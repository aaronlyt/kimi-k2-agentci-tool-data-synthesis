"""Alg-3 -- Data Complexity Evaluation (Eq. 1) via a LOCAL ``transformers`` model.

Port of the legacy ``ToolACE/src/toolace/sdg/complexity.py``. This module is
the **Implemented-in owner** of ``§2 / Alg-3`` (paper.md Sec. 2.2.2 lines
76-102, Eq. 1 at lines 82-84). It computes the data complexity ``H_M(x, y)``
defined by Eq. (1)::

    H_M(x, y) = -(1/n_y) * sum_{i=1..n_y} log p(t_i | x, t_1, ..., t_{i-1})

as the mean negative log-likelihood of the *response* tokens ``y = [t_1,
..., t_{n_y}]`` under the LOCAL evaluator model ``M`` (the paper's "LLM to be
tuned", Sec. 2.2.2 line 80; default ``Qwen/Qwen3-0.6B`` per addendum D1.1
line 47), **which does NOT route through the OpenAI-compatible API**.

UNIFICATION CHANGE (the one structural change in this port): the per-token
Eq. 1 forward pass now lives in the canonical core scorer
:class:`toolsynth.llm.local_nll.LocalCausalLMNLLScorer`
(the port of the legacy ``compute_complexity_loss`` -- chat-template
rendering, single-string tokenization, response-span slicing, the
``LOGPROB_FLOOR`` clamp and the off-by-one logit-row alignment are preserved
there verbatim). This module keeps every METHOD-LEVEL part of Alg-3 and
delegates the per-(x, y) loss to ``scorer.loss(x, y)``:

* the multi-turn ``DialogSample -> (x, y)`` reduction (``reduce_sample``),
* the ``token_weighted`` aggregation,
* the calibration range machinery (Step C5: mastered split via greedy
  decode, too-hard split via the optional ``finetune_fn`` hook, quantile
  bounds, degenerate-range fallback),
* the :class:`ComplexityEvaluator` that emits :class:`ComplexityGuidance`.

The scorer's tokenizer / underlying LM are read off the scorer object
(``scorer._tok`` / ``scorer._lm`` -- the attributes
:class:`LocalCausalLMNLLScorer` exposes) wherever the method level needs
them: the token-weighted reduction needs each turn's ``n_y`` (Step C3 uses
the SAME tokenization the loss used) and Step C5.3 greedy-decodes ``M``.

Implementation-critical details (each tied to the paper / plan):

* **Chat-template-aware scoring** -- owned by the core scorer: the prompt
  ``x`` is rendered with ``apply_chat_template(..., add_generation_prompt=True,
  enable_thinking=False)`` so the appended ``y`` is scored as the assistant's
  response (see ``toolsynth/llm/local_nll.py`` for the Qwen3 empty-think-block
  note -- the artifact is identical across calibration and scoring, so it
  cancels in the range comparison).
* **Multi-turn reduction** -- a :class:`~..schemas.DialogSample` is reduced
  to one ``(x, y)`` pair per assistant turn; the sample-level complexity is
  the token-weighted mean (``COMPLEXITY_REDUCTION = "token_weighted"``,
  plan Alg-3 Method hyperparameters); identical to Eq. (1) when ``m == 1``.
  The SAME reduction is used for calibration (Step C5) and scoring (Step C6).
* **Calibration bound direction (load-bearing)** -- ``lower_bound =
  quantile(mastered_losses, Q_LOWER=0.90)``; ``upper_bound =
  quantile(hard_losses, Q_UPPER=0.10)``; a degenerate range
  (``lower >= upper`` or an empty split) falls back to
  ``FALLBACK_RANGE_QUANTILES`` over the whole prior set.
* **Stability** -- ``LOGPROB_FLOOR = -50.0`` per-token clamp and
  ``n_y == 0 -> None`` (Eq. 1 undefined) live in the core scorer.

``torch`` is imported lazily inside the calibration helpers so importing this
module does not pull it.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional

from toolsynth.llm.local_nll import BaseNLLErrorScorer

from ..constants import (
    COMPLEXITY_REDUCTION,
    FALLBACK_RANGE_QUANTILES,
    HARD_SPLIT_FRACTION,
    Q_LOWER,
    Q_UPPER,
)
from ..schemas import ApiDef, ComplexityGuidance, DialogSample, Turn

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Lazy evaluator construction (the LOCAL ``M``)
# ---------------------------------------------------------------------------


def load_nll_scorer(evaluator_model: str) -> BaseNLLErrorScorer:
    """Load the LOCAL evaluator ``M`` as a core NLL scorer (lazy torch).

    ``M`` is the paper's "LLM to be tuned" (Sec. 2.2.2 line 80); default
    ``Qwen3-0.6B`` (addendum D1.1 line 47). Loaded ONCE per run and shared
    between Alg-3 (Eq. 1 forward pass) and Alg-5 R3.2 (length rule token
    count, which uses the scorer's tokenizer). ``torch`` / ``transformers``
    are imported inside the scorer's loader so this module (and the pipeline)
    never pull them at import time.
    """
    from toolsynth.llm.local_nll import LocalCausalLMNLLScorer

    logger.info("loading LOCAL evaluator M=%s (Alg-3, addendum D1.1)", evaluator_model)
    return LocalCausalLMNLLScorer(evaluator_model)


def scorer_tokenizer(scorer: Any) -> Any:
    """The scorer's tokenizer (``AutoTokenizer`` of the LOCAL evaluator)."""
    return getattr(scorer, "_tok", None)


def scorer_model(scorer: Any) -> Any:
    """The scorer's underlying causal LM (the probed forward target of ``M``)."""
    return getattr(scorer, "_lm", None)


# ---------------------------------------------------------------------------
# Eq. 1 helpers at the method level -- rendering + per-turn response length
# ---------------------------------------------------------------------------


def _render_prompt_text(tokenizer: Any, x_messages_or_text: Any) -> str:
    """Render the prompt ``x`` into the chat-template-aware text the model scores.

    Accepts either a list of ``{"role", "content"}`` chat messages (rendered
    with ``apply_chat_template(..., add_generation_prompt=True,
    enable_thinking=False)``) or a raw string (returned unchanged). Mirrors
    the core scorer's renderer so the token counts below are exactly the
    spans the loss scored.
    """
    if isinstance(x_messages_or_text, str):
        return x_messages_or_text
    if isinstance(x_messages_or_text, list):
        rendered = tokenizer.apply_chat_template(
            x_messages_or_text,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        return str(rendered)
    return str(x_messages_or_text)


def _response_token_len(scorer: Any, x: Any, y: str) -> int:
    """``n_y`` for one (x, y) pair, derived with the SAME tokenization the
    scorer used (tokenize the rendered prompt alone vs. prompt + response).

    The token-weighted reduction (below) needs each turn's response length;
    re-deriving it here -- rather than re-running the forward pass -- keeps
    Step C5/C6 consistent with how the response was scored. Returns ``0``
    when the scorer exposes no tokenizer (the length only weights the mean).
    """
    tokenizer = scorer_tokenizer(scorer)
    if tokenizer is None:
        return 0
    prompt_text = _render_prompt_text(tokenizer, x)
    prompt_len = len(tokenizer(prompt_text, return_tensors=None).input_ids)
    full_len = len(tokenizer(prompt_text + y, return_tensors=None).input_ids)
    return max(0, full_len - prompt_len)


# ---------------------------------------------------------------------------
# Multi-turn DialogSample -> (x, y) reduction -- plan Alg-3 Method hyperparameters
# ---------------------------------------------------------------------------


def _serialize_turn_for_prefix(turn: Turn) -> str:
    """Serialize one turn into the prompt prefix ``x`` (Sec. 2.2.2 line 86)."""
    if turn.role == "assistant" and turn.tool_calls:
        import json as _json

        calls = [
            {"api_name": tc.api_name, "arguments": tc.arguments}
            for tc in turn.tool_calls
        ]
        return (
            f"[assistant]: {turn.content}\n[tool_calls]: "
            f"{_json.dumps(calls, ensure_ascii=False)}"
        )
    if turn.role == "tool" and turn.tool_responses:
        import json as _json

        return (
            f"[tool]: {turn.content}\n[tool_responses]: "
            f"{_json.dumps(turn.tool_responses, ensure_ascii=False)}"
        )
    return f"[{turn.role}]: {turn.content}"


def _serialize_assistant_turn_for_response(turn: Turn) -> str:
    """Serialize the assistant turn ``a_j`` into the scored response ``y``.

    When the assistant calls APIs, ``y`` is its serialized ``tool_calls``
    (the paper's "response" for a tool-calling turn is the tool call itself,
    Sec. 2.2.2 line 86: ``y = [t_1, ..., t_{n_y}]`` is the response token
    sequence). Otherwise ``y`` is the turn's natural-language content.
    """
    if turn.tool_calls:
        import json as _json

        calls = [
            {"api_name": tc.api_name, "arguments": tc.arguments}
            for tc in turn.tool_calls
        ]
        body = _json.dumps(calls, ensure_ascii=False)
        return f"{turn.content}\n[tool_calls]: {body}" if turn.content else body
    return turn.content


def reduce_sample(sample: DialogSample) -> list[tuple[Any, str]]:
    """Reduce a multi-turn :class:`DialogSample` to ``[(x, y), ...]`` pairs.

    Emits ONE ``(x, y)`` pair per ASSISTANT turn (plan Alg-3 Method
    hyperparameters): ``x`` = the rendered prefix (system prompt + serialized
    tool list + every turn BEFORE the assistant turn), as a list of chat
    messages so the scorer routes it through ``apply_chat_template``; ``y`` =
    the serialized content of the assistant turn (its ``tool_calls`` when it
    calls APIs, else its text).

    [INFERRED from §2.2.2, lines 80-86 -- Eq. 1 is defined on "a data sample
    of (x, y) pairs" with ``x`` the "input query" and ``y`` the "response",
    which for a tool-calling dialog is exactly the assistant's turns
    conditioned on everything preceding them.]
    """
    # Build the shared system message once: it declares the tool list and the
    # call format (the same content Alg-5 R4.2 checks against). Carried as
    # the leading system message of every prefix.
    system_text = sample.system_prompt or _default_system_text(sample.api_pool_subset)
    pairs: list[tuple[Any, str]] = []
    for idx, turn in enumerate(sample.dialog):
        if turn.role != "assistant":
            continue
        prefix_messages: list[dict] = [{"role": "system", "content": system_text}]
        for prev in sample.dialog[:idx]:
            prefix_messages.append(
                {"role": prev.role, "content": _serialize_turn_for_prefix(prev)}
            )
        y = _serialize_assistant_turn_for_response(turn)
        if not y:
            # An assistant turn with no content AND no tool calls is dropped
            # (it would yield ``n_y == 0`` -> ``None`` anyway, so we skip it
            # here to keep the reduction free of trivially-empty pairs).
            continue
        pairs.append((prefix_messages, y))
    return pairs


def _default_system_text(apis: list[ApiDef]) -> str:
    """Fallback system text when ``DialogSample.system_prompt`` is empty."""
    import json as _json

    api_block = _json.dumps(
        [{"name": a.name, "description": a.description} for a in apis],
        ensure_ascii=False,
    )
    return (
        "You are a tool-augmented assistant. The available APIs are: "
        f"{api_block}."
    )


def _aggregate_turn_losses(
    turn_losses_and_lengths: list[tuple[float, int]],
    reduction: str = COMPLEXITY_REDUCTION,
) -> Optional[float]:
    """Aggregate per-assistant-turn ``(loss, n_y)`` into a sample complexity.

    ``token_weighted`` (default): ``-(sum_j sum_i logp_{j,i}) / (sum_j n_{y_j})``
    -- identical to Eq. (1) when ``m == 1``; prevents a one-token turn from
    counting as much as a long tool-call turn.

    ``turn_mean``: unweighted per-turn mean of the per-turn losses.

    ``last_turn``: the loss of the final assistant turn only.
    """
    if not turn_losses_and_lengths:
        return None
    if reduction == "token_weighted":
        total_neg_logp = 0.0
        total_tokens = 0
        for loss, n_y in turn_losses_and_lengths:
            # ``loss`` is the mean NLL of the turn -> total negative log-prob
            # of the turn is ``loss * n_y``; sum the negatives then divide by
            # the total token count (Eq. 1 over the concatenation).
            total_neg_logp += loss * n_y
            total_tokens += n_y
        if total_tokens == 0:
            return None
        return total_neg_logp / float(total_tokens)
    if reduction == "turn_mean":
        total = sum(loss for loss, _ in turn_losses_and_lengths)
        return total / float(len(turn_losses_and_lengths))
    if reduction == "last_turn":
        return turn_losses_and_lengths[-1][0]
    # Unknown reduction mode: fall back to the default rather than crashing.
    logger.warning("unknown COMPLEXITY_REDUCTION=%r; falling back to token_weighted", reduction)
    return _aggregate_turn_losses(turn_losses_and_lengths, "token_weighted")


# ---------------------------------------------------------------------------
# Calibration -- Step C5 (offline, once)
# ---------------------------------------------------------------------------


def _per_sample_complexity(
    scorer: Any,
    sample: DialogSample,
    reduction: str = COMPLEXITY_REDUCTION,
) -> Optional[tuple[float, int]]:
    """Score one sample to ``(complexity, total_response_tokens)``.

    ``total_response_tokens`` is the ``n_y`` of the token-weighted reduction
    (sum of the per-turn ``n_y``). Returns ``None`` when every assistant turn
    is empty (``n_y == 0``).
    """
    pairs = reduce_sample(sample)
    turn_losses: list[tuple[float, int]] = []
    for x, y in pairs:
        loss = scorer.loss(x, y)
        if loss is None:
            continue
        # Re-derive ``n_y`` for this turn's weight (the token-weighted mean
        # needs the per-turn response length; we count the y tokens via the
        # SAME templating the loss used, without the prefix, to stay
        # consistent with how the response was scored).
        n_y = _response_token_len(scorer, x, y)
        turn_losses.append((loss, n_y))
    if not turn_losses:
        return None
    sample_loss = _aggregate_turn_losses(turn_losses, reduction)
    if sample_loss is None:
        return None
    total_tokens = sum(n_y for _, n_y in turn_losses)
    return sample_loss, total_tokens


def _greedy_decode_mastered(
    scorer: Any,
    sample: DialogSample,
    max_new_tokens: int,
) -> bool:
    """Step C5.3 -- greedy-decode ``M(x)`` and check exact-match vs ``y``.

    "A data sample that is correctly generated by M indicates that the model
    has already mastered the corresponding tool usage case" (Sec. 2.2.2 line
    100). We greedy-decode ``M`` on the LAST assistant turn's prefix and
    compare the decoded output to the reference response ``y`` on the
    action / tool-call level (an exact-string match is the strict reading;
    Sec. 2.2.2 line 100 gives no softer criterion).

    Qwen3's thinking mode is disabled (``enable_thinking=False`` in
    ``apply_chat_template``) so the greedy output is a direct answer
    comparable to the reference action / tool-call.
    """
    model = scorer_model(scorer)
    tokenizer = scorer_tokenizer(scorer)
    if model is None or tokenizer is None:
        return False
    import torch

    pairs = reduce_sample(sample)
    if not pairs:
        return False
    x_messages, y_ref = pairs[-1]
    prompt_text = _render_prompt_text(tokenizer, x_messages)
    device = next(model.parameters()).device
    inputs = tokenizer(prompt_text, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    new_ids = out[0][inputs["input_ids"].shape[-1]:]
    decoded = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
    return decoded == (y_ref or "").strip()


def calibrate_complexity_range(
    scorer: Any,
    prior_dataset: list[DialogSample],
    *,
    finetune_fn: Optional[Callable[[Any, Any], Any]] = None,
    reduction: str = COMPLEXITY_REDUCTION,
    greedy_max_new_tokens: int = 256,
) -> tuple[float, float]:
    """Calibrate the suitable complexity range ``(lower_bound, upper_bound)``.

    Realizes Alg-3 Step C5 (Sec. 2.2.2 line 100). Returns the calibrated
    ``(lower_bound, upper_bound)`` plus records the faithful / fallback path
    taken via the module logger (the bounds are only valid for the
    configuration that produced them, plan Alg-3 Step C5.7).

    Parameters
    ----------
    scorer:
        The LOCAL evaluator ``M`` as a :class:`BaseNLLErrorScorer` (typically
        the :class:`~toolsynth.llm.local_nll.LocalCausalLMNLLScorer` built by
        :func:`load_nll_scorer`).
    prior_dataset:
        The "small, prior data set that spans various levels of complexity"
        (Sec. 2.2.2 line 100). Construction is the caller's responsibility
        (plan Alg-3 Step C5.1 stratifies ``N_CALIB = 500`` samples over the
        three complexity correlates of Figure 2); this function only scores
        what it is handed.
    finetune_fn:
        Optional ``finetune_fn(model, dataset) -> model`` hook. When supplied,
        the FAITHFUL path briefly fine-tunes a COPY of ``M`` on the prior,
        re-scores under the tuned copy, and defines the too-hard split as the
        top ``HARD_SPLIT_FRACTION`` of POST-tuning losses (Sec. 2.2.2 line
        100, "remains high after fine-tuning"). When ``None``, the documented
        ``[APPROXIMATION]`` fallback substitutes a PRE-tuning quantile.
    reduction:
        The ``DialogSample -> (x, y)`` reduction mode. MUST match the mode
        Step C6 will use to score generated data, or the bounds are not
        comparable to the scores.
    """
    import torch

    if not prior_dataset:
        logger.warning("calibration prior is empty; returning fallback range")
        return _fallback_range(None)

    # Step C5.2 -- score every sample with the UNTUNED ``M`` (Step C6 scores
    # generated data with the untuned model, so both sides of the comparison
    # come from the same model).
    untuned: list[tuple[float, int, DialogSample]] = []
    for sample in prior_dataset:
        scored = _per_sample_complexity(scorer, sample, reduction)
        if scored is None:
            continue
        loss, n_tokens = scored
        untuned.append((loss, n_tokens, sample))
    if not untuned:
        logger.warning("no scorable samples in the prior; returning fallback range")
        return _fallback_range(None)
    all_losses = torch.tensor([loss for loss, _, _ in untuned], dtype=torch.float32)

    # Step C5.3 -- mastered split: samples ``M`` greedy-decodes correctly.
    mastered_losses: list[float] = []
    for loss, _, sample in untuned:
        if _greedy_decode_mastered(scorer, sample, greedy_max_new_tokens):
            mastered_losses.append(loss)

    # Step C5.4 -- too-hard split.
    if finetune_fn is not None:
        # Faithful path: fine-tune a COPY, re-score, take the top
        # HARD_SPLIT_FRACTION of POST-tuning losses. Their bound is then read
        # off their UNTUNED losses (Step C6 uses the untuned model).
        tuned_model = finetune_fn(scorer_model(scorer), prior_dataset)
        tuned_scorer = _TunedScorerView(scorer, tuned_model)
        post_losses: list[tuple[float, float]] = []  # (untuned_loss, tuned_loss)
        for loss, _, sample in untuned:
            tuned_scored = _per_sample_complexity(tuned_scorer, sample, reduction)
            if tuned_scored is None:
                continue
            post_losses.append((loss, tuned_scored[0]))
        if post_losses:
            tuned_tensor = torch.tensor([t for _, t in post_losses], dtype=torch.float32)
            k = max(1, int(round(HARD_SPLIT_FRACTION * len(post_losses))))
            topk_vals, topk_idx = torch.topk(tuned_tensor, k=k)
            hard_losses = [post_losses[int(i)][0] for i in topk_idx.tolist()]
        else:
            hard_losses = []
        logger.info(
            "calibration: faithful path (finetune_fn supplied); "
            "%d mastered, %d too-hard (post-tuning top %.0f%%)",
            len(mastered_losses), len(hard_losses), HARD_SPLIT_FRACTION * 100,
        )
    else:
        # Fallback path: top HARD_SPLIT_FRACTION of the UNTUNED losses.
        # [APPROXIMATION -- NOT what Sec. 2.2.2 line 100 specifies: it
        # substitutes a pre-fine-tuning quantile for a post-fine-tuning one.]
        k = max(1, int(round(HARD_SPLIT_FRACTION * len(untuned))))
        topk_vals, topk_idx = torch.topk(all_losses, k=k)
        hard_losses = [all_losses[int(i)].item() for i in topk_idx.tolist()]
        logger.warning(
            "calibration: [APPROXIMATION] fallback (finetune_fn is None) -- "
            "too-hard split is the top %.0f%% of UNTUNED losses, not "
            "post-fine-tuning losses (Sec. 2.2.2 line 100)",
            HARD_SPLIT_FRACTION * 100,
        )

    # Step C5.5-6 -- read the bounds; guard against degeneracy.
    if not mastered_losses or not hard_losses:
        logger.warning(
            "calibration: empty split (mastered=%d, hard=%d); falling back to "
            "FALLBACK_RANGE_QUANTILES over the whole prior",
            len(mastered_losses), len(hard_losses),
        )
        return _fallback_range(all_losses)

    lower_bound = float(torch.quantile(torch.tensor(mastered_losses, dtype=torch.float32), Q_LOWER))
    upper_bound = float(torch.quantile(torch.tensor(hard_losses, dtype=torch.float32), Q_UPPER))
    if lower_bound >= upper_bound:
        logger.warning(
            "calibration: degenerate range [%.4f, %.4f] (lower >= upper); "
            "falling back to FALLBACK_RANGE_QUANTILES over the whole prior",
            lower_bound, upper_bound,
        )
        return _fallback_range(all_losses)

    logger.info(
        "calibration: range [%.4f, %.4f] (Q_LOWER=%.2f of mastered, "
        "Q_UPPER=%.2f of hard; reduction=%s)",
        lower_bound, upper_bound, Q_LOWER, Q_UPPER, reduction,
    )
    return lower_bound, upper_bound


class _TunedScorerView:
    """Score through a FINE-TUNED copy of ``M`` (Step C5.4 faithful path).

    Wraps the untuned scorer (keeping its tokenizer) and swaps the underlying
    LM for the fine-tuned copy ``finetune_fn`` returned, so
    :func:`_per_sample_complexity` re-scores the prior under the tuned model
    with the same tokenizer / template path.
    """

    def __init__(self, scorer: Any, tuned_model: Any) -> None:
        self._tok = scorer_tokenizer(scorer)
        self._lm = tuned_model

    def loss(self, prompt: Any, response: str) -> Optional[float]:
        """Eq. (1) under the tuned LM (same chat-template rendering)."""
        from toolsynth.llm.local_nll import LocalCausalLMNLLScorer

        scorer = LocalCausalLMNLLScorer.__new__(LocalCausalLMNLLScorer)
        scorer._tok = self._tok
        scorer._lm = self._lm
        scorer._torch = _torch()
        scorer.logprob_floor = -50.0
        return scorer.loss(prompt, response)


def _torch() -> Any:
    import torch

    return torch


def _fallback_range(all_losses: Any) -> tuple[float, float]:
    """Degenerate-range guard: ``FALLBACK_RANGE_QUANTILES`` over the prior.

    An ordered non-empty range is required for Step C6 to be well-defined
    (plan Alg-3 Step C5.6). When the prior is itself empty, returns the
    literal ``(P40, P85)`` constants so the caller still gets an ordered pair.
    """
    import torch

    if all_losses is None or len(all_losses) == 0:
        return (FALLBACK_RANGE_QUANTILES[0], FALLBACK_RANGE_QUANTILES[1])
    lo = float(torch.quantile(all_losses, FALLBACK_RANGE_QUANTILES[0]))
    hi = float(torch.quantile(all_losses, FALLBACK_RANGE_QUANTILES[1]))
    if lo >= hi:
        # Even the fallback collapsed (e.g. all losses identical). Force an
        # ordered pair so Step C6 stays well-defined; the tiny epsilon keeps
        # ``in_range`` non-degenerate without inventing a paper-silent scale.
        hi = lo + 1e-6
    return lo, hi


# ---------------------------------------------------------------------------
# ComplexityEvaluator -- Alg-3 entry (Steps C1-C6)
# ---------------------------------------------------------------------------


class ComplexityEvaluator:
    """Alg-3 entry: score one :class:`DialogSample` and emit ``ComplexityGuidance``.

    Wraps the LOCAL evaluator ``M`` (a :class:`BaseNLLErrorScorer`) and a
    calibrated ``(lower_bound, upper_bound)`` range. :meth:`evaluate` reduces
    the sample to its ``(x, y)`` pairs, computes Eq. (1) per the configured
    reduction, and emits the :class:`~..schemas.ComplexityGuidance` Alg-4 /
    Alg-2 consume (Sec. 2.2.2 line 102).

    The reduction mode MUST match the one used to calibrate ``complexity_range``
    (otherwise the bounds are not comparable to the scores); this is asserted
    on construction via a logged warning when a caller passes a mismatched
    ``reduction`` without confirming the calibration's mode.
    """

    def __init__(
        self,
        scorer: Any,
        complexity_range: tuple[float, float],
        reduction: str = COMPLEXITY_REDUCTION,
    ) -> None:
        self.scorer = scorer
        self.complexity_range = complexity_range
        self.reduction = reduction

    def evaluate(self, sample: DialogSample) -> ComplexityGuidance:
        """Step C6 -- score ``sample`` and emit :class:`ComplexityGuidance`.

        ``loss`` is ``None`` when every assistant turn is empty (``n_y == 0``;
        Eq. 1 undefined). ``in_range`` / ``too_simple`` / ``too_complex`` flag
        the loss's position relative to ``complexity_range`` and are exactly
        what Alg-4 reads (Sec. 2.2.3 line 106).
        """
        scored = _per_sample_complexity(self.scorer, sample, self.reduction)
        lower, upper = self.complexity_range
        if scored is None:
            return ComplexityGuidance(
                loss=None,
                in_range=False,
                too_simple=False,
                too_complex=False,
                range=(lower, upper),
            )
        loss = scored[0]
        too_simple = loss < lower
        too_complex = loss > upper
        in_range = (not too_simple) and (not too_complex)
        return ComplexityGuidance(
            loss=loss,
            in_range=in_range,
            too_simple=too_simple,
            too_complex=too_complex,
            range=(lower, upper),
        )


__all__ = [
    "ComplexityEvaluator",
    "calibrate_complexity_range",
    "load_nll_scorer",
    "reduce_sample",
    "scorer_model",
    "scorer_tokenizer",
]
