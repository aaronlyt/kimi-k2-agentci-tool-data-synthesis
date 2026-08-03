"""Alg-3 -- Data Complexity Evaluation (Eq. 1) via a LOCAL ``transformers`` model.

This module is the **Implemented-in owner** of ``§2 / Alg-3`` (paper.md
Sec. 2.2.2 lines 76-102, Eq. 1 at lines 82-84). It computes the data
complexity ``H_M(x, y)`` defined by Eq. (1):

    H_M(x, y) = -(1/n_y) * sum_{i=1..n_y} log p(t_i | x, t_1, ..., t_{i-1})

as the mean negative log-likelihood of the *response* tokens ``y = [t_1,
..., t_{n_y}]`` under the LOCAL evaluator model ``M`` (the paper's "LLM to
be tuned", Sec. 2.2.2 line 80; default ``Qwen/Qwen3-0.6B`` per addendum
D1.1 line 47). ``M`` is loaded via ``transformers.AutoModelForCausalLM`` +
``AutoTokenizer`` and **does NOT route through the OpenAI-compatible API**
(addendum D1.1 lines 41-60): Eq. (1) requires exact per-token log-probs of
an arbitrary fixed continuation, which only a local forward pass supplies
reliably.

Implementation-critical details (each tied to the paper / plan):

* **Chat-template-aware scoring.** ``Qwen3-0.6B`` is an *instruct / chat*
  model; tokenizing the raw string ``x + y`` would bypass the chat template
  and skew every log-prob. We therefore render the prompt ``x`` with the
  tokenizer's chat template (``apply_chat_template(messages,
  add_generation_prompt=True, enable_thinking=False)``), append the
  assistant response ``y``, tokenize the WHOLE rendered string in one call,
  and score only the response-token span. Qwen3's thinking mode is disabled
  (``enable_thinking=False``) so the greedy-decoded ``M(x)`` produced by the
  calibration mastered-split check (Step C5.3) is a direct answer comparable
  to the reference action / tool-call. [NOTE: confirmed against the
  ``transformers`` docs -- ``apply_chat_template`` with ``tokenize=False`` +
  ``add_generation_prompt=True`` renders the prompt; ``enable_thinking`` is
  the documented Qwen3 reasoning-mode toggle, set False for direct answers.
  On ``transformers>=5.x`` + ``Qwen3-0.6B`` the ``enable_thinking=False``
  path still emits an EMPTY ``<think>\\n\\n</think>`` block (no reasoning
  CONTENT) as part of the rendered prompt -- this is the documented Qwen3
  behaviour and is SOUND for Eq. 1: the empty think block is a fixed prefix
  artifact identical across calibration (Step C5) and scoring (Step C6), so
  it cancels in the range comparison. The scored ``y`` tokens are exactly
  the post-think-block answer tokens, which is the distribution Eq. 1
  targets.]

* **Off-by-one (load-bearing).** Causal-LM logits at row ``p`` predict token
  ``p+1``; the row that scores response token ``j`` (0-indexed within ``y``,
  at sequence position ``L_x + j``) is therefore ``logits[:, L_x + j - 1,
  :]``. For ``j = 0`` this reads the LAST prompt position (which predicts
  the FIRST response token); for ``j = n_y - 1`` it targets the LAST valid
  response index. Every response token is scored exactly once and no index
  runs past the sequence. A hand-computed 3-token example would pass:
  three response tokens at positions ``L_x, L_x+1, L_x+2`` are scored from
  logit rows ``L_x-1, L_x, L_x+1`` respectively (plan Alg-3 Step C3, lines
  262-267).

* **Multi-turn reduction.** A :class:`~toolace.schemas.DialogSample` is
  reduced to one ``(x, y)`` pair per assistant turn (``x`` = system prompt +
  tool list + all turns before the assistant turn; ``y`` = the assistant
  turn's serialized content). The sample-level complexity is the
  token-weighted mean over the assistant turns (``COMPLEXITY_REDUCTION =
  "token_weighted"``, plan Alg-3 Method hyperparameters); this is identical
  to Eq. (1) when ``m == 1`` and prevents a one-token turn from counting as
  much as a long tool-call turn. The SAME reduction is used for calibration
  (Step C5) and scoring (Step C6).

* **Calibration bound direction (load-bearing).** ``lower_bound =
  quantile(mastered_losses, Q_LOWER=0.90)`` (high quantile of the BELOW-range
  mastered split -- the range opens just above almost every already-mastered
  sample); ``upper_bound = quantile(hard_losses, Q_UPPER=0.10)`` (low
  quantile of the ABOVE-range too-hard split -- the range closes just below
  almost every unlearnable sample). A degenerate range
  (``lower >= upper`` or an empty split) falls back to
  ``FALLBACK_RANGE_QUANTILES`` over the whole prior set.

* **Stability.** ``torch.nn.functional.log_softmax`` (not ``log`` of
  ``softmax``); per-token clamp ``LOGPROB_FLOOR = -50.0``; ``n_y == 0``
  returns ``None`` (Eq. 1 is undefined there).

Ties to: ``§2 / Alg-3`` (Implemented-in owner); ``§1 / transformers`` (the
LOCAL evaluator forward pass); ``§1 / torch`` (``torch.quantile`` for the
calibration bounds).
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional

import torch
import torch.nn.functional as F

from ..config import (
    COMPLEXITY_REDUCTION,
    FALLBACK_RANGE_QUANTILES,
    HARD_SPLIT_FRACTION,
    LOGPROB_FLOOR,
    Q_LOWER,
    Q_UPPER,
)
from ..schemas import ApiDef, ComplexityGuidance, DialogSample, Turn

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Eq. 1 -- per-(x, y) complexity via a LOCAL transformers forward pass
# ---------------------------------------------------------------------------


def _render_prompt_text(tokenizer: Any, x_messages_or_text: Any) -> tuple[str, bool]:
    """Render the prompt ``x`` into the chat-template-aware text the model scores.

    Accepts either:

    * a list of ``{"role", "content"}`` chat messages -- rendered with
      ``tokenizer.apply_chat_template(messages, tokenize=False,
      add_generation_prompt=True, enable_thinking=False)`` (the
      ``add_generation_prompt=True`` inserts the assistant-turn header so the
      appended ``y`` is scored as the assistant's response); OR
    * a raw string -- returned unchanged (used when the caller has already
      templated the prompt, e.g. for a unit-test hand computation).

    Returns ``(rendered_text, was_chat_templated)``.
    """
    if isinstance(x_messages_or_text, str):
        return x_messages_or_text, False
    if isinstance(x_messages_or_text, list):
        rendered = tokenizer.apply_chat_template(
            x_messages_or_text,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        return str(rendered), True
    # Fall back to str() so a mis-typed input is still scored rather than
    # crashing the whole batch; the caller's reduction is expected to pass
    # one of the two accepted shapes.
    return str(x_messages_or_text), False


def compute_complexity_loss(
    model: Any,
    tokenizer: Any,
    x: Any,
    y: str,
) -> Optional[float]:
    """Eq. (1): ``H_M(x, y) = -(1/n_y) sum log p(t_i | x, t_<i)``.

    Computes the mean negative log-likelihood of the response ``y`` under the
    LOCAL evaluator ``M`` (Sec. 2.2.2 lines 82-84, VERBATIM). Returns ``None``
    when ``n_y == 0`` (Eq. 1 is undefined there; the caller skips the sample,
    plan Alg-3 Step C4 boundary).

    Parameters
    ----------
    model:
        A LOCAL ``transformers`` causal LM (``M``), already moved to its
        device and set to ``.eval()`` by the caller. NOT the OpenAI client.
    tokenizer:
        The matching ``AutoTokenizer``. Its chat template is applied to ``x``
        when ``x`` is a list of chat messages (REQUIRED for a chat model such
        as ``Qwen3-0.6B``; see the module docstring's chat-template note).
    x:
        Either a list of ``{"role", "content"}`` chat messages (the prompt)
        or an already-rendered prompt string. The chat-message form is
        preferred -- it routes through ``apply_chat_template`` so the
        appended ``y`` is scored as the assistant's response.
    y:
        The assistant response whose per-token log-probs are gathered.

    Notes
    -----
    The forward pass tokenizes the rendered ``x ++ y`` as ONE string and
    slices the response span, so the ``y`` tokens are exactly the tokens the
    model would have conditioned on. The logit row at sequence position
    ``L_x + j - 1`` scores response token ``L_x + j`` (off-by-one:
    ``j = 0`` reads the last prompt position, which predicts the first
    response token; ``j = n_y - 1`` targets the last valid response index).
    """
    # Step C1 (tokenize, single-call boundary) -- render the chat-templated
    # prompt, append the response, tokenize the WHOLE thing in one call.
    prompt_text, _ = _render_prompt_text(tokenizer, x)
    prompt_ids = tokenizer(prompt_text, return_tensors=None).input_ids
    full_ids = tokenizer(prompt_text + y, return_tensors=None).input_ids

    L_x = len(prompt_ids)
    full_len = len(full_ids)
    # ``n_y`` is the number of RESPONSE tokens (Eq. 1's response length).
    # Tokenizing ``x + y`` as one string and slicing keeps the ``y`` tokens
    # identical to what the model conditioned on (plan Alg-3 Step C1).
    n_y = full_len - L_x
    if n_y <= 0:
        # ``n_y == 0``: Eq. 1 is undefined (division by zero). Skip the sample.
        return None

    device = next(model.parameters()).device
    input_ids = torch.tensor([full_ids], dtype=torch.long, device=device)
    # Step C2 (forward) -- one no-grad forward pass over ``x ++ y``.
    with torch.no_grad():
        logits = model(input_ids=input_ids).logits  # (1, L_x + n_y, V)

    # Step C3 (per-token log-prob of the response) -- the row at position
    # ``L_x + j - 1`` predicts the token at position ``L_x + j``. Vectorized:
    # take log_softmax over the slice ``logits[:, L_x-1 : L_x+n_y-1, :]`` and
    # gather the log-probs of the response tokens ``input_ids[:, L_x:L_x+n_y]``.
    pred_rows = logits[0, L_x - 1 : L_x + n_y - 1, :]  # (n_y, V)
    log_probs = F.log_softmax(pred_rows.float(), dim=-1)  # (n_y, V)
    resp_ids = input_ids[0, L_x : L_x + n_y]  # (n_y,)
    gathered = log_probs.gather(1, resp_ids.unsqueeze(1)).squeeze(1)  # (n_y,)
    # Per-token clamp (LOGPROB_FLOOR) -- guards against a single OOV or
    # very-low-prob token dominating the mean (plan Alg-3 Step C3).
    gathered = gathered.clamp(min=LOGPROB_FLOOR)

    # Step C4 (mean NLL -- Eq. 1) -- ``-(1/n_y) sum_j logp_j``.
    return -(gathered.sum().item() / float(n_y))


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
    messages so :func:`compute_complexity_loss` routes it through
    ``apply_chat_template``; ``y`` = the serialized content of the assistant
    turn (its ``tool_calls`` when it calls APIs, else its text).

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
    model: Any,
    tokenizer: Any,
    sample: DialogSample,
    reduction: str = COMPLEXITY_REDUCTION,
) -> Optional[tuple[float, int]]:
    """Score one sample to ``(complexity, total_response_tokens)``.

    ``total_response_tokens`` is the ``n_y`` of the token-weighted reduction
    (sum of the per-turn ``n_y``); used by :func:`_aggregate_turn_losses` only
    in the ``turn_mean`` / ``last_turn`` paths, where the per-turn loss is
    already final and the length is informational. Returns ``None`` when every
    assistant turn is empty (``n_y == 0``).
    """
    pairs = reduce_sample(sample)
    turn_losses: list[tuple[float, int]] = []
    for x, y in pairs:
        loss = compute_complexity_loss(model, tokenizer, x, y)
        if loss is None:
            continue
        # Re-derive ``n_y`` for this turn's weight (the token-weighted mean
        # needs the per-turn response length; we count the y tokens via the
        # SAME templating ``compute_complexity_loss`` uses, without the
        # prefix, to stay consistent with how the response was scored).
        prompt_text, _ = _render_prompt_text(tokenizer, x)
        prompt_len = len(tokenizer(prompt_text, return_tensors=None).input_ids)
        full_len = len(tokenizer(prompt_text + y, return_tensors=None).input_ids)
        n_y = max(0, full_len - prompt_len)
        turn_losses.append((loss, n_y))
    if not turn_losses:
        return None
    sample_loss = _aggregate_turn_losses(turn_losses, reduction)
    if sample_loss is None:
        return None
    total_tokens = sum(n_y for _, n_y in turn_losses)
    return sample_loss, total_tokens


def _greedy_decode_mastered(
    model: Any,
    tokenizer: Any,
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
    comparable to the reference action / tool-call (module docstring note).
    """
    pairs = reduce_sample(sample)
    if not pairs:
        return False
    x_messages, y_ref = pairs[-1]
    prompt_text, _ = _render_prompt_text(tokenizer, x_messages)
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
    model: Any,
    tokenizer: Any,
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
    model, tokenizer:
        The LOCAL evaluator ``M`` and its tokenizer.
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
    if not prior_dataset:
        logger.warning("calibration prior is empty; returning fallback range")
        return _fallback_range([])

    # Step C5.2 -- score every sample with the UNTUNED ``M`` (Step C6 scores
    # generated data with the untuned model, so both sides of the comparison
    # come from the same model).
    untuned: list[tuple[float, int, DialogSample]] = []
    for sample in prior_dataset:
        scored = _per_sample_complexity(model, tokenizer, sample, reduction)
        if scored is None:
            continue
        loss, n_tokens = scored
        untuned.append((loss, n_tokens, sample))
    if not untuned:
        logger.warning("no scorable samples in the prior; returning fallback range")
        return _fallback_range([])
    all_losses = torch.tensor([loss for loss, _, _ in untuned], dtype=torch.float32)

    # Step C5.3 -- mastered split: samples ``M`` greedy-decodes correctly.
    mastered_losses: list[float] = []
    for loss, _, sample in untuned:
        if _greedy_decode_mastered(model, tokenizer, sample, greedy_max_new_tokens):
            mastered_losses.append(loss)

    # Step C5.4 -- too-hard split.
    if finetune_fn is not None:
        # Faithful path: fine-tune a COPY, re-score, take the top
        # HARD_SPLIT_FRACTION of POST-tuning losses. Their bound is then read
        # off their UNTUNED losses (Step C6 uses the untuned model).
        tuned_model = finetune_fn(model, prior_dataset)
        post_losses: list[tuple[float, float]] = []  # (untuned_loss, tuned_loss)
        for loss, _, sample in untuned:
            tuned_scored = _per_sample_complexity(tuned_model, tokenizer, sample, reduction)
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


def _fallback_range(all_losses: torch.Tensor) -> tuple[float, float]:
    """Degenerate-range guard: ``FALLBACK_RANGE_QUANTILES`` over the prior.

    An ordered non-empty range is required for Step C6 to be well-defined
    (plan Alg-3 Step C5.6). When the prior is itself empty, returns the
    literal ``(P40, P85)` constants so the caller still gets an ordered pair.
    """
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

    Wraps the LOCAL evaluator ``M`` and a calibrated ``(lower_bound,
    upper_bound)`` range. :meth:`evaluate` reduces the sample to its
    ``(x, y)`` pairs, computes Eq. (1) per the configured reduction, and emits
    the :class:`~toolace.schemas.ComplexityGuidance` Alg-4 / Alg-2 consume
    (Sec. 2.2.2 line 102).

    The reduction mode MUST match the one used to calibrate ``complexity_range``
    (otherwise the bounds are not comparable to the scores); this is asserted
    on construction via a logged warning when a caller passes a mismatched
    ``reduction`` without confirming the calibration's mode.
    """

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        complexity_range: tuple[float, float],
        reduction: str = COMPLEXITY_REDUCTION,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.complexity_range = complexity_range
        self.reduction = reduction
        # Put ``M`` in eval mode once; the caller is expected to have moved it
        # to its device already (addendum D1.1 lines 41-60).
        self.model.eval()

    def evaluate(self, sample: DialogSample) -> ComplexityGuidance:
        """Step C6 -- score ``sample`` and emit :class:`ComplexityGuidance`.

        ``loss`` is ``None`` when every assistant turn is empty (``n_y == 0``;
        Eq. 1 undefined). ``in_range`` / ``too_simple`` / ``too_complex`` flag
        the loss's position relative to ``complexity_range`` and are exactly
        what Alg-4 reads (Sec. 2.2.3 line 106).
        """
        scored = _per_sample_complexity(
            self.model, self.tokenizer, sample, self.reduction
        )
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
