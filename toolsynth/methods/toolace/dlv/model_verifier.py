"""Alg-6 entry -- Model Verification Layer (the LLM-based checker).

Port of the legacy ``ToolACE/src/toolace/dlv/model_verifier.py``. This module
is the **Implemented-in owner** of ``§2 / Alg-6`` (paper.md Sec. 2.3 lines
116-124). It decomposes the model-verification task into three sub-query
expert aspects (Sec. 2.3 lines 118-122) plus an auxiliary aspect (Sec. 2.3
line 124) and aggregates their verdicts conjunctively (plan Alg-6 Step M6,
``VERIFIER_AGGREGATION = "conjunctive"``):

* **Step M1 (decompose)** -- build the four sub-queries (one per aspect).
* **Step M2 (Hallucination)** -- delegated to
  :class:`~.experts.hallucination.HallucinationExpert`.
* **Step M3 (Consistency)** -- delegated to
  :class:`~.experts.consistency.ConsistencyExpert`.
* **Step M4 (Tool Response)** -- delegated to
  :class:`~.experts.tool_response.ToolResponseExpert`.
* **Step M5 (auxiliary)** -- rule-based repetition (``REP_NGRAM`` /
  ``REP_MIN_REPEAT``) and meaningless-token (``MEANINGLESS_RUN``) checks over
  whitespace / character chunks -- NO tokenizer (the experts depend only on
  the client / prompts / schemas); a borderline meaningless-token case is
  adjudicated by the auxiliary LLM prompt (fetched via
  :meth:`toolsynth.llm.BaseLLMClient.json_object`, ``retries=0`` -- the
  un-parseable case is resolved conservatively exactly as the legacy
  ``_adjudicate_auxiliary`` did).
* **Step M6 (aggregate)** -- ``pass = hallucination_ok AND consistency_ok AND
  tool_response_ok AND auxiliary_ok``.

Per Sec. 2.3 line 110, a sample that fails any aspect is dropped from the
dataset; per the same line, "these results are all overseen by human experts"
-- the human-oversight pass is out of automation scope and is left as a
manual review over the persisted output (handled by the pipeline).

Ties to: ``§2 / Alg-6`` (Implemented-in owner).
"""

from __future__ import annotations

import logging
from collections import Counter

from toolsynth.llm.base import BaseLLMClient, ChatMessage, LLMCallError

from ..constants import (
    MEANINGLESS_RUN,
    REP_MIN_REPEAT,
    REP_NGRAM,
    VERIFIER_TEMPERATURE,
)
from ..schemas import AspectVerdict, DialogSample, Verdict
from .experts.consistency import ConsistencyExpert
from .experts.hallucination import HallucinationExpert
from .experts.tool_response import ToolResponseExpert
from .prompts import build_auxiliary_prompt, parse_auxiliary_verdict

logger = logging.getLogger(__name__)

# The auxiliary LLM adjudicator's sampling budget. The verdict is a single
# JSON object; 128 tokens is ample. [INFERRED -- auxiliary adjudicator
# budget, Sec. 2.3 line 124]
_AUX_MAX_TOKENS = 128


class ModelVerifier:
    """Alg-6 entry -- decompose, run the three expert aspects + the auxiliary
    check, and aggregate conjunctively (Sec. 2.3 lines 116-124).

    Parameters
    ----------
    hallucination_expert, consistency_expert, tool_response_expert:
        The three Step M2/M3/M4 expert agents. Each wraps the shared
        :class:`~toolsynth.llm.BaseLLMClient` (default model
        ``deepseek-v4-flash``, addendum D1 line 26).
    llm:
        The shared client used by the Step M5 auxiliary adjudicator (the
        borderline-meaningless-token LLM call). Defaults to ``None`` -- when
        ``None``, the adjudicator is skipped and a borderline case is
        resolved conservatively (treated as fail).
    """

    def __init__(
        self,
        hallucination_expert: HallucinationExpert,
        consistency_expert: ConsistencyExpert,
        tool_response_expert: ToolResponseExpert,
        *,
        llm: BaseLLMClient | None = None,
    ) -> None:
        self.hallucination_expert = hallucination_expert
        self.consistency_expert = consistency_expert
        self.tool_response_expert = tool_response_expert
        self.llm = llm

    def verify(self, sample: DialogSample) -> Verdict:
        """Run Steps M1-M6 on ``sample`` and return the aggregate
        :class:`Verdict` (Sec. 2.3 lines 116-124).

        ``Verdict.passed`` is the conjunctive aggregate of the four aspect
        verdicts. The ``aspect_verdicts`` list carries one
        :class:`AspectVerdict` per aspect (hallucination, consistency,
        tool_response, auxiliary) for full auditability. ``rule_verdicts`` is
        empty here (Alg-6 does not re-run the rule layer).
        """
        # Step M1 (decompose) -- the decomposition granularity is the three
        # aspects (Sec. 2.3 lines 118-122) plus the auxiliary sub-query; the
        # experts build their own prompts from the sample.

        # Steps M2-M4 -- one expert call per aspect.
        aspect_verdicts: list[AspectVerdict] = [
            self.hallucination_expert.check(sample),
            self.consistency_expert.check(sample),
            self.tool_response_expert.check(sample),
        ]

        # Step M5 -- auxiliary repetition + meaningless-token checks
        # (rule-based, character-level; NO tokenizer). The adjudicator LLM is
        # called only when the rule is borderline.
        aspect_verdicts.append(self._check_auxiliary(sample))

        # Step M6 -- aggregate conjunctively.
        passed = all(av.passed for av in aspect_verdicts)
        if not passed:
            failed = [av.aspect for av in aspect_verdicts if not av.passed]
            logger.debug(
                "Alg-6 model verifier: sample FAILED aspects %s", failed
            )
        return Verdict(passed=passed, rule_verdicts=[], aspect_verdicts=aspect_verdicts)

    # ------------------------------------------------------------------
    # Step M5 -- auxiliary checks (Sec. 2.3 line 124)
    # ------------------------------------------------------------------

    def _check_auxiliary(self, sample: DialogSample) -> AspectVerdict:
        """Repetition + meaningless-token check over whitespace chunks.

        Both checks operate on whitespace/character chunks, not model tokens,
        so this aspect needs NO tokenizer anywhere
        (``[INFERRED, Sec. 2.3 line 124]``).

        * repetition -- flag any response containing a single whitespace-
          delimited ``REP_NGRAM``-gram occurring >= ``REP_MIN_REPEAT`` times;
        * meaningless tokens -- flag any response containing a run of >=
          ``MEANINGLESS_RUN`` consecutive whitespace-delimited chunks with no
          alphanumeric character, or containing U+FFFD.

        A borderline meaningless-token case is adjudicated by the auxiliary
        LLM prompt when ``self.llm`` is set; otherwise resolved conservatively
        (treated as fail).
        """
        for turn in sample.dialog:
            if turn.role not in {"assistant", "tool"} or not turn.content:
                continue
            content = turn.content

            # (a) repetition -- whitespace-delimited REP_NGRAM repeat count.
            rep_hit = _detect_repetition(content)
            if rep_hit is not None:
                return AspectVerdict(
                    aspect="auxiliary",
                    passed=False,
                    reason=f"repetitive response detected ({rep_hit})",
                )

            # (b) meaningless tokens -- run of >= MEANINGLESS_RUN chunks with
            # no alphanumeric character, OR U+FFFD present.
            meaningless_hit = _detect_meaningless_run(content)
            if meaningless_hit is None:
                # Cleanly not-meaningless -- no adjudication needed.
                continue

            # Borderline: adjudicate via the auxiliary LLM when available.
            if self.llm is None:
                return AspectVerdict(
                    aspect="auxiliary",
                    passed=False,
                    reason=(
                        f"meaningless-token run detected ({meaningless_hit}); "
                        "no adjudicator available, treating as fail (conservative)"
                    ),
                )
            ok, reason = self._adjudicate_auxiliary(sample)
            if not ok:
                return AspectVerdict(
                    aspect="auxiliary",
                    passed=False,
                    reason=f"meaningless-token run ({meaningless_hit}); {reason}",
                )
            # Adjudicator cleared it -- continue scanning the remaining turns.

        return AspectVerdict(
            aspect="auxiliary",
            passed=True,
            reason="no repetition or meaningless-token runs detected",
        )

    def _adjudicate_auxiliary(self, sample: DialogSample) -> tuple[bool, str]:
        """Call the auxiliary LLM adjudicator and parse its verdict.

        Returns ``(ok, reason)`` where ``ok`` is ``True`` when the adjudicator
        did NOT find the flagged response problematic. On un-parseable output
        returns ``(False, ...)`` (conservative, plan Alg-6 Step M5.2).
        """
        prompt = build_auxiliary_prompt(sample)
        try:
            # One strict JSON-object call; the adjudicator's verdict is a
            # single tiny object, so no self-correction rounds are spent.
            data = self.llm.json_object(
                [ChatMessage(role="user", content=prompt)],
                retries=0,
                temperature=VERIFIER_TEMPERATURE,
            )
        except LLMCallError:
            return False, "auxiliary adjudicator produced un-parseable output"
        parsed = parse_auxiliary_verdict(data)
        if parsed is None:
            return False, "auxiliary adjudicator produced un-parseable output"
        return parsed


# ---------------------------------------------------------------------------
# M5 rule-based detectors -- whitespace/character chunks, NO tokenizer
# ---------------------------------------------------------------------------


def _detect_repetition(content: str) -> str | None:
    """Flag a response whose single most-repeated ``REP_NGRAM``-gram (over
    whitespace-delimited chunks) occurs >= ``REP_MIN_REPEAT`` times.

    Returns a short human description of the hit, or ``None`` when the
    response is clean. ``[INFERRED from §2.3, line 124]`` -- the paper gives
    no n-gram size or threshold; REP_NGRAM=8 / REP_MIN_REPEAT=4 are the
    faithful defaults for "repetitive responses".
    """
    chunks = content.split()
    if len(chunks) < REP_NGRAM:
        return None
    # Build every length-``REP_NGRAM`` window and count occurrences; the
    # window is a tuple so it is hashable.
    windows: list[tuple[str, ...]] = []
    for i in range(len(chunks) - REP_NGRAM + 1):
        windows.append(tuple(chunks[i : i + REP_NGRAM]))
    if not windows:
        return None
    counts = Counter(windows)
    top_window, top_count = counts.most_common(1)[0]
    if top_count >= REP_MIN_REPEAT:
        preview = " ".join(top_window[:6]) + (" ..." if len(top_window) > 6 else "")
        return f'"{preview}" repeated {top_count} times (REP_NGRAM={REP_NGRAM})'
    return None


def _detect_meaningless_run(content: str) -> str | None:
    """Flag a response with a run of >= ``MEANINGLESS_RUN`` consecutive
    whitespace-delimited chunks that carry no alphanumeric character, or any
    chunk containing the Unicode replacement character U+FFFD.

    Returns a short human description of the hit, or ``None`` when the
    response is clean. ``[INFERRED from §2.3, line 124]`` -- the paper gives
    no run length; MEANINGLESS_RUN=3 is the faithful default for
    "meaningless tokens".
    """
    if "\ufffd" in content:
        return "contains Unicode replacement character U+FFFD"
    chunks = content.split()
    run = 0
    longest = 0
    for chunk in chunks:
        if _has_alphanumeric(chunk):
            run = 0
            continue
        run += 1
        longest = max(longest, run)
    if longest >= MEANINGLESS_RUN:
        return (
            f"run of {longest} consecutive non-alphanumeric whitespace-delimited "
            f"chunks (MEANINGLESS_RUN={MEANINGLESS_RUN})"
        )
    return None


def _has_alphanumeric(chunk: str) -> bool:
    """Whether ``chunk`` carries at least one alphanumeric Unicode character.

    ``str.isalnum()`` over the WHOLE chunk is too strict (a chunk like
    "hello!" would read non-alphanumeric); scanning character-by-character
    catches any alphanumeric content (Latin, CJK, digits) per the paper's
    intent of "meaningless tokens".
    """
    return any(ch.isalnum() for ch in chunk)


__all__ = ["ModelVerifier"]
