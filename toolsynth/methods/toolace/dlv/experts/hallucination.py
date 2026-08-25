"""Alg-6 Step M2 -- Hallucination Detection expert agent.

Port of the legacy ``ToolACE/src/toolace/dlv/experts/hallucination.py``. This
module realizes **Step M2 (Hallucination Detection)** of ``§2 / Alg-6``
(paper.md Sec. 2.3 line 118). The expert is "powered by an LLM" (Sec. 2.3
line 124) -- the same framework client the rest of the pipeline uses (default
model ``deepseek-v4-flash`` per addendum D1 line 26). It runs at the low
``VERIFIER_TEMPERATURE = 0.2`` (``[INFERRED, Sec. 2.3 line 124]``) since
hallucination detection is a factual binary judgment, and it re-tries on
un-parseable output up to ``VERIFIER_MAX_RETRIES`` before treating the aspect
as failed (conservative, plan Alg-6 Step M2).

UNIFICATION CHANGE: the LLM call fetches its JSON through
:meth:`toolsynth.llm.BaseLLMClient.json_object` (``retries=0`` -- the expert
keeps its own bounded retry loop, preserving the legacy "N+1 single-shot
attempts, then conservative fail" semantics; the framework client owns the
JSON-mode ``response_format`` handling). The legacy per-call ``max_tokens``
budget (2048, sized for a reasoning model's trace) is carried in the client's
call parameters where the surface allows and otherwise rides the client
default.

M2 is VACUOUS on a non-tool-use dialog (no tool calls to audit): the expert
short-circuits to ``passed=True`` (plan Alg-6 boundary condition).

Ties to: ``§2 / Alg-6`` (Step M2).
"""

from __future__ import annotations

import logging

from toolsynth.llm.base import BaseLLMClient, ChatMessage, LLMCallError

from ...constants import VERIFIER_MAX_RETRIES, VERIFIER_TEMPERATURE
from ...schemas import AspectVerdict, DialogSample
from ..prompts import build_hallucination_prompt, parse_hallucination_verdict

logger = logging.getLogger(__name__)

# Sampling budget for the hallucination expert. Bumped 512 -> 2048:
# deepseek-v4-flash is a REASONING model, so the budget must cover the
# (separate) reasoning trace AND the short JSON verdict. DeepSeek's JSON-mode
# guidance warns that too-small max_tokens truncates the JSON, and that JSON
# mode itself occasionally returns EMPTY content when reasoning exhausts the
# budget -- both surface here as the un-parseable-output flake this loop
# retries around. 2048 leaves comfortable headroom. [INFERRED -- expert verdict
# budget, Sec. 2.3 line 118]
_MAX_TOKENS = 2048

ASPECT = "hallucination"


class HallucinationExpert:
    """Alg-6 Step M2 -- audit each tool call's argument values for fabrication.

    Parameters
    ----------
    llm:
        The framework client shared with the rest of the pipeline (default
        model ``deepseek-v4-flash``, addendum D1 line 26).
    temperature:
        The expert sampling temperature (``VERIFIER_TEMPERATURE = 0.2``).
    max_retries:
        Bounded re-runs on un-parseable output before treating the aspect as
        failed (``VERIFIER_MAX_RETRIES = 3``).
    """

    def __init__(
        self,
        llm: BaseLLMClient,
        *,
        temperature: float = VERIFIER_TEMPERATURE,
        max_retries: int = VERIFIER_MAX_RETRIES,
    ) -> None:
        self.llm = llm
        self.temperature = temperature
        self.max_retries = max_retries

    def check(self, sample: DialogSample) -> AspectVerdict:
        """Run M2 on ``sample`` and return the :class:`AspectVerdict`.

        Returns ``passed=True`` vacuously when the dialog has no tool calls
        (non-tool-use case). Otherwise builds the hallucination prompt, calls
        the expert, and on un-parseable output retries up to ``max_retries``
        times; on exhaustion returns ``passed=False`` (conservative).
        """
        if not _has_tool_calls(sample):
            return AspectVerdict(
                aspect=ASPECT,
                passed=True,
                reason="non-tool-use dialog: no tool calls to audit",
            )

        prompt = build_hallucination_prompt(sample)
        for attempt in range(self.max_retries + 1):
            try:
                # One strict JSON-object call (the framework client owns the
                # JSON-mode response_format; retries=0 keeps the legacy
                # per-attempt semantics in THIS loop).
                data = self.llm.json_object(
                    [ChatMessage(role="user", content=prompt)],
                    retries=0,
                    temperature=self.temperature,
                )
            except LLMCallError:
                continue
            parsed = parse_hallucination_verdict(data)
            if parsed is not None:
                grounded, reason = parsed
                return AspectVerdict(aspect=ASPECT, passed=grounded, reason=reason)
            logger.debug(
                "M2 hallucination expert: un-parseable output on attempt %d/%d",
                attempt + 1, self.max_retries + 1,
            )
        return AspectVerdict(
            aspect=ASPECT,
            passed=False,
            reason=(
                f"hallucination expert produced un-parseable output after "
                f"{self.max_retries + 1} attempts; treating as fail (conservative)"
            ),
        )


def _has_tool_calls(sample: DialogSample) -> bool:
    """Whether the dialog carries any assistant tool calls (M2 applicability)."""
    return any(
        turn.role == "assistant" and turn.tool_calls for turn in sample.dialog
    )


__all__ = ["HallucinationExpert"]
