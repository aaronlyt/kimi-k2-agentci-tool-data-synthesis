"""Alg-6 Step M4 -- Tool Response Check expert agent.

Port of the legacy ``ToolACE/src/toolace/dlv/experts/tool_response.py``. This
module realizes **Step M4 (Tool Response Check)** of ``§2 / Alg-6``
(paper.md Sec. 2.3 line 122). The expert is "powered by an LLM" (Sec. 2.3
line 124) -- the same framework client the rest of the pipeline uses (default
model ``deepseek-v4-flash`` per addendum D1 line 26). It runs at the low
``VERIFIER_TEMPERATURE = 0.2`` (``[INFERRED, Sec. 2.3 line 124]``) and
retries on un-parseable output up to ``VERIFIER_MAX_RETRIES`` before treating
the aspect as failed (plan Alg-6 Step M4). The LLM call fetches its JSON via
:meth:`toolsynth.llm.BaseLLMClient.json_object` (``retries=0``; the expert
keeps its own bounded retry loop -- see ``hallucination.py``).

M4 is VACUOUS on a non-tool-use dialog (no tool responses to check): the
expert short-circuits to ``passed=True`` (plan Alg-6 boundary condition).
When the dialog HAS tool calls but the tool agent returned NO responses, M4
flags mis-alignment (plan Alg-6 boundary: "Empty tool response ... M4 flags
mis-alignment").

Ties to: ``§2 / Alg-6`` (Step M4).
"""

from __future__ import annotations

import logging

from toolsynth.llm.base import BaseLLMClient, ChatMessage, LLMCallError

from ...constants import VERIFIER_MAX_RETRIES, VERIFIER_TEMPERATURE
from ...schemas import AspectVerdict, DialogSample
from ..prompts import build_tool_response_prompt, parse_tool_response_verdict

logger = logging.getLogger(__name__)

# Sampling budget for the tool-response expert. Bumped 512 -> 2048: the verdict
# JSON is small, but deepseek-v4-flash is a REASONING model whose reasoning
# trace draws from the same budget -- 512 let reasoning exhaust it and return
# empty/truncated content (DeepSeek's documented JSON-mode caveat). 2048 leaves
# headroom for reasoning + a per-call verdict. [INFERRED -- expert verdict
# budget, Sec. 2.3 line 122]
_MAX_TOKENS = 2048

ASPECT = "tool_response"


class ToolResponseExpert:
    """Alg-6 Step M4 -- audit each simulated tool response against its API
    definition (Sec. 2.3 line 122).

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
        """Run M4 on ``sample`` and return the :class:`AspectVerdict`.

        Returns ``passed=True`` vacuously when the dialog has no tool calls
        (non-tool-use case). When the dialog has tool calls but the tool agent
        returned NO responses, returns ``passed=False`` (plan Alg-6 boundary:
        "Empty tool response ... M4 flags mis-alignment"). Otherwise builds
        the tool-response prompt, calls the expert, and on un-parseable
        output retries up to ``max_retries`` times; on exhaustion returns
        ``passed=False`` (conservative).
        """
        has_calls = any(
            turn.role == "assistant" and turn.tool_calls for turn in sample.dialog
        )
        if not has_calls:
            return AspectVerdict(
                aspect=ASPECT,
                passed=True,
                reason="non-tool-use dialog: no tool responses to check",
            )

        n_responses = sum(
            len(turn.tool_responses or [])
            for turn in sample.dialog
            if turn.role == "tool" and turn.tool_responses
        )
        if n_responses == 0:
            # Tool calls present but no responses -- the tool agent returned
            # nothing. Plan Alg-6 boundary: M4 flags mis-alignment.
            return AspectVerdict(
                aspect=ASPECT,
                passed=False,
                reason="tool calls present but no simulated tool responses emitted",
            )

        prompt = build_tool_response_prompt(sample)
        for attempt in range(self.max_retries + 1):
            try:
                # One strict JSON-object call (framework JSON mode; the retry
                # semantics stay in THIS loop -- see hallucination.py).
                data = self.llm.json_object(
                    [ChatMessage(role="user", content=prompt)],
                    retries=0,
                    temperature=self.temperature,
                )
            except LLMCallError:
                continue
            parsed = parse_tool_response_verdict(data)
            if parsed is not None:
                aligned, reason = parsed
                return AspectVerdict(aspect=ASPECT, passed=aligned, reason=reason)
            logger.debug(
                "M4 tool-response expert: un-parseable output on attempt %d/%d",
                attempt + 1, self.max_retries + 1,
            )
        return AspectVerdict(
            aspect=ASPECT,
            passed=False,
            reason=(
                f"tool-response expert produced un-parseable output after "
                f"{self.max_retries + 1} attempts; treating as fail (conservative)"
            ),
        )


__all__ = ["ToolResponseExpert"]
