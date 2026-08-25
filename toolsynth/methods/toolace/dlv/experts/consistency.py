"""Alg-6 Step M3 -- Consistency Validation expert agent.

Port of the legacy ``ToolACE/src/toolace/dlv/experts/consistency.py``. This
module realizes **Step M3 (Consistency Validation)** of ``§2 / Alg-6``
(paper.md Sec. 2.3 line 120). The expert is "powered by an LLM" (Sec. 2.3
line 124) -- the same framework client the rest of the pipeline uses (default
model ``deepseek-v4-flash`` per addendum D1 line 26). It runs at the low
``VERIFIER_TEMPERATURE = 0.2`` (``[INFERRED, Sec. 2.3 line 124]``) and
retries on un-parseable output up to ``VERIFIER_MAX_RETRIES`` before treating
the aspect as failed (plan Alg-6 Step M3). The LLM call fetches its JSON via
:meth:`toolsynth.llm.BaseLLMClient.json_object` (``retries=0``; the expert
keeps its own bounded retry loop -- see ``hallucination.py``).

Unlike M2 / M4, M3 applies to EVERY dialog -- tool-use or not -- because the
question "do the responses complete the user's task?" is meaningful even for
non-tool-use answers (plan Alg-6 boundary).

Ties to: ``§2 / Alg-6`` (Step M3).
"""

from __future__ import annotations

import logging

from toolsynth.llm.base import BaseLLMClient, ChatMessage, LLMCallError

from ...constants import VERIFIER_MAX_RETRIES, VERIFIER_TEMPERATURE
from ...schemas import AspectVerdict, DialogSample
from ..prompts import build_consistency_prompt, parse_consistency_verdict

logger = logging.getLogger(__name__)

# Sampling budget for the consistency expert. Bumped 512 -> 2048: the verdict
# JSON is tiny, but deepseek-v4-flash is a REASONING model whose reasoning
# trace draws from the same budget -- 512 let reasoning exhaust it and return
# empty/truncated content (DeepSeek's documented JSON-mode caveat). 2048 leaves
# headroom for reasoning + the one-line verdict. [INFERRED -- expert verdict
# budget, Sec. 2.3 line 120]
_MAX_TOKENS = 2048

ASPECT = "consistency"


class ConsistencyExpert:
    """Alg-6 Step M3 -- audit the dialog for task-completion and constraint
    adherence (Sec. 2.3 line 120).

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
        """Run M3 on ``sample`` and return the :class:`AspectVerdict`.

        Applies to every dialog (tool-use or not). Builds the consistency
        prompt, calls the expert, and on un-parseable output retries up to
        ``max_retries`` times; on exhaustion returns ``passed=False``
        (conservative).
        """
        prompt = build_consistency_prompt(sample)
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
            parsed = parse_consistency_verdict(data)
            if parsed is not None:
                consistent, reason = parsed
                return AspectVerdict(aspect=ASPECT, passed=consistent, reason=reason)
            logger.debug(
                "M3 consistency expert: un-parseable output on attempt %d/%d",
                attempt + 1, self.max_retries + 1,
            )
        return AspectVerdict(
            aspect=ASPECT,
            passed=False,
            reason=(
                f"consistency expert produced un-parseable output after "
                f"{self.max_retries + 1} attempts; treating as fail (conservative)"
            ),
        )


__all__ = ["ConsistencyExpert"]
