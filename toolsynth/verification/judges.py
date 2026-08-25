"""N-judge majority voting — one primitive for the three historical votes.

* k2 ``stage4/rejection_sample``: 8 judge votes per sub-query, accept at
  >= 4 (ToolEval-style);
* ACEBench ``data/quality.llm_based_check``: ``n_judges`` votes, majority
  required, ties REJECT;
* ToolACE ``sdg/agents.AssistantAgent``: consistency vote over ``n``
  re-samples, discard on mismatch.

All three are "cast a boolean vote ``n`` times, accept iff count >=
threshold" — only ``(n_votes, threshold)`` differ, so they become one
function. The caller's ``cast_vote`` callable owns the LLM prompt.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable


@dataclass
class MajorityResult:
    """Outcome of one n-judge vote."""

    passed: bool
    votes: list[bool] = field(default_factory=list)

    @property
    def n_pass(self) -> int:
        return sum(1 for v in self.votes if v)


def n_judge_votes(
    cast_vote: Callable[[], bool],
    *,
    n_votes: int,
    threshold: int,
) -> MajorityResult:
    """Cast ``n_votes`` boolean votes; pass iff ``n_pass >= threshold``.

    Args:
        cast_vote: callable performing ONE vote (one LLM judge call, one
            re-sample comparison, ...). May raise; exceptions propagate so
            a failed judge call aborts the sample rather than counting as
            a silent rejection.
        n_votes: total votes to cast.
        threshold: minimum passing votes to accept. Strict-majority with
            tie-rejection is ``n_votes // 2 + 1``; k2's ToolEval-style
            acceptance is ``threshold=n_votes // 2`` (>= 4 of 8).
    """
    if n_votes < 1:
        raise ValueError(f"n_votes must be >= 1, got {n_votes}")
    if not 1 <= threshold <= n_votes:
        raise ValueError(f"threshold must be in [1, {n_votes}], got {threshold}")
    votes = [bool(cast_vote()) for _ in range(n_votes)]
    return MajorityResult(passed=sum(votes) >= threshold, votes=votes)


__all__ = ["MajorityResult", "n_judge_votes"]
