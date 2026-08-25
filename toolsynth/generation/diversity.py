"""Diversity-indicator selection (ToolACE §2.1 line 58, canonical port).

The five verbatim indicator operations plus the uniform non-empty-subset
selector used by every tool-synthesis evolution loop (ToolACE ``tss/
evolution._select_indicators`` and its k2 ``stage1`` re-implementation).
The *application* of an indicator is a prompt-coupled LLM rewrite pass —
that stays method-owned (each paper's prompt); this module owns only the
shared taxonomy and sampling.
"""

from __future__ import annotations

import random
from typing import Optional, Sequence

#: The five diversity-indicator operations, verbatim from ToolACE §2.1
#: line 58: "adding new functionalities or parameters, including
#: additional constraints, mutating parameter type, and updating
#: returned results".
DIVERSITY_INDICATORS: tuple[str, ...] = (
    "add new functionality",
    "add new parameter",
    "add new constraint",
    "mutate parameter type",
    "update returned result",
)


def select_diversity_indicators(
    rng: random.Random,
    indicators: Optional[Sequence[str]] = None,
    *,
    strategy: str = "uniform-subset",
) -> list[str]:
    """Sample a non-empty subset of the indicator set.

    ``[INFERRED, ToolACE §2.1 line 58]`` — the paper names the indicator
    set but not the selector. Two historical semantics, kept as explicit
    strategies (a KNOWN DIVERGENCE between the two implementations of the
    same ancestor mechanism):

    * ``"uniform-subset"`` (ToolACE canonical): draw ``k`` uniformly from
      ``[1, len(pool)]`` then a uniform ``k``-subset — uniform over subset
      *sizes*;
    * ``"per-item"`` (k2-agentic historical): each indicator is included
      with an independent 50% coin flip, re-sampled until non-empty
      (geometric(1/2), expected 2 draws) — biases toward smaller subsets.

    At least one indicator is always selected so every evolved tool is
    diversified.
    """
    pool = list(indicators if indicators is not None else DIVERSITY_INDICATORS)
    if not pool:
        raise ValueError("indicator pool is empty")
    if strategy == "uniform-subset":
        k = rng.randint(1, len(pool))
        return rng.sample(pool, k)
    if strategy == "per-item":
        while True:
            chosen = [item for item in pool if rng.random() < 0.5]
            if chosen:
                return chosen
    raise ValueError(f"unknown diversity selection strategy {strategy!r}")


__all__ = ["DIVERSITY_INDICATORS", "select_diversity_indicators"]
