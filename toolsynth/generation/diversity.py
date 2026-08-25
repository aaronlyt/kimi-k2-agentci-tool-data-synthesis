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
) -> list[str]:
    """Uniformly sample a non-empty subset of the indicator set.

    ``[INFERRED, ToolACE §2.1 line 58]`` — the paper names the indicator
    set but not the selector; uniform random choice of >= 1 indicator per
    evolved tool is the faithful default. At least one indicator is always
    selected so every evolved tool is diversified.
    """
    pool = list(indicators if indicators is not None else DIVERSITY_INDICATORS)
    k = rng.randint(1, len(pool))
    return rng.sample(pool, k)


__all__ = ["DIVERSITY_INDICATORS", "select_diversity_indicators"]
