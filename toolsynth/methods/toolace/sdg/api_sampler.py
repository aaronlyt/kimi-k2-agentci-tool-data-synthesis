"""Step A0 of Alg-2 -- sample the per-dialog candidate API set.

Verbatim port of the legacy ``ToolACE/src/toolace/sdg/api_sampler.py`` (no
unification change -- pure stdlib sampling over the method schemas).

This module realizes **Step A0** of ``§2 / Alg-2`` (Multi-Agent Dialog
Generation, paper.md Sec. 2.2.1 line 72): "One or more API candidates are
sampled from our curated API pool and presented to the agents." The count
``k`` of candidates is drawn uniformly from ``[1, 5]`` per dialog (the plan's
``API_SAMPLE_RANGE``, ``[INFERRED -- uniform "one or more" API candidates,
Sec. 2.2.1 line 72]`` -- Figure 2(a)/(b) confirm the candidate / utilized
counts are variable knobs, not constants). The set is then handed to the
three role-playing agents as the dialog's tool list.

For the ``non_tool_use`` dialog type the candidate set may legitimately be
empty (the assistant takes the "provide non-tool-use answer" path, Sec. 2.2.1
line 72); for the three tool-use types a non-empty set is required, and this
function samples at least one API so Step A1 always has a tool list to anchor
its request on (Sec. 2.2.1 line 74).

Ties to: ``§2 / Alg-2`` (Step A0); ``schemas`` (``ApiDef``);
``constants`` (``API_SAMPLE_RANGE``).
"""

from __future__ import annotations

import random

from ..constants import API_SAMPLE_RANGE
from ..schemas import ApiDef


def sample_apis(
    api_pool: list[ApiDef],
    dialog_type: str,
    rng: random.Random,
) -> list[ApiDef]:
    """Sample the per-dialog candidate API set (Alg-2 Step A0).

    Parameters
    ----------
    api_pool:
        The curated API pool produced by Alg-1 (Sec. 2.2.1 line 72:
        "sampled from our curated API pool"). May be empty only for the
        ``non_tool_use`` type.
    dialog_type:
        One of ``single`` / ``parallel`` / ``dependent`` / ``non_tool_use``
        (Sec. 2.2.1 line 70). Controls the minimum candidate count.
    rng:
        Seeded ``random.Random`` instance the pipeline threads through for
        reproducibility; the count ``k`` is drawn from it and the subset is
        an ``rng.sample`` of the pool.

    Returns
    -------
    list[ApiDef]
        The candidate API set for this dialog. For the ``non_tool_use`` type
        the set MAY be empty (with probability ``1 / 6`` under the uniform
        ``[0, 5]`` draw used there); for the three tool-use types it is
        non-empty. The caller (Alg-2 Step A1) treats this set as the dialog's
        tool list.

    Notes
    -----
    The count ``k`` is drawn uniformly from ``API_SAMPLE_RANGE = (1, 5)`` for
    tool-use types, and from ``[0, 5]`` for the ``non_tool_use`` type (so a
    tool-less dialog is admissible, Sec. 2.2.1 line 72: "the assistant must
    take the 'provide non-tool-use answer' path at least once"). Both ranges
    realize "one or more API candidates are sampled" / "may be 0" in the
    plan's Alg-2 Step A0 (``[INFERRED, Sec. 2.2.1 line 72]``).
    """
    if dialog_type == "non_tool_use":
        # ``k`` may be 0 for tool-less dialogs (plan Alg-2 Step A0 boundary
        # condition: "For the ``non_tool_use`` type, ``k`` may be 0").
        lo, hi = 0, API_SAMPLE_RANGE[1]
    else:
        lo, hi = API_SAMPLE_RANGE

    if hi <= 0 or not api_pool:
        # Nothing to sample (empty pool, or the configured range is degenerate).
        return []

    k = rng.randint(lo, min(hi, len(api_pool)))
    if k <= 0:
        return []
    # Uniform sampling over the pool realizes "one or more API candidates are
    # sampled" with no preference for any particular API (Sec. 2.2.1 line 72).
    return rng.sample(api_pool, k)


__all__ = ["sample_apis"]
