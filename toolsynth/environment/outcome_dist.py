"""Alg-7 — outcome distribution (ZeroSearch Eq.1 annealing, 3-way).

Realises ``plan.md §2`` Alg-7 and ``pipeline_reconstruction.md §3.2
"Primitive C"`` (lines 254–269). The success-probability schedule is the
ZeroSearch Eq.1 formula VERBATIM (ancestor ``refs/2505.04588_ZeroSearch/
paper.md §3.4`` Eq.1, line 91):

    p_i = p_s + ( b^(i/m) - 1 ) / ( b - 1 ) * ( p_e - p_s ),    b=4, m=200

K2 generalises ZeroSearch's binary ``{useful, noisy}`` into its verbatim
trichotomy ``{success, partial_failure, edge_case}``
(``kimi-k2.md §3.1.1`` line 272). The success probability follows Eq.1
(retargeted: ZeroSearch anneals over RL *training steps*; K2 is SFT *data
generation*, so ``i`` runs over the dataset index — reconstruction §3.2
line 259, §7 row "schedule index domain"). The non-success mass is split
``0.6`` partial / ``0.4`` edge (reconstruction §3.2 line 269).

The outcome-tag string literals are the SAME constants exported by
:mod:`toolsynth.schemas.observation` (K2's verbatim trichotomy) so the
simulator (Alg-11 step 3) and the
:class:`~toolsynth.schemas.observation.Obs.outcome` field agree exactly.

Boundary conditions (plan §2 lines 333): ``i ∈ [0, m-1]``; at ``i=0`` the
schedule equals ``p_succ_s`` (success-heavy early); at ``i=m-1`` it
approaches ``p_succ_e`` (failure/edge-heavy tail). ``b**(i/m) - 1 >= 0``
for ``i >= 0`` so the schedule is monotone non-decreasing in failure
mass. Numerical stability: when ``b == 1`` the formula degenerates to the
linear interpolation ``p_s + (i/m) * (p_e - p_s)`` (guard against
div-by-zero; ``b=4`` by default). The returned probabilities sum to
exactly ``p_succ + 0.6*rem + 0.4*rem = p_succ + rem = 1.0``.

Ported verbatim from ``k2-agentic/src/k2_agentic/stage3/outcome_dist.py``
onto the ``toolsynth`` schemas (the only change is the import target of
the outcome-tag constants).
"""

from __future__ import annotations

import numpy as np

from toolsynth.schemas.observation import (
    EDGE_CASE,
    PARTIAL_FAILURE,
    SUCCESS,
)

# Verbatim reconstruction-doc §3.2 line 263 constants — exported here so the
# Alg-11 simulator and any caller share one source of truth. These string
# literals MUST match :data:`toolsynth.schemas.observation.OUTCOME_TAGS`.
SUCCESS_TAG: str = SUCCESS
PARTIAL_TAG: str = PARTIAL_FAILURE
EDGE_TAG: str = EDGE_CASE

# ZeroSearch Eq.1 defaults (ancestor paper.md §3.4 line 94; reconstruction
# doc §3.2 line 257 and §7 row "outcome-class mixture & schedule params").
# ``b=4`` and ``m=200`` are ZeroSearch-stated; ``p_succ_s``/``p_succ_e`` are
# the reconstruction-doc's 3-way generalization defaults (§7) — recorded
# WITH the doc's own justification, not invented.
B: float = 4.0
M: int = 200
P_SUCC_S: float = 0.7
P_SUCC_E: float = 0.4

# Non-success mass split (reconstruction §3.2 line 269). Verbatim.
PARTIAL_SHARE: float = 0.6
EDGE_SHARE: float = 0.4


def outcome_dist(
    i: int,
    m: int = M,
    p_succ_s: float = P_SUCC_S,
    p_succ_e: float = P_SUCC_E,
    b: float = B,
) -> dict[str, float]:
    """Return the 3-way outcome distribution at dataset index ``i`` (Alg-7).

    Implements ZeroSearch Eq.1 (ancestor ``refs/2505.04588_ZeroSearch/
    paper.md §3.4`` line 91) on the success probability, then splits the
    non-success mass ``0.6`` partial / ``0.4`` edge (reconstruction §3.2
    line 269).

    Args:
        i: dataset index in ``[0, m-1]``. ZeroSearch anneals over RL
            training steps; K2 is SFT data generation, so ``i`` runs over
            the dataset index (reconstruction §3.2 line 259). The Alg-11
            simulator passes ``state.clock`` when no global index is given.
        m: total schedule length. ZeroSearch default ``200`` (ancestor
            paper.md §3.4 line 94: *"i and m denote the current and total
            number of training steps"*); retargeted to dataset size.
        p_succ_s: success-probability start (i=0). Reconstruction-doc
            default ``0.7`` (§3.2 line 265, §7 row).
        p_succ_e: success-probability end (i=m-1). Reconstruction-doc
            default ``0.4`` (§3.2 line 265, §7 row).
        b: exponential base. ZeroSearch default ``4`` (ancestor paper.md
            §3.4 line 94: *"b is the exponential base, with a default
            value of 4"*).

    Returns:
        Dict mapping each outcome tag (``SUCCESS_TAG`` / ``PARTIAL_TAG`` /
        ``EDGE_TAG``) to its probability; the values sum to ``1.0``.
    """
    # Eq.1, verbatim (ancestor paper.md §3.4 line 91; reconstruction §3.2
    # line 329): p_succ = p_succ_s + (b**(i/m) - 1)/(b - 1) * (p_succ_e - p_succ_s).
    if b == 1.0:
        # Degenerate linear-interpolation guard (reconstruction §3.2 line 333:
        # "when b == 1 the formula is the linear interpolation ... guard
        # against div-by-zero, though b=4 by default").
        p_succ = p_succ_s + (i / m) * (p_succ_e - p_succ_s)
    else:
        p_succ = p_succ_s + (b ** (i / m) - 1.0) / (b - 1.0) * (p_succ_e - p_succ_s)
    # 3-way split of the non-success mass (reconstruction §3.2 line 269):
    #     { SUCCESS: p_succ, PARTIAL: 0.6*rem, EDGE: 0.4*rem }
    rem = 1.0 - p_succ
    return {
        SUCCESS_TAG: p_succ,
        PARTIAL_TAG: PARTIAL_SHARE * rem,
        EDGE_TAG: EDGE_SHARE * rem,
    }


def sample_outcome(
    dist: dict[str, float],
    *,
    rng: np.random.Generator | None = None,
) -> str:
    """Sample one outcome tag from a distribution returned by :func:`outcome_dist`.

    Helper on the Alg-11 step-3 dependency chain (Alg-11 step 3 calls
    ``sample_from(outcome_dist(state.clock, m))`` per the reconstruction
    doc §3.2 line 301). Kept here — next to the distribution it samples
    from — so the Alg-7 module owns both the schedule and its sampler.

    Args:
        dist: a ``{tag: probability}`` dict whose values sum to ``1.0``.
        rng: optional :class:`numpy.random.Generator`; a fresh default
            generator is constructed when ``None`` (deterministic only
            when the caller seeds the injected generator).

    Returns:
        One of ``dist``'s keys (``SUCCESS_TAG`` / ``PARTIAL_TAG`` /
        ``EDGE_TAG``), drawn with the corresponding probability.
    """
    generator = rng if rng is not None else np.random.default_rng()
    tags = list(dist.keys())
    probs = np.asarray([dist[t] for t in tags], dtype=np.float64)
    # ``dist`` may arrive straight from an LLM (WorldModelSimulator step 5),
    # whose JSON is not guaranteed to be a valid probability vector: clip
    # negative / non-finite entries and renormalize, falling back to uniform
    # when nothing survives, so one malformed draw cannot kill the rollout.
    probs = np.where(np.isfinite(probs) & (probs > 0.0), probs, 0.0)
    total = float(probs.sum())
    if total <= 0.0:
        probs = np.full(len(tags), 1.0 / len(tags)) if tags else probs
    else:
        probs = probs / total
    # ``numpy.random.choice`` over the tag list with the probability vector
    # (plan §2 line 336: "numpy.random.choice([SUCCESS, PARTIAL, EDGE],
    # p=[...]) using the returned probability vector").
    idx = int(generator.choice(len(tags), p=probs))
    return tags[idx]


__all__ = [
    "SUCCESS_TAG",
    "PARTIAL_TAG",
    "EDGE_TAG",
    "B",
    "M",
    "P_SUCC_S",
    "P_SUCC_E",
    "PARTIAL_SHARE",
    "EDGE_SHARE",
    "outcome_dist",
    "sample_outcome",
]
