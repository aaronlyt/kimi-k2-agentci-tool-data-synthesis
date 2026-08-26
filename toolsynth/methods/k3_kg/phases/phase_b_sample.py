"""Phase B: target-distribution node sampling (Alg-6).

Realizes plan §2 / Alg-6 (reconstruction §4 lines 170–191; §0 line 16). Samples
nodes from the current graph snapshot per the target distribution's two Phase-B
marginals — ``domains`` (coverage: across domains) and ``granularity_by_depth``
(granularity: depth-weighted) — then, with Bernoulli probability ``p_joint``,
augments the anchor with ``k ∈ [1,3]`` related nodes (Alg-3 ``related``) to form
a joint keyword set (Fig.9 ``RoPE + GPU kernel``); otherwise returns the single
anchor.

Provenance: the single-vs-related and granularity-sampling requirements are
【原文】 (§4 lines 177–187); ``target_dist`` / ``p_joint`` / ``related_k`` / the
``depth`` field are 【推断】/config (§12 line 381). ``p_joint`` defaults to ``0.4``
(mid of the §11 line 356 advisory range 0.3–0.5).

Boundary conditions (plan §2 / Alg-6): a filter miss is recovered by relaxing
granularity one level then re-drawing up to ``max_resample`` times, finally
falling back to an unfiltered pick — the sampler NEVER raises (a transient
depth-miss, e.g. Phase A has not reached that depth yet, must not kill a
long-running job). ``G.related`` returning fewer than ``k`` returns what is
available. Empty graph -> ``[]`` (Alg-14 then waits for Phase A).
"""

from __future__ import annotations

import random
from typing import TYPE_CHECKING, Optional

from ..config import DEFAULT_P_JOINT, TargetDist

if TYPE_CHECKING:
    from ..graph.concept_graph import ConceptGraph, ConceptNode, GraphView


def _weighted_draw(marginal: dict, rng: random.Random) -> Optional[object]:
    """Weighted draw of one key from a ``{label: weight}`` marginal (Alg-6).

    Weights need not be normalized; non-negative only (zero/negative dropped).
    Returns ``None`` for an empty / all-non-positive marginal.
    """
    items = [(k, float(w)) for k, w in marginal.items() if float(w) > 0]
    if not items:
        return None
    keys = [k for k, _ in items]
    weights = [w for _, w in items]
    return rng.choices(keys, weights=weights, k=1)[0]


def _maybe_joint(
    anchor: "ConceptNode",
    G: "ConceptGraph | GraphView",
    rng: random.Random,
    p_joint: float,
) -> list["ConceptNode"]:
    """With probability ``p_joint``, augment ``anchor`` with related nodes (Alg-6).

    ``k ∈ [1,3]`` (§4 line 184 【推断】); related via ``G.related(anchor.id, k)``
    (Alg-3 three-source union). Returns ``[anchor]`` when the Bernoulli draw
    fails or ``G.related`` yields nothing.
    """
    if p_joint <= 0.0 or rng.random() >= p_joint:
        return [anchor]
    k = rng.randint(1, 3)
    related = G.related(anchor.id, k)
    if not related:
        return [anchor]
    # de-dup by id, preserving the agent/cosine precedence order from G.related.
    seen = {anchor.id}
    node_set = [anchor]
    for n in related:
        if n.id not in seen:
            seen.add(n.id)
            node_set.append(n)
    return node_set


def sample_nodes(
    G: "ConceptGraph | GraphView",
    target_dist: Optional[TargetDist],
    rng: random.Random,
    *,
    p_joint: float = DEFAULT_P_JOINT,
    max_resample: Optional[int] = None,
) -> list["ConceptNode"]:
    """Sample a node set (single or related combination) per ``target_dist``.

    Realizes plan §2 / Alg-6 (reconstruction §4 lines 175–188). ``G`` is the live
    :class:`ConceptGraph` or a :class:`GraphView` snapshot — any object exposing
    ``.nodes`` (id -> :class:`ConceptNode`) and ``.related(node_id, k)``.

    Args:
        G: The graph (or snapshot) to sample from.
        target_dist: The target distribution (two Phase-B marginals: ``domains``
            and ``granularity_by_depth``); ``None`` or empty marginals -> uniform
            unfiltered pick over all nodes.
        rng: Seeded :class:`random.Random` (Alg-1 ``Ops.rng``).
        p_joint: Bernoulli probability of joint / related-combination sampling
            (default ``DEFAULT_P_JOINT = 0.4``, §11 line 356 【推断】).
        max_resample: Max filter-miss redraws before the unfiltered fallback
            (``None`` = no retries: fall back on the first miss).

    Returns:
        A list of one or more :class:`ConceptNode` (``[]`` for an empty graph).
        Never raises.
    """
    nodes = list(G.nodes.values()) if hasattr(G, "nodes") else []
    if not nodes:
        return []

    has_domain = bool(target_dist and target_dist.domains)
    has_gran = bool(target_dist and target_dist.granularity_by_depth)

    # No usable marginals -> uniform unfiltered pick (still honours p_joint).
    if not has_domain and not has_gran:
        anchor = rng.choice(nodes)
        return _maybe_joint(anchor, G, rng, p_joint)

    retries = max_resample or 0
    domains = target_dist.domains if has_domain else {}
    gran = target_dist.granularity_by_depth if has_gran else {}
    depth_tol = 0
    for _ in range(retries + 1):  # 1 + retries total draws
        domain = _weighted_draw(domains, rng) if has_domain else None
        granularity = _weighted_draw(gran, rng) if has_gran else None

        def _matches(n: "ConceptNode") -> bool:
            if domain is not None and n.domain != domain:
                return False
            if granularity is not None:
                try:
                    if abs(n.depth - int(granularity)) > depth_tol:
                        return False
                except (TypeError, ValueError):
                    return False
            return True

        matches = [n for n in nodes if _matches(n)]
        if matches:
            anchor = rng.choice(matches)
            return _maybe_joint(anchor, G, rng, p_joint)
        # miss: relax granularity one level for the next attempt (Alg-6 boundary).
        depth_tol += 1

    # Fallback: unfiltered weighted pick (uniform over all nodes). Never raises.
    anchor = rng.choice(nodes)
    return _maybe_joint(anchor, G, rng, p_joint)
