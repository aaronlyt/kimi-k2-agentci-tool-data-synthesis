"""Phase A dedup subprocess: vector recall + agent semantic judge (Alg-5).

Realizes plan §2 / Alg-5 (reconstruction §3 lines 150–166; §11 line 354). This
is the dedup step that distinguishes Kimi K3's "reuse-first, minimize
duplication" concept-graph expansion from WebSailor's density-maximizing random
walk (reconstruction §3 lines 162–166).

Two layers (§3 lines 151–159; §11 line 354):
  1. Vector recall Top-``k=10`` nearest existing nodes by cosine similarity over
     the in-memory node-embedding matrix (Alg-3 ``nn_by_embedding``).
  2. An agent semantic judge (``agent_judge_relation``) classifies each recall as
     ``EQUIVALENT`` / ``PARENT`` / ``CHILD`` / ``RELATED`` / ``NONE``, with the
     existing node's ancestor path injected for same-name disambiguation.

Precedence (plan §2 / Alg-5): ``EQUIVALENT`` (reuse) > ``PARENT`` (extra parent)
> ``CHILD`` (extra child) > ``RELATED`` (side-link only). ``EQUIVALENT`` and
``PARENT`` short-circuit on first hit (recall is in descending cosine order);
``CHILD`` does NOT short-circuit, because a later recall may still be
``EQUIVALENT`` and reuse always wins.

The candidate vector is computed ONCE by the caller (Alg-4) and passed IN, so
no node is ever embedding-less and the candidate is not re-embedded here.

Provenance: 【原文】 constraint ③ (dedup/reuse) is the requirement; the two-layer
implementation, the ``CHILD`` branch, and the ``RELATED`` side-links are 【推断】
additions (plan §2 / Alg-5). Disabling ``CHILD``/``RELATED`` degenerates to the
reconstruction's EQUIVALENT/PARENT-only form without touching any 【原文】
behaviour.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional, Union

from ..operators.agent_ops import agent_judge_relation
from ..operators.interfaces import Ops
from ..tasks import Candidate

if TYPE_CHECKING:
    from ..graph.concept_graph import ConceptGraph, ConceptNode, GraphView


# --------------------------------------------------------------------------- #
# Create-the-candidate sentinels (plan §2 / Alg-5)                            #
# --------------------------------------------------------------------------- #
#
# All three mean "CREATE the candidate" — they only say WHERE ELSE to hang it.
# All expose ``.related_ids`` so Alg-4's candidate loop can read the RELATED
# verdicts uniformly (``match.related_ids if match else []``).
# A bare ``ConceptNode`` means "REUSE existing" (no new node); ``None`` means a
# plain new node with no extra edges.


@dataclass
class AttachUnder:
    """The judge found a COARSER existing node; create the candidate and give it
    that node as an ADDITIONAL parent (Alg-4 adds ``parent -> child``).

    The ``parent -> child`` edge can never cycle because the candidate is brand
    new (no outgoing edges yet), so Alg-4 adds it unconditionally.
    """

    parent: "ConceptNode"
    related_ids: list[str] = field(default_factory=list)


@dataclass
class AttachOver:
    """The judge found a FINER existing node; create the candidate and add
    ``candidate -> child`` (Alg-4 guards this edge with ``try_add_edge`` because
    it is the only one that can create a cycle)."""

    child: "ConceptNode"
    related_ids: list[str] = field(default_factory=list)


@dataclass
class Verdicts:
    """No equivalent/parent/child found, but RELATED verdicts were collected;
    create a plain new node and record the side-links."""

    related_ids: list[str] = field(default_factory=list)


#: The union returned by :func:`find_existing_node`. A bare ``ConceptNode`` (the
#: reuse case) is also a member; ``None`` is the plain-new-node case.
DedupMatch = Union["ConceptNode", AttachUnder, AttachOver, Verdicts, None]


# --------------------------------------------------------------------------- #
# recall_k (cited)                                                            #
# --------------------------------------------------------------------------- #

#: Top-k vector-recall depth — reconstruction §3 line 153 【推断】
#: (``nn_by_embedding(..., k=10)``); plan §2 / Alg-5 ``recall_k = 10``.
RECALL_K = 10


def find_existing_node(
    G: "ConceptGraph | GraphView",
    cand: Candidate,
    cand_vec: list[float],
    ops: Ops,
) -> DedupMatch:
    """Find an existing node to reuse, or signal how to attach a new candidate.

    Realizes plan §2 / Alg-5 (reconstruction §3 lines 151–159). ``G`` is the live
    :class:`ConceptGraph` (or a :class:`GraphView` snapshot) — any object exposing
    ``nn_by_embedding(query_vec, k) -> list[ConceptNode]``. ``cand_vec`` is the
    candidate's embedding, computed once by the caller (Alg-4) and reused both
    here (recall query) and for the new node if one is created.

    Returns one of:
      - an existing :class:`ConceptNode` — reuse it (add ``parent -> match`` only);
      - :class:`AttachUnder` — create the candidate, add ``parent -> candidate``;
      - :class:`AttachOver` — create the candidate, add ``candidate -> child`` if
        acyclic;
      - :class:`Verdicts` — create a plain new node, record the side-links;
      - ``None`` — create a plain new node with no extra edges.

    Boundary conditions (plan §2 / Alg-5): empty / all-unembedded graph ->
    ``cands = []`` -> return ``None``; multiple ``PARENT`` matches -> first wins;
    a judge refusal propagates as an error (Alg-2 convention), it is never
    silently treated as ``NONE``.
    """
    # 1) vector recall Top-k nearest existing nodes (returns NODES — Alg-3.6).
    cands = G.nn_by_embedding(cand_vec, k=RECALL_K)

    # 2) agent semantic judge with ancestor-path disambiguation.
    related_ids: list[str] = []
    attach_over: Optional["ConceptNode"] = None
    for c in cands:
        rel = agent_judge_relation(cand, c, G, ops)
        if rel == "EQUIVALENT":
            # reuse the existing node — reuse always wins (§3 line 157).
            return c
        if rel == "PARENT":
            # c is COARSER than cand -> create cand, give it c as an extra parent.
            return AttachUnder(parent=c, related_ids=related_ids)
        if rel == "CHILD" and attach_over is None:
            # c is FINER than cand — remember it but keep scanning for an
            # EQUIVALENT/PARENT (which always win over CHILD).
            attach_over = c
        if rel == "RELATED":
            # non-hierarchical side-link (recorded into G.related_edges by Alg-4).
            related_ids.append(c.id)
        # rel == "NONE" -> ignored.

    if attach_over is not None:
        return AttachOver(child=attach_over, related_ids=related_ids)
    if related_ids:
        return Verdicts(related_ids=related_ids)
    return None
