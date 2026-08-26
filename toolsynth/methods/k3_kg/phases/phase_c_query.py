"""Phase C: keyword + ancestor-context -> web query (Alg-7).

Realizes plan §2 / Alg-7 (reconstruction §5 lines 195–211; §11 line 357). For
each sampled node, joins its ancestor names with ``" > "`` into a disambiguation
context (e.g. ``"CS/AI > Deep Learning > Positional Encoding"``), then emits one
query per node keyword suffixed with that context. For a multi-node (joint)
sample, appends a single cross-concept query so retrieved material jointly
covers all nodes (forcing combinatorial / cross-type tasks).

Provenance: keyword + ancestor assembly is 【原文】 (§5 lines 203, 207);
:func:`agent_compose_cross_query` is 【借鉴】 (§5 line 209). The ancestor-path
join separator ``" > "`` is the reconstruction's formatting constant
(``agent_ops.ANCESTOR_JOIN``).

Boundary: a seed node (no ancestors) yields an empty context, so the query is
just the keyword (§5 line 204); empty ``keywords`` falls back to ``[node.name]``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

from ..operators.agent_ops import ANCESTOR_JOIN, agent_compose_cross_query
from ..operators.interfaces import Ops

if TYPE_CHECKING:
    from ..graph.concept_graph import ConceptGraph, ConceptNode, GraphView


def formulate_queries(
    G: "ConceptGraph | GraphView",
    node_set: Sequence["ConceptNode"],
    ops: Ops,
) -> list[str]:
    """Formulate web queries from sampled-node keywords + ancestor context (Alg-7).

    ``G`` is the live :class:`ConceptGraph` or a :class:`GraphView` snapshot —
    any object exposing ``.ancestors(node_id)``. One query per node keyword,
    suffixed with the ``" > "``-joined ancestor path; a single
    :func:`agent_compose_cross_query` is appended when the node set is a joint
    sample (``len > 1``).
    """
    queries: list[str] = []
    for n in node_set:
        anc_ctx = ANCESTOR_JOIN.join(a.name for a in G.ancestors(n.id))
        base_kw = n.keywords or [n.name]
        for kw in base_kw:
            if anc_ctx:
                queries.append(f"{kw} ({anc_ctx})")
            else:
                # seed node (no ancestors) -> query is just the keyword.
                queries.append(kw)
    if len(node_set) > 1:
        queries.append(agent_compose_cross_query(node_set, G, ops))
    return queries
