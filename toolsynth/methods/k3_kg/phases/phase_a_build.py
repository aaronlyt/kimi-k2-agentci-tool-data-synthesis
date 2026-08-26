"""Phase A: agentic hierarchical concept-graph build (Alg-4).

Realizes plan §2 / Alg-4 (reconstruction §3 lines 99–148; §2 lines 70–72). One
agent instance per node: multiple web searches -> summary + keywords -> refresh
embedding -> atomicity check -> propose finer children -> dedup-each (Alg-5) ->
attach (reuse / AttachUnder / AttachOver / new) -> enqueue new nodes -> per-node
checkpoint.

Faithful to the reconstruction's 5 【原文】 expansion constraints (§3 lines
101–106):
  1. start from predefined coarse-grained seed nodes (depth 0);
  2. one agent instance per node, doing multiple web searches;
  3. BEFORE adding a node, explore the existing graph and reuse equivalent /
     related concepts to minimize duplication (Alg-5);
  4. edges ALWAYS point coarse -> fine regardless of discovery order;
  5. new nodes are enqueued for further exploration; an agent stops the branch
     when the concept is sufficiently atomic.

The 【推断】 additions (plan §2 / Alg-4) flagged inline: the budget guard, the
candidate-vector reuse (embed each candidate ONCE, hand the vector to both
recall and the new node), the explicit AttachOver third dedup branch, the
per-node checkpoint, and the frontier-as-G-frontier wiring.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Optional, Sequence

from ..config import Budget
from ..graph.concept_graph import (
    ATOMIC,
    EXPANDED,
    EXPLORING,
    UNEXPLORED,
    ConceptGraph,
    ConceptNode,
)
from ..operators.agent_ops import (
    agent_extract_keywords,
    agent_is_atomic,
    agent_propose_finer_concepts,
    agent_summarize,
    agent_web_search,
)
from ..operators.interfaces import Ops
from .phase_a_dedup import (
    AttachOver,
    AttachUnder,
    find_existing_node,
)

_logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Frontier — a FIFO adapter over ConceptGraph's locked, persisted frontier     #
# --------------------------------------------------------------------------- #
#
# ConceptGraph owns its frontier (``self.frontier: deque[str]``) and exposes the
# locked, version-bumped, checkpoint-persisted ``push_frontier`` / ``pop_frontier``
# (Alg-3). :func:`expand_node` takes a ``frontier`` argument per the plan §5
# signature; this thin wrapper forwards ``push`` to ``G.push_frontier`` so the
# frontier the build loop drives is EXACTLY the one ``G.save`` checkpoints — a
# restart therefore resumes the right pending nodes (§11 line 353).


class _Frontier:
    """FIFO frontier adapter delegating to ``G.push_frontier`` (Alg-4/Alg-3)."""

    def __init__(self, G: ConceptGraph) -> None:
        self._G = G

    def push(self, node_id: str) -> None:
        """Append ``node_id`` to the pending frontier (FIFO)."""
        self._G.push_frontier(node_id)


# --------------------------------------------------------------------------- #
# Budget exhaustion (plan §2 / Alg-4 【推断】)                                  #
# --------------------------------------------------------------------------- #


def _exhausted(
    budget: Optional[Budget],
    G: ConceptGraph,
    expansions: int,
    start_time: float,
) -> bool:
    """``True`` when any budget dimension is reached (Alg-4 【推断】 guard).

    ``budget=None`` -> never exhausted (the source's unbounded self-evolving
    loop, reconstruction §3 line 116). Otherwise the build stops as soon as ANY
    of ``max_nodes`` / ``max_depth`` / ``max_expansions`` / ``wall_clock_s`` is
    reached — each expansion costs multiple web searches + several LLM calls, so
    an unbounded frontier neither terminates nor bounds spend.
    """
    if budget is None:
        return False
    if budget.max_nodes is not None and len(G.nodes) >= budget.max_nodes:
        return True
    if budget.max_depth is not None and any(
        n.depth >= budget.max_depth for n in G.nodes.values()
    ):
        return True
    if budget.max_expansions is not None and expansions >= budget.max_expansions:
        return True
    if budget.wall_clock_s is not None and (
        time.monotonic() - start_time
    ) >= budget.wall_clock_s:
        return True
    return False


# --------------------------------------------------------------------------- #
# load_or_init (Alg-4: reuse caller graph -> resume checkpoint -> cold start)  #
# --------------------------------------------------------------------------- #


def load_or_init(
    graph: Optional[ConceptGraph],
    store: Optional[str],
    seed_concepts: Sequence[str],
    ops: Ops,
) -> ConceptGraph:
    """Pick the graph to build on (Alg-4 pseudocode line 1, §11 line 353 【推断】).

    Resolution order: reuse the caller's ``graph`` -> else resume from the
    ``store`` checkpoint (``ConceptGraph.load``) -> else cold start a new empty
    graph. If the resolved graph has no nodes, seed it: embed each seed concept,
    ``add_node`` (depth 0, status ``UNEXPLORED``), and enqueue it. Duplicate seed
    names: first wins, later skipped. A non-empty graph with a populated frontier
    (a mid-build resume) is returned untouched so the loop continues correctly.
    """
    if graph is not None:
        G = graph
    elif store:
        G = ConceptGraph.load(store)
    else:
        G = ConceptGraph()

    if not G.nodes:
        seen_names: set[str] = set()
        for c in seed_concepts:
            name = c.strip()
            if not name or name in seen_names:
                continue
            seen_names.add(name)
            n = ConceptNode(name=name, domain=name, depth=0, status=UNEXPLORED)
            # embed at creation, never later — so the first candidate's Top-k
            # recall can already see every seed (Alg-4 【推断】 ordering fix).
            n.embedding = ops.embed(name)
            G.add_node(n)
            G.push_frontier(n.id)
    return G


# --------------------------------------------------------------------------- #
# try_add_edge — delegate to ConceptGraph's cycle-guarded add                  #
# --------------------------------------------------------------------------- #


def try_add_edge(G: ConceptGraph, coarse: str, fine: str) -> bool:
    """Add ``coarse -> fine`` if acyclic, else log-and-skip (Alg-4 AttachOver arm).

    Thin delegate to :meth:`ConceptGraph.try_add_edge` (which wraps the
    cycle-checked :meth:`add_edge`). Returns ``True`` on success, ``False`` when
    the edge would create a cycle (the AttachOver ``candidate -> existing`` edge
    is the only Alg-4 edge that can cycle, because the candidate is brand new but
    ``existing`` may already reach ``candidate`` via the just-added
    ``parent -> candidate``).
    """
    return G.try_add_edge(coarse, fine)


# --------------------------------------------------------------------------- #
# expand_node (Alg-4)                                                          #
# --------------------------------------------------------------------------- #


def expand_node(
    G: ConceptGraph,
    node: ConceptNode,
    frontier: _Frontier,
    ops: Ops,
    stop_event: Optional[threading.Event] = None,
) -> None:
    """Expand one node: research, summarize, dedup children, attach (Alg-4).

    Realizes reconstruction §3 lines 121–148 with the plan's dedup-branch
    structure (§2 / Alg-4). Steps:
      (1) multiple web searches -> evidence -> summary + keywords; REFRESH the
          embedding with ``name + " " + summary`` (richer text than the seed);
      (2) atomicity check — if atomic, stop this branch (status ATOMIC);
      (3) propose finer children; for each candidate embed ONCE, dedup via Alg-5,
          and attach:
            - bare ConceptNode (EQUIVALENT) -> ``add_edge(node, match)``, reuse,
              NOT re-enqueued (match may already be EXPANDED/ATOMIC);
            - AttachUnder -> create child, ``add_edge(node, child)`` AND
              ``add_edge(match.parent, child)`` (DAG multi-parent);
            - AttachOver -> create child, ``add_edge(node, child)`` AND
              ``try_add_edge(child, match.child)`` (skip on cycle);
            - Verdicts / None -> create child, ``add_edge(node, child)``;
          record RELATED verdicts via ``G.add_related_edge`` (locked); enqueue
          new children.
      (4) status EXPANDED.

    Cooperative cancel: ``stop_event`` is checked between EACH external operator
    call (before ``agent_web_search`` / ``agent_summarize`` /
    ``agent_extract_keywords`` / ``agent_is_atomic`` /
    ``agent_propose_finer_concepts`` and at the top of each per-candidate
    iteration before ``find_existing_node``). When set, ``expand_node`` returns
    immediately WITHOUT marking the node EXPANDED (the node is left mid-status),
    so a concurrent Alg-14 stop request is bounded to roughly one external call
    and the blocking ``phase_a_thread.join()`` in the orchestrator terminates
    promptly 【推断 — cooperative cancellation wiring】.

    Boundary: ``expand_node`` on an ATOMIC node is a no-op.
    """
    if node.status == ATOMIC or node.is_atomic:
        return

    node.status = EXPLORING

    # (1) multiple web searches -> evidence -> summary + keywords + refreshed emb.
    ancestors_ctx = [a.name for a in G.ancestors(node.id)]
    if stop_event is not None and stop_event.is_set():
        return  # cooperative cancel before a web call.
    evidence = agent_web_search(node.name, ancestors_ctx, ops)
    if stop_event is not None and stop_event.is_set():
        return  # cooperative cancel before an LLM call.
    node.summary = agent_summarize(evidence, ops)
    if stop_event is not None and stop_event.is_set():
        return  # cooperative cancel before an LLM call.
    node.keywords = agent_extract_keywords(evidence, ops)
    node.embedding = ops.embed(node.name + " " + node.summary)

    # (2) atomicity -> stop this branch (§3 line 129).
    if stop_event is not None and stop_event.is_set():
        return  # cooperative cancel before an LLM call.
    if agent_is_atomic(node, evidence, ops):
        node.status = ATOMIC
        node.is_atomic = True
        return

    # (3) propose finer children (§3 line 134).
    if stop_event is not None and stop_event.is_set():
        return  # cooperative cancel before an LLM call.
    candidate_children = agent_propose_finer_concepts(node, evidence, ops)
    for cand in candidate_children:
        if stop_event is not None and stop_event.is_set():
            return  # cooperative cancel before the per-candidate dedup call.
        # embed the candidate ONCE — reused for recall AND the new node.
        cand_vec = ops.embed(cand.name + " " + cand.gloss)
        match = find_existing_node(G, cand, cand_vec, ops)

        if isinstance(match, ConceptNode):
            # EQUIVALENT -> reuse; add node -> match edge (coarse -> fine), do
            # NOT re-enqueue (match may already be EXPANDED/ATOMIC). Constraint ③.
            G.add_edge(coarse_id=node.id, fine_id=match.id)
            continue

        # All sentinels (and None) mean CREATE the candidate.
        child = ConceptNode(
            name=cand.name,
            domain=node.domain,
            depth=node.depth + 1,
            status=UNEXPLORED,
            embedding=cand_vec,
        )
        G.add_node(child)
        # edge ALWAYS coarse -> fine (constraint ④); node -> child is always safe
        # (child is brand new, has no outgoing edges).
        G.add_edge(coarse_id=node.id, fine_id=child.id)

        if isinstance(match, AttachUnder):
            # judge said match.parent is COARSER than cand -> second parent.
            # Can never cycle (child is brand new).
            G.add_edge(coarse_id=match.parent.id, fine_id=child.id)
        elif isinstance(match, AttachOver):
            # judge said match.child is FINER than cand -> child -> match.child.
            # The only edge that can cycle; guard with try_add_edge.
            try_add_edge(G, coarse=child.id, fine=match.child.id)

        # record RELATED verdicts as non-hierarchical side-links (both sentinels
        # expose .related_ids; None and bare ConceptNode have none here).
        related_ids = getattr(match, "related_ids", None) or []
        for r in related_ids:
            if r and r != child.id:
                G.add_related_edge(child.id, r)

        # constraint ⑤: new nodes keep being explored.
        frontier.push(child.id)

    node.status = EXPANDED


# --------------------------------------------------------------------------- #
# build_concept_graph (Alg-4)                                                  #
# --------------------------------------------------------------------------- #


def build_concept_graph(
    seed_concepts: Sequence[str],
    ops: Ops,
    budget: Optional[Budget] = None,
    store: Optional[str] = None,
    graph: Optional[ConceptGraph] = None,
    stop_event: Optional[threading.Event] = None,
) -> ConceptGraph:
    """Build / continue the hierarchical concept DAG (Alg-4 / reconstruction §3).

    FIFO frontier; pops a node, expands it (one agent instance per node), and
    checkpoints after each expansion (incremental, resumable). The loop stops
    when the frontier empties OR the 【推断】 ``budget`` is exhausted (``budget=None``
    -> unbounded self-evolving, §3 line 116) OR ``stop_event`` is set (cooperative
    cancellation so Alg-14 can wind down the background build when the B–F loop
    finishes — realizes ``phase_a.stop()``). Returns the (possibly partial)
    graph; never raises on a budget/stop termination (Alg-14 keeps sampling from
    it).

    Args:
        seed_concepts: Coarse-grained seed set (§3 line 112). Used only on a cold
            start (empty graph); an existing graph or checkpoint is continued.
        ops: The :class:`Ops` bundle (Alg-1).
        budget: Optional expansion budget (Alg-4 【推断】); ``None`` = unbounded.
        store: Optional checkpoint directory (``G.save(store)`` per node). When
            given AND no ``graph`` is supplied, the build resumes from it.
        graph: Optional caller graph to build into (takes precedence over
            ``store``); used by Alg-14 to grow the shared graph in a background
            thread.
        stop_event: Optional cooperative cancel flag checked at each iteration;
            when set, the loop exits at the next boundary (the checkpoint on disk
            is left intact for the next run).

    Returns:
        The expanded :class:`ConceptGraph`.
    """
    G = load_or_init(graph, store, seed_concepts, ops)
    frontier = _Frontier(G)

    expansions = 0
    start_time = time.monotonic()
    while not _exhausted(budget, G, expansions, start_time):
        if stop_event is not None and stop_event.is_set():
            break  # Alg-14 wound down the background build.
        node_id = G.pop_frontier()
        if node_id is None:
            break  # frontier empty
        node = G.nodes.get(node_id)
        if node is None:
            # frontier id without a node (shouldn't happen post-load); skip.
            continue
        expand_node(G, node, frontier, ops, stop_event=stop_event)
        expansions += 1
        if store:
            G.save(store)  # incremental checkpoint (§11 line 353).
    return G
