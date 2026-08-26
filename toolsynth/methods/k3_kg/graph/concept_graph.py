"""Concept data structures: ConceptNode + persistent hierarchical ConceptGraph(DAG).

Realizes plan §2 / Alg-3: the persistent, self-evolving, hierarchical concept
DAG at the centre of Kimi K3 §4.2.2's synthesis pipeline (reconstruction §1
lines 34–59; §3 lines 99–107; §11 lines 353–354).

Provenance (per plan §2 / Alg-3):
  - 【原文】 DAG invariant: edges ALWAYS point coarse -> fine regardless of
    discovery order (§3 line 146); the 5 expansion constraints (§3 lines
    101–106); multi-parent DAG allowed; "contextual info from ancestors" (§1
    line 57).
  - 【推断】 fields ``depth`` / ``status`` / ``embedding`` (reconstruction §1
    line 36, §12 line 381 — explicitly replaceable engineering completion);
    the non-hierarchical ``related_edges`` side-set, the ``related``
    three-source composition, ``snapshot``, and append-only ``save``/``load``
    (the source states the PROPERTIES — persistent, append-only, resumable,
    "related combinations", agent identifies "equivalent OR related" concepts
    — but names no storage for them; reconstruction §1 line 58, §3 line 104,
    §11 line 353). ``related_edges`` is deliberately kept OUT of the DAG so the
    coarse->fine invariant is untouched.

This module depends ONLY on numpy + the free function ``nn_by_embedding`` from
``operators/vector_recall.py`` (Alg-1). It never imports the operator stack,
the task schemas, or the entrypoint, so Phase 3 may import it freely.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import uuid
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np

from ..operators.vector_recall import nn_by_embedding

_logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Node-status constants (reconstruction §1 line 51 【推断: scheduler states】)  #
# --------------------------------------------------------------------------- #

UNEXPLORED = "UNEXPLORED"
EXPLORING = "EXPLORING"
EXPANDED = "EXPANDED"
ATOMIC = "ATOMIC"
_ALL_STATUS = frozenset({UNEXPLORED, EXPLORING, EXPANDED, ATOMIC})


# --------------------------------------------------------------------------- #
# ConceptNode                                                                 #
# --------------------------------------------------------------------------- #


@dataclass
class ConceptNode:
    """A concept node in the hierarchical DAG (reconstruction §1 lines 40–51).

    Attributes:
        name: Concept name, e.g. "RoPE", "GPU kernel", "Coding" 【原文 Fig.9】.
        domain: Top-level domain label (CS/AI, Math, Physics, ...) 【原文 Fig.9】.
        depth: Granularity depth from the seed domain; 0 = seed 【推断 §1 line 44】.
        id: Unique id; assigned by :meth:`ConceptGraph.add_node` when empty.
        parents: Parent (coarser) node ids; DAG allows multiple 【原文: DAG, 粗→细】.
            Reconstructed from edges on load; not persisted directly.
        children: Child (finer) node ids. Reconstructed from edges on load.
        summary: Agent-explored concept profile / features 【借鉴 WebSailor "features"】.
        keywords: Retrieval keywords 【原文 "keywords derived from nodes"】.
        embedding: Concept vector for dedup / related recall 【推断 §1 line 49】.
            Empty when unset; such nodes are excluded from the recall matrix.
        is_atomic: Whether expansion of this branch is stopped 【原文 "sufficiently atomic"】.
        status: Scheduler state 【推断 §1 line 51】; one of the module constants
            :data:`UNEXPLORED` / :data:`EXPLORING` / :data:`EXPANDED` / :data:`ATOMIC`.
    """

    name: str
    domain: str = ""
    depth: int = 0
    id: str = ""
    parents: list[str] = field(default_factory=list)
    children: list[str] = field(default_factory=list)
    summary: str = ""
    keywords: list[str] = field(default_factory=list)
    embedding: list[float] = field(default_factory=list)
    is_atomic: bool = False
    status: str = UNEXPLORED


def _node_record(node: ConceptNode) -> dict:
    """The persistable record for ``node`` (parents/children excluded — derived
    from edges on load, the single source of truth)."""
    rec = asdict(node)
    rec.pop("parents", None)
    rec.pop("children", None)
    return rec


def _node_sig(node: ConceptNode) -> str:
    """A deterministic JSON signature of ``node``'s persistable state.

    Used by incremental :meth:`ConceptGraph.save` to detect any mutation
    (status / summary / keywords / embedding / is_atomic) since the last flush.
    Excludes parents/children (edge-derived, tracked separately).
    """
    return json.dumps(_node_record(node), sort_keys=True)


# --------------------------------------------------------------------------- #
# Read-side helpers (shared by ConceptGraph and GraphView — no duplication)   #
# --------------------------------------------------------------------------- #


def _ancestors(nodes: dict[str, ConceptNode], node_id: str) -> list[ConceptNode]:
    """Return the full ancestor chain of ``node_id`` (multi-parent BFS).

    Realizes Alg-3 ``ancestors`` (§1 line 57: "contextual info from ancestors").
    Traverses ``parents`` upward across all paths to the seed(s), deduplicated.
    Ordered coarsest-first (ascending ``depth``, stable tiebreak by BFS
    discovery order) so joining ancestor names with ``" > "`` yields the
    readable disambiguation path the reconstruction exemplifies
    (``"CS/AI > Deep Learning"`` for a ``"Positional Encoding"`` node — §5 line
    203). A seed node (no parents) returns ``[]``.
    """
    if node_id not in nodes:
        return []
    visited: set[str] = set()
    discovery: list[tuple[str, int]] = []  # (ancestor_id, bfs_index)
    queue: deque[str] = deque(nodes[node_id].parents)
    idx = 0
    while queue:
        pid = queue.popleft()
        if pid in visited or pid not in nodes:
            continue
        visited.add(pid)
        discovery.append((pid, idx))
        idx += 1
        parent = nodes[pid]
        for grandparent in parent.parents:
            if grandparent not in visited:
                queue.append(grandparent)
    ordered = sorted(discovery, key=lambda t: (nodes[t[0]].depth, t[1]))
    return [nodes[pid] for pid, _ in ordered]


def _nn_over_nodes(
    nodes: dict[str, ConceptNode],
    query_vec,
    k: int,
) -> list[ConceptNode]:
    """Top-k cosine near-neighbour nodes over the embedded-node matrix.

    Realizes Alg-3 ``nn_by_embedding``'s index-to-node mapping: builds the
    embedding matrix from nodes that HAVE an embedding, delegates the cosine
    Top-k to :func:`vector_recall.nn_by_embedding` (which returns row INDICES),
    and maps those indices back to :class:`ConceptNode` objects. **Callers
    receive nodes, never indices.** Nodes without an embedding are excluded
    from the matrix (Alg-3 boundary). An empty / all-unembedded graph returns
    ``[]``.
    """
    embedded = [(nid, n) for nid, n in nodes.items() if n.embedding]
    if not embedded or k <= 0:
        return []
    matrix = np.array([n.embedding for _, n in embedded], dtype=np.float32)
    indices = nn_by_embedding(matrix, query_vec, k)
    return [embedded[i][1] for i in indices]


def _collect_related(
    nodes: dict[str, ConceptNode],
    related_edges: set[frozenset],
    node_id: str,
    k: int,
) -> list[ConceptNode]:
    """Union of the three relatedness sources, deduped, truncated to ``k``.

    Realizes Alg-3 ``related`` (§1 line 58; §4 line 184). Sources, in
    descending precedence (preserved as insertion order before truncation):
      (a) ``related_edges`` partners of ``node_id`` — the agent's own RELATED
          verdicts (semantic judgments, highest precedence; §3 line 104
          "equivalent or related");
      (b) structural siblings — nodes sharing at least one parent (§1 line 58
          "同父兄弟");
      (c) cosine near-neighbours via :func:`_nn_over_nodes` — the weak
          cross-domain links (Fig.9's jointly-sampled group spans branches).

    Excludes the node itself and its direct parents/children (a parent-child
    pair is already expressible via :func:`_ancestors`) 【推断 — the filter is
    not stated by the source; drop it if joint samples become too sparse】.
    Returns fewer than ``k`` when that is all that is available (Alg-3
    boundary).
    """
    if node_id not in nodes or k <= 0:
        return []
    node = nodes[node_id]
    exclude = {node_id, *node.parents, *node.children}
    seen: set[str] = set()
    result: list[ConceptNode] = []

    def _add(nid: str) -> None:
        if nid in exclude or nid in seen or nid not in nodes:
            return
        seen.add(nid)
        result.append(nodes[nid])

    # (a) recorded RELATED side-link partners
    for pair in related_edges:
        if node_id in pair:
            others = pair - {node_id}
            if others:
                _add(next(iter(others)))
    # (b) structural siblings: share >= 1 parent
    for pid in node.parents:
        if pid in nodes:
            for cid in nodes[pid].children:
                _add(cid)
    # (c) cosine near-neighbours (the node's own embedding is the query; the
    # node itself is the top hit and is excluded by `exclude`)
    if node.embedding:
        for nbr in _nn_over_nodes(nodes, node.embedding, k):
            _add(nbr.id)
    return result[:k]


# --------------------------------------------------------------------------- #
# GraphView — read-only shallow snapshot of a ConceptGraph                    #
# --------------------------------------------------------------------------- #


@dataclass
class GraphView:
    """A consistent READ-ONLY shallow snapshot of a :class:`ConceptGraph`.

    Realizes Alg-3 ``snapshot()`` (plan §2 / Alg-3 【推断 decoupling】). Captures
    a stable shallow COPY of the graph's ``nodes`` / ``edges`` / ``related_edges``
    containers plus the ``version`` under the graph lock. Copying the containers
    under the lock is what makes iteration safe against a concurrent Phase A
    thread that calls ``add_node`` / ``add_edge`` / ``add_related_edge`` — a live
    dict/set would raise ``RuntimeError: (dictionary|set) changed size during
    iteration`` when Phase A mutates it mid-iteration, and the copies are
    immutable from the reader's side so no lock is needed to iterate them. It is
    still NOT a deep copy: because Phase A is append-only (§11 line 353 —
    "图只增不减"), a reader can never observe a deleted node, and the container
    copies are cheap relative to an O(N) deep copy on every task iteration. The
    read methods (``ancestors`` / ``related`` / ``nn_by_embedding``) delegate to
    the same helpers as :class:`ConceptGraph`, so a :class:`GraphView` is
    drop-in wherever a ``ConceptGraph`` is read (Alg-6 ``sample_nodes``, Alg-7
    ``formulate_queries``, Alg-9/10/11/12 synthesizers).

    The :class:`ConceptNode` objects themselves are shared live with Phase A
    (not copied): Phase A reassigns node attributes (status / summary / keywords
    / embedding) while the B–F loop reads them via this view. Each attribute
    write is GIL-atomic (no crash), but multi-field reads can be torn — a reader
    may see a node's new ``summary`` with its old ``keywords`` for one iteration.
    This is benign for prompt rendering (cosmetic staleness corrected on the
    next snapshot); an O(N) deep copy per snapshot is too costly for a
    long-running self-evolving graph 【推断 — accepted trade-off】.

    Callers MUST NOT mutate the exposed sets/dict.
    """

    nodes: dict[str, ConceptNode]
    edges: set[tuple[str, str]]
    related_edges: set[frozenset]
    version: int

    def ancestors(self, node_id: str) -> list[ConceptNode]:
        return _ancestors(self.nodes, node_id)

    def related(self, node_id: str, k: int) -> list[ConceptNode]:
        return _collect_related(self.nodes, self.related_edges, node_id, k)

    def nn_by_embedding(self, query_vec: list[float], k: int) -> list[ConceptNode]:
        return _nn_over_nodes(self.nodes, query_vec, k)


# --------------------------------------------------------------------------- #
# ConceptGraph                                                                #
# --------------------------------------------------------------------------- #


class ConceptGraph:
    """Persistent hierarchical concept DAG (reconstruction §1 lines 54–59; §3).

    The graph is append-only across Phase A (nodes/edges never removed), which
    is what makes shallow snapshots and resumable checkpoints sound (§11 line
    353). All mutation methods acquire ``_lock`` and bump ``_version``;
    :meth:`snapshot` captures consistent refs under the same lock.

    Attributes:
        nodes: id -> :class:`ConceptNode`.
        edges: directed (coarse_id, fine_id) pairs — the DAG (§1 line 56).
        related_edges: non-hierarchical symmetric side-links recording the
            agent's RELATED verdicts (kept OUT of the DAG; never traversed by
            :meth:`ancestors`).
        frontier: pending node-id queue for Phase A (persisted so the build is
            resumable across restarts).
    """

    def __init__(self) -> None:
        self.nodes: dict[str, ConceptNode] = {}
        self.edges: set[tuple[str, str]] = set()
        self.related_edges: set[frozenset] = set()
        self.frontier: deque[str] = deque()
        self._version: int = 0
        self._lock = threading.RLock()
        # Incremental-save watermarks (initialised from the loaded state by
        # :meth:`load`, so a post-load save only appends the diff).
        self._flushed_sig: dict[str, str] = {}
        self._flushed_edges: set[tuple[str, str]] = set()
        self._flushed_related: set[tuple[str, str]] = set()

    # -- version ------------------------------------------------------------- #

    @property
    def version(self) -> int:
        """Monotonic version stamp, bumped on every structural mutation."""
        with self._lock:
            return self._version

    # -- mutation ------------------------------------------------------------ #

    def add_node(self, node: ConceptNode) -> ConceptNode:
        """Insert ``node``; assign its id when empty (Alg-3 ``add_node``).

        Validates ``status`` against the Alg-3 enum. Returns the node (with id
        assigned). A later node with the same id overwrites the earlier one
        (last-write-wins on the in-memory dict).
        """
        with self._lock:
            if not node.id:
                node.id = uuid.uuid4().hex
            if node.status not in _ALL_STATUS:
                raise ValueError(
                    f"add_node: invalid status {node.status!r}; "
                    f"expected one of {sorted(_ALL_STATUS)}"
                )
            self.nodes[node.id] = node
            self._version += 1
            return node

    def add_edge(self, coarse_id: str, fine_id: str) -> None:
        """Add a directed coarse->fine edge (Alg-3 ``add_edge``; §3 line 146).

        Direction is ALWAYS coarse->fine regardless of discovery order 【原文】.
        Asserts ``coarse_id != fine_id`` and both nodes exist. Rejects any edge
        that would create a cycle (DAG invariant): adding ``coarse -> fine``
        cycles iff ``fine`` is already an ancestor of ``coarse``. Adding an
        edge INTO a freshly created node can never cycle (it has no children
        yet), so the Alg-4 multi-parent attach is always safe; only edges into
        pre-existing nodes need this guard.
        """
        with self._lock:
            if coarse_id == fine_id:
                raise ValueError(
                    f"add_edge: coarse_id == fine_id ({coarse_id!r}); self-loop"
                )
            if coarse_id not in self.nodes:
                raise KeyError(f"add_edge: unknown coarse node {coarse_id!r}")
            if fine_id not in self.nodes:
                raise KeyError(f"add_edge: unknown fine node {fine_id!r}")
            ancestor_ids = {a.id for a in _ancestors(self.nodes, coarse_id)}
            if fine_id in ancestor_ids:
                raise ValueError(
                    f"add_edge({coarse_id!r} -> {fine_id!r}) would create a "
                    f"cycle ({fine_id!r} is already an ancestor of "
                    f"{coarse_id!r}); DAG invariant violated"
                )
            self.edges.add((coarse_id, fine_id))
            coarse_children = self.nodes[coarse_id].children
            if fine_id not in coarse_children:
                coarse_children.append(fine_id)
            fine_parents = self.nodes[fine_id].parents
            if coarse_id not in fine_parents:
                fine_parents.append(coarse_id)
            self._version += 1

    def try_add_edge(self, coarse_id: str, fine_id: str) -> bool:
        """Non-raising :meth:`add_edge` for the Alg-4 AttachOver arm.

        Returns ``True`` on success, ``False`` (with a warning log) when the
        edge would create a cycle — the log-and-skip behaviour the Alg-4
        AttachOver branch needs (the candidate is brand new, so the only
        possible failure is the ``candidate -> existing`` edge closing a loop).
        Unknown-node errors still propagate (they are programming errors, not
        cycles).
        """
        try:
            self.add_edge(coarse_id, fine_id)
            return True
        except ValueError as exc:
            _logger.warning("try_add_edge rejected cycle-creating edge: %s", exc)
            return False

    def add_related_edge(self, a: str, b: str) -> None:
        """Record a non-hierarchical RELATED side-link ``{a, b}`` under the lock.

        The side-link is kept OUT of the DAG (never traversed by
        :meth:`ancestors`), so the coarse->fine invariant is untouched; it is
        only read by :meth:`related` / :class:`GraphView.related`.
        """
        with self._lock:
            self.related_edges.add(frozenset({a, b}))
            self._version += 1

    def push_frontier(self, node_id: str) -> None:
        """Append ``node_id`` to the pending Phase-A frontier (FIFO)."""
        with self._lock:
            self.frontier.append(node_id)
            self._version += 1

    def pop_frontier(self) -> Optional[str]:
        """Pop and return the next pending node id (FIFO), or ``None`` if empty."""
        with self._lock:
            if not self.frontier:
                return None
            self._version += 1
            return self.frontier.popleft()

    # -- reads --------------------------------------------------------------- #

    def ancestors(self, node_id: str) -> list[ConceptNode]:
        """Multi-parent ancestor chain, coarsest-first (Alg-3 ``ancestors``)."""
        with self._lock:
            return _ancestors(self.nodes, node_id)

    def related(self, node_id: str, k: int) -> list[ConceptNode]:
        """Union of related-edges / siblings / cosine neighbours (Alg-3 ``related``)."""
        with self._lock:
            return _collect_related(self.nodes, self.related_edges, node_id, k)

    def nn_by_embedding(self, query_vec: list[float], k: int) -> list[ConceptNode]:
        """Top-k cosine near-neighbour NODES (Alg-3 ``nn_by_embedding``)."""
        with self._lock:
            return _nn_over_nodes(self.nodes, query_vec, k)

    def snapshot(self) -> GraphView:
        """A consistent READ-ONLY shallow snapshot for the B–F loop (Alg-3 ``snapshot``).

        Copies the ``nodes`` / ``edges`` / ``related_edges`` containers under
        the graph lock and returns them with the current ``version``. Copying
        the containers (rather than handing out live references) is required
        because the default concurrent schedule runs Phase A in a background
        thread that calls ``add_node`` / ``add_edge`` / ``add_related_edge``
        while the B–F loop iterates this view — a live dict/set would raise
        ``RuntimeError: (dictionary|set) changed size during iteration``. The
        container copies are stable to iterate without a lock; the
        :class:`ConceptNode` objects inside are shared live with Phase A
        (multi-field reads may be torn — benign for prompt rendering; see
        :class:`GraphView`). Alg-14 re-snapshots each iteration so any staleness
        is bounded to one loop step.
        """
        with self._lock:
            return GraphView(
                nodes=dict(self.nodes),
                edges=set(self.edges),
                related_edges=set(self.related_edges),
                version=self._version,
            )

    # -- persistence --------------------------------------------------------- #

    def save(self, dir_path: str) -> None:
        """Incremental append-only checkpoint (Alg-3 ``save``; §11 line 353).

        Writes four files under ``dir_path``:
          - ``nodes.jsonl``    — one node record per line, append-only; a node
            is re-appended only when its persistable signature changed since
            the last flush (so status/summary/etc. mutations are captured), and
            replayed last-write-wins by :meth:`load`. parents/children are NOT
            persisted (rebuilt from edges).
          - ``edges.jsonl``    — one ``[coarse, fine]`` per line, append-only,
            new edges only.
          - ``related.jsonl``  — one ``[a, b]`` per line, append-only, new
            side-links only.
          - ``frontier.json``  — the current pending frontier ids, overwritten
            each call (the frontier is transient queue state, not append-only).

        Idempotent against the post-:meth:`load` watermarks: a save immediately
        after load appends nothing (the diff is empty).
        """
        with self._lock:
            os.makedirs(dir_path, exist_ok=True)
            nodes_path = os.path.join(dir_path, "nodes.jsonl")
            edges_path = os.path.join(dir_path, "edges.jsonl")
            related_path = os.path.join(dir_path, "related.jsonl")
            frontier_path = os.path.join(dir_path, "frontier.json")

            with open(nodes_path, "a", encoding="utf-8") as f:
                for nid, node in self.nodes.items():
                    sig = _node_sig(node)
                    if self._flushed_sig.get(nid) != sig:
                        f.write(json.dumps(_node_record(node), sort_keys=True))
                        f.write("\n")
                        self._flushed_sig[nid] = sig

            with open(edges_path, "a", encoding="utf-8") as f:
                for edge in sorted(self.edges):
                    if edge not in self._flushed_edges:
                        f.write(json.dumps(list(edge)))
                        f.write("\n")
                        self._flushed_edges.add(edge)

            with open(related_path, "a", encoding="utf-8") as f:
                for pair in self.related_edges:
                    key = tuple(sorted(pair))
                    if key not in self._flushed_related:
                        f.write(json.dumps(list(key)))
                        f.write("\n")
                        self._flushed_related.add(key)

            with open(frontier_path, "w", encoding="utf-8") as f:
                json.dump(list(self.frontier), f)

    @classmethod
    def load(cls, dir_path: Optional[str]) -> ConceptGraph:
        """Reconstruct a graph from a :meth:`save` checkpoint (Alg-3 ``load``).

        A missing/empty ``dir_path`` returns an empty graph (cold start).
        Otherwise replays ``nodes.jsonl`` (last-write-wins per id),
        ``edges.jsonl`` (into the set AND into each endpoint's parents/
        children — edges are the single source of truth for hierarchy),
        ``related.jsonl`` (into the side-link set), and ``frontier.json`` (into
        the pending queue). Post-load save watermarks are seeded from the
        reloaded state so the next save only appends the diff.
        """
        g = cls()
        if not dir_path or not os.path.isdir(dir_path):
            return g

        nodes_path = os.path.join(dir_path, "nodes.jsonl")
        edges_path = os.path.join(dir_path, "edges.jsonl")
        related_path = os.path.join(dir_path, "related.jsonl")
        frontier_path = os.path.join(dir_path, "frontier.json")

        if os.path.isfile(nodes_path):
            with open(nodes_path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    node = ConceptNode(**rec)  # parents/children default to []
                    g.nodes[node.id] = node
                    g._flushed_sig[node.id] = _node_sig(node)

        if os.path.isfile(edges_path):
            with open(edges_path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    coarse_id, fine_id = json.loads(line)
                    g.edges.add((coarse_id, fine_id))

        # Rebuild parents/children purely from edges (single source of truth).
        for coarse_id, fine_id in g.edges:
            if coarse_id in g.nodes and fine_id in g.nodes:
                coarse_children = g.nodes[coarse_id].children
                if fine_id not in coarse_children:
                    coarse_children.append(fine_id)
                fine_parents = g.nodes[fine_id].parents
                if coarse_id not in fine_parents:
                    fine_parents.append(coarse_id)
        g._flushed_edges = set(g.edges)

        if os.path.isfile(related_path):
            with open(related_path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    a, b = json.loads(line)
                    g.related_edges.add(frozenset({a, b}))
        g._flushed_related = {tuple(sorted(p)) for p in g.related_edges}

        if os.path.isfile(frontier_path):
            with open(frontier_path, encoding="utf-8") as f:
                data = json.load(f)
            g.frontier = deque(str(x) for x in data)

        return g
