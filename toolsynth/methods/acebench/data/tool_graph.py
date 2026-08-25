"""ToolFlow tool-graph construction + Algorithm 1 random-walk sampling (Alg-9).

Realizes the **graph-based candidate sampling** arm of ACEBench §3.1.1 (paper.md
lines 58-62), reproducing ToolFlow (Wang et al., 2024d / arXiv:2410.18447, NAACL
2025) §3.1.1-3.1.2:

  - :func:`build_tool_graph` — build the undirected, unweighted tool graph
    ``G=(V,E)`` (one node per tool). An edge links two tools when any of their
    parameters are similar (P-P) or a parameter of one is similar to a return
    value of the other (P-R), by cosine similarity of the ``"{Name}:
    {Description}"`` embeddings above a threshold τ (ToolFlow Eq. 2, τ=0.82).
  - :func:`graph_sample` — **Algorithm 1 verbatim**: a random walk that grows a
    connected tool subset of size ``n`` (ACEBench's "three to six candidate
    APIs").
  - :func:`classify_subset` — our discriminator (ACEBench splits "similar APIs"
    vs "multi-turn"; ToolFlow does not): an induced subgraph with a P-R edge is a
    **multi-turn** candidate (data can flow between tools), else a
    **similar-API** cluster.

The embedder is injectable (:class:`Encoder`). ToolFlow uses Sentence-BERT
(Reimers & Gurevych 2019) but does not name the variant, and DeepSeek exposes no
embedding endpoint — see :func:`default_encoder`.

The graph is built from :class:`~src.data.api_synthesis.ApiDef` dicts OR from the
DeepSeek tool-call definitions emitted by
:func:`src.data.api_synthesis._api_def_to_tool_def` (both shapes carry
``parameters`` + optional ``results``); the helpers normalise either.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterable, Protocol, Sequence

#: ToolFlow Eq. 2 cosine threshold (§3.1.1, τ=0.82). An edge exists when the
#: cosine similarity of two "{Name}: {Description}" embeddings exceeds this.
DEFAULT_TAU: float = 0.82


class Encoder(Protocol):
    """Injectable text embedder (ToolFlow uses Sentence-BERT).

    ``fit`` lets a corpus-aware encoder (e.g. TF-IDF) build its vocabulary; a
    pre-trained encoder (Sentence-BERT) treats it as a no-op. ``embed`` returns a
    fixed-length vector for cosine comparison.
    """

    def fit(self, texts: list[str]) -> None: ...

    def embed(self, text: str) -> Sequence[float]: ...


# ----------------------------------------------------------------------------
# Encoders
# ----------------------------------------------------------------------------
class SentenceBERTEncoder:
    """Sentence-BERT embedder (ToolFlow §3.1.1's choice).

    [UNRESOLVED — ToolFlow §3.1.1] — the paper does not name the Sentence-BERT
    variant; ``all-MiniLM-L6-v2`` is a reasonable default. Constructing this
    downloads model weights on first use.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer  # type: ignore

        self._model = SentenceTransformer(model_name)

    def fit(self, texts: list[str]) -> None:  # noqa: D401 - no-op for a pretrained model
        """No-op (a pretrained encoder needs no corpus fit)."""

    def embed(self, text: str) -> Sequence[float]:
        return self._model.encode(text).tolist()


class LexicalEncoder:
    """TF-IDF embedder — the non-faithful fallback when Sentence-BERT is absent.

    [UNRESOLVED — ToolFlow §3.1.1] — ToolFlow uses Sentence-BERT; this lexical
    fallback is NOT faithful (bag-of-words TF-IDF cosine instead of contextual
    embeddings). It exists so the graph still builds offline / without the
    sentence-transformers (+ torch) dependency. Inject a real :class:`Encoder`
    (e.g. :class:`SentenceBERTEncoder`) for fidelity.
    """

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {}
        self._idf: dict[str, float] = {}

    def fit(self, texts: list[str]) -> None:
        import re

        document_frequency: Counter[str] = Counter()
        for text in texts:
            tokens = {token for token in re.findall(r"\w+", text.lower())}
            for token in tokens:
                document_frequency[token] += 1
        num_docs = max(len(texts), 1)
        # Smoothed inverse document frequency (the standard "idf + 1" form).
        self._idf = {
            token: math.log((num_docs + 1) / (count + 1)) + 1
            for token, count in document_frequency.items()
        }
        self._vocab = {token: idx for idx, token in enumerate(self._idf)}

    def embed(self, text: str) -> Sequence[float]:
        import re

        vector = [0.0] * len(self._vocab)
        for token, count in Counter(re.findall(r"\w+", text.lower())).items():
            idx = self._vocab.get(token)
            if idx is not None:
                vector[idx] = count * self._idf.get(token, 1.0)
        return vector


def default_encoder() -> Encoder:
    """Return a Sentence-BERT encoder if importable, else the lexical fallback.

    [UNRESOLVED — ToolFlow §3.1.1] — Sentence-BERT is ToolFlow's choice; the
    lexical fallback is non-faithful (see :class:`LexicalEncoder`). No model
    weights are downloaded unless Sentence-BERT is both installed AND selected.
    """
    try:
        return SentenceBERTEncoder()
    except Exception:  # noqa: BLE001 - any install/load failure -> fallback
        return LexicalEncoder()


# ----------------------------------------------------------------------------
# Graph
# ----------------------------------------------------------------------------
@dataclass
class ToolGraph:
    """Undirected, unweighted tool graph (ToolFlow §3.1.1).

    ``adjacency`` maps an ordered pair ``(i, j)`` with ``i < j`` to the set of
    edge kinds present (``"PP"`` for parameter-parameter, ``"PR"`` for
    parameter-return). Neighbours are derived from the adjacency keys.
    """

    tools: list[dict[str, Any]]
    adjacency: dict[tuple[int, int], set[str]] = field(default_factory=dict)

    def neighbours(self, node: int) -> list[int]:
        """All nodes adjacent to ``node`` (Algorithm 1's ``N(v_i)``)."""
        adjacent: list[int] = []
        for left, right in self.adjacency:
            if left == node:
                adjacent.append(right)
            elif right == node:
                adjacent.append(left)
        return adjacent

    def edge_types(self, i: int, j: int) -> set[str]:
        """Edge-kind set for the pair ``(i, j)`` (empty if no edge)."""
        key = (i, j) if i < j else (j, i)
        return set(self.adjacency.get(key, set()))


def _function_block(tool: dict[str, Any]) -> dict[str, Any]:
    """Return the ``function`` block of a tool def, or the ApiDef itself."""
    return tool.get("function", tool) if isinstance(tool, dict) else {}


def _properties(block: dict[str, Any], key: str) -> dict[str, Any]:
    """Return the ``properties`` map under ``block[key]`` (parameters/results)."""
    container = block.get(key)
    if not isinstance(container, dict):
        return {}
    properties = container.get("properties")
    return properties if isinstance(properties, dict) else {}


def _slot_strings(tool: dict[str, Any], key: str) -> list[str]:
    """The ``"{Name}: {Description}"`` string for each property under ``key``.

    ToolFlow §3.1.1 embeds each parameter (and each declared return value) as
    ``"{Name}: {Description}"``; the curly-brace template is verbatim.
    """
    block = _function_block(tool)
    properties = _properties(block, key)
    return [
        f"{name}: {(spec or {}).get('description', '')}"
        for name, spec in properties.items()
    ]


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity; 0.0 when either vector is zero-length."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def build_tool_graph(
    tools: list[dict[str, Any]], *, tau: float = DEFAULT_TAU,
    encoder: Encoder | None = None,
) -> ToolGraph:
    """Build the tool graph ``G=(V,E)`` (ToolFlow §3.1.1, Eq. 2).

    One node per tool. For every tool, embed each parameter's and each declared
    return value's ``"{Name}: {Description}"`` string. An undirected edge
    ``e_{i,j}`` exists when:

      - **P-P**: some parameter of ``i`` is similar (cosine > τ) to some
        parameter of ``j``; or
      - **P-R**: some parameter of ``i`` is similar to a return value of ``j``,
        or vice-versa (data can flow between the two tools).

    The edge's kind set records which relation(s) hold (used by
    :func:`classify_subset`).
    """
    encoder = encoder or default_encoder()
    all_strings: list[str] = []
    for tool in tools:
        all_strings.extend(_slot_strings(tool, "parameters"))
        all_strings.extend(_slot_strings(tool, "results"))
    encoder.fit(all_strings)
    param_vectors = [
        [encoder.embed(text) for text in _slot_strings(tool, "parameters")]
        for tool in tools
    ]
    result_vectors = [
        [encoder.embed(text) for text in _slot_strings(tool, "results")]
        for tool in tools
    ]

    adjacency: dict[tuple[int, int], set[str]] = {}
    count = len(tools)
    for i in range(count):
        for j in range(i + 1, count):
            kinds: set[str] = set()
            if any(_cosine(a, b) > tau for a in param_vectors[i] for b in param_vectors[j]):
                kinds.add("PP")
            if any(_cosine(a, b) > tau for a in param_vectors[i] for b in result_vectors[j]):
                kinds.add("PR")
            if any(_cosine(a, b) > tau for a in result_vectors[i] for b in param_vectors[j]):
                kinds.add("PR")
            if kinds:
                adjacency[(i, j)] = kinds
    return ToolGraph(tools=list(tools), adjacency=adjacency)


# ----------------------------------------------------------------------------
# Algorithm 1 — random-walk sampling (ToolFlow §3.1.2, verbatim + restart guard)
# ----------------------------------------------------------------------------
def graph_sample(
    graph: ToolGraph, n: int, *, restart: str = "fresh-seed",
    rng: random.Random | None = None, max_attempts_factor: int = 1000,
) -> list[int]:
    """Sample ``n`` tools via the ToolFlow Algorithm 1 random walk.

    Verbatim rule (ToolFlow §3.1.2, p.4)::

        V̂ ← {Uniform(V)}
        while |V̂| < n:
            v_j ← Uniform(N(v_i))     # over ALL neighbours of the current node
            if v_j ∉ V̂: add v_j to V̂

    The ``if v_j ∉ V̂`` guard is **load-bearing** — it is the ONLY thing keeping
    already-visited nodes out (an earlier draft wrongly sampled from *unvisited*
    neighbours and called the guard a no-op). Sampling over ALL neighbours (then
    guarding) is faithful; it gives a different visitation distribution than
    filtering to unvisited first.

    [UNRESOLVED — ToolFlow §3.1.2] — the paper specifies NO restart. Under the
    verbatim rule, a node whose entire neighbourhood is already in V̂ will
    **livelock** (re-picking visited nodes forever). ``restart`` handles that
    dead-end:

      - ``"fresh-seed"`` (default): on a dead-end, seed a fresh node from
        ``V \\ V̂`` and continue the walk from it (the partial subset is kept).
      - ``"uniform-fallback"``: same reseed from ``V \\ V̂`` (degenerate to
        ACEBench's "random for most cases").
      - ``"none"``: break on dead-end (the verbatim algorithm would livelock;
        we break to stay finite rather than spin).

    Returns the sampled node indices (size ``min(n, |V|)``).
    """
    rng = rng or random.Random()
    nodes = list(range(len(graph.tools)))
    n = max(0, min(n, len(nodes)))
    if n == 0:
        return []
    chosen: list[int] = [rng.choice(nodes)]
    attempts = 0
    attempts_cap = max(n * max_attempts_factor, max_attempts_factor)
    while len(chosen) < n and attempts < attempts_cap:
        attempts += 1
        current = chosen[-1]
        neighbourhood = graph.neighbours(current)
        unvisited_remaining = [v for v in nodes if v not in chosen]
        if not neighbourhood or all(v in chosen for v in neighbourhood):
            # Dead-end: no unvisited neighbour reachable from `current`.
            if restart in ("fresh-seed", "uniform-fallback") and unvisited_remaining:
                chosen.append(rng.choice(unvisited_remaining))
            else:  # "none" (or nowhere left to jump): stop, finite.
                break
            continue
        # Verbatim: pick uniformly over ALL neighbours, then guard membership.
        next_node = rng.choice(neighbourhood)
        if next_node not in chosen:
            chosen.append(next_node)
    return chosen


def topical_neighbours(graph: ToolGraph, names: Iterable[str]) -> set[str]:
    """Names of the tools adjacent to any tool in ``names``.

    Used by the Irrelevant builder (§B.2 line 350): after the correct API is
    removed, at least one SURVIVING candidate should still be topically adjacent
    to it. Figure 20 shows why — the question asks for restaurants in New York
    City and the survivors are ``Get_Weather_Report`` and
    ``GetTravelDestinationInfo``: same trip-planning neighbourhood, neither able
    to serve. A pool of obviously unrelated tools would make the item trivial.

    Adjacency here is the graph's own (P-P or P-R edge, ToolFlow §3.1.1 Eq. 2).
    """
    wanted = {n for n in names if n}
    index_of = {
        _function_block(tool).get("name"): i
        for i, tool in enumerate(graph.tools)
    }
    neighbours: set[str] = set()
    for name in wanted:
        node = index_of.get(name)
        if node is None:
            continue
        for other in graph.neighbours(node):
            other_name = _function_block(graph.tools[other]).get("name")
            if isinstance(other_name, str) and other_name not in wanted:
                neighbours.add(other_name)
    return neighbours


def classify_subset(graph: ToolGraph, subset: list[int]) -> str:
    """Discriminate a sampled subset (our construction; ToolFlow does not split).

    ACEBench §3.1.1 separates "similar APIs" from "multi-turn" instances but does
    not give the rule. We use the edge structure: if the induced subgraph on
    ``subset`` has at least one **P-R** edge (a parameter of one tool matches a
    return of another -> data can chain), the subset is a **multi-turn**
    candidate; a dense **P-P**-only cluster is a **similar-API** candidate.
    Returns ``"multi_turn"`` or ``"similar_apis"``.
    """
    subset_set = set(subset)
    for i in subset:
        for j in subset:
            if i < j and {i, j} <= subset_set and "PR" in graph.edge_types(i, j):
                return "multi_turn"
    return "similar_apis"
