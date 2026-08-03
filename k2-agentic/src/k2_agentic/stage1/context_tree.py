"""Alg-4 — ToolACE Speciation context tree.

Realises ``pipeline_reconstruction.md §1.2`` (lines 99–114) and the plan
§2 Alg-4 entry. The authoritative mechanism is ToolACE §2.1 Speciation
(ancestor ``refs/ToolACE/paper.md`` lines 52–54):

    *"Starting with API-related raw documents from the pretraining data
    (e.g., technical manuals, API documentation, product specifications,
    user guides, and tutorials), we prompt an agent powered by a frontier
    LLM to extract an API domain along with all possible API
    functionalities or use cases from each document. Children nodes of
    the context tree are recursively generated at each step, with each
    node denoting a possible API functionality (e.g., get the weather
    forecast, get the stock price, send an email)."*

K2's own wording (``kimi-k2.md §3.1.1`` line 262) is the prose
equivalent: *"begin with key categories … then evolve multiple specific
application domains"*. The seeds are :data:`ROOT_CATEGORIES` (Alg-1);
docs expand them — a doc whose domain is not in the seeds is added as a
new top-level key (the doc's own note: "seeds anchor, docs expand",
``pipeline_reconstruction.md §1.2`` lines 112–113).

The tree is consumed by Alg-5 via :func:`sample_subtree` (ToolACE §2.1
Adaptation: *"some APIs may cover more nodes … some APIs may only
include a single node"*).
"""

from __future__ import annotations

import random
from typing import Any, Iterable, Mapping, NamedTuple

from k2_agentic.llm_client import ContextTreeExtractor
from k2_agentic.schemas.tool_spec import ROOT_CATEGORIES


# A ContextTree is a nested dict: every node is either a leaf (empty dict)
# or maps a child functionality name to its own subtree. The root maps
# top-level domain names to their subtrees. Leaf = empty dict; a
# non-leaf node's children are themselves functionality names per
# ToolACE §2.1 (each node denotes one possible API functionality).
ContextTree = dict[str, "dict[str, Any]"]


class Subtree(NamedTuple):
    """A sampled slice of a :data:`ContextTree` (Alg-5 ADAPTATION context).

    Carries the path from the root (so the synthesizer prompt can name
    the domain and the chain of functionalities) and the nested
    functionality map rooted at the chosen node. Implements ToolACE §2.1
    Adaptation verbatim: *"we sample a subtree and obtain unique
    functionalities from the API context tree for each individual API, so
    that different APIs possess distinct functionalities"* (ancestor
    paper.md line 56).
    """

    path: tuple[str, ...]
    nodes: dict[str, Any]


def build_context_tree(
    api_related_docs: Iterable[str],
    llm_agent: ContextTreeExtractor,
) -> ContextTree:
    """Return the hierarchical API context tree (ToolACE §2.1 Speciation).

    Procedure (``pipeline_reconstruction.md §1.2`` lines 105–114):

    1. Seed the root with :data:`ROOT_CATEGORIES` (K2's three named
       domains) — empty buckets that anchor the tree.
    2. For each API-related document, prompt the LLM agent for one
       ``(domain, [functionalities])`` tuple (ToolACE §2.1: one extraction
       per doc).
    3. Reconcile: if the domain is a seed, its functionalities hang under
       the seed; if not, the domain becomes a new top-level key (the
       doc's "seeds anchor, docs expand" note, lines 112–113).
    4. For each functionality, recursively expand children depth-first
       until the agent returns an empty list (ToolACE §2.1 Speciation
       termination — no fixed ``k_evol``, per plan §2 line 224).

    The tree is a serialisable nested dict consumed by Alg-5's
    :func:`sample_subtree`.
    """
    tree: ContextTree = {root: {} for root in ROOT_CATEGORIES}
    for doc in api_related_docs:
        domain, functionalities = llm_agent.extract_domain_and_funcs(doc)
        # Reconcile seed-vs-extracted: docs expand the seeds, but a doc
        # whose domain is genuinely new opens a new top-level key
        # (pipeline_reconstruction.md §1.2 lines 112–113).
        bucket = tree.setdefault(domain, {})
        for functionality in functionalities:
            # Only expand new functionalities — an existing node has
            # already been (or is being) expanded; ToolACE generates
            # children recursively "at each step" but the tree itself
            # keys on unique functionality names.
            if functionality not in bucket:
                bucket[functionality] = _recursively_expand(
                    functionality, doc, llm_agent
                )
    return tree


def _recursively_expand(
    node: str,
    document: str,
    llm_agent: ContextTreeExtractor,
) -> dict[str, Any]:
    """Depth-first recursive expansion of ``node``'s children.

    ToolACE §2.1 Speciation: *"Children nodes of the context tree are
    recursively generated at each step, with each node denoting a
    possible API functionality."* The recursion terminates when the agent
    returns an empty list (``ContextTreeExtractor.expand_children``'s
    contract). No fixed depth cap — the doc resolves the "evolution
    mechanism" gap to ToolACE's termination-signal recursion
    (``pipeline_reconstruction.md §7`` row "evolution mechanism").
    """
    children_map: dict[str, Any] = {}
    for child in llm_agent.expand_children(node, document):
        if child not in children_map:
            children_map[child] = _recursively_expand(child, document, llm_agent)
    return children_map


def sample_subtree(
    tree: ContextTree,
    *,
    rng: random.Random | None = None,
) -> Subtree:
    """Return one :class:`Subtree` sampled from ``tree`` (Alg-5 ADAPTATION).

    ToolACE §2.1 Adaptation (ancestor paper.md line 56): *"some APIs may
    cover more nodes, thereby acquiring more domain-specific and detailed
    capabilities. Whereas some APIs may only include a single node from
    the context tree, focusing on an easy, straightforward purpose."*

    We implement this diversity by (1) picking a uniformly-random root
    domain (``[UNRESOLVED — pipeline_reconstruction.md §7``: the doc does
    not fix the subtree-sampling distribution; uniform-over-subtrees is a
    tagged reconstruction-doc default, NOT a paper-stated value), then
    (2) descending a uniformly-random number of levels (0 to the local
    max depth) — depth 0 returns the leaf marker, which means a single
    functionality; deeper descent returns a multi-node subtree. The
    distribution is injectable via ``rng`` for reproducible runs.
    """
    sampler = rng if rng is not None else random.Random()
    roots = list(tree.keys())
    if not roots:
        raise ValueError("sample_subtree: empty context tree")
    root = sampler.choice(roots)
    path: list[str] = [root]
    current: Mapping[str, Any] = tree[root]
    # Walk down a random-but-bounded number of levels. Each step picks a
    # child uniformly at random; stop at the first empty-or-leaf child
    # OR when a fair coin says "stop here" (the source of the single-node
    # vs multi-node diversity ToolACE names).
    while current:
        # 50/50 stop here vs descend — uniform geometric-ish descent that
        # gives non-trivial mass to every depth (plan advisory #3: tagged
        # reconstruction-doc default; injectable via rng).
        if sampler.random() < 0.5:
            break
        child_name = sampler.choice(list(current.keys()))
        path.append(child_name)
        current = current[child_name]
    # ``nodes`` is the dict rooted at the chosen node (empty for a leaf).
    nodes = dict(current)
    return Subtree(path=tuple(path), nodes=nodes)


__all__ = [
    "ContextTree",
    "Subtree",
    "build_context_tree",
    "sample_subtree",
]
