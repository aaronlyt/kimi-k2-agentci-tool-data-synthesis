"""TSS Step S1 -- Speciation: build the API context tree from raw documents.

Port of the legacy ``ToolACE/src/toolace/tss/speciation.py``. Realizes the
**Speciation** step of Alg-1 (paper.md Sec. 2.1 lines 52-54):
"we propose to create a hierarchical API context tree to guide the synthesis
process with possible API domains and functionalities ... we prompt an agent
powered by a frontier LLM to extract an API domain along with all possible
API functionalities or use cases from each document. Children nodes of the
context tree are recursively generated at each step, with each node denoting
a possible API functionality".

The driver iterates the supplied ``raw_docs`` (Sec. 2.1 line 54 names the
document genres -- technical manuals, API documentation, product
specifications, user guides, tutorials -- but the corpus itself is
caller-supplied per plan Alg-1 Method hyperparameters ``[UNRESOLVED]`` note).
For each document the speciation agent (the framework OpenAI-compatible
client, default model ``deepseek-v4-flash`` per addendum D1 line 26) returns
``{"domain", "functionalities"}``; the driver then recursively expands each
functionality node, stopping per the two termination caps in
:meth:`ContextTree.can_expand` (``MAX_TREE_DEPTH`` / ``MAX_CHILDREN_PER_NODE``,
``[INFERRED, §2.1 line 54]``) or when the agent proposes no new distinct
functionality.

UNIFICATION CHANGES vs the legacy module (behavior preserved):

* :class:`~toolsynth.generation.context_tree.ContextTree` comes from the core
  generation package (the canonical port); its constructor takes the depth /
  branching caps explicitly (method :mod:`..constants` values, identical to
  the historical module constants).
* LLM calls go through the framework :class:`~toolsynth.llm.BaseLLMClient`
  via the method's legacy-``generate`` shim (:func:`.._llm.complete`).

Ties to: ``§2 / Alg-1`` (Speciation step); the generation client that runs
the speciation agent.
"""

from __future__ import annotations

from toolsynth.generation.context_tree import ContextTree, Node
from toolsynth.llm.base import BaseLLMClient

from .._llm import complete
from ..constants import MAX_CHILDREN_PER_NODE, MAX_TREE_DEPTH, TSS_TEMPERATURE
from .prompts import (
    build_speciation_expansion_prompt,
    build_speciation_prompt,
    parse_domain_functionalities,
)

# Sampling budgets for the speciation agent. The speciation task is open-ended
# extraction where exhaustive coverage is the explicit goal ("all possible API
# functionalities or use cases", Sec. 2.1 line 54), so the budgets are sized to
# admit a thorough response without being so large the agent rambles.
# [INFERRED -- single-shot extraction budget, Sec. 2.1 line 54]
_SPECIATION_MAX_TOKENS = 1024
# Recursive expansion is bounded: per-node budgets are smaller because each
# call proposes only the sub-functionalities of ONE node.
# [INFERRED -- per-node expansion budget, Sec. 2.1 line 54]
_EXPANSION_MAX_TOKENS = 512


def _new_tree() -> ContextTree:
    """Build the Speciation tree with the historical depth/branching caps."""
    return ContextTree(
        root_name="domains",
        max_depth=MAX_TREE_DEPTH,
        max_children_per_node=MAX_CHILDREN_PER_NODE,
    )


def run_speciation(
    raw_docs: list[str],
    llm: BaseLLMClient,
    temperature: float = TSS_TEMPERATURE,
) -> ContextTree:
    """Execute TSS Step S1 -- build the :class:`ContextTree` from ``raw_docs``.

    For each document: ask the speciation agent for a domain + functionality
    list, insert the domain, then recursively expand each functionality node
    until the caps fire or the agent proposes no new functionality. The tree
    is returned frozen (Speciation runs once per pipeline run, Sec. 2.1
    line 52; Adaptation/Evolution then sample from it).
    """
    tree = _new_tree()
    for doc in raw_docs:
        domain_name, functionalities = _speciate_one_document(doc, llm, temperature)
        if domain_name is None:
            # No domain extracted from this document -- skip it; the next
            # document's speciation populates the tree independently.
            continue
        domain_node = tree.insert_domain(domain_name)
        for func in functionalities:
            _expand_functionality(tree, domain_node, domain_name, [func], llm, temperature)
    return tree


def _speciate_one_document(
    doc: str,
    llm: BaseLLMClient,
    temperature: float,
) -> tuple[str | None, list[str]]:
    """Run the speciation agent on one document and parse its JSON response."""
    prompt = build_speciation_prompt(doc)
    text = complete(
        llm,
        prompt,
        temperature=temperature,
        max_tokens=_SPECIATION_MAX_TOKENS,
    )
    domain, funcs = parse_domain_functionalities(text)
    if domain is None:
        return None, []
    # Dedupe functionalities within one document while preserving order
    # (Sec. 2.1 line 56 requires distinct functionalities).
    seen: set[str] = set()
    unique: list[str] = []
    for f in funcs:
        if f and f not in seen:
            seen.add(f)
            unique.append(f)
    return domain, unique


def _expand_functionality(
    tree: ContextTree,
    parent: Node,
    domain_name: str,
    parent_path: list[str],
    llm: BaseLLMClient,
    temperature: float,
) -> None:
    """Recursively expand one functionality node per Sec. 2.1 line 54.

    ``parent_path`` is the chain of node names from the FIRST functionality
    below ``domain_name`` down to the node being added now (i.e. the path
    inside the domain subtree, excluding the domain name itself -- the
    expansion prompt prepends the domain).
    """
    name = parent_path[-1]
    node = tree.add_functionality(parent, name)
    if node is None:
        # ``can_expand`` is False -- depth/branching cap fired; stop this branch.
        return
    if not tree.can_expand(node):
        return
    child_path = [n.name for n in _node_chain_excluding_domain(node)]
    text = complete(
        llm,
        build_speciation_expansion_prompt(domain_name, child_path),
        temperature=temperature,
        max_tokens=_EXPANSION_MAX_TOKENS,
    )
    _, children = parse_domain_functionalities(text)
    # Termination condition 1: no new distinct functionality proposed for this
    # node (Sec. 2.1 line 54 recursion stops when the agent has nothing new
    # to add).
    added_any = False
    for child_name in children:
        if not child_name or _has_child_named(node, child_name):
            continue
        _expand_functionality(tree, node, domain_name, [child_name], llm, temperature)
        added_any = True
    if not added_any:
        return


def _node_chain_excluding_domain(node: Node) -> list[Node]:
    """Return the chain from the first functionality below the domain down to ``node``.

    The expansion prompt's ``parent_path`` excludes the domain name (the domain
    is passed separately), so this stops at the domain node.
    """
    chain: list[Node] = []
    cur: Node | None = node
    while cur is not None and cur.depth >= 2:
        chain.append(cur)
        cur = cur.parent
    chain.reverse()
    return chain


def _has_child_named(node: Node, name: str) -> bool:
    """Whether ``node`` already has a direct child named ``name`` (dedupe)."""
    return any(child.name == name for child in node.children)


__all__ = ["run_speciation"]
