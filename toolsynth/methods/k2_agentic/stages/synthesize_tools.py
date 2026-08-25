"""Alg-4 + Alg-5 — context-tree Speciation and synthetic-tool Evolution.

The historical ``k2-agentic/src/k2_agentic/stage1/synthesize_tools.py`` /
``stage1/context_tree.py`` ported with two RETIRES onto core:

* the nested-dict :class:`ContextTree` / ``sample_subtree`` RETIRE onto
  :class:`toolsynth.generation.ContextTree` (the canonical ToolACE
  Alg-1 tree). :func:`build_context_tree` keeps the k2 Speciation
  procedure — seed the root with :data:`ROOT_CATEGORIES` ("seeds anchor,
  docs expand"), extract ``(domain, [functionalities])`` per document,
  recursively expand children until the agent returns ``[]`` — but stores
  the nodes in the core tree (its ``max_depth`` / ``max_children_per_node``
  caps, historically ToolACE ``MAX_TREE_DEPTH=4`` /
  ``MAX_CHILDREN_PER_NODE=16``, are the recursion's termination bound);
  the core ``sample_subtree`` (uniform-over-nodes root sampling) replaces
  the k2 50/50-descent sampler — ``[UNRESOLVED — §7`` subtree-sampling
  distribution; both are tagged reconstruction defaults, the core one is
  the canonical ToolACE reading].
* the diversity-indicator selector (the historical local
  ``_sample_non_empty_subset``, per-item 50% inclusion) RETIRES onto
  :func:`toolsynth.generation.select_diversity_indicators` (uniform
  non-empty subset). The METHOD's four operator strings — the ToolACE
  §2.1 reconstruction vocabulary the ``mutate`` prompt names verbatim —
  are passed through its ``indicators`` parameter, so both the prompt
  text and the operator set are unchanged.

The rule-layer gate delegates to a ``rule_checker`` callable wired by the
pipeline to :func:`.rule_bridge.rule_layer` (the core ToolACE-DLV rules
behind the dual-arity bridge).
"""

from __future__ import annotations

import random
from typing import Any, Callable, Optional, Sequence

from toolsynth.generation import ContextTree, Node, select_diversity_indicators
from toolsynth.generation.context_tree import Subtree
from toolsynth.schemas.tool_spec import ROOT_CATEGORIES, ToolSpec

#: The synthesizer protocol object (duck-typed): ``synthesize(subtree,
#: example)`` / ``mutate(spec, op)`` / ``complete(spec_partial)`` (the
#: historical ``ToolSpecSynthesizer`` protocol; concrete binding is the
#: method's ``DeepSeekToolSpecSynthesizer``).
AnyToolSpecSynthesizer = Any

#: The extractor protocol object (duck-typed): ``extract_domain_and_funcs
#: (document)`` / ``expand_children(node, document)`` (the historical
#: ``ContextTreeExtractor`` protocol).
AnyContextTreeExtractor = Any

# The four ToolACE §2.1 diversity-indicator mutation operators, verbatim
# (pipeline_reconstruction.md §1.2 lines 122–126). These are the strings
# the ToolSpecSynthesizer.mutate contract accepts and the mutate prompt
# names; they are passed to the core selector as the indicator vocabulary.
ADD_FUNCTIONALITY_OR_PARAM = "ADD_FUNCTIONALITY_OR_PARAM"
ADD_CONSTRAINT = "ADD_CONSTRAINT"
MUTATE_PARAM_TYPE = "MUTATE_PARAM_TYPE"
UPDATE_RETURN = "UPDATE_RETURN"

# The canonical fixed 4-operator set (ToolACE §2.1 verbatim, plan §2
# line 238). Construction-time invariant: the diversity indicators are
# part of the paper's specification, not a tunable.
DIVERSITY_INDICATORS: tuple[str, ...] = (
    ADD_FUNCTIONALITY_OR_PARAM,
    ADD_CONSTRAINT,
    MUTATE_PARAM_TYPE,
    UPDATE_RETURN,
)

# ``[paper, kimi-k2.md §3.1.1 line 262]`` ("over 20,000 synthetic tools").
TARGETS_SYNTH: int = 20000

# ToolACE historical tree caps (``ToolACE/src/toolace/config.py``:
# ``MAX_TREE_DEPTH=4`` / ``MAX_CHILDREN_PER_NODE=16``) — the core
# ContextTree's constructor parameters. The k2 tree terminated purely on
# the LLM's empty-children signal; these caps are the safety bound.
DEFAULT_MAX_TREE_DEPTH: int = 4
DEFAULT_MAX_CHILDREN_PER_NODE: int = 16


# =====================================================================
# Alg-4 — build_context_tree (onto the core ContextTree)
# =====================================================================


def build_context_tree(
    api_related_docs: Sequence[str],
    llm_agent: AnyContextTreeExtractor,
    *,
    max_depth: int = DEFAULT_MAX_TREE_DEPTH,
    max_children_per_node: int = DEFAULT_MAX_CHILDREN_PER_NODE,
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
       termination) or the core tree's caps forbid expansion.
    """
    tree = ContextTree(max_depth=max_depth, max_children_per_node=max_children_per_node)
    for root in ROOT_CATEGORIES:
        tree.insert_domain(root)
    for doc in api_related_docs:
        domain, functionalities = llm_agent.extract_domain_and_funcs(doc)
        # Reconcile seed-vs-extracted: docs expand the seeds, but a doc
        # whose domain is genuinely new opens a new top-level key.
        bucket = tree.insert_domain(domain)
        for functionality in functionalities:
            # Only expand new functionalities — an existing node has
            # already been (or is being) expanded; the tree keys on
            # unique functionality names.
            if functionality not in {c.name for c in bucket.children}:
                _recursively_expand(tree, bucket, functionality, doc, llm_agent)
    return tree


def _recursively_expand(
    tree: ContextTree,
    parent: Node,
    node: str,
    document: str,
    llm_agent: AnyContextTreeExtractor,
) -> None:
    """Depth-first recursive expansion of ``node``'s children.

    ToolACE §2.1 Speciation: *"Children nodes of the context tree are
    recursively generated at each step, with each node denoting a
    possible API functionality."* The recursion terminates when the agent
    returns an empty list (the extractor contract) or when the core
    tree's ``can_expand`` caps forbid another child.
    """
    children = llm_agent.expand_children(node, document)
    if not children:
        return  # leaf — ToolACE §2.1 termination signal
    existing = {c.name for c in parent.children}
    for child in children:
        if child in existing:
            continue
        added = tree.add_functionality(parent, child)
        if added is None:
            continue  # caps forbid expansion
        _recursively_expand(tree, added, child, document, llm_agent)


def sample_subtree(tree: ContextTree, *, rng: Optional[random.Random] = None) -> Subtree:
    """Sample one :class:`Subtree` via the core selector (Alg-5 ADAPTATION).

    ``[INFERRED, ToolACE §2.1 line 56]`` — uniform-over-nodes root
    sampling yields both single-node and multi-node subtrees. Replaces the
    historical k2 50/50-descent sampler (a tagged reconstruction default,
    superseded by the canonical core selector).
    """
    sampler = rng if rng is not None else random.Random()
    return tree.sample_subtree(sampler)


def _subtree_to_dict(subtree: Subtree) -> dict[str, Any]:
    """Render a core :class:`Subtree` as the dict the synthesizer prompt expects.

    Carries both the path (domain → functionality chain, relative to the
    synthetic root — the historical prompt shape) and the nested
    functionality map so the synthesizer can name the domain and list the
    functionalities (ToolACE §2.1: *"the generated definitions of new APIs
    are required to be clear and thorough"*).
    """
    node = subtree.root
    chain: list[Node] = []
    cursor: Optional[Node] = node
    while cursor is not None:
        chain.append(cursor)
        cursor = cursor.parent
    chain.reverse()  # [root, ..., node]
    # Drop the synthetic root ("domains") from the path; a domain-level
    # sample keeps [domain], deeper samples keep the functionality chain.
    path = [n.name for n in chain[1:]] or [chain[0].name]
    return {"path": path, "nodes": _nodes_to_nested(node)}


def _nodes_to_nested(node: Node) -> dict[str, Any]:
    """Render ``node``'s descendants as the historical nested functionality map."""
    return {child.name: _nodes_to_nested(child) for child in node.children}


# =====================================================================
# Alg-5 — synthesize_tools (buffer-based Evolution loop)
# =====================================================================


def synthesize_tools(
    tree: ContextTree,
    example_buffer: list[ToolSpec],
    targets: int,
    synthesizer: AnyToolSpecSynthesizer,
    rule_checker: Callable[[ToolSpec], bool],
    *,
    rng: Optional[random.Random] = None,
) -> list[ToolSpec]:
    """Return ``targets`` synthetic :class:`ToolSpec` objects (Alg-5).

    Implements the buffer-based Evolution loop (ToolACE §2.1;
    ``pipeline_reconstruction.md §1.2`` lines 116–131). Each iteration:

    1. **Adaptation** — :func:`sample_subtree` (Alg-4) → unique
       functionalities for this candidate.
    2. **Population draw** — sample one example from ``example_buffer``
       if non-empty, else synthesise a seed example from the subtree
       alone (bootstrap, plan §2 line 265).
    3. **Evolution step 1 — synthesis.**
       ``synthesizer.synthesize`` emits a candidate spec.
    4. **Evolution step 2 — mutation.** Apply the four diversity
       indicators via :func:`apply_diversity_indicators`.
    5. **Rule-layer gate (ToolACE DLV, single-shot).** ``rule_checker``
       rejects executability/consistency failures (Alg-13 helper,
       injected to avoid the stage-import cycle).
    6. **Buffer write-back.** Accepted spec → ``repo`` AND
       ``example_buffer`` (ToolACE §2.1 verbatim: "iteratively, we sample
       an example from the buffer … and generate the next generation").

    Boundary conditions (plan §2 lines 265): a rejected spec does NOT
    enter ``example_buffer`` (only accepted specs feed the population).
    """
    sampler = rng if rng is not None else random.Random()
    repo: list[ToolSpec] = []
    # [UNRESOLVED — pipeline_reconstruction.md §7 row "evolution mechanism":
    # the doc resolves the mechanism (buffer loop, no fixed k_evol) but
    # does not fix the per-operator application probability or the
    # subtree-sampling distribution. The core selector's uniform
    # non-empty-subset choice is the canonical ToolACE default.]
    while len(repo) < targets:
        subtree = sample_subtree(tree, rng=sampler)
        example = _draw_example(example_buffer, subtree, synthesizer, sampler)
        spec = synthesizer.synthesize(
            _subtree_to_dict(subtree), example=example
        )
        spec = apply_diversity_indicators(spec, DIVERSITY_INDICATORS,
                                          synthesizer=synthesizer,
                                          rng=sampler)
        # ToolACE DLV rule layer (Alg-13 helper, single-shot form).
        if not rule_checker(spec):
            continue  # rejected: not appended to repo nor example_buffer
        repo.append(spec)
        example_buffer.append(spec)  # feed the evolutionary population
    return repo


def _draw_example(
    example_buffer: Sequence[ToolSpec],
    subtree: Subtree,
    synthesizer: AnyToolSpecSynthesizer,
    sampler: random.Random,
) -> Optional[ToolSpec]:
    """Return one example for the Evolution step (population draw or seed).

    ToolACE §2.1 Evolution: *"Iteratively, we sample an example from the
    buffer, adapt it to the current subtree …"*. On iteration 0 the
    buffer is empty — the plan's boundary condition (§2 line 265) says
    ``seed_example(subtree)`` synthesises a spec from the subtree alone
    (bootstrap).
    """
    if example_buffer:
        return sampler.choice(list(example_buffer))
    # Bootstrap: synthesise a seed from the subtree alone. The ToolSpec
    # synthesizer's contract treats ``example=None`` as the seed signal —
    # the synthesizer's prompt emits a spec from the subtree's
    # functionalities without an example to adapt.
    return synthesizer.synthesize(_subtree_to_dict(subtree), example=None)


def apply_diversity_indicators(
    spec: ToolSpec,
    ops: Sequence[str],
    synthesizer: AnyToolSpecSynthesizer,
    *,
    rng: Optional[random.Random] = None,
) -> ToolSpec:
    """Apply a non-empty subset of diversity indicators ``ops`` to ``spec``.

    ToolACE §2.1 Evolution (ancestor paper.md line 58; reconstruction
    doc §1.2 lines 122–126): the fixed four-operator set is applied as
    *mutation* on the synthesised spec. Each chosen op is one
    ``synthesizer.mutate`` call (LLM-in-the-loop); the output is
    re-validated as :class:`ToolSpec` by the synthesizer's contract.

    Operator application (plan §2 line 263):
    * :data:`ADD_FUNCTIONALITY_OR_PARAM` — add a new parameter or extend
      ``returns``.
    * :data:`ADD_CONSTRAINT` — add a ``pattern`` / ``enum`` / ``required``.
    * :data:`MUTATE_PARAM_TYPE` — swap a parameter's JSON-schema type to
      a compatible-but-different one.
    * :data:`UPDATE_RETURN` — reshape the ``returns`` schema.

    The doc does not fix the per-operator application probability
    (``[UNRESOLVED — §7``); the RETIRED selector is the core
    :func:`toolsynth.generation.select_diversity_indicators` — a uniform
    non-empty subset of ``ops`` via the historical per-item-50% inclusion
    sampler (k2 semantics, preserved as the core ``"per-item"`` strategy —
    a documented divergence from ToolACE's uniform-subset default over the
    same ancestor mechanism).
    """
    sampler = rng if rng is not None else random.Random()
    unknown = [op for op in ops if op not in DIVERSITY_INDICATORS]
    if unknown:
        raise ValueError(
            f"apply_diversity_indicators: unknown ops {unknown}; "
            f"expected subset of {list(DIVERSITY_INDICATORS)} (ToolACE §2.1)."
        )
    chosen = select_diversity_indicators(
        sampler, indicators=list(ops), strategy="per-item"
    )
    mutated = spec
    for op in chosen:
        # Each mutation is a fresh LLM call; the synthesizer re-validates
        # the output as a ToolSpec.
        mutated = synthesizer.mutate(mutated, op)
    return mutated


__all__ = [
    "ADD_FUNCTIONALITY_OR_PARAM",
    "ADD_CONSTRAINT",
    "MUTATE_PARAM_TYPE",
    "UPDATE_RETURN",
    "DIVERSITY_INDICATORS",
    "TARGETS_SYNTH",
    "DEFAULT_MAX_TREE_DEPTH",
    "DEFAULT_MAX_CHILDREN_PER_NODE",
    "build_context_tree",
    "sample_subtree",
    "synthesize_tools",
    "apply_diversity_indicators",
]
