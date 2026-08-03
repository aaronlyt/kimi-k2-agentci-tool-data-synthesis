"""Alg-5 — ToolACE Adaptation + Evolution synthetic-tool synthesis.

Realises ``pipeline_reconstruction.md §1.2`` (lines 116–131) and the
plan §2 Alg-5 entry. The authoritative mechanism is ToolACE §2.1
Adaptation + Evolution (ancestor ``refs/ToolACE/paper.md`` lines 56–58):

    *Adaptation.* *"In the adaption step, we specify the domain and
    diversity level of each API. We sample a subtree and obtain unique
    functionalities from the API context tree for each individual API, so
    that different APIs possess distinct functionalities."*

    *Evolution.* *"An LLM is instructed to synthesize new APIs according
    to a sampled subtree of the API context tree and an API example. … We
    then apply a set of diversity indicators, e.g., adding new
    functionalities or parameters, including additional constraints,
    mutating parameter type, and updating returned results, to diversify
    the generated APIs. We maintain an API example buffer containing
    various API examples. Iteratively, we sample an example from the
    buffer, adapt it to the current subtree of functionalities, and
    generate the next generation of the APIs."*

The four diversity-indicator mutation operators are ToolACE §2.1
**verbatim** (lines 91–96 of the reconstruction doc). The buffer-based
``while len(repo) < targets`` loop is the doc's open-ended evolutionary
form (no fixed ``k_evol`` — ``pipeline_reconstruction.md §7`` row
"evolution mechanism"). ``targets_synth = 20000`` is the
``[paper, kimi-k2.md §3.1.1 line 262]`` floor ("over 20,000 synthetic
tools").

The rule-layer gate delegates to a callable passed in as ``rule_checker``
(the real :func:`k2_agentic.stage4.rule_layer.rule_layer` is wired by the
pipeline at runtime — Phase 4). A ``TYPE_CHECKING`` import gives the
type hint without a runtime cycle, matching the plan §5 phase-2 note.
"""

from __future__ import annotations

import random
from typing import Any, Callable, Optional, Sequence

from k2_agentic.llm_client import ToolSpecSynthesizer
from k2_agentic.schemas.tool_spec import ToolSpec
from k2_agentic.stage1.context_tree import ContextTree, Subtree, sample_subtree

# The four ToolACE §2.1 diversity-indicator mutation operators, verbatim
# (pipeline_reconstruction.md §1.2 lines 122–126). These are the strings
# the ToolSpecSynthesizer.mutate contract (llm_client.py) accepts.
ADD_FUNCTIONALITY_OR_PARAM = "ADD_FUNCTIONALITY_OR_PARAM"
ADD_CONSTRAINT = "ADD_CONSTRAINT"
MUTATE_PARAM_TYPE = "MUTATE_PARAM_TYPE"
UPDATE_RETURN = "UPDATE_RETURN"

# The canonical fixed 4-operator set (ToolACE §2.1 verbatim, plan §2
# line 238). Construction-time invariant: callers MUST pass exactly
# these four — the diversity indicators are part of the paper's
# specification, not a tunable.
DIVERSITY_INDICATORS: tuple[str, ...] = (
    ADD_FUNCTIONALITY_OR_PARAM,
    ADD_CONSTRAINT,
    MUTATE_PARAM_TYPE,
    UPDATE_RETURN,
)

# ``[paper, kimi-k2.md §3.1.1 line 262]`` ("over 20,000 synthetic tools").
TARGETS_SYNTH: int = 20000


def synthesize_tools(
    tree: ContextTree,
    example_buffer: list[ToolSpec],
    targets: int,
    synthesizer: ToolSpecSynthesizer,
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
       :meth:`ToolSpecSynthesizer.synthesize` emits a candidate spec.
    4. **Evolution step 2 — mutation.** Apply the four diversity
       indicators via :func:`apply_diversity_indicators`.
    5. **Rule-layer gate (ToolACE DLV, single-shot).** ``rule_checker``
       rejects executability/consistency failures (Alg-13 helper,
       injected to avoid the Phase-4 import cycle).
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
    # subtree-sampling distribution. Uniform-over-operators is a tagged
    # reconstruction-doc default, NOT a paper-stated value (§7); it is
    # injectable via rng and via the ops list).]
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
    synthesizer: ToolSpecSynthesizer,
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
    # synthesizer's contract (llm_client.py) treats ``example=None`` as
    # the seed signal — the synthesizer's prompt emits a spec from the
    # subtree's functionalities without an example to adapt.
    return synthesizer.synthesize(_subtree_to_dict(subtree), example=None)


def _subtree_to_dict(subtree: Subtree) -> dict[str, Any]:
    """Render a :class:`Subtree` as the dict the synthesizer prompt expects.

    Carries both the path (domain → functionality chain) and the nested
    functionality map so the synthesizer can name the domain and list the
    functionalities (ToolACE §2.1: *"the generated definitions of new
    APIs are required to be clear and thorough"*).
    """
    return {"path": list(subtree.path), "nodes": subtree.nodes}


def apply_diversity_indicators(
    spec: ToolSpec,
    ops: Sequence[str],
    synthesizer: ToolSpecSynthesizer,
    *,
    rng: Optional[random.Random] = None,
) -> ToolSpec:
    """Apply a non-empty subset of diversity indicators ``ops`` to ``spec``.

    ToolACE §2.1 Evolution (ancestor paper.md line 58; reconstruction
    doc §1.2 lines 122–126): the fixed four-operator set is applied as
    *mutation* on the synthesised spec. Each chosen op is one
    :meth:`ToolSpecSynthesizer.mutate` call (LLM-in-the-loop); the output
    is re-validated as :class:`ToolSpec` by the synthesizer's contract.

    Operator application (plan §2 line 263):
    * :data:`ADD_FUNCTIONALITY_OR_PARAM` — add a new parameter or extend
      ``returns``.
    * :data:`ADD_CONSTRAINT` — add a ``pattern`` / ``enum`` / ``required``.
    * :data:`MUTATE_PARAM_TYPE` — swap a parameter's JSON-schema type to
      a compatible-but-different one.
    * :data:`UPDATE_RETURN` — reshape the ``returns`` schema.

    The doc does not fix the per-operator application probability
    (``[UNRESOLVED — §7``); the reconstruction-doc default is
    uniform-over-operators — we apply a non-empty subset sampled
    uniformly from the power set of ``ops`` (minus the empty set).
    """
    sampler = rng if rng is not None else random.Random()
    unknown = [op for op in ops if op not in DIVERSITY_INDICATORS]
    if unknown:
        raise ValueError(
            f"apply_diversity_indicators: unknown ops {unknown}; "
            f"expected subset of {list(DIVERSITY_INDICATORS)} (ToolACE §2.1)."
        )
    chosen = _sample_non_empty_subset(list(ops), sampler)
    mutated = spec
    for op in chosen:
        # Each mutation is a fresh LLM call; the synthesizer re-validates
        # the output as a ToolSpec (llm_client.py contract).
        mutated = synthesizer.mutate(mutated, op)
    return mutated


def _sample_non_empty_subset(
    items: Sequence[str], sampler: random.Random
) -> list[str]:
    """Return a uniformly-sampled non-empty subset of ``items``.

    Implements the "apply a non-empty subset of ops" rule (plan §2 line
    263). The subset is non-empty by construction — the doc applies
    diversity indicators *to diversify*, so applying zero would be a
    no-op the doc does not name. Uniform over the ``2**n − 1`` non-empty
    subsets via per-item inclusion (re-sampled if empty) — simple and
    faithful to the ``[UNRESOLVED]`` uniform default (§7).
    """
    n = len(items)
    if n == 0:
        raise ValueError("_sample_non_empty_subset: items is empty")
    # Re-sample until non-empty (expected 2 draws; geometric(1/2)).
    while True:
        chosen = [item for item in items if sampler.random() < 0.5]
        if chosen:
            return chosen


__all__ = [
    "ADD_FUNCTIONALITY_OR_PARAM",
    "ADD_CONSTRAINT",
    "MUTATE_PARAM_TYPE",
    "UPDATE_RETURN",
    "DIVERSITY_INDICATORS",
    "TARGETS_SYNTH",
    "synthesize_tools",
    "apply_diversity_indicators",
]
