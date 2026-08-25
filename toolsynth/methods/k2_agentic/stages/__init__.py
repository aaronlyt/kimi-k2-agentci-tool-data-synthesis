"""The four algorithmic stages of the K2 agentic pipeline (Alg-3..Alg-13).

Import convention (mirrors the historical ``k2_agentic.stageN`` packages):
each Alg entry-point function shares its name with its owning submodule
(``ingest_real_mcp`` is both the module ``...stages.ingest_real_mcp`` and
the function it exports). To access a submodule object itself, use
``importlib.import_module`` or ``sys.modules`` — the function shadows the
submodule on the package namespace by design.

What RETIRED onto core vs what ports method-local:

* ``stage1/context_tree.py`` (the nested-dict tree + sampler) → core
  :class:`toolsynth.generation.ContextTree` + ``sample_subtree`` (the
  build procedure stays in ``synthesize_tools.build_context_tree``).
* ``stage3/outcome_dist.py`` / ``world_model.py`` / ``real_sandbox.py`` →
  ``toolsynth.environment`` (verbatim ports).
* ``stage3/rollout.py``'s two-level loop → core
  ``toolsynth.generation.run_agentic_conversation`` (the Trajectory
  assembly wrapper stays in ``rollout.generate_trajectory``).
* ``stage4/rule_layer.py`` → core ``toolsynth.verification.rules`` behind
  ``rule_bridge``.

The Alg-6 module keeps ``numpy`` / ``scikit-learn`` imports inside its
functions (the repo-wide lazy-heavy-dependency convention), so importing
this package — and hence ``toolsynth.methods`` — stays side-effect-free
without the embedding extras installed.
"""

from .ingest_real_mcp import (
    TARGETS_REAL,
    has_semantics,
    ingest_real_mcp,
    normalize_to_canonical,
    scrape_mcp_manifests,
    valid_schema,
)
from .synthesize_tools import (
    ADD_CONSTRAINT,
    ADD_FUNCTIONALITY_OR_PARAM,
    DEFAULT_MAX_CHILDREN_PER_NODE,
    DEFAULT_MAX_TREE_DEPTH,
    DIVERSITY_INDICATORS,
    MUTATE_PARAM_TYPE,
    TARGETS_SYNTH,
    UPDATE_RETURN,
    apply_diversity_indicators,
    build_context_tree,
    sample_subtree,
    synthesize_tools,
)
from .assemble_repository import (
    CoverageImbalanceError,
    CoverageReport,
    DEFAULT_N_CLUSTERS,
    DEDUP_SIMILARITY_THRESHOLD,
    EMBEDDING_MODEL_NAME,
    assemble_repository,
    tsne_coverage_check,
)
from .generate_agents import (
    SETTING_I1,
    SETTING_I2,
    SETTING_I3,
    SETTINGS,
    generate_agents,
    sample_tool_subset,
)
from .generate_tasks import (
    H_M,
    generate_tasks,
    hallucinated_tools,
)
from .user_simulator import (
    FINISH_CONVERSATION_TOKEN,
    is_finish_conversation,
    persona_prompt,
    sample_persona,
    user_simulator,
)
from .rollout import Environment, generate_trajectory
from .rule_bridge import rule_layer, trajectory_to_rule_sample
from .rejection_sample import (
    N_VOTES,
    SUB_QUERIES,
    THRESHOLD,
    process_accuracy,
    rejection_sample,
    rejection_sample_with_reason,
    target_matches,
)

__all__ = [
    # Alg-3
    "TARGETS_REAL",
    "ingest_real_mcp",
    "scrape_mcp_manifests",
    "valid_schema",
    "has_semantics",
    "normalize_to_canonical",
    # Alg-4 / Alg-5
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
    # Alg-6 (lazy — numpy/scikit-learn)
    "CoverageImbalanceError",
    "CoverageReport",
    "DEDUP_SIMILARITY_THRESHOLD",
    "EMBEDDING_MODEL_NAME",
    "DEFAULT_N_CLUSTERS",
    "assemble_repository",
    "tsne_coverage_check",
    # Alg-8 / Alg-9
    "SETTING_I1",
    "SETTING_I2",
    "SETTING_I3",
    "SETTINGS",
    "generate_agents",
    "sample_tool_subset",
    "H_M",
    "generate_tasks",
    "hallucinated_tools",
    # Alg-10
    "FINISH_CONVERSATION_TOKEN",
    "user_simulator",
    "sample_persona",
    "persona_prompt",
    "is_finish_conversation",
    # Alg-12
    "Environment",
    "generate_trajectory",
    # Alg-13 (rule bridge + rejection sampling)
    "rule_layer",
    "trajectory_to_rule_sample",
    "N_VOTES",
    "THRESHOLD",
    "SUB_QUERIES",
    "rejection_sample",
    "rejection_sample_with_reason",
    "process_accuracy",
    "target_matches",
]
