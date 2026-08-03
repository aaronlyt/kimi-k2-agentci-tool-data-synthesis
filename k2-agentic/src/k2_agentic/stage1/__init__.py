"""Stage 1 — tool spec generation.

Realises ``pipeline_reconstruction.md §1`` (K2's Stage 1): real-MCP
ingestion (Alg-3), ToolACE Speciation context-tree building (Alg-4),
ToolACE Adaptation+Evolution synthetic-tool synthesis (Alg-5), and
SelfInstruct-analog dedup + Fig-9 coverage filtering (Alg-6). Together
these produce the unified tool repository (``3000`` real MCP +
``20000`` synthetic) that Stages 2/3 sample agents and rollouts from.

Import convention: each Alg entry-point function shares its name with
its owning submodule (``ingest_real_mcp`` is both the module
``k2_agentic.stage1.ingest_real_mcp`` and the function it exports).
``from k2_agentic.stage1 import ingest_real_mcp`` returns the function
(the public entry point). To access a submodule object itself (e.g. to
monkey-patch a private helper in tests), use
``importlib.import_module("k2_agentic.stage1.ingest_real_mcp")`` or
``sys.modules["k2_agentic.stage1.ingest_real_mcp"]`` — the function
shadows the submodule on the package namespace by design, matching the
standard Python convention used across the ecosystem.
"""

from k2_agentic.stage1.ingest_real_mcp import (
    TARGETS_REAL,
    has_semantics,
    ingest_real_mcp,
    normalize_to_canonical,
    scrape_mcp_manifests,
    valid_schema,
)
from k2_agentic.stage1.context_tree import (
    ContextTree,
    Subtree,
    build_context_tree,
    sample_subtree,
)
from k2_agentic.stage1.synthesize_tools import (
    ADD_CONSTRAINT,
    ADD_FUNCTIONALITY_OR_PARAM,
    DIVERSITY_INDICATORS,
    MUTATE_PARAM_TYPE,
    TARGETS_SYNTH,
    UPDATE_RETURN,
    apply_diversity_indicators,
    synthesize_tools,
)
from k2_agentic.stage1.assemble_repository import (
    CoverageImbalanceError,
    CoverageReport,
    DEFAULT_N_CLUSTERS,
    DEDUP_SIMILARITY_THRESHOLD,
    EMBEDDING_MODEL_NAME,
    assemble_repository,
    tsne_coverage_check,
)

__all__ = [
    # Alg-3
    "TARGETS_REAL",
    "ingest_real_mcp",
    "scrape_mcp_manifests",
    "valid_schema",
    "has_semantics",
    "normalize_to_canonical",
    # Alg-4
    "ContextTree",
    "Subtree",
    "build_context_tree",
    "sample_subtree",
    # Alg-5
    "ADD_FUNCTIONALITY_OR_PARAM",
    "ADD_CONSTRAINT",
    "MUTATE_PARAM_TYPE",
    "UPDATE_RETURN",
    "DIVERSITY_INDICATORS",
    "TARGETS_SYNTH",
    "synthesize_tools",
    "apply_diversity_indicators",
    # Alg-6
    "CoverageImbalanceError",
    "CoverageReport",
    "DEDUP_SIMILARITY_THRESHOLD",
    "EMBEDDING_MODEL_NAME",
    "DEFAULT_N_CLUSTERS",
    "assemble_repository",
    "tsne_coverage_check",
]
