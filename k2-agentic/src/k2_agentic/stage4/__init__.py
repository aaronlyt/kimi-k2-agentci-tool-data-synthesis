"""Stage 4 — quality filtering (large-scale rejection sampling).

Realises ``pipeline_reconstruction.md §4`` (K2's Stage 4): kimi-k2.md
§3.1.1 (line 274/278) — *"An LLM-based judge evaluates each trajectory
against the task rubrics. Only trajectories that meet the success
criteria are retained … effectively implements large-scale rejection
sampling."* The acceptance test A is the ToolACE DLV rule layer +
decomposed model sub-queries scored by a ToolEval-style ≥4/8 vote, plus
the ACEBench EA/PA state-and-process gates (Alg-13).

Import convention (mirrors :mod:`k2_agentic.stage1`/`stage2`/`stage3`):
the Alg-13 entry-point function ``rejection_sample`` lives in its owning
submodule ``k2_agentic.stage4.rejection_sample`` and shares its name;
``from k2_agentic.stage4 import rejection_sample`` returns the function.
``rule_layer`` is the shared ToolACE-DLV rule checker consumed by both
Alg-5 (single-shot, via the ``rule_checker`` callable injected into
``synthesize_tools``) and Alg-13 (trajectory-level).

``rule_layer.py`` deliberately depends only on
:mod:`k2_agentic.schemas.tool_spec` + :mod:`k2_agentic.schemas.trajectory`
+ stdlib :mod:`re` — the minimal surface that keeps the
``synthesize_tools → rule_layer`` import acyclic (plan §5 Phase-4 note,
phase-implementer rule #4).
"""

from k2_agentic.stage4.rule_layer import (
    check_api_def_clarity,
    check_dialog_correctness,
    check_executability,
    check_sample_consistency,
    rule_layer,
)
from k2_agentic.stage4.rejection_sample import (
    N_VOTES,
    SUB_QUERIES,
    THRESHOLD,
    process_accuracy,
    rejection_sample,
    target_matches,
)

__all__ = [
    # Alg-13 rule layer (shared by Alg-5 and Alg-13)
    "rule_layer",
    "check_api_def_clarity",
    "check_executability",
    "check_dialog_correctness",
    "check_sample_consistency",
    # Alg-13 rejection sampling
    "N_VOTES",
    "THRESHOLD",
    "SUB_QUERIES",
    "rejection_sample",
    "process_accuracy",
    "target_matches",
]
