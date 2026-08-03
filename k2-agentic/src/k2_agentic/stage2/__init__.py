"""Stage 2 — agent & rubric-based task generation.

Realises ``pipeline_reconstruction.md §2`` (K2's Stage 2): ToolLLM
I1/I2/I3 agent generation (Alg-8) and ToolACE self-guided-complication
task generation with rubric + hallucination filter (Alg-9). Together
these produce the ``(agent, task_list)`` pairs that Stage 3 rolls out
trajectories for.

Import convention (mirrors :mod:`k2_agentic.stage1`): each Alg
entry-point function shares its name with its owning submodule
(``generate_agents`` is both the module
``k2_agentic.stage2.generate_agents`` and the function it exports).
``from k2_agentic.stage2 import generate_agents`` returns the function
(the public entry point). To access a submodule object itself (e.g. to
monkey-patch a private helper in tests), use
``importlib.import_module("k2_agentic.stage2.generate_agents")`` or
``sys.modules["k2_agentic.stage2.generate_agents"]``.
"""

from k2_agentic.stage2.generate_agents import (
    DEFAULT_N_AGENTS,
    I2_MAX_TOOLS,
    I2_MIN_TOOLS,
    I3_MAX_APIS_PER_TOOL,
    I3_MAX_COLLECTIONS,
    I3_MIN_COLLECTIONS,
    SETTINGS,
    SETTING_I1,
    SETTING_I2,
    SETTING_I3,
    generate_agents,
    sample_tool_subset,
)
from k2_agentic.stage2.generate_tasks import (
    H_M,
    MAX_LOSS_BAND_ITERS,
    N_SEED_INSTRUCTIONS,
    generate_tasks,
    hallucinated_tools,
)

__all__ = [
    # Alg-8
    "SETTING_I1",
    "SETTING_I2",
    "SETTING_I3",
    "SETTINGS",
    "DEFAULT_N_AGENTS",
    "I2_MIN_TOOLS",
    "I2_MAX_TOOLS",
    "I3_MAX_APIS_PER_TOOL",
    "I3_MIN_COLLECTIONS",
    "I3_MAX_COLLECTIONS",
    "generate_agents",
    "sample_tool_subset",
    # Alg-9
    "N_SEED_INSTRUCTIONS",
    "MAX_LOSS_BAND_ITERS",
    "H_M",
    "generate_tasks",
    "hallucinated_tools",
]
