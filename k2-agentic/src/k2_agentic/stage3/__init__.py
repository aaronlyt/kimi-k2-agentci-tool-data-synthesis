"""Stage 3 — multi-turn trajectory generation.

Realises ``pipeline_reconstruction.md §3`` (K2's Stage 3): the
ZeroSearch-annealed outcome distribution (Alg-7), the ACEBench-style user
simulator (Alg-10), the 6-step world-model simulator composite (Alg-11),
the hybrid real-sandbox routing for coding/SWE (Alg-12), and the rollout
loop that ties them together (Alg-12). Together these produce the raw
trajectories that Stage 4 (Alg-13) judges for the SFT corpus.

Import convention (mirrors :mod:`k2_agentic.stage1`): each Alg
entry-point function/class shares its name with its owning submodule
(``outcome_dist`` is both the module
``k2_agentic.stage3.outcome_dist`` and the function it exports;
``WorldModelSimulator`` is both the class and the module name). ``from
k2_agentic.stage3 import outcome_dist`` returns the function. To access
a submodule object itself, use ``importlib.import_module(...)`` or
``sys.modules[...]``.
"""

from k2_agentic.stage3.outcome_dist import (
    B,
    EDGE_SHARE,
    EDGE_TAG,
    M,
    PARTIAL_SHARE,
    PARTIAL_TAG,
    P_SUCC_E,
    P_SUCC_S,
    SUCCESS_TAG,
    outcome_dist,
    sample_outcome,
)
from k2_agentic.stage3.user_simulator import (
    ACEBENCH_PERSONA_RULES,
    FINISH_CONVERSATION_TOKEN,
    PERSONA_COMMUNICATION_STYLES,
    PERSONA_EXPERTISE_LEVELS,
    PERSONA_PREFERENCE_SETS,
    is_finish_conversation,
    persona_prompt,
    sample_persona,
    user_simulator,
)
from k2_agentic.stage3.world_model import (
    API_RESPONSE_SCHEMA,
    API_SERVER_PROMPT,
    CACHE_FEW_SHOT_K,
    TEMPERATURE_FAILURE,
    TEMPERATURE_SUCCESS,
    WorldModelSimulator,
    apply_effect,
    few_shot,
    hash_args,
    outcome_directive,
    signature,
    summarize,
)
from k2_agentic.stage3.real_sandbox import (
    DEFAULT_MAX_CONCURRENT,
    K8sSandbox,
    K8sSandboxLike,
    RealSandbox,
    RoutingError,
    SandboxResult,
    execute_real,
)
from k2_agentic.stage3.rollout import (
    Environment,
    generate_trajectory,
)

__all__ = [
    # Alg-7
    "SUCCESS_TAG",
    "PARTIAL_TAG",
    "EDGE_TAG",
    "B",
    "M",
    "P_SUCC_S",
    "P_SUCC_E",
    "PARTIAL_SHARE",
    "EDGE_SHARE",
    "outcome_dist",
    "sample_outcome",
    # Alg-10
    "PERSONA_COMMUNICATION_STYLES",
    "PERSONA_EXPERTISE_LEVELS",
    "PERSONA_PREFERENCE_SETS",
    "ACEBENCH_PERSONA_RULES",
    "FINISH_CONVERSATION_TOKEN",
    "user_simulator",
    "sample_persona",
    "persona_prompt",
    "is_finish_conversation",
    # Alg-11
    "CACHE_FEW_SHOT_K",
    "TEMPERATURE_SUCCESS",
    "TEMPERATURE_FAILURE",
    "API_SERVER_PROMPT",
    "API_RESPONSE_SCHEMA",
    "WorldModelSimulator",
    "apply_effect",
    "few_shot",
    "summarize",
    "outcome_directive",
    "hash_args",
    "signature",
    # Alg-12 (real_sandbox + rollout)
    "DEFAULT_MAX_CONCURRENT",
    "RoutingError",
    "K8sSandboxLike",
    "SandboxResult",
    "K8sSandbox",
    "RealSandbox",
    "execute_real",
    "Environment",
    "generate_trajectory",
]
