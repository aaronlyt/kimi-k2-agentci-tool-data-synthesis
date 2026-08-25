"""Validated data structures for the K2 agentic pipeline.

Every model here is a ``pydantic`` v2 ``BaseModel``. They are consumed by the
stage-1/2/3/4 algorithms (Alg-3 .. Alg-14) and bound to the abstract LLM
protocols in :mod:`k2_agentic.llm_client`.
"""

from toolsynth.schemas.tool_spec import (
    FailureMode,
    Interface,
    ParamSpec,
    StateMutation,
    ToolSpec,
)
from toolsynth.schemas.state import State
from toolsynth.schemas.observation import Obs
from toolsynth.schemas.rubric import (
    Checkpoint,
    ExpectedCall,
    Rubric,
    TargetState,
)
from toolsynth.schemas.agent import Agent, Persona
from toolsynth.schemas.trajectory import (
    Message,
    Task,
    ToolCall,
    Trajectory,
)
from toolsynth.schemas.legacy_adapters import (
    acebench_apidef_to_toolspec,
    agentinstruct_apispec_to_toolspec,
    toolace_apidef_to_toolspec,
    toolspec_to_toolace_apidef,
)

__all__ = [
    "FailureMode",
    "Interface",
    "ParamSpec",
    "StateMutation",
    "ToolSpec",
    "State",
    "Obs",
    "Checkpoint",
    "ExpectedCall",
    "Rubric",
    "TargetState",
    "Agent",
    "Persona",
    "Message",
    "Task",
    "ToolCall",
    "Trajectory",
    "acebench_apidef_to_toolspec",
    "agentinstruct_apispec_to_toolspec",
    "toolace_apidef_to_toolspec",
    "toolspec_to_toolace_apidef",
]
