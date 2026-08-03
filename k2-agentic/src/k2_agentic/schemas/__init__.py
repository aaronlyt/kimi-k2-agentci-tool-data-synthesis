"""Validated data structures for the K2 agentic pipeline.

Every model here is a ``pydantic`` v2 ``BaseModel``. They are consumed by the
stage-1/2/3/4 algorithms (Alg-3 .. Alg-14) and bound to the abstract LLM
protocols in :mod:`k2_agentic.llm_client`.
"""

from k2_agentic.schemas.tool_spec import (
    FailureMode,
    Interface,
    ParamSpec,
    StateMutation,
    ToolSpec,
)
from k2_agentic.schemas.state import State
from k2_agentic.schemas.observation import Obs
from k2_agentic.schemas.rubric import (
    Checkpoint,
    ExpectedCall,
    Rubric,
    TargetState,
)
from k2_agentic.schemas.agent import Agent, Persona
from k2_agentic.schemas.trajectory import (
    Message,
    Task,
    ToolCall,
    Trajectory,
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
]
