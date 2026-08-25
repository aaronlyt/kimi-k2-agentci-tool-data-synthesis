"""BaseEnvironment — the unified tool-execution boundary.

One abstract surface for the four historical executors:

* k2 ``stage3.world_model.WorldModelSimulator`` (stateful 6-step composite
  world model) and ``stage3.real_sandbox.RealSandbox`` (K8s, coding/SWE);
* ACEBench ``sandbox.base.Sandbox`` (3-component stateful sandbox + 4
  scenario implementations);
* AgentInstruct ``skills/tool_use.ApiOutputSimulator`` / ToolACE
  ``sdg/agents.ToolAgent`` (LLM-simulated static responses).

Contract: :meth:`initialize` prepares per-task state; :meth:`execute`
performs one tool call and returns an observation (any object;
:meth:`render_observation` turns it into the conversation text);
:meth:`tool_definitions` exposes the OpenAI tool schemas for the loop.
``as_tool_executor()`` bridges into
:class:`toolsynth.generation.tool_loop.ToolExecutor`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, Optional

from toolsynth.generation.tool_loop import ToolExecutor


class BaseEnvironment(ABC):
    """Abstract tool-execution environment."""

    @abstractmethod
    def execute(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        """Perform one tool call; return the observation object."""

    def initialize(self, task: Any = None) -> Any:
        """Prepare per-task state; returns the initial state (or None)."""
        return None

    def tool_definitions(self) -> Optional[list[dict[str, Any]]]:
        """OpenAI tool schemas for the conversation loop (None = free-form)."""
        return None

    def render_observation(self, result: Any) -> str:
        """Render an execute() result as the ``tool``-message content.

        Default: ``str(result)``. Stateful environments with structured
        observations (``Obs``-like with ``error``/``response`` fields)
        override to render ``"error=<err>: <response>"`` on error.
        """
        return str(result)

    def as_tool_executor(self) -> ToolExecutor:
        """Bridge this environment into the tool-loop executor callback."""

        def _execute(name: str, args: dict[str, Any]) -> str:
            return self.render_observation(self.execute(name, args))

        return _execute


class StaticResponseEnvironment(BaseEnvironment):
    """A stateless environment answering from a fixed ``name -> response`` map.

    Shared base for the LLM-simulated-response executors (AgentInstruct's
    ``ApiOutputSimulator``-style and ToolACE's ``ToolAgent``-style callers
    pre-compute or lazily compute responses); unknown tools raise
    ``KeyError`` so a hallucinated call fails loudly.
    """

    def __init__(self, responses: dict[str, Callable[[dict[str, Any]], str] | str]) -> None:
        self.responses = responses

    def execute(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        if tool_name not in self.responses:
            raise KeyError(f"unknown tool {tool_name!r}")
        value = self.responses[tool_name]
        return value(arguments) if callable(value) else value


__all__ = ["BaseEnvironment", "StaticResponseEnvironment"]
