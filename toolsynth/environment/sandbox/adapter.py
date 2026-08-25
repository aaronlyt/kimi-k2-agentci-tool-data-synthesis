"""SandboxEnvironment — the BaseEnvironment adapter over the ACEBench Sandbox.

Bridges the ACEBench three-component sandbox
(:class:`~toolsynth.environment.sandbox.base.Sandbox`, ported from
``2501.12851_ACEBench/src/sandbox/base.py``) into the unified
:class:`toolsynth.environment.base.BaseEnvironment` contract:

* :meth:`SandboxEnvironment.execute` dispatches through
  :meth:`Sandbox.invoke` (resolve → validate → precondition → handler →
  mutate Instance → log to the ExecutionMonitor) and returns the handler's
  result dict — or the ``{"error": ...}`` dict a failed call yields (the
  sandbox's documented guarantee: failures never raise out of ``invoke``).
* :meth:`SandboxEnvironment.tool_definitions` returns the sandbox's
  DeepSeek-tool list (the same ``tools`` payload the ACEBench agent loop
  passes to the chat-completions API).
* :meth:`SandboxEnvironment.render_observation` renders a result the same
  way the ACEBench agent loop formats tool responses into the
  ``role:"tool"`` content (``2501.12851_ACEBench/src/agent/loop.py``):
  ``json.dumps(result, ensure_ascii=False, default=str)``.
* :meth:`SandboxEnvironment.initialize` re-arms the wrapped sandbox for a
  fresh task by resetting the Instance attributes and the ExecutionMonitor
  to their construction-time state (the scenario registry builds a sandbox
  "fresh per dialogue"; the reset lets one wrapper serve repeated tasks).
"""

from __future__ import annotations

import copy
import json
from typing import Any, Optional

from toolsynth.environment.base import BaseEnvironment
from toolsynth.environment.sandbox.base import ExecutionMonitor, Sandbox


class SandboxEnvironment(BaseEnvironment):
    """A :class:`BaseEnvironment` wrapping one ACEBench :class:`Sandbox`."""

    def __init__(self, sandbox: Sandbox) -> None:
        self.sandbox = sandbox
        # Construction-time snapshot for initialize(): a deep copy because
        # the scenario's attribute values include mutable containers
        # (notifications/reminders lists, memos/alarms dicts) that a shallow
        # copy would alias back into the live instance.
        self._initial_attributes: dict[str, Any] = copy.deepcopy(
            sandbox.instance.attributes
        )

    def initialize(self, task: Any = None) -> dict[str, Any]:
        """Reset the wrapped sandbox to its construction-time state.

        Re-installs the initial attribute set on the
        :class:`~toolsynth.environment.sandbox.base.Instance` and clears the
        transition log + the
        :class:`~toolsynth.environment.sandbox.base.ExecutionMonitor`
        records, so one adapter can serve repeated per-task rollouts. The
        ``task`` argument is accepted (BaseEnvironment contract) but unused —
        the scenario, not the task, owns the sandbox's initial state.

        Returns the freshly-reset attribute snapshot (the EA-grading view).
        """
        self.sandbox.instance.attributes = copy.deepcopy(self._initial_attributes)
        self.sandbox.instance.transition_log = []
        self.sandbox.monitor = ExecutionMonitor()  # fresh, empty records
        return self.sandbox.instance.snapshot()

    def execute(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        """Dispatch one tool call through :meth:`Sandbox.invoke`.

        Returns the handler's result dict on success, or the
        ``{"error": <message>}`` dict on any failure (unknown interface,
        validation, precondition, handler error) — never raises.
        """
        return self.sandbox.invoke(tool_name, arguments)

    def tool_definitions(self) -> list[dict[str, Any]]:
        """The sandbox's DeepSeek tool-call definitions (one per interface)."""
        return self.sandbox.tool_definitions()

    def render_observation(self, result: Any) -> str:
        """Render an invoke() result as the ``tool``-message content.

        Replicates the ACEBench agent loop's tool-response formatting
        (``src/agent/loop.py``): ``json.dumps(result, ensure_ascii=False,
        default=str)`` so a non-JSON-native handler value is stringified for
        the model rather than crashing.
        """
        return json.dumps(result, ensure_ascii=False, default=str)


__all__ = ["SandboxEnvironment"]
