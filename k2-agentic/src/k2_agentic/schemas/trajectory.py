"""Trajectory, Task, ToolCall, Message — Stage-3 rollout output structures.

Realizes the ``Trajectory`` / ``Task`` half of **Alg-2** (``plan.md §2``),
grounded in:

* ``pipeline_reconstruction.md §3.4`` (lines 348–362): the rollout loop
  produces ``Trajectory(messages, final_state, task)`` and threads
  ``ToolCall`` through ``env.execute``.
* ToolLLM §2.3 (the action/observation turn structure): each turn is a
  ``Message`` with a role, content, and (for assistant turns) optional
  ``tool_calls``; tool messages carry the :class:`~k2_agentic.schemas.observation.Obs`.
* kimi-k2.md §3.1.1 (line 276): the hybrid real-sandbox routing predicate
  ``domain ∈ {coding, SWE}`` (``SANDBOX_DOMAINS``); tasks in those domains
  carry a ``tests`` payload used by ``execute_real`` (Alg-12).

``Task`` carries the :class:`~k2_agentic.schemas.rubric.Rubric` plus the
``init_vars`` / ``init_instances`` that seed ``State`` (Alg-11
``init_state``) and the ``level`` (= ToolACE ``H_M`` student-loss
difficulty, Alg-9).
"""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field

from k2_agentic.schemas.observation import Obs
from k2_agentic.schemas.rubric import Rubric
from k2_agentic.schemas.state import State

# kimi-k2.md §3.1.1 (line 276): *"real execution sandboxes for … coding and
# software engineering tasks."* Verbatim routing predicate (§7 row "env
# routing threshold": "domain ∈ {coding, SWE} → sandbox").
SANDBOX_DOMAIN_CODING: str = "coding"
SANDBOX_DOMAIN_SWE: str = "SWE"
SANDBOX_DOMAINS: frozenset[str] = frozenset({SANDBOX_DOMAIN_CODING, SANDBOX_DOMAIN_SWE})

# ToolLLM §2.3 turn-structure roles.
ROLE_SYSTEM: str = "system"
ROLE_USER: str = "user"
ROLE_ASSISTANT: str = "assistant"
ROLE_TOOL: str = "tool"


class ToolCall(BaseModel):
    """A single function call emitted by the teacher/assistant.

    ``tool`` is the :class:`~k2_agentic.schemas.tool_spec.ToolSpec` ``name``
    (Alg-11 looks the spec up in ``self.repo[call.tool]``). ``args`` carries
    the argument dict; ``code`` is populated only for the real-sandbox path
    (coding/SWE) where ``execute_real`` submits the code to the K8s sandbox.
    """

    model_config = ConfigDict(extra="forbid")

    id: str = Field(
        description="Call id; threaded into the matching tool-role Message's tool_call_id."
    )
    tool: str = Field(description="ToolSpec.name; looked up in the repo by execute.")
    args: dict[str, Any] = Field(default_factory=dict)
    code: Optional[str] = Field(
        default=None,
        description="Code payload, coding/SWE domains only (execute_real path).",
    )


class Message(BaseModel):
    """One turn in the trajectory's message list (ToolLLM §2.3 structure).

    The rollout loop (Alg-12) appends:
    * a ``system`` message carrying ``Agent.system_prompt``;
    * ``user`` messages from the user simulator (Alg-10);
    * ``assistant`` messages from the teacher model, with ``tool_calls``
      when the teacher emits them;
    * ``tool`` messages wrapping the :class:`~k2_agentic.schemas.observation.Obs`
      returned by ``env.execute``.
    """

    model_config = ConfigDict(extra="forbid")

    role: str = Field(description=f"One of '{ROLE_SYSTEM}'/'{ROLE_USER}'/'{ROLE_ASSISTANT}'/'{ROLE_TOOL}'.")
    content: str = Field(default="", description="The textual turn content.")
    tool_calls: list[ToolCall] = Field(
        default_factory=list,
        description="Assistant-turn tool calls; empty for non-assistant turns.",
    )
    tool_call_id: Optional[str] = Field(
        default=None,
        description="Set on tool-role messages to match the originating ToolCall.id.",
    )
    tool_obs: Optional[Obs] = Field(
        default=None,
        description="Set on tool-role messages: the Obs returned by env.execute.",
    )


class Task(BaseModel):
    """A rubric-paired task.

    ``init_vars`` / ``init_instances`` seed :class:`State` via
    ``WorldModelSimulator.init_state`` (Alg-11). ``level`` is the ToolACE
    ``H_M`` student-loss difficulty (Alg-9) that drives the simple→complex
    distribution. ``domain`` routes the hybrid environment (Alg-12 / Alg-14).
    ``tests`` is the test-suite payload for coding/SWE domains (Alg-12
    ``execute_real``).
    """

    model_config = ConfigDict(extra="forbid")

    instruction: str = Field(min_length=1)
    rubric: Rubric
    level: float = Field(
        description="ToolACE H_M student-loss difficulty (Alg-9); higher = harder.",
    )
    init_vars: dict[str, Any] = Field(default_factory=dict)
    init_instances: dict[str, dict[str, Any]] = Field(default_factory=dict)
    domain: str = Field(
        default="",
        description=(
            "Task domain; if in SANDBOX_DOMAINS the rollout uses the real "
            "sandbox (Alg-12 / Alg-14)."
        ),
    )
    tests: Optional[Any] = Field(
        default=None,
        description="Test-suite payload for coding/SWE domains (execute_real path).",
    )


class Trajectory(BaseModel):
    """A completed rollout: messages + final state + the task it served.

    Produced by Alg-12 ``generate_trajectory``; consumed by Alg-13
    ``rejection_sample`` (reads ``final_state`` for EA, ``messages`` for
    PA / rule layer / decomposed model sub-queries, and ``task.rubric`` for
    the acceptance criteria).
    """

    model_config = ConfigDict(extra="forbid")

    messages: list[Message]
    final_state: State
    task: Task

    def tool_calls(self) -> list[ToolCall]:
        """Return the trajectory's actual tool calls, in order.

        Convenience for the PA scorer (Alg-13 ``process_accuracy``): the
        ideal sequence ``rubric.expected_tool_use`` is matched against this
        list in order.
        """
        calls: list[ToolCall] = []
        for msg in self.messages:
            calls.extend(msg.tool_calls)
        return calls
