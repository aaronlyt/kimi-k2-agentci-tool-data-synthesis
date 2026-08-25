"""Alg-12 (part 2) — generate_trajectory (the multi-step rollout loop).

ROLLOUT-LOOP DECISION: the historical two-level loop RETIRES onto the core
:func:`toolsynth.generation.run_agentic_conversation` /
:func:`toolsynth.generation.run_tool_segment` — the semantics match exactly:

* outer user turns; inner dependent tool-call segment; forced
  ``tools=None`` summary re-solicit on budget exhaustion (unexecuted tool
  calls never appended); finish-token termination WITHOUT appending the
  finish user message; every segment closes on a content-only assistant
  turn. (Verified line-by-line against
  ``k2-agentic/src/k2_agentic/stage3/rollout.py``.)

What stays method-local (this module) is the Trajectory assembly the core
loop intentionally does not do:

* the env side — ``init_state`` / the hybrid ``execute`` routing
  (:class:`~toolsynth.environment.WorldModelSimulator` vs
  :class:`~toolsynth.environment.RealSandbox`), the ``Obs`` capture that
  populates ``Message.tool_obs``, and the RealSandbox ``clock`` advance;
* the ``ChatMessage`` → :class:`~toolsynth.schemas.trajectory.Message`
  conversion (typed ``ToolCall`` objects + ``tool_call_id`` + ``Obs``), so
  Alg-13 (``traj.tool_calls()``, ``final_state``) and the rule bridge keep
  their k2 shapes;
* the per-turn persona sampling for the user simulator callbacks.

Representational NOTE (semantics-preserving): the historical loop stored
assistant tool calls as typed ``ToolCall`` objects and re-serialized them
to the teacher with ``json.dumps(args, sort_keys=True)`` on every
re-decision; the core loop keeps the endpoint's original ``tool_calls``
dicts verbatim. Same wire content, no sorting round-trip.
"""

from __future__ import annotations

import itertools
import json
import random
from typing import Any, Iterator, Optional, Sequence, Union

from toolsynth.environment.base import BaseEnvironment
from toolsynth.environment.real_sandbox import RealSandbox
from toolsynth.environment.world_model import WorldModelSimulator
from toolsynth.generation.tool_loop import run_agentic_conversation
from toolsynth.llm.base import BaseLLMClient, ChatMessage
from toolsynth.schemas.agent import Agent
from toolsynth.schemas.observation import Obs
from toolsynth.schemas.state import State
from toolsynth.schemas.trajectory import (
    Message,
    ROLE_ASSISTANT,
    ROLE_TOOL,
    Task,
    ToolCall,
    Trajectory,
)

from .user_simulator import sample_persona, user_simulator

# Type alias: the environment is the union of the simulator and the real
# sandbox wrapper. Both satisfy the core BaseEnvironment contract.
Environment = Union[WorldModelSimulator, RealSandbox]

#: The user-simulator protocol object (duck-typed; see user_simulator).
AnyUserSimulatorModel = Any


def generate_trajectory(
    agent: Agent,
    task: Task,
    env: Environment,
    max_turns: int,
    user_model: AnyUserSimulatorModel,
    teacher: BaseLLMClient,
    *,
    max_tool_steps: int,
    dataset_index_stream: Optional[Iterator[int]] = None,
    rng: Optional[random.Random] = None,
) -> Trajectory:
    """Roll out one multi-step trajectory for ``(agent, task)`` in ``env``.

    ToolACE §2.2.1 multi-step dialog generation (two-level loop — see the
    module docstring). The outer loop is user turns; the inner loop lets
    the assistant chain dependent tool calls (call A → see A's observation
    → call B) before a content-only summary turn hands back to the user.
    No DFSDT backtracking (reconstruction §3.4 lines 364–365 — K2 has
    strong teachers so it rolls out and filters).

    Args:
        agent: the ``(system_prompt, tools)`` pair.
        task: the rubric-paired task to solve.
        env: the environment — :class:`WorldModelSimulator` for most
            domains, :class:`RealSandbox` when ``task.domain`` is in
            ``SANDBOX_DOMAINS``. A ``WorldModelSimulator`` consumes the
            global ``dataset_index`` per executed call through its
            constructor-injected stream (the pipeline threads one shared
            iterator; when the simulator has none it uses ``state.clock``,
            exactly as the historical rollout's ``dataset_index_stream or
            itertools.count()`` fallback did).
        max_turns: turn cap. ``[UNRESOLVED — pipeline_reconstruction.md
            §3.4 line 349]``; required, no invented default.
        user_model: the gpt-4o-class user simulator (Alg-10).
        teacher: the K1.5/expert teacher — a
            :class:`~toolsynth.llm.BaseLLMClient` (the method's
            ``DeepSeekTeacher``) driven directly by the core loop.
        max_tool_steps: cap on tool-call rounds within one user turn.
            ``[UNRESOLVED — ToolACE §2.2.1]``; required.
        dataset_index_stream: legacy parameter kept for call-shape parity;
            a ``WorldModelSimulator`` must be constructed with the stream
            instead (see ``env`` above). Kept because the historical
            signature threaded it; when given AND the env is a simulator
            without its own stream, the stream is re-injected.
        rng: optional persona-sampling RNG (the historical loop drew a
            fresh unseeded persona per turn; pass a seeded RNG for
            reproducible rollouts).

    Returns:
        The :class:`Trajectory` (messages + final_state + task), judged
        downstream by Alg-13 (``rejection_sample``).
    """
    if max_turns <= 0:
        raise ValueError(
            f"generate_trajectory: max_turns ({max_turns}) must be >= 1; "
            "[UNRESOLVED — pipeline_reconstruction.md §3.4 line 349 gives "
            "no numeric value]."
        )
    if max_tool_steps <= 0:
        raise ValueError(
            f"generate_trajectory: max_tool_steps ({max_tool_steps}) must "
            "be >= 1; [UNRESOLVED — ToolACE §2.2.1 gives no numeric value]."
        )

    sampler = rng if rng is not None else random.Random()

    # (1) STATE init — reconstruction §3.4 line 350.
    if isinstance(env, RealSandbox):
        # The real sandbox has no stateful simulator; synthesize an empty
        # initial state so the Trajectory contract holds. The task's
        # init_vars/init_instances still seed it for the EA scorer.
        state = State(
            vars=dict(task.init_vars),
            instances={
                iid: dict(attrs) for iid, attrs in task.init_instances.items()
            },
            clock=0,
        )
    else:
        if dataset_index_stream is not None and isinstance(env, WorldModelSimulator):
            if env.dataset_index_stream is None:
                env.dataset_index_stream = dataset_index_stream
        state = env.initialize(task)

    # The executed-call bookkeeping the Trajectory assembly needs: the Obs
    # payloads (Message.tool_obs) in execution order, and the RealSandbox
    # clock advance (the simulator advances its own state internally).
    captured_obs: list[Obs] = []

    def _execute(name: str, args: dict[str, Any]) -> str:
        """ToolExecutor over the env: execute, capture the Obs, render.

        The core ``BaseEnvironment.execute`` routes both branches: the
        simulator returns its 6-step ``Obs``; ``RealSandbox.execute``
        builds the code-submission ``ToolCall`` (code payload read from
        ``arguments["code"]`` — the historical rollout carried it on
        ``ToolCall.code``, which defaulted to ``None``) and calls
        ``execute_real``. Only the sandbox needs the manual clock advance
        (the simulator advances its own state internally).
        """
        obs = env.execute(name, args)
        if not isinstance(obs, Obs):  # defensive: non-Obs environments
            obs = Obs(response=str(obs))
        if isinstance(env, RealSandbox):
            state.clock += 1
        captured_obs.append(obs)
        return env.render_observation(obs)

    # (2)+(3) SYSMSG + OPENING USER MSG, then (4) the two-level rollout —
    # all driven by the core loop; the user-sim callbacks sample a fresh
    # persona per turn (the historical behavior).
    def _opening() -> ChatMessage:
        persona = sample_persona(rng=sampler)
        msg = user_simulator(task, persona, None, user_model)
        return ChatMessage(role=msg.role, content=msg.content)

    def _react(messages: Sequence[ChatMessage]) -> ChatMessage:
        persona = sample_persona(rng=sampler)
        as_traj_messages = [_chat_to_message(m) for m in messages]
        msg = user_simulator(task, persona, as_traj_messages, user_model)
        return ChatMessage(role=msg.role, content=msg.content)

    chat_messages = run_agentic_conversation(
        system=agent.system_prompt,
        opening_user=_opening,
        react=_react,
        client=teacher,
        tools=_tool_schemas_for(agent, env),
        execute=_execute,
        max_turns=max_turns,
        max_tool_steps=max_tool_steps,
        finish_token="finish conversation",
    )

    # (5) Assemble the Trajectory: ChatMessages → typed Messages (+ Obs).
    messages = _chat_messages_to_trajectory(chat_messages, captured_obs)
    if isinstance(env, WorldModelSimulator):
        state = env.state if env.state is not None else state
    return Trajectory(messages=messages, final_state=state, task=task)


# --- adapters ---------------------------------------------------------------


def _chat_messages_to_trajectory(
    chat_messages: Sequence[ChatMessage],
    captured_obs: Sequence[Obs],
) -> list[Message]:
    """Cast the core loop's :class:`ChatMessage` list to trajectory Messages.

    Assistant ``tool_calls`` become typed :class:`ToolCall` objects
    (arguments JSON-decoded); each ``tool`` message pairs its rendered
    content with the next captured :class:`Obs` (execution order is the
    message order — the core loop appends one tool message per executed
    call, in order).
    """
    obs_iter = iter(captured_obs)
    out: list[Message] = []
    for chat in chat_messages:
        if chat.role == ROLE_TOOL:
            out.append(
                Message(
                    role=ROLE_TOOL,
                    content=chat.content,
                    tool_call_id=chat.tool_call_id,
                    tool_obs=next(obs_iter, None),
                )
            )
            continue
        if chat.role == ROLE_ASSISTANT:
            out.append(
                Message(
                    role=ROLE_ASSISTANT,
                    content=chat.content,
                    tool_calls=[
                        ToolCall(id=call_id or "", tool=name, args=args)
                        for call_id, name, args in _parsed_calls(chat)
                    ],
                )
            )
            continue
        out.append(Message(role=chat.role, content=chat.content))
    return out


def _parsed_calls(chat: ChatMessage) -> list[tuple[str, str, dict[str, Any]]]:
    """Decode a ChatMessage's OpenAI tool_calls into ``(id, name, args)``."""
    calls: list[tuple[str, str, dict[str, Any]]] = []
    for tc in chat.tool_calls or []:
        fn = tc.get("function", {}) if isinstance(tc, dict) else {}
        raw = fn.get("arguments", "{}")
        if isinstance(raw, dict):
            args = dict(raw)
        else:
            try:
                parsed = json.loads(raw or "{}")
                args = parsed if isinstance(parsed, dict) else {"_value": parsed}
            except json.JSONDecodeError:
                args = {"_raw": raw}
        calls.append((str(tc.get("id", "")), str(fn.get("name", "")), args))
    return calls


def _chat_to_message(chat: ChatMessage) -> Message:
    """Cast one :class:`ChatMessage` to a :class:`Message` (role + content)."""
    return Message(role=chat.role, content=chat.content)


def _tool_schemas_for(
    agent: Agent, env: Environment
) -> Optional[list[dict[str, Any]]]:
    """Return the OpenAI-shape tool schemas for the teacher (Alg-12 line 354).

    ``teacher.generate(traj, tools=agent.tools)`` in the doc (§3.4 line
    354) — concretely the agent's tool names are looked up in the
    environment's repo and projected via ``ToolSpec.to_openai_schema``.
    The real-sandbox path (coding/SWE) has no repo of MCP-style tools
    (the "tool" is the code submission itself); we return ``None`` there
    so the teacher emits free-form code in its content.
    """
    if isinstance(env, RealSandbox):
        # Coding/SWE: the teacher emits code via the final-answer path;
        # no function-call tool schemas are needed (the sandbox runs the
        # code, not an API call).
        return None
    repo = getattr(env, "repo", {})
    schemas: list[dict[str, Any]] = []
    for name in agent.tools:
        spec = repo.get(name)
        if spec is None:
            continue
        schemas.append(spec.to_openai_schema())
    return schemas or None


def fresh_dataset_index_stream() -> Iterator[int]:
    """The historical global dataset-index stream (``itertools.count(0)``)."""
    return itertools.count(start=0, step=1)


__all__ = [
    "Environment",
    "generate_trajectory",
    "fresh_dataset_index_stream",
]
