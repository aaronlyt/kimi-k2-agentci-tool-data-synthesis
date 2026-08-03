"""Alg-12 (part 2) — generate_trajectory (the multi-step rollout loop).

Realises the ToolACE §2.2.1 "Self-Guided Dialog Generation" multi-step
rollout (``refs/ToolACE/paper.md`` §2.2.1). This **supersedes** the
single-step-per-turn loop formerly transcribed in
``pipeline_reconstruction.md §3.4`` (lines 345–363): that loop gave the
assistant exactly one ``teacher.generate`` per user turn and then
unconditionally handed back to the user, so it could never make a
**dependent** follow-up call (call A → see A's observation → call B).

The new loop is two-level:

1. ``state = env.init_state(task)``.
2. ``traj = [SysMsg(agent.system_prompt)]`` (agent persona, ``[paper]``).
3. ``traj += [UserMsg(user_simulator(task, persona=sample_persona()))]``
   (``[paper]`` user sim).
4. For each of ``max_turns`` user turns (the **outer** loop):
   * **Inner tool-step loop** (up to ``max_tool_steps`` rounds): the
     assistant decides on the full in-progress trajectory; if it emits
     ``tool_calls`` (the ``call_tool`` action), each call is simulated by
     the env and its observation is appended, then the assistant decides
     *again* — so call B may depend on call A's observation. The user
     simulator never enters this inner loop.
   * The segment closes on a content-only assistant turn (the
     ``summarize_tool_fb`` / ``direct_answer`` action): either the teacher
     emits one voluntarily, or — when the ``max_tool_steps`` budget is
     exhausted while the teacher still wants tools — a forced content-only
     summary is re-solicited with ``tools=None`` (never appending
     unexecuted tool calls).
   * Unless this is the last turn, ``traj.append(UserMsg(user_simulator
     .react(traj)))`` (multi-turn, ``[paper]``) and the outer loop
     continues.
5. Return ``Trajectory(traj, final_state=state, task=task)``.

Rule-layer contract (``stage4/rule_layer.py``): every segment and the
whole trajectory close on a content-only ``ASSISTANT`` turn
(``_dialog_complete``); each ``tool_call_id`` is consumed by a ``TOOL``
message before the next ``USER`` (``_tool_response_follows_call``); the
role order is ``USER → ASSISTANT → TOOL → ASSISTANT → … → ASSISTANT →
USER`` (``_role_order_correct``). The two-level structure makes a
``TOOL→TOOL`` adjacency and a dangling ``tool_call_id`` impossible by
construction.

The search-vs-sampling note (reconstruction §3.4 lines 364–365):
ToolLLM's DFSDT is the *ancestor* of trajectory annotation, but K2 has
strong teacher models (K1.5 + in-house experts), so it does **not search
— it rolls out and filters** (rejection sampling, Alg-13). This module
implements **no backtracking**: no child-node sorting, no branch
exploration. ``max_turns`` and ``max_tool_steps`` are the only
termination bounds beside the user simulator's finish-conversation token.
"""

from __future__ import annotations

import itertools
from typing import Iterator, Optional, Protocol, Union

from k2_agentic.llm_client import (
    ChatCompletion,
    ChatMessage,
    TeacherModel,
    UserSimulatorModel,
)
from k2_agentic.schemas.agent import Agent
from k2_agentic.schemas.observation import Obs
from k2_agentic.schemas.trajectory import (
    Message,
    ROLE_ASSISTANT,
    ROLE_SYSTEM,
    ROLE_TOOL,
    Task,
    ToolCall,
    Trajectory,
)
from k2_agentic.stage3.real_sandbox import RealSandbox, execute_real
from k2_agentic.stage3.user_simulator import sample_persona, user_simulator
from k2_agentic.stage3.world_model import WorldModelSimulator

# Type alias: the environment is the union of the simulator and the real
# sandbox wrapper. Both expose the rollout's required surface.
Environment = Union[WorldModelSimulator, RealSandbox]


class _EnvLike(Protocol):
    """The rollout's required environment surface (for type-checkers).

    Both :class:`WorldModelSimulator` and :class:`RealSandbox` satisfy it:
    the simulator has ``init_state(task)`` + ``execute(call,
    dataset_index)`` + ``repo``; the sandbox wrapper has ``task`` +
    ``sandbox`` and is handled via :func:`execute_real` directly.
    """

    def init_state(self, task: Task) -> object: ...


def generate_trajectory(
    agent: Agent,
    task: Task,
    env: Environment,
    max_turns: int,
    user_model: UserSimulatorModel,
    teacher: TeacherModel,
    *,
    max_tool_steps: int,
    dataset_index_stream: Optional[Iterator[int]] = None,
) -> Trajectory:
    """Roll out one multi-step trajectory for ``(agent, task)`` in ``env``.

    ToolACE §2.2.1 multi-step dialog generation (two-level loop — see the
    module docstring). The outer loop is user turns; the inner loop lets
    the assistant chain dependent tool calls (call A → see A's observation
    → call B) before a content-only summary turn hands back to the user.
    No DFSDT backtracking (§3.4 lines 364–365 — K2 has strong teachers so
    it rolls out and filters).

    Args:
        agent: the ``(system_prompt, tools)`` pair.
        task: the rubric-paired task to solve.
        env: the environment — :class:`WorldModelSimulator` for most
            domains, :class:`RealSandbox` when ``task.domain`` is in
            :data:`~k2_agentic.schemas.trajectory.SANDBOX_DOMAINS`.
        max_turns: turn cap. ``[UNRESOLVED — pipeline_reconstruction.md
            §3.4 line 349: the doc gives no numeric value; ToolLLM uses
            "target turn length" without a fixed number; ACEBench reports
            1–8 turns in its data but does not fix a synthesis cap]``.
            Required parameter, no invented default.
        max_tool_steps: cap on tool-call rounds within one user turn (the
            inner multi-step loop). ``[UNRESOLVED — ToolACE §2.2.1 "target
            turn length"; the paper gives no numeric value]``. The closing
            summary turn is extra (a segment is at most ``max_tool_steps``
            tool rounds + 1 summary). Required parameter, no invented default.
        user_model: the gpt-4o-class user simulator (Alg-10).
        teacher: the K1.5/expert teacher model that emits tool calls.
        dataset_index_stream: optional iterator yielding the global dataset
            index per simulator step (the ``global_idx()`` call in the
            doc §3.4 line 357). When ``None``, the simulator uses
            ``state.clock`` (per-trajectory schedule; plan §2 line 335).

    Returns:
        The :class:`Trajectory` (messages + final_state + task). The
        trajectory is judged downstream by Alg-13 (``rejection_sample``).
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

    # (1) STATE init — reconstruction §3.4 line 350.
    if isinstance(env, RealSandbox):
        # The real sandbox has no stateful simulator; synthesize an empty
        # initial state so the Trajectory contract holds. The task's
        # init_vars/init_instances still seed it for the EA scorer.
        from k2_agentic.schemas.state import State

        state = State(
            vars=dict(task.init_vars),
            instances={
                iid: dict(attrs) for iid, attrs in task.init_instances.items()
            },
            clock=0,
        )
    else:
        state = env.init_state(task)

    # (2) SYSMSG — reconstruction §3.4 line 351.
    messages: list[Message] = [
        Message(role=ROLE_SYSTEM, content=agent.system_prompt)
    ]

    # (3) OPENING USER MSG — reconstruction §3.4 line 352.
    opening_persona = sample_persona()
    opening_user = user_simulator(task, opening_persona, None, user_model)
    messages.append(opening_user)

    # (4) TWO-LEVEL ROLLOUT — ToolACE §2.2.1 multi-step dialog generation.
    # Supersedes the single-step-per-turn loop in pipeline_reconstruction.md
    # §3.4 (lines 345–363): the outer loop is user turns (multi-turn); the
    # inner loop lets the assistant chain DEPENDENT tool calls within one
    # turn — call A, see A's simulated observation, then call B that reads
    # A's result — with NO user message in between, until a content-only
    # summary turn (summarize_tool_fb) hands back to the user. The user
    # simulator never enters the inner loop; it reacts only at handoffs.
    index_stream = dataset_index_stream or itertools.count(start=0, step=1)
    for turn in range(max_turns):
        # --- inner: multi-step tool segment (ToolACE §2.2.1) ---
        tool_steps = 0
        while True:
            # Teacher decides on the full in-progress trajectory, which now
            # carries prior tool observations — so call B may depend on A.
            chat_messages = [_message_to_chat(m) for m in messages]
            tool_schemas = _tool_schemas_for(agent, env)
            completion = teacher.generate(chat_messages, tools=tool_schemas)

            # call_tool: append the assistant turn, simulate each call, then
            # re-decide (multi-step dependent chaining).
            if completion.tool_calls and tool_steps < max_tool_steps:
                messages.append(_completion_to_message(completion))
                for call in completion.tool_calls:
                    tool_call_obj = _dict_to_tool_call(call)
                    if isinstance(env, RealSandbox):
                        obs = execute_real(tool_call_obj, task, env.sandbox)
                        # Real sandbox: no state transition beyond pass_rate;
                        # clock advances to reflect the consumed step.
                        state.clock += 1
                    else:
                        obs, state = env.execute(
                            tool_call_obj, dataset_index=next(index_stream)
                        )
                    messages.append(_obs_to_tool_message(obs, tool_call_obj))
                tool_steps += 1
                continue  # ★ re-decide: observations are now in `messages`

            # Tool-step budget exhausted while the teacher still wants tools:
            # re-solicit a content-only summary with tool schemas withdrawn.
            # Never append unexecuted tool_calls — that would dangle a
            # tool_call_id before the next USER (breaks
            # _tool_response_follows_call). tools=None forces content-only
            # (DeepSeekTeacher.generate forwards tools=None verbatim).
            if completion.tool_calls:
                completion = teacher.generate(chat_messages, tools=None)
                if completion.tool_calls:  # defensive: API ignored tools=None
                    completion = ChatCompletion(
                        content=completion.content or "(summary)",
                        tool_calls=[],
                        raw=completion.raw,
                    )

            # summarize_tool_fb / direct_answer: close the segment on a
            # content-only assistant turn. Every segment (and the trajectory)
            # must end here so _dialog_complete holds.
            messages.append(_completion_to_message(completion))
            break

        # --- handoff / termination (multi-turn) ---
        if turn + 1 >= max_turns:
            break  # budget done → trajectory ends on the assistant summary ✓
        react_persona = sample_persona()
        # Cast the in-progress trajectory for the user simulator protocol.
        react_user = user_simulator(task, react_persona, messages, user_model)
        # ACEBench "finish conversation" termination (Alg-10 boundary): end
        # on the assistant summary WITHOUT appending the finish user message,
        # so _dialog_complete still holds.
        if _is_finish_conversation(react_user):
            break
        messages.append(react_user)

    # (5) RETURN Trajectory.
    return Trajectory(messages=messages, final_state=state, task=task)


# --- adapters ---------------------------------------------------------------


def _message_to_chat(message: Message) -> ChatMessage:
    """Cast a trajectory :class:`Message` to the teacher protocol's :class:`ChatMessage`.

    The :class:`TeacherModel.generate` contract takes a
    :class:`ChatMessage` sequence; the rollout loop stores :class:`Message`
    instances. This adapter preserves role, content, tool-call metadata,
    and tool-call-id so the teacher sees the full multi-turn context
    including prior tool observations.
    """
    tool_calls_payload: list[dict[str, object]] = []
    for tc in message.tool_calls:
        tool_calls_payload.append(
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.tool, "arguments": _args_to_json(tc.args)},
            }
        )
    return ChatMessage(
        role=message.role,
        content=message.content,
        tool_calls=tool_calls_payload,
        tool_call_id=message.tool_call_id,
    )


def _completion_to_message(completion: ChatCompletion) -> Message:
    """Cast the teacher's :class:`ChatCompletion` to a trajectory :class:`Message`.

    The assistant turn carries ``content`` and/or ``tool_calls``; the
    :class:`Message.tool_calls` list is populated with
    :class:`ToolCall` objects (cast via :func:`_dict_to_tool_call`).
    """
    tool_calls = [_dict_to_tool_call(tc) for tc in (completion.tool_calls or [])]
    return Message(
        role=ROLE_ASSISTANT,
        content=completion.content,
        tool_calls=tool_calls,
    )


def _dict_to_tool_call(payload: dict[str, object]) -> ToolCall:
    """Cast one OpenAI-shape tool-call dict to a :class:`ToolCall`.

    The teacher protocol returns ``tool_calls`` as dicts of the OpenAI
    shape (``{"id": ..., "type": "function", "function": {"name": ...,
    "arguments": <json-str>}}``); the trajectory stores typed
    :class:`ToolCall` objects.
    """
    call_id = str(payload.get("id", ""))
    function = payload.get("function") or {}
    if not isinstance(function, dict):
        raise ValueError(
            f"_dict_to_tool_call: malformed function slot {function!r}"
        )
    name = str(function.get("name", ""))
    args_raw = function.get("arguments", "{}")
    args = _parse_arguments(args_raw)
    return ToolCall(id=call_id, tool=name, args=args)


def _obs_to_tool_message(obs: Obs, call: ToolCall) -> Message:
    """Wrap an :class:`Obs` as a ``tool``-role :class:`Message`.

    Reconstruction §3.4 line 358: ``traj.append(ToolMsg(obs))``. The
    tool-role message carries ``tool_call_id`` (matching the originating
    :class:`ToolCall.id`) and ``tool_obs`` (the :class:`Obs` payload) so
    the judge (Alg-13) and the rule layer can read it back.
    """
    response = obs.response if obs.error == "" else f"error={obs.error}: {obs.response}"
    return Message(
        role=ROLE_TOOL,
        content=response,
        tool_call_id=call.id,
        tool_obs=obs,
    )


def _tool_schemas_for(agent: Agent, env: Environment) -> Optional[list[dict[str, object]]]:
    """Return the OpenAI-shape tool schemas for the teacher (Alg-12 line 354).

    ``teacher.generate(traj, tools=agent.tools)`` in the doc (§3.4 line
    354) — concretely the agent's tool names are looked up in the
    environment's repo and projected via
    :meth:`ToolSpec.to_openai_schema`. The real-sandbox path (coding/SWE)
    typically has no repo of MCP-style tools (the "tool" is the code
    submission itself); we return ``None`` there so the teacher emits
    free-form code in its content.
    """
    if isinstance(env, RealSandbox):
        # Coding/SWE: the teacher emits code via the final-answer path;
        # no function-call tool schemas are needed (the sandbox runs the
        # code, not an API call).
        return None
    repo = env.repo
    schemas: list[dict[str, object]] = []
    for name in agent.tools:
        spec = repo.get(name)
        if spec is None:
            continue
        schemas.append(spec.to_openai_schema())
    return schemas or None


def _parse_arguments(raw: object) -> dict[str, object]:
    """Parse the ``arguments`` slot of an OpenAI tool call (JSON string or dict)."""
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, str):
        if not raw:
            return {}
        try:
            import json

            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {"_value": parsed}
        except json.JSONDecodeError:
            return {"_raw": raw}
    return {}


def _args_to_json(args: dict[str, object]) -> str:
    """Render a tool-call's args dict as a JSON string (OpenAI shape)."""
    import json

    return json.dumps(args, default=str, sort_keys=True)


def _is_finish_conversation(message: Message) -> bool:
    """Return True if ``message`` signals end-of-conversation.

    Lazy import to avoid a circular dependency at module load time
    (``user_simulator`` imports ``Message`` from ``schemas.trajectory``,
    and this module imports ``user_simulator``; pulling the helper at
    call-time keeps the import graph acyclic).
    """
    from k2_agentic.stage3.user_simulator import is_finish_conversation

    return is_finish_conversation(message)


__all__ = [
    "Environment",
    "generate_trajectory",
]
