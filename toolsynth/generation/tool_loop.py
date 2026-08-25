"""The unified tool-call conversation loop.

One implementation of the shape that five historical modules hand-wrote
(k2 ``stage3/rollout.generate_trajectory``, ACEBench ``agent/loop``'s inner
loop + ``data/normal_dialogue``'s agent trio, AgentInstruct
``skills/tool_use.run_tool_conversation``, ToolACE ``sdg/multi_agent``):

* :func:`run_tool_segment` — the **inner** loop: the assistant chains
  *dependent* tool calls (call A → observe A → call B) until it emits a
  content-only summary turn, with a forced summary re-solicit (``tools
  = None``) when the step budget is exhausted while it still wants tools
  — unexecuted tool calls are never appended (a dangling ``tool_call_id``
  is impossible by construction);
* :func:`run_agentic_conversation` — the **two-level** loop: outer user
  turns via user-simulator callbacks (with the finish-conversation
  protocol), inner :func:`run_tool_segment`.

Tool *execution* is a callback (:data:`ToolExecutor`) so every
environment — k2's WorldModelSimulator / RealSandbox, ACEBench's Sandbox,
ToolACE's ToolAgent, AgentInstruct's ApiOutputSimulator — plugs in without
the loop knowing which one is running.
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Sequence

from toolsynth.llm.base import BaseLLMClient, ChatCompletion, ChatMessage
from toolsynth.generation.user_sim import is_finish_conversation

#: (tool_name, arguments_dict) -> observation text appended as the ``tool`` message.
ToolExecutor = Callable[[str, dict[str, Any]], str]


def _assistant_message(completion: ChatCompletion) -> ChatMessage:
    return ChatMessage(
        role="assistant",
        content=completion.content,
        tool_calls=list(completion.tool_calls),
    )


def run_tool_segment(
    messages: list[ChatMessage],
    client: BaseLLMClient,
    *,
    tools: Optional[Sequence[dict[str, Any]]],
    execute: ToolExecutor,
    max_tool_steps: int,
    temperature: Optional[float] = None,
) -> list[ChatMessage]:
    """Run the inner tool-call loop; append to and return ``messages``.

    The assistant decides on the full in-progress conversation (so call B
    may depend on call A's observation). On a tool-calling reply within
    budget: append the assistant turn, execute every call via ``execute``,
    append one ``tool`` message per call, re-decide. On a content-only
    reply (or budget exhaustion, after a forced ``tools=None``
    re-solicit): append the summary turn and close the segment.

    Raises ``ValueError`` if ``max_tool_steps < 1`` (the cap is a required,
    paper-unspecified ``[UNRESOLVED]`` scalar — no invented default).
    """
    if max_tool_steps < 1:
        raise ValueError(f"max_tool_steps must be >= 1, got {max_tool_steps}")
    steps = 0
    while True:
        completion = client.chat(messages, tools=tools, temperature=temperature)
        if completion.tool_calls and steps < max_tool_steps:
            messages.append(_assistant_message(completion))
            for call_id, name, args in completion.parsed_tool_calls():
                observation = execute(name, args)
                messages.append(
                    ChatMessage(role="tool", content=observation, tool_call_id=call_id)
                )
            steps += 1
            continue  # re-decide: observations are now in the conversation
        if completion.tool_calls:
            # Budget exhausted while the model still wants tools: force a
            # content-only summary by withdrawing the tool schemas. Never
            # append unexecuted tool_calls (dangling tool_call_id).
            completion = client.chat(messages, tools=None, temperature=temperature)
            if completion.tool_calls:  # defensive: endpoint ignored tools=None
                completion = ChatCompletion(
                    content=completion.content or "(summary)",
                    tool_calls=[],
                    raw=completion.raw,
                )
        messages.append(_assistant_message(completion))
        return messages


def run_agentic_conversation(
    *,
    system: str,
    opening_user: Callable[[], ChatMessage],
    react: Callable[[list[ChatMessage]], ChatMessage],
    client: BaseLLMClient,
    tools: Optional[Sequence[dict[str, Any]]],
    execute: ToolExecutor,
    max_turns: int,
    max_tool_steps: int,
    temperature: Optional[float] = None,
    finish_token: Optional[str] = None,
) -> list[ChatMessage]:
    """Two-level rollout: outer user turns, inner tool segments.

    Per outer turn: one :func:`run_tool_segment`, then (unless the turn
    budget is done) the user simulator reacts to the full conversation; a
    finish-conversation reply ends the trajectory *without* being appended,
    so every conversation closes on an assistant summary turn.
    """
    if max_turns < 1:
        raise ValueError(f"max_turns must be >= 1, got {max_turns}")
    messages: list[ChatMessage] = [ChatMessage(role="system", content=system)]
    messages.append(opening_user())
    for turn in range(max_turns):
        run_tool_segment(
            messages,
            client,
            tools=tools,
            execute=execute,
            max_tool_steps=max_tool_steps,
            temperature=temperature,
        )
        if turn + 1 >= max_turns:
            break
        next_user = react(messages)
        if finish_token is None:
            done = is_finish_conversation(next_user.content)
        else:
            done = is_finish_conversation(next_user.content, token=finish_token)
        if done:
            break
        messages.append(next_user)
    return messages


__all__ = ["ToolExecutor", "run_agentic_conversation", "run_tool_segment"]
