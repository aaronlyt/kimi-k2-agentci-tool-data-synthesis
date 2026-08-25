"""Generic Agent abstraction for AgentInstruct, built on a toolsynth client.

Realizes §2 / Alg-1 (paper §2 line 76): "an agent is powered by an LLM and can
optionally have the ability to use tools such as search APIs, code interpreter
or a calculator. Each agent has a specific role and set of instructions
specified as part of the underlying LLM system message."

Substrate: this Agent issues ONE :meth:`~toolsynth.llm.BaseLLMClient.chat`
call per :meth:`run` against a shared toolsynth
:class:`~toolsynth.llm.BaseLLMClient` (the plain OpenAI-compatible Chat
Completions API — the same call DeepSeek documents,
https://api-docs.deepseek.com/guides/tool_calls/). There is **no** OpenAI
Agents SDK dependency. (Historical note: the pre-toolsynth ``Agent`` wrapped
the raw ``openai.OpenAI`` client via ``src.llm_client.Backend``; the port
re-based it on ``BaseLLMClient`` with identical message/temperature semantics
— the historical ``Backend`` passthrough is retired.)

* ``role`` → the agent's human-readable label (also the ``system`` author).
* ``instructions`` → the ``system`` message body; per §2 line 76 the system
  message IS the agent's role + instruction set, so no extra templating.
* ``client`` → the shared :class:`~toolsynth.llm.BaseLLMClient` threaded once
  by the pipeline (the "configure once, thread one handle" path) and reused
  by every agent.
* ``run(user_message)`` → ``[{"role":"system", instructions}, {"role":"user",
  user_message}]`` → the assistant message ``content`` of the completion.

Multi-turn *tool-calling* conversations (the Tool-Use skill) are NOT driven
through this single-shot :meth:`run`; they use the explicit ``messages`` +
``tools`` + ``tool_calls`` loop in
:func:`.skills.tool_use.run_tool_conversation`, which reuses this agent's
shared client.
"""

from typing import Optional

from toolsynth.llm.base import BaseLLMClient, ChatMessage


class Agent:
    """An AgentInstruct agent: an LLM with a role, a system message, and
    optional decoding temperature (§2 / Alg-1, line 76).

    The constructor validates that ``instructions`` is non-empty (the system
    message is the defining attribute of an agent, §2 line 76).

    Args:
        role: Human-readable label for the agent (the ``system`` author label).
        instructions: The agent's system-message body — its "specific role and
            set of instructions" (§2 line 76). Must be non-empty.
        client: The shared :class:`~toolsynth.llm.BaseLLMClient` used for
            every call (reused as-is; one client is threaded through the
            whole framework rather than rebuilding one per agent).
        temperature: Optional decoding temperature. The paper is silent on a
            decoding temperature for any agent (§2 / §2.1-2.3), so ``None``
            means "omit" — no invented default; when supplied it is passed to
            the chat call as ``temperature=...``.

    Raises:
        ValueError: If ``instructions`` is empty (the system message is the
            defining attribute of an agent, §2 line 76).
    """

    def __init__(
        self,
        role: str,
        instructions: str,
        *,
        client: BaseLLMClient,
        temperature: Optional[float] = None,
    ) -> None:
        if not instructions or not instructions.strip():
            raise ValueError(
                "instructions must be a non-empty string: the system message is "
                "the defining attribute of an agent (§2 line 76)."
            )
        self.role = role
        self.instructions = instructions
        self.temperature = temperature
        self.client: BaseLLMClient = client

    def run(self, user_message: str) -> str:
        """Invoke the agent once on ``user_message`` and return its textual
        response.

        Issues one chat call to the teacher LLM with a ``system`` (the agent's
        instructions) + ``user`` (``user_message``) message pair and returns
        the assistant message ``content`` (empty string if the model returns
        no content). The user message is the handoff payload between flows
        (§2 lines 57-61).

        Args:
            user_message: The seed / transformed seed / instruction text to feed
                to the agent.

        Returns:
            The agent's textual response.
        """
        completion = self.client.chat(
            [
                ChatMessage(role="system", content=self.instructions),
                ChatMessage(role="user", content=user_message),
            ],
            temperature=self.temperature,
        )
        return completion.content or ""
