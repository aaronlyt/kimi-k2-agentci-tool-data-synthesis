"""Generic Agent abstraction for AgentInstruct, built on the raw OpenAI client.

Realizes §2 / Alg-1 (paper §2 line 76): "an agent is powered by an LLM and can
optionally have the ability to use tools such as search APIs, code interpreter
or a calculator. Each agent has a specific role and set of instructions
specified as part of the underlying LLM system message."

Substrate: this Agent issues one ``client.chat.completions.create`` call per
:meth:`run` against a shared :class:`src.llm_client.Backend` — the plain
OpenAI-compatible Chat Completions API (the same call DeepSeek documents,
https://api-docs.deepseek.com/guides/tool_calls/). There is **no** OpenAI
Agents SDK dependency.

* ``role`` → the agent's human-readable label (also the ``system`` author).
* ``instructions`` → the ``system`` message body; per §2 line 76 the system
  message IS the agent's role + instruction set, so no extra templating.
* ``model`` → resolved via :func:`src.llm_client.resolve_backend` (default
  ``"gpt-4"``, §1 line 27). A pre-built :class:`~src.llm_client.Backend`
  (threaded once by :func:`src.pipeline.configure_backend`) is reused as-is.
* ``run(user_message)`` → ``[{"role":"system", instructions}, {"role":"user",
  user_message}]`` → ``chat.completions.create(...).choices[0].message.content``.

Multi-turn *tool-calling* conversations (the Tool-Use skill) are NOT driven
through this single-shot :meth:`run`; they use the explicit ``messages`` +
``tools`` + ``tool_calls`` loop in
:func:`src.skills.tool_use.run_tool_conversation`, which reuses this agent's
:attr:`Agent.backend`.
"""

from typing import List, Optional, Union

from src.llm_client import Backend, resolve_backend


class Agent:
    """An AgentInstruct agent: an LLM with a role, a system message, and
    optional decoding temperature (§2 / Alg-1, line 76).

    The constructor validates that ``instructions`` is non-empty (the system
    message is the defining attribute of an agent, §2 line 76) and resolves the
    backend via :func:`src.llm_client.resolve_backend`.

    Args:
        role: Human-readable label for the agent (the ``system`` author label).
        instructions: The agent's system-message body — its "specific role and
            set of instructions" (§2 line 76). Must be non-empty.
        model: A pre-built :class:`~src.llm_client.Backend` (reused as-is), a
            model-id string, or ``None`` (defaults to ``"gpt-4"`` per §1
            line 27).
        api_key: Optional API key for a custom OpenAI-compatible provider
            (ignored when ``model`` is already a :class:`~src.llm_client.Backend`).
        base_url: Optional base URL for a custom OpenAI-compatible provider
            (ignored when ``model`` is already a :class:`~src.llm_client.Backend`).
        temperature: Optional decoding temperature. The paper is silent on a
            decoding temperature for any agent (§2 / §2.1-2.3), so ``None``
            means "omit" — no invented default; when supplied it is passed to
            ``chat.completions.create(temperature=...)``.

    Raises:
        ValueError: If ``instructions`` is empty (the system message is the
            defining attribute of an agent, §2 line 76).
    """

    def __init__(
        self,
        role: str,
        instructions: str,
        *,
        model: Union[str, Backend, None] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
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
        self.backend: Backend = resolve_backend(
            model, api_key=api_key, base_url=base_url
        )

    def run(self, user_message: str) -> str:
        """Invoke the agent once on ``user_message`` and return its textual
        response.

        Issues one ``chat.completions.create`` call to the teacher LLM with a
        ``system`` (the agent's instructions) + ``user`` (``user_message``)
        message pair and returns the assistant message ``content`` (empty string
        if the model returns no content). The user message is the handoff
        payload between flows (§2 lines 57-61).

        Args:
            user_message: The seed / transformed seed / instruction text to feed
                to the agent.

        Returns:
            The agent's textual response.
        """
        messages: List[dict] = [
            {"role": "system", "content": self.instructions},
            {"role": "user", "content": user_message},
        ]
        kwargs = {"model": self.backend.model_id, "messages": messages}
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        response = self.backend.client.chat.completions.create(**kwargs)
        return response.choices[0].message.content or ""
