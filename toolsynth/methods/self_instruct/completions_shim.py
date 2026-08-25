"""The Completions→Chat shim — SELF-INSTRUCT's method-specific backend adapter.

The paper queried OpenAI's closed ``davinci`` through the legacy
**Completions** surface (``client.completions.create(prompt=...) ->
choices[0].text``); the three data-generation modules call exactly that
surface. Ported verbatim (behaviors and docstrings) from
``2212.10560_SelfInstruct/src/self_instruct/lm_client.py``; the only
change is the transport: instead of constructing its own ``openai.OpenAI``
session, the shim rides a :class:`toolsynth.llm.BaseLLMClient` (the
framework's unified client — config, retry and session handling live
there). Because the surface matches, no method module is changed.

DeepSeek accommodations (infra, not method — see the historical module
docstring): (1) a continuation system message, (2) thinking disabled via
``extra_body``, (3) degenerate ``top_p`` clamped to a tiny epsilon.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Optional, Sequence

from toolsynth.llm.base import BaseLLMClient, ChatMessage

# Accommodation 1 (verbatim from the historical module).
DEFAULT_CONTINUATION_SYSTEM_MESSAGE: str = (
    "Continue the user's message verbatim from the exact point it ends. "
    "Output ONLY the continuation. Do NOT add any preamble, introductory sentence, "
    "greeting, heading, acknowledgement, or markdown formatting (no **bold**, no "
    "headers). Reproduce the format of the examples above exactly -- the same "
    "numbering style and field labels -- and keep going in the same list."
)


class CompletionsShim:
    """Exposes ``.create(prompt=..., **params)`` over a BaseLLMClient.

    This is the object bound to :attr:`CompletionsLMClient.completions`.
    Translates the Completions-style call into a chat call on the
    framework client and re-exposes the reply so
    ``response.choices[0].text`` holds the continuation.
    """

    # DeepSeek accepts top_p in (0, 1.0] only; Table-4
    # classification/instance stages pass top_p=0.
    DEGENERATE_TOP_P_FALLBACK: float = 1e-6

    def __init__(
        self,
        client: BaseLLMClient,
        *,
        disable_thinking: bool = True,
        system_message: Optional[str] = DEFAULT_CONTINUATION_SYSTEM_MESSAGE,
    ) -> None:
        self._client = client
        self._disable_thinking = disable_thinking
        self._system_message = system_message

    def create(self, prompt: Any = None, model: Any = None, **kwargs: Any) -> Any:
        # ``model`` (the paper's closed "davinci") is ignored — the client
        # carries the configured backend model.
        if isinstance(prompt, list):
            content = "\n".join(str(p) for p in prompt)
        else:
            content = prompt if prompt is not None else ""
        messages: list[ChatMessage] = []
        if self._system_message:
            messages.append(ChatMessage(role="system", content=self._system_message))
        messages.append(ChatMessage(role="user", content=content))

        # Forward every Table 4 parameter; clamp degenerate top_p (<=0).
        top_p = kwargs.get("top_p")
        if top_p is not None and top_p <= 0:
            kwargs = dict(kwargs)
            kwargs["top_p"] = self.DEGENERATE_TOP_P_FALLBACK
        extra_body = None
        if self._disable_thinking:
            extra_body = {"thinking": {"type": "disabled"}}

        completion = self._client.chat(
            messages,
            temperature=kwargs.get("temperature"),
            top_p=kwargs.get("top_p"),
            max_tokens=kwargs.get("max_tokens"),
            stop=kwargs.get("stop"),
            frequency_penalty=kwargs.get("frequency_penalty"),
            presence_penalty=kwargs.get("presence_penalty"),
            extra_body=extra_body,
        )
        return SimpleNamespace(choices=[SimpleNamespace(text=completion.content)])


class CompletionsLMClient:
    """The LM surface the SELF-INSTRUCT modules call, over a framework client."""

    def __init__(
        self,
        client: BaseLLMClient,
        *,
        disable_thinking: bool = True,
        system_message: Optional[str] = DEFAULT_CONTINUATION_SYSTEM_MESSAGE,
    ) -> None:
        self.client = client
        self.disable_thinking = disable_thinking
        self.system_message = system_message
        self.completions = CompletionsShim(
            client, disable_thinking=disable_thinking, system_message=system_message
        )


__all__ = ["CompletionsLMClient", "CompletionsShim", "DEFAULT_CONTINUATION_SYSTEM_MESSAGE"]
