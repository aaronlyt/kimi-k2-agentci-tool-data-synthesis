"""Chat message shapes + the ``BaseLLMClient`` abstract base.

``ChatMessage`` / ``ChatCompletion`` mirror the OpenAI chat-completion
schema (as the historical k2 client did) so any OpenAI-compatible endpoint
serves every method through thin adapters. ``tool_calls`` entries keep the
OpenAI shape ``{"id", "type", "function": {"name", "arguments"}}`` where
``arguments`` is a JSON *string*.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence, Type, TypeVar

from pydantic import BaseModel, ValidationError

from toolsynth.llm.json_utils import extract_json_text, short_validation_error, strip_unknown

T = TypeVar("T", bound=BaseModel)


@dataclass(frozen=True)
class ChatMessage:
    """A single chat-completion message (OpenAI shape)."""

    role: str
    content: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    tool_call_id: Optional[str] = None

    @classmethod
    def from_openai(cls, message: Any) -> "ChatMessage":
        """Normalize an SDK / dict message (``tool_calls`` encoded if SDK objects)."""
        if isinstance(message, cls):
            return message
        if isinstance(message, dict):
            role = message.get("role", "")
            content = message.get("content") or ""
            tool_calls = list(message.get("tool_calls") or [])
            return cls(role=role, content=content, tool_calls=tool_calls,
                       tool_call_id=message.get("tool_call_id"))
        tool_calls = []
        for tc in getattr(message, "tool_calls", None) or []:
            if isinstance(tc, dict):
                tool_calls.append(tc)
            else:
                fn = tc.function
                tool_calls.append({
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": fn.name, "arguments": fn.arguments},
                })
        return cls(
            role=getattr(message, "role", ""),
            content=getattr(message, "content", None) or "",
            tool_calls=tool_calls,
            tool_call_id=getattr(message, "tool_call_id", None),
        )

    def to_openai(self) -> dict[str, Any]:
        """Encode for a chat-completions request (OpenAI-compatible)."""
        out: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.tool_calls:
            out["tool_calls"] = list(self.tool_calls)
        if self.tool_call_id is not None:
            out["tool_call_id"] = self.tool_call_id
        return out


@dataclass(frozen=True)
class ChatCompletion:
    """The return value of :meth:`BaseLLMClient.chat`."""

    content: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def is_final_answer(self) -> bool:
        """Non-empty ``content`` with no tool calls = a final conversational turn."""
        return bool(self.content) and not self.tool_calls

    def parsed_tool_calls(self) -> list[tuple[str, str, dict[str, Any]]]:
        """``(tool_call_id, name, parsed_arguments)`` per tool call (arguments JSON-decoded)."""
        out: list[tuple[str, str, dict[str, Any]]] = []
        for tc in self.tool_calls:
            fn = tc.get("function", {})
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            out.append((tc.get("id", ""), fn.get("name", ""), args))
        return out


class LLMCallError(RuntimeError):
    """A chat-completion call failed permanently (after retries, if any)."""


class BaseLLMClient(ABC):
    """The abstract chat-completion client every method programs against.

    Subclasses implement :meth:`chat`; the structured-output helpers
    (:meth:`json_object`, :meth:`json_model`) are concrete here so the
    OpenAI-compatible client and the test fake share one self-correcting
    JSON path.
    """

    #: Default temperature for plain calls (None = endpoint default).
    default_temperature: Optional[float] = None

    @abstractmethod
    def chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        tools: Optional[Sequence[dict[str, Any]]] = None,
        tool_choice: Optional[str] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        stop: Optional[Sequence[str]] = None,
        frequency_penalty: Optional[float] = None,
        presence_penalty: Optional[float] = None,
        response_format: Optional[dict[str, Any]] = None,
        max_tokens: Optional[int] = None,
        extra_body: Optional[dict[str, Any]] = None,
    ) -> ChatCompletion:
        """Return one chat completion.

        The non-OpenAI-standard ``extra_body`` carries provider extensions
        (e.g. DeepSeek's ``{"thinking": {"type": "disabled"}}``).
        """

    def chat_n(
        self,
        messages: Sequence[ChatMessage],
        *,
        n: int,
        temperature: Optional[float] = None,
        response_format: Optional[dict[str, Any]] = None,
        max_tokens: Optional[int] = None,
    ) -> list[ChatCompletion]:
        """``n`` independent samples (default: sequential single calls)."""
        return [
            self.chat(
                messages,
                temperature=temperature,
                response_format=response_format,
                max_tokens=max_tokens,
            )
            for _ in range(n)
        ]

    def text(
        self,
        system: str,
        user: str,
        *,
        temperature: Optional[float] = None,
        tools: Optional[Sequence[dict[str, Any]]] = None,
        tool_choice: Optional[str] = None,
    ) -> ChatCompletion:
        """One plain call with a system + user turn."""
        return self.chat(
            [
                ChatMessage(role="system", content=system),
                ChatMessage(role="user", content=user),
            ],
            tools=tools,
            tool_choice=tool_choice,
            temperature=self.default_temperature if temperature is None else temperature,
        )

    def json_object(
        self,
        messages: Sequence[ChatMessage],
        *,
        retries: int = 2,
        temperature: Optional[float] = None,
    ) -> Any:
        """One ``json_object``-mode call; return the parsed JSON value.

        Reasoning models occasionally return empty/garbage content; the
        validation error is fed back as a user nudge for up to ``retries``
        self-correction rounds (k2 ``adapters/_base`` semantics).
        """
        base = list(messages)
        err: Optional[str] = None
        for _ in range(retries + 1):
            attempt = base
            if err is not None:
                attempt = base + [
                    ChatMessage(
                        role="user",
                        content=(
                            f"Your previous reply was empty or not valid JSON ({err}). "
                            "Reply with ONLY a JSON object, nothing else."
                        ),
                    )
                ]
            comp = self.chat(
                attempt,
                temperature=self.default_temperature if temperature is None else temperature,
                response_format={"type": "json_object"},
            )
            try:
                return json.loads(extract_json_text(comp.content))
            except (json.JSONDecodeError, ValueError) as exc:
                err = str(exc)
        raise LLMCallError(f"no valid JSON after {retries + 1} attempt(s); last error: {err}")

    def json_model(
        self,
        messages: Sequence[ChatMessage],
        model_cls: Type[T],
        *,
        retries: int = 2,
        temperature: Optional[float] = None,
    ) -> T:
        """Call → parse JSON → strip unknown keys → validate to ``model_cls``.

        On a parse or validation failure the error is fed back into the next
        attempt so the model self-corrects (k2 ``adapters/_base`` semantics).
        """
        base = list(messages)
        err: Optional[str] = None
        for _ in range(retries + 1):
            attempt = base
            if err is not None:
                attempt = base + [
                    ChatMessage(
                        role="user",
                        content=(
                            f"Your previous reply failed validation:\n{err}\n"
                            "Return ONLY a JSON object matching the schema exactly."
                        ),
                    )
                ]
            try:
                obj = self.json_object(attempt, retries=retries, temperature=temperature)
            except LLMCallError as exc:
                err = str(exc)
                continue
            try:
                return model_cls.model_validate(strip_unknown(obj, model_cls))
            except ValidationError as exc:
                err = short_validation_error(exc)
        raise LLMCallError(
            f"no valid {model_cls.__name__} after {retries + 1} attempt(s); last error: {err}"
        )


__all__ = [
    "BaseLLMClient",
    "ChatCompletion",
    "ChatMessage",
    "LLMCallError",
]
