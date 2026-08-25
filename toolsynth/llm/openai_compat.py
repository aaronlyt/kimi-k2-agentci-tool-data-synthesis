"""The OpenAI-compatible client — the one production :class:`BaseLLMClient`.

Merges the best capabilities of the five historical clients (see the
package docstring). Sync :class:`OpenAICompatLLMClient` plus an async
wrapper :class:`AsyncOpenAICompatLLMClient` for the ACEBench-style
async paths (the async wrapper reuses the sync client's policy via
``asyncio.to_thread`` so both share one retry/``n``/``response_format``
implementation).
"""

from __future__ import annotations

import asyncio
import random
from typing import Any, Optional, Sequence

from toolsynth.llm.base import (
    BaseLLMClient,
    ChatCompletion,
    ChatMessage,
    LLMCallError,
)

#: Transient openai errors worth retrying (rate-limit / network / server-side).
#: Built defensively so a name absent in some openai version does not break
#: import; ``openai.APIError`` below still catches the rest as non-transient.
_RETRYABLE: tuple[type[BaseException], ...] = ()


def _retryable_errors() -> tuple[type[BaseException], ...]:
    global _RETRYABLE
    if _RETRYABLE:
        return _RETRYABLE
    import openai

    _RETRYABLE = tuple(
        exc
        for exc in (
            getattr(openai, "APITimeoutError", None),
            getattr(openai, "APIConnectionError", None),
            getattr(openai, "RateLimitError", None),
            getattr(openai, "InternalServerError", None),
        )
        if exc is not None
    )
    return _RETRYABLE


def _backoff_delay(attempt: int) -> float:
    """Exponential backoff + jitter: 0.5, 1.0, 2.0, ... seconds (ACEBench)."""
    return 0.5 * (2**attempt) + random.random() * 0.25


class OpenAICompatLLMClient(BaseLLMClient):
    """OpenAI-compatible endpoint client; HTTP session created lazily.

    Constructing the client does no I/O and requires no ``openai`` install
    (imported lazily on first call), so method packages import freely.
    """

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model_id: str,
        *,
        timeout: float = 180.0,
        sdk_max_retries: int = 5,
        transient_retries: int = 3,
        supports_n: Optional[bool] = None,
        extra_headers: Optional[dict[str, str]] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model_id = model_id
        self.timeout = timeout
        self.sdk_max_retries = sdk_max_retries
        self.transient_retries = transient_retries
        # ``supports_n`` starts unknown (None) and is probed on the first
        # ``n>1`` request; once probed the outcome is cached (ToolACE).
        self.supports_n = supports_n
        self.extra_headers = dict(extra_headers) if extra_headers else {}
        self._client: Any = None

    # --- session -------------------------------------------------------------

    def _session(self) -> Any:
        if self._client is None:
            try:
                from openai import OpenAI  # type: ignore[import-not-found]
            except ImportError as exc:  # pragma: no cover - env-dependent
                raise LLMCallError(
                    "OpenAICompatLLMClient requires the 'openai' package; "
                    "install it or inject a FakeLLMClient for tests."
                ) from exc
            self._client = OpenAI(
                base_url=self.base_url,
                api_key=self.api_key,
                timeout=self.timeout,
                max_retries=self.sdk_max_retries,
                default_headers=self.extra_headers or None,
            )
        return self._client

    # --- request with retry / response_format fallback ------------------------

    def _create(self, payload: dict[str, Any]) -> Any:
        """One ``chat.completions.create`` with transient retry + JSON-mode fallback.

        * transient errors (timeout / connection / rate limit / 5xx) retry up
          to ``transient_retries`` times with exponential backoff, then raise
          :class:`LLMCallError` (ACEBench);
        * non-transient ``openai.APIError`` fails fast as :class:`LLMCallError`;
        * a failure while ``response_format`` is set retries once WITHOUT it
          (some reasoning models reject the parameter — ToolACE), letting the
          caller's parse+retry absorb a non-conformant reply.
        """
        import openai

        kwargs = self._build_kwargs(payload)
        last_error: Optional[BaseException] = None
        for attempt in range(self.transient_retries + 1):
            try:
                return self._session().chat.completions.create(**kwargs)
            except _retryable_errors() as exc:
                last_error = exc
                if attempt < self.transient_retries:
                    self._sleep(_backoff_delay(attempt))
                    continue
                raise LLMCallError(
                    f"chat failed after {self.transient_retries + 1} transient attempts: {exc}"
                ) from exc
            except openai.APIError as exc:
                if payload.get("response_format") is not None:
                    # Best-effort JSON mode: retry once without response_format.
                    kwargs.pop("response_format", None)
                    try:
                        return self._session().chat.completions.create(**kwargs)
                    except openai.APIError as exc2:
                        raise LLMCallError(f"chat failed: {exc2}") from exc2
                raise LLMCallError(f"chat failed: {exc}") from exc
        raise LLMCallError("chat exhausted retries") from last_error  # pragma: no cover

    def _sleep(self, seconds: float) -> None:
        import time

        time.sleep(seconds)

    def _build_kwargs(self, payload: dict[str, Any]) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self.model_id,
            "messages": [m.to_openai() if isinstance(m, ChatMessage) else dict(m)
                         for m in payload["messages"]],
            "temperature": payload.get("temperature"),
        }
        for key in ("tools", "tool_choice", "response_format", "max_tokens", "n", "logprobs",
                    "top_logprobs", "top_p", "stop", "frequency_penalty", "presence_penalty",
                    "extra_body"):
            if payload.get(key) is not None:
                kwargs[key] = payload[key]
        return kwargs

    # --- completion mapping -----------------------------------------------------

    @staticmethod
    def _to_completion(response: Any) -> ChatCompletion:
        choices = getattr(response, "choices", None)
        if not choices:
            # A 200 response with an empty choices list (some safety/overload
            # responses) normalizes to an empty-text completion (ACEBench).
            return ChatCompletion(content="", tool_calls=[], raw={})
        message = choices[0].message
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
        raw = response.model_dump() if hasattr(response, "model_dump") else {}
        return ChatCompletion(
            content=getattr(message, "content", None) or "",
            tool_calls=tool_calls,
            raw=raw,
        )

    # --- BaseLLMClient ----------------------------------------------------------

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
        payload: dict[str, Any] = {
            "messages": list(messages),
            "temperature": self.default_temperature if temperature is None else temperature,
        }
        for key, value in (
            ("tools", tools),
            ("tool_choice", tool_choice),
            ("response_format", response_format),
            ("max_tokens", max_tokens),
            ("top_p", top_p),
            ("stop", stop),
            ("frequency_penalty", frequency_penalty),
            ("presence_penalty", presence_penalty),
            ("extra_body", extra_body),
        ):
            if value is not None:
                payload[key] = value
        return self._to_completion(self._create(payload))

    def chat_n(
        self,
        messages: Sequence[ChatMessage],
        *,
        n: int,
        temperature: Optional[float] = None,
        response_format: Optional[dict[str, Any]] = None,
        max_tokens: Optional[int] = None,
    ) -> list[ChatCompletion]:
        """``n`` samples: try server-side ``n`` once, else sequential fallback (ToolACE)."""
        if n <= 1:
            return [
                self.chat(
                    messages,
                    temperature=temperature,
                    response_format=response_format,
                    max_tokens=max_tokens,
                )
            ]
        payload: dict[str, Any] = {
            "messages": list(messages),
            "temperature": self.default_temperature if temperature is None else temperature,
            "n": n,
        }
        if response_format is not None:
            payload["response_format"] = response_format
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if self.supports_n is not False:
            try:
                response = self._create(dict(payload))
                completions = [
                    self._to_completion_from_choice(response, idx)
                    for idx in range(len(getattr(response, "choices", []) or []))
                ]
                if len(completions) == n:
                    if self.supports_n is None:
                        self.supports_n = True
                    return completions
                # Short return: endpoint silently ignored part of n.
            except LLMCallError:
                pass  # endpoint rejected server-side n; fall through
            self.supports_n = False
        # Sequential fallback: n independent single-sample calls.
        return [
            self.chat(
                messages,
                temperature=temperature,
                response_format=response_format,
                max_tokens=max_tokens,
            )
            for _ in range(n)
        ]

    def _to_completion_from_choice(self, response: Any, idx: int) -> ChatCompletion:
        """Map one choice of a multi-choice response into a ChatCompletion."""
        choice = response.choices[idx]
        message = choice.message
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
        return ChatCompletion(
            content=getattr(message, "content", None) or "",
            tool_calls=tool_calls,
            raw={"index": idx},
        )


class AsyncOpenAICompatLLMClient:
    """Async facade over :class:`OpenAICompatLLMClient` for async method paths.

    Every call is dispatched to the sync client via ``asyncio.to_thread``
    so both surfaces share the exact retry / ``n`` / ``response_format``
    policy (ACEBench's async loop keeps its execution model without a
    second policy implementation).
    """

    def __init__(self, client: OpenAICompatLLMClient) -> None:
        self._client = client

    async def chat(self, messages, **kwargs: Any) -> ChatCompletion:
        return await asyncio.to_thread(self._client.chat, messages, **kwargs)

    async def chat_n(self, messages, *, n: int, **kwargs: Any) -> list[ChatCompletion]:
        return await asyncio.to_thread(self._client.chat_n, messages, n=n, **kwargs)

    async def json_object(self, messages, **kwargs: Any) -> Any:
        return await asyncio.to_thread(self._client.json_object, messages, **kwargs)

    async def json_model(self, messages, model_cls, **kwargs: Any) -> Any:
        return await asyncio.to_thread(self._client.json_model, messages, model_cls, **kwargs)


__all__ = ["AsyncOpenAICompatLLMClient", "OpenAICompatLLMClient"]
