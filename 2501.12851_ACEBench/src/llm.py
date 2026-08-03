"""The shared DeepSeek chat-completions client — the single model interface.

This module is the ONE place the package talks to an LLM. Both the Agent
multi-agent loop (:mod:`src.agent.loop`, Alg-7) and the data construction /
quality-inspection pipeline (:mod:`src.data.construction`, :mod:`src.data.quality`,
Alg-9) import :func:`chat_complete` and :func:`build_client` from here, so the
two halves of the package use the SAME mechanism (resolving the prior split
where the Agent loop used the OpenAI Agents SDK while the data pipeline used
raw chat-completions).

DeepSeek's API is **OpenAI-compatible** and is driven through the ``openai``
python SDK pointed at DeepSeek's base URL (no OpenAI Agents SDK is used).
Verified against the official docs:
  - tool calls:    https://api-docs.deepseek.com/zh-cn/guides/tool_calls
  - JSON output:   https://api-docs.deepseek.com/zh-cn/guides/json_mode
  - multi-round:   https://api-docs.deepseek.com/zh-cn/guides/multi_round_chat

Contract (verbatim from the docs):
  - client:  ``AsyncOpenAI(api_key=<DEEPSEEK_API_KEY>,
                            base_url="https://api.deepseek.com")``
  - model:   ``deepseek-v4-flash`` (``deepseek-chat`` was retired 2026-07-24;
              ``deepseek-v4-pro`` is the higher-tier alternative)
  - tools:   ``tools=[{"type":"function","function":{"name","description",
              "parameters":{"type":"object","properties":{...},"required":[...]}}}]``
  - tool_calls in the response live at
              ``resp.choices[0].message.tool_calls``; each has ``.id``,
              ``.function.name``, ``.function.arguments`` (a JSON **string**)
  - continue a tool call: append the assistant message, then one
              ``{"role":"tool","tool_call_id":<id>,"content":<result_str>}``
  - JSON mode: ``response_format={"type":"json_object"}`` (prompt must mention
              "json"); content at ``resp.choices[0].message.content``
  - multi-round is stateless: the full ``messages`` history is sent each call

No ``agents`` (OpenAI Agents SDK) import lives in this module or, after the
migration, anywhere else in the package.
"""

from __future__ import annotations

import asyncio
import os
import random
import types
from typing import Any

import openai
from openai import AsyncOpenAI

#: Default DeepSeek model. The paper fixes the user-simulator to ``gpt-4o``
#: (§3.2.3 line 109); this implementation standardizes on DeepSeek across all
#: roles, so every model parameter defaults to this value and remains
#: overridable per call. ``deepseek-v4-pro`` is the higher-tier alternative.
DEFAULT_MODEL: str = "deepseek-v4-flash"

#: DeepSeek's OpenAI-compatible API root.
DEFAULT_BASE_URL: str = "https://api.deepseek.com"

#: Environment variable holding the DeepSeek API key (read when ``build_client``
#: is called without an explicit ``api_key``).
API_KEY_ENV_VAR: str = "DEEPSEEK_API_KEY"


class LLMCallError(RuntimeError):
    """Raised when a chat-completion call fails permanently.

    Wraps the underlying ``openai`` error via ``raise ... from`` after retries
    are exhausted (transient errors: rate-limit / network / 5xx) or immediately
    (non-transient ``openai.APIError``). Callers catch ONE exception type
    instead of the openai error zoo. Uncaught, it aborts the in-flight build /
    dialogue — the contract every caller already assumed (a failed LLM call ends
    the run); the difference is they can now catch it deliberately.
    """


#: Transient openai errors worth retrying (rate-limit / network / server-side).
#: Built defensively so a name absent in some openai version does not break
#: import — the bare ``openai.APIError`` fallback still catches the rest.
_RETRYABLE: tuple[type[BaseException], ...] = tuple(
    exc for exc in (
        getattr(openai, "APITimeoutError", None),
        getattr(openai, "APIConnectionError", None),
        getattr(openai, "RateLimitError", None),
        getattr(openai, "InternalServerError", None),
    ) if exc is not None
)

#: Max retry attempts on a transient error (total attempts = 1 + _MAX_RETRIES).
_MAX_RETRIES: int = 3


def _backoff_delay(attempt: int) -> float:
    """Exponential backoff + small jitter for ``attempt`` (0-indexed).

    0.5, 1.0, 2.0, ... seconds plus 0–0.25s jitter. Tests monkeypatch this to
    0.0 to keep retry assertions fast and deterministic.
    """
    return 0.5 * (2 ** attempt) + random.random() * 0.25


def _empty_completion() -> Any:
    """A synthetic completion with one empty-text choice (no tool_calls).

    Some safety / overloaded responses return HTTP 200 with an empty ``choices``
    list (spec-violating but observed). Normalizing to this lets every call
    site keep doing ``completion.choices[0].message.content`` without an
    IndexError; ``content`` is ``""`` and ``tool_calls`` is ``None``, so callers
    that branch on tool_calls treat it as a plain (empty) text reply.
    """
    return types.SimpleNamespace(choices=[
        types.SimpleNamespace(
            index=0,
            message=types.SimpleNamespace(content="", tool_calls=None),
            finish_reason="stop",
        )
    ])


def build_client(
    api_key: str | None = None,
    base_url: str = DEFAULT_BASE_URL,
) -> AsyncOpenAI:
    """Construct the async DeepSeek (OpenAI-compatible) client.

    ``api_key`` defaults to ``$DEEPSEEK_API_KEY``. The client is returned to the
    caller, which owns its lifetime; nothing in the package instantiates a
    client at import time (so importing the package is side-effect-free and
    needs no API key).
    """
    resolved = api_key if api_key is not None else os.environ.get(API_KEY_ENV_VAR, "")
    return AsyncOpenAI(api_key=resolved, base_url=base_url)


async def chat_complete(
    client: AsyncOpenAI,
    messages: list[dict[str, Any]],
    *,
    model: str = DEFAULT_MODEL,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: str | dict[str, Any] | None = None,
    response_format: dict[str, Any] | None = None,
    temperature: float = 0.0,
) -> Any:
    """One DeepSeek chat-completion call; returns the raw completion object.

    A thin kwargs-passing wrapper over
    ``client.chat.completions.create(...)`` so callers deal with one shape for
    plain chat, tool-calling, and JSON-mode requests.

    Parameters
    ----------
    client:
        An :class:`openai.AsyncOpenAI` pointed at DeepSeek (see
        :func:`build_client`). Injected by the caller.
    messages:
        The full conversation history (DeepSeek multi-round is stateless — the
        whole history is sent every call; see the multi-round doc).
    model:
        Defaults to :data:`DEFAULT_MODEL` (``deepseek-v4-flash``).
    tools:
        DeepSeek tool definitions —
        ``[{"type":"function","function":{"name","description","parameters"}}]``.
        When set, the response may carry ``choices[0].message.tool_calls``.
    tool_choice:
        Optional ``tool_choice`` (``"auto"`` / ``"none"`` / a specific tool). By
        default DeepSeek chooses (auto), which is what a tool-use benchmark
        wants: the model decides when (and whether) to call.
    response_format:
        Optional ``{"type":"json_object"}`` to force JSON output (the prompt
        must mention "json" per the JSON-mode doc). Used by the Alg-9 quality
        judge for a structured verdict.
    temperature:
        Defaults to ``0.0`` (deterministic) — appropriate for graders / judges;
        callers that want varied generation (the construction generator, the
        user-simulator) pass a higher value.

    Returns
    -------
    ChatCompletion
        The raw response. Text is at ``choices[0].message.content``; tool calls
        at ``choices[0].message.tool_calls``. A 200 response with an empty
        ``choices`` list (some safety/overload responses) is normalized to a
        synthetic empty-text completion so the access cannot IndexError.

    Raises
    ------
    LLMCallError
        On a non-transient ``openai`` error, or after retries are exhausted on a
        transient one (rate-limit / network / 5xx). Carries the last underlying
        error as ``__cause__``.
    """
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
    }
    if tools is not None:
        kwargs["tools"] = tools
    if tool_choice is not None:
        kwargs["tool_choice"] = tool_choice
    if response_format is not None:
        kwargs["response_format"] = response_format
    # Retry transient errors (rate-limit / network / 5xx) with exponential
    # backoff, then raise a typed LLMCallError so callers catch one type; non-
    # transient openai errors fail fast. Normalize an empty-`choices` response
    # to an empty-text completion so call sites' ``choices[0]`` access stays
    # IndexError-safe.
    last_error: BaseException | None = None
    for attempt in range(_MAX_RETRIES + 1):
        try:
            completion = await client.chat.completions.create(**kwargs)
        except _RETRYABLE as exc:
            last_error = exc
            if attempt < _MAX_RETRIES:
                await asyncio.sleep(_backoff_delay(attempt))
                continue
            raise LLMCallError(
                f"chat_complete failed after {_MAX_RETRIES + 1} transient "
                f"attempts: {exc}") from exc
        except openai.APIError as exc:
            raise LLMCallError(f"chat_complete failed: {exc}") from exc
        if not getattr(completion, "choices", None):
            return _empty_completion()
        return completion
    raise LLMCallError("chat_complete exhausted retries") from last_error  # pragma: no cover
