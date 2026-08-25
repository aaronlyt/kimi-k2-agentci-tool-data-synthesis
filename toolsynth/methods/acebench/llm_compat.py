"""Legacy ``src.llm`` surface over the framework's async client.

The historical module ``2501.12851_ACEBench/src/llm.py`` is RETIRED: the
async DeepSeek spine (``build_client`` / ``chat_complete``) is replaced by
:class:`toolsynth.llm.openai_compat.AsyncOpenAICompatLLMClient`, and its
retry/backoff, typed :class:`toolsynth.llm.LLMCallError` and
empty-``choices`` normalization all live in the core client now. This module
keeps ONLY the historical call signature the ported data/agent modules were
written against, so their code stays verbatim:

.. code-block:: python

    completion = await chat_complete(
        client, messages, model=model, tools=..., temperature=0.7)
    text = completion.choices[0].message.content

The returned completion is an attribute-shaped wrapper (``choices[0].message.
{content, tool_calls}``, OpenAI-SDK style — ``tool_calls`` entries carry
``.id`` / ``.function.name`` / ``.function.arguments``) rebuilt from the
core client's :class:`toolsynth.llm.ChatCompletion` dataclass.

Two accepted divergences, both documented at the call sites too:

* the ``model=`` kwarg is accepted and IGNORED — the core client carries its
  ``model_id`` at construction (one client per role); callers wanting a
  different model for a role inject a different client;
* ``client.chat`` may be SYNC (e.g. ``toolsynth.llm.FakeLLMClient`` in
  tests) — an awaitable result is awaited, anything else is used directly.
"""

from __future__ import annotations

import inspect
from types import SimpleNamespace
from typing import Any, Optional, Sequence

from toolsynth.llm import ChatCompletion, LLMCallError  # noqa: F401  (re-export)

#: Default model name (metadata only — see the module docstring). Matches the
#: historical ``src.llm.DEFAULT_MODEL`` and ``LLMSettings.model``'s default.
DEFAULT_MODEL: str = "deepseek-v4-flash"


def _legacy_tool_calls(tool_calls: Sequence[Any]) -> Any:
    """Rebuild OpenAI-SDK-style tool-call objects (or ``None`` when empty)."""
    if not tool_calls:
        return None
    out = []
    for tc in tool_calls:
        if isinstance(tc, dict):
            fn = tc.get("function", {})
            out.append(SimpleNamespace(
                id=tc.get("id"),
                type="function",
                function=SimpleNamespace(
                    name=fn.get("name"), arguments=fn.get("arguments") or ""),
            ))
        else:  # pragma: no cover - already attribute-shaped
            out.append(tc)
    return out


def _to_legacy_completion(completion: Any) -> Any:
    """Wrap a core :class:`ChatCompletion` in the historical response shape."""
    if isinstance(completion, ChatCompletion):
        content, tool_calls, raw = completion.content, completion.tool_calls, completion.raw
    else:  # pragma: no cover - defensive: anything with .content/.tool_calls
        content = getattr(completion, "content", "") or ""
        tool_calls = getattr(completion, "tool_calls", None)
        raw = getattr(completion, "raw", {})
    message = SimpleNamespace(
        content=content,
        tool_calls=_legacy_tool_calls(tool_calls),
    )
    return SimpleNamespace(
        choices=[SimpleNamespace(index=0, message=message, finish_reason="stop")],
        raw=raw,
    )


async def chat_complete(
    client: Any,
    messages: list[dict[str, Any]],
    *,
    model: str = DEFAULT_MODEL,
    tools: Optional[list[dict[str, Any]]] = None,
    tool_choice: str | dict[str, Any] | None = None,
    response_format: dict[str, Any] | None = None,
    temperature: float = 0.0,
) -> Any:
    """One chat-completion call on the framework's async client (retired spine).

    Same contract as the historical ``src.llm.chat_complete``: a thin
    kwargs-passing wrapper so callers deal with one shape for plain chat,
    tool-calling, and JSON-mode requests. Retry/backoff on transient errors,
    the typed :class:`LLMCallError`, and the empty-``choices`` normalization
    now live in :class:`toolsynth.llm.OpenAICompatLLMClient` (shared by the
    sync and async surfaces) rather than here.

    ``model`` is accepted for signature compatibility and IGNORED (the client
    carries its model id).
    """
    result = client.chat(
        messages,
        tools=tools,
        tool_choice=tool_choice,
        response_format=response_format,
        temperature=temperature,
    )
    if inspect.isawaitable(result):
        result = await result
    return _to_legacy_completion(result)


__all__ = ["DEFAULT_MODEL", "LLMCallError", "chat_complete"]
