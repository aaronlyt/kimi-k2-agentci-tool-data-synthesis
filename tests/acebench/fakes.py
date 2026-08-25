"""Shared offline fakes for the ACEBench method tests (no API key, no network).

The historical suite stubbed the OpenAI-shaped ``client.chat.completions.
create`` surface; the ported code talks to the framework client surface
(``await client.chat(messages, **kwargs) -> ChatCompletion``, consumed
through :mod:`toolsynth.methods.acebench.llm_compat`). These fakes reproduce
the same scripted-responder pattern at the new surface:

* :class:`FakeAsyncClient` — a responder ``f(messages, kwargs) -> str``
  decides the canned ``content`` per call (the legacy ``FakeClient`` role);
* :func:`json_stub_client` — always returns ``json.dumps(payload)``;
* :class:`ScriptedAsyncClient` — returns/raises a fixed response sequence,
  counting calls in ``state["i"]`` (the legacy ``_scripted_client`` role);
* :func:`tool_call` — one OpenAI-dict-shape tool call for scripted replies.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Optional

from toolsynth.llm.base import ChatCompletion


def tool_call(name: str, arguments: str = "{}") -> dict[str, Any]:
    """One OpenAI-dict-shape tool call (``arguments`` is a JSON string)."""
    return {
        "id": f"call_{name}",
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


class FakeAsyncClient:
    """A deterministic fake over the framework client's ``chat`` surface.

    ``responder(messages, kwargs) -> str`` decides the canned content for each
    call, so a single stub can drive the plan / user / assistant / tool agents
    of the 3-agent loop in the right order regardless of plan length.
    """

    def __init__(self, responder: Callable[[list, dict], str]) -> None:
        self._responder = responder
        self.calls: list[dict[str, Any]] = []

    async def chat(self, messages, **kwargs: Any) -> ChatCompletion:
        self.calls.append({
            "messages": [dict(m) for m in messages],
            **kwargs,
        })
        return ChatCompletion(
            content=self._responder(list(messages), kwargs), tool_calls=[], raw={})


def json_stub_client(payload: Any) -> FakeAsyncClient:
    """A FakeAsyncClient that always returns ``json.dumps(payload)`` (JSON mode)."""
    blob = json.dumps(payload, ensure_ascii=False)
    return FakeAsyncClient(lambda messages, kwargs: blob)


class ScriptedAsyncClient:
    """A fake whose ``chat`` returns/raises ``responses`` in order.

    Each entry is either a ``BaseException`` (raised) or a
    :class:`~toolsynth.llm.ChatCompletion` (returned). The last entry clamps
    (repeats) once the script is exhausted. ``state['i']`` counts calls.
    """

    def __init__(self, responses: list[Any]) -> None:
        self._responses = responses
        self.state: dict[str, int] = {"i": 0}

    async def chat(self, messages, **kwargs: Any) -> ChatCompletion:
        idx = min(self.state["i"], len(self._responses) - 1)
        self.state["i"] += 1
        item = self._responses[idx]
        if isinstance(item, BaseException):
            raise item
        return item


def completion(text: str = "",
               tool_calls: Optional[list[dict[str, Any]]] = None) -> ChatCompletion:
    """One completion; ``tool_calls`` entries are :func:`tool_call` dicts."""
    return ChatCompletion(content=text, tool_calls=tool_calls or [], raw={})
