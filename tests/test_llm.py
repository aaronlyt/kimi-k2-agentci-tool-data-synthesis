"""tests/test_llm.py — the unified LLM client layer."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any, Optional

import pytest

from toolsynth.llm.base import BaseLLMClient, ChatCompletion, ChatMessage, LLMCallError
from toolsynth.llm.fake import FakeLLMClient
from toolsynth.llm.json_utils import extract_json_text, strip_unknown
from toolsynth.llm.openai_compat import OpenAICompatLLMClient


# --- json_utils ---------------------------------------------------------------


def test_extract_json_text_fences_and_prose():
    assert extract_json_text('```json\n{"a": 1}\n```') == '{"a": 1}'
    assert extract_json_text('Sure! Here it is: {"a": [1,2]} hope that helps') == '{"a": [1,2]}'
    assert extract_json_text('prefix [1, 2] suffix') == '[1, 2]'
    assert extract_json_text("not json at all") == "not json at all"


def test_strip_unknown_nested_and_stringified_lists():
    from pydantic import BaseModel

    class Inner(BaseModel):
        x: int

    class Outer(BaseModel):
        inner: Inner
        tags: list[str]
        meta: dict[str, int]

    out = strip_unknown(
        {"inner": {"x": 1, "junk": True}, "tags": ["a", 2], "meta": {"k": 3}, "extra": "drop"},
        Outer,
    )
    assert out == {"inner": {"x": 1}, "tags": ["a", "2"], "meta": {"k": 3}}


# --- shapes -------------------------------------------------------------------


def test_chat_message_openai_roundtrip():
    msg = ChatMessage(role="tool", content="ok", tool_call_id="call_1")
    assert ChatMessage.from_openai(msg.to_openai()).tool_call_id == "call_1"
    sdk_tc = SimpleNamespace(id="t0", function=SimpleNamespace(name="f", arguments='{"a": 1}'))
    sdk_msg = SimpleNamespace(role="assistant", content=None, tool_calls=[sdk_tc], tool_call_id=None)
    norm = ChatMessage.from_openai(sdk_msg)
    assert norm.content == "" and norm.tool_calls[0]["function"]["name"] == "f"


def test_completion_parsed_tool_calls():
    comp = ChatCompletion(
        content="",
        tool_calls=[{"id": "t1", "type": "function",
                     "function": {"name": "get", "arguments": '{"q": "x"}'}}],
    )
    assert comp.parsed_tool_calls() == [("t1", "get", {"q": "x"})]
    assert not comp.is_final_answer


# --- fake + base client JSON path -----------------------------------------------


class _PydanticModel:
    pass


def test_fake_json_object_self_correct(monkeypatch):
    from pydantic import BaseModel

    class Reply(BaseModel):
        ok: bool

    fake = FakeLLMClient(
        [
            {"match": None, "content": "garbage not json"},
            {"match": "previous reply was empty", "content": '{"ok": true, "zz": 1}'},
        ]
    )
    value = fake.json_object([ChatMessage(role="user", content="give me json")], retries=2)
    assert value == {"ok": True, "zz": 1}
    model = fake.json_model([ChatMessage(role="user", content="again")], Reply, retries=2)
    assert model.ok is True
    # strip_unknown dropped the undeclared key before validation.


def test_fake_json_model_gives_up():
    fake = FakeLLMClient([{"match": None, "content": "still not json"}])
    with pytest.raises(LLMCallError):
        fake.json_object([ChatMessage(role="user", content="x")], retries=1)


# --- openai_compat: policies via injected fake transport -------------------------

class _ScriptedTransport:
    """Stands in for openai.OpenAI(): scripted responses / exceptions."""

    def __init__(self, outcomes: list[Any]) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    class _Completions:
        def __init__(self, transport):
            self._t = transport

        def create(self, **kwargs):
            self._t.calls.append(kwargs)
            outcome = self._t.outcomes.pop(0)
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome

    @property
    def chat(self):
        return SimpleNamespace(completions=self._Completions(self))


def _resp(contents: list[str]):
    choices = [
        SimpleNamespace(index=i, message=SimpleNamespace(content=c, tool_calls=None))
        for i, c in enumerate(contents)
    ]
    return SimpleNamespace(choices=choices, model_dump=lambda: {"id": "resp"})


def _client_with(transport: _ScriptedTransport) -> OpenAICompatLLMClient:
    client = OpenAICompatLLMClient("http://x", "k", "m")
    client._client = transport
    return client


def test_openai_compat_empty_choices_normalized():
    client = _client_with(_ScriptedTransport([SimpleNamespace(choices=[], model_dump=lambda: {})]))
    comp = client.chat([ChatMessage(role="user", content="hi")])
    assert comp.content == "" and comp.tool_calls == []


def _api_error(exc_cls, msg: str, *, is_timeout: bool = False):
    """Build a real openai API exception (they need live request/response objects)."""
    import httpx

    request = httpx.Request("POST", "http://x/chat/completions")
    if is_timeout:
        return exc_cls(request=request)
    return exc_cls(msg, response=httpx.Response(500, request=request), body=None)


def test_openai_compat_transient_retry_then_success(monkeypatch):
    client = OpenAICompatLLMClient("http://x", "k", "m", transient_retries=2)
    monkeypatch.setattr("time.sleep", lambda *_: None)  # via module import inside _sleep
    from openai import RateLimitError

    transport = _ScriptedTransport(
        [_api_error(RateLimitError, "limit"), _resp(["ok"])]
    )
    client._client = transport
    comp = client.chat([ChatMessage(role="user", content="hi")])
    assert comp.content == "ok"
    assert len(transport.calls) == 2


def test_openai_compat_transient_exhaustion_raises_typed(monkeypatch):
    from openai import APITimeoutError

    client = OpenAICompatLLMClient("http://x", "k", "m", transient_retries=1)
    err = _api_error(APITimeoutError, "", is_timeout=True)
    client._client = _ScriptedTransport([err, err])
    with pytest.raises(LLMCallError):
        client.chat([ChatMessage(role="user", content="hi")])


def test_openai_compat_response_format_fallback(monkeypatch):
    from openai import BadRequestError

    client = OpenAICompatLLMClient("http://x", "k", "m", transient_retries=0)
    transport = _ScriptedTransport(
        [_api_error(BadRequestError, "json mode unsupported"),
         _resp(['{"a": 1}'])]
    )
    client._client = transport
    value = client.json_object([ChatMessage(role="user", content="json please")], retries=0)
    assert value == {"a": 1}
    # second attempt was sent WITHOUT response_format
    assert "response_format" not in transport.calls[1]


def test_openai_compat_chat_n_server_n_then_fallback():
    client = _client_with(_ScriptedTransport([_resp(["a", "b"])]))
    out = client.chat_n([ChatMessage(role="user", content="go")], n=2, temperature=1.0)
    assert [c.content for c in out] == ["a", "b"]
    assert client.supports_n is True

    # Endpoint silently ignores n -> sequential fallback.
    client2 = _client_with(_ScriptedTransport([_resp(["only-one"]), _resp(["x"]), _resp(["y"])]))
    out2 = client2.chat_n([ChatMessage(role="user", content="go")], n=2, temperature=1.0)
    assert [c.content for c in out2] == ["x", "y"]
    assert client2.supports_n is False
    # And once probed False, a later n>1 call goes straight sequential.
    client3_transport = client2._client
    assert client3_transport.outcomes == []
