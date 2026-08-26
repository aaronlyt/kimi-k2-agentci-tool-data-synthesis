"""OpenAILLMClient json_schema -> json_object fallback (gateway compat)."""

from types import SimpleNamespace

import httpx
import openai
import pytest
from pydantic import BaseModel

from toolsynth.methods.k3_kg.config import Config


class Pair(BaseModel):
    question: str
    answer: str


def _config() -> Config:
    return Config(api_key="k", base_url="http://x", llm_model="m")


def _bad_request() -> openai.BadRequestError:
    return openai.BadRequestError(
        "json_schema unsupported",
        response=httpx.Response(400, request=httpx.Request("POST", "http://x")),
        body={"error": {"message": "Supported formats: json_object."}},
    )


class _RejectingParseTransport:
    """chat.completions.parse always 400s; create returns a JSON reply."""

    def __init__(self, reply: str) -> None:
        self.create_calls: list[dict] = []
        self._reply = reply

        class _Completions:
            def __init__(self, outer) -> None:
                self._outer = outer

            def parse(self, **kwargs):
                raise _bad_request()

            def create(self, **kwargs):
                self._outer.create_calls.append(kwargs)
                msg = SimpleNamespace(content=self._outer._reply)
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=msg, refusal=None)])

        self.chat = SimpleNamespace(completions=_Completions(self))


def test_json_schema_rejection_falls_back_to_json_object():
    from toolsynth.methods.k3_kg.operators.llm_client import OpenAILLMClient

    transport = _RejectingParseTransport(
        '{"question": "q?", "answer": "a."}'
    )
    client = OpenAILLMClient(_config(), client=transport)
    result = client.chat(
        [{"role": "user", "content": "make a pair"}], response_format=Pair
    )
    assert isinstance(result, Pair)
    assert (result.question, result.answer) == ("q?", "a.")
    # The degraded call must carry json_object + the schema in the messages.
    call = transport.create_calls[0]
    assert call["response_format"] == {"type": "json_object"}
    schema_prompt = call["messages"][-1]["content"]
    assert "JSON Schema" in schema_prompt and "question" in schema_prompt


def test_fenced_reply_is_stripped_before_validation():
    from toolsynth.methods.k3_kg.operators.llm_client import OpenAILLMClient

    transport = _RejectingParseTransport(
        '```json\n{"question": "q2?", "answer": "a2."}\n```'
    )
    client = OpenAILLMClient(_config(), client=transport)
    result = client.chat(
        [{"role": "user", "content": "make a pair"}], response_format=Pair
    )
    assert isinstance(result, Pair) and result.answer == "a2."


def test_nonvalidating_reply_raises_loud_refusal():
    from toolsynth.methods.k3_kg.operators.llm_client import (
        OpenAILLMClient, StructuredOutputRefusal,
    )

    transport = _RejectingParseTransport("not json at all")
    client = OpenAILLMClient(_config(), client=transport)
    with pytest.raises(StructuredOutputRefusal, match="Pair"):
        client.chat(
            [{"role": "user", "content": "make a pair"}], response_format=Pair
        )
