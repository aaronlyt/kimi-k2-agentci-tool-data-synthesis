"""FakeLLMClient — deterministic test double for golden/equivalence tests.

Scripted responses are matched against the last user message's content (a
substring ``match``, or ``None`` for the catch-all default). Raises
``LookupError`` when no scripted response matches so a test fails loudly
rather than silently mocking. Extends the historical k2 fake with
per-call recording for call-order assertions.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any, Optional, Sequence, Union

from toolsynth.llm.base import BaseLLMClient, ChatCompletion, ChatMessage


class FakeLLMClient(BaseLLMClient):
    """A deterministic :class:`BaseLLMClient` driven by a script list.

    Each script entry: ``{"match": str | None, "content": str,
    "tool_calls": [...], "raw": {...}}``. ``match`` is a substring of the
    last user message content; ``None`` = default entry. The *first*
    matching entry wins; a default entry is used only when no explicit
    match applies.
    """

    def __init__(
        self,
        script: Optional[Sequence[dict[str, Any]]] = None,
        *,
        sequential: bool = False,
    ) -> None:
        self._script: list[dict[str, Any]] = list(script or [])
        #: ``sequential=True`` consumes the script FIFO (one entry per call),
        #: ignoring matching — needed when two consecutive calls carry the
        #: same conversation (e.g. a forced ``tools=None`` re-solicit).
        self.sequential = sequential
        self.calls: list[dict[str, Any]] = []

    def add(self, match: Optional[str], content: str = "", *, tool_calls: Optional[list] = None,
            raw: Optional[dict] = None) -> None:
        """Append one scripted response at runtime."""
        self._script.append(
            {"match": match, "content": content, "tool_calls": tool_calls or [], "raw": raw or {}}
        )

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
        # Match against the LAST message's content of any role: single-shot
        # (system, user) calls behave as "last user message" (the historical
        # k2 semantics), while conversation loops re-enter on a trailing
        # ``tool`` observation, letting scripts key on each decision point.
        last_content = messages[-1].content if messages else ""
        if self.sequential:
            if not self._script:
                raise LookupError("FakeLLMClient sequential script exhausted")
            chosen = self._script.pop(0)
        else:
            chosen = None
            default: Optional[dict[str, Any]] = None
            for entry in self._script:
                match = entry.get("match")
                if match is None:
                    default = entry
                    continue
                if match in last_content:
                    chosen = entry
                    break
            if chosen is None:
                chosen = default
        if chosen is None:
            raise LookupError(
                f"FakeLLMClient has no scripted response matching {last_content!r}"
            )
        self.calls.append(
            {
                "last_message": last_content,
                "messages": [m.to_openai() for m in messages],
                "tools": list(tools) if tools else None,
                "response_format": response_format,
                "temperature": temperature,
            }
        )
        return ChatCompletion(
            content=chosen.get("content", ""),
            tool_calls=list(chosen.get("tool_calls", [])),
            raw=dict(chosen.get("raw", {})),
        )


class FakeEmbedder:
    """Deterministic hash-embedding test double (no network, no model).

    Each text maps to a stable unit vector: the sha256 digest of the text
    scaled to ``[0, 1]`` and L2-normalized. Deterministic across processes and
    ``PYTHONHASHSEED`` (hashlib, not ``hash()``), so golden fixtures can
    compare embeddings exactly.
    """

    def __init__(self, dim: int = 32) -> None:
        self.dim = dim

    def embed(self, text: Union[str, list[str]]) -> Union[list[float], list[list[float]]]:
        if isinstance(text, str):
            return self._vector(text)
        return [self._vector(item) for item in text]

    def _vector(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        values = [byte / 255.0 for byte in digest[: self.dim]]
        while len(values) < self.dim:
            values.append(0.0)
        norm = math.sqrt(sum(value * value for value in values)) or 1.0
        return [value / norm for value in values]


__all__ = ["FakeEmbedder", "FakeLLMClient"]
