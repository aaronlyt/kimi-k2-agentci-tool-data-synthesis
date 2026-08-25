"""Legacy-``LLMClient.generate`` surface over the framework BaseLLMClient.

The historical ToolACE modules program against a single-string prompt API
(``llm.generate(prompt, temperature=..., max_tokens=..., n=..., response_format=...)
-> list[GenerationResult]``, one result per requested sample -- see
``ToolACE/src/toolace/llm_client.py``). The toolsynth unification replaces that
client with :class:`toolsynth.llm.BaseLLMClient` (chat-shaped, ``chat`` /
``chat_n`` with the server-``n`` probe + sequential fallback). This module is
the thin adapter the ported TSS/SDG/DLG modules call, so the algorithm code
keeps its historical control flow while every HTTP decision (retries, the
``n>1`` probe, JSON-mode best-effort) lives in the framework client:

* :func:`complete` -- one single-string sample (legacy ``generate(..., n=1)``).
* :func:`complete_n` -- ``n`` independent samples (legacy ``generate(..., n=k)``;
  routes through :meth:`BaseLLMClient.chat_n`, the ToolACE probe + sequential
  fallback's canonical home).
"""

from __future__ import annotations

from typing import Optional, Sequence

from toolsynth.llm.base import BaseLLMClient, ChatCompletion, ChatMessage


def _messages(prompt: str) -> list[ChatMessage]:
    """The legacy client sent ``[{"role": "user", "content": prompt}]``."""
    return [ChatMessage(role="user", content=prompt)]


def complete(
    client: BaseLLMClient,
    prompt: str,
    *,
    temperature: float,
    max_tokens: int,
    response_format: Optional[dict] = None,
) -> str:
    """One sample for ``prompt`` -> the assistant text ("" on empty content).

    Mirrors ``results = llm.generate(prompt, ..., n=1); results[0].text if
    results else ""`` from the legacy modules (the normalization of a ``None``
    endpoint content to ``""`` moved into :class:`ChatCompletion`).
    """
    completion: ChatCompletion = client.chat(
        _messages(prompt),
        temperature=temperature,
        max_tokens=max_tokens,
        response_format=response_format,
    )
    return completion.content


def complete_n(
    client: BaseLLMClient,
    prompt: str,
    *,
    temperature: float,
    max_tokens: int,
    n: int,
    response_format: Optional[dict] = None,
) -> list[str]:
    """``n`` independent samples for ``prompt`` -> the assistant texts.

    Mirrors ``llm.generate(prompt, ..., n=k)``: the framework
    :meth:`BaseLLMClient.chat_n` tries server-side ``n`` once (probing and
    caching ``supports_n``) and falls back to ``k`` sequential single-sample
    calls -- the exact semantics of the legacy ``LLMClient.generate`` n>1 path.
    """
    completions: Sequence[ChatCompletion] = client.chat_n(
        _messages(prompt),
        n=n,
        temperature=temperature,
        response_format=response_format,
        max_tokens=max_tokens,
    )
    return [c.content for c in completions]


__all__ = ["complete", "complete_n"]
