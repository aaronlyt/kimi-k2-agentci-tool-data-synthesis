"""Shared helpers for the DeepSeek-backed adapters (integration glue).

Holds one :class:`~k2_agentic.llm_client.OpenAICompatibleLLMClient` (the
shipped, lazy-session OpenAI-compatible client) and three helpers every
adapter builds on:

* :meth:`DeepSeekBase.text` — one plain chat-completion call.
* :meth:`DeepSeekBase.json_object` — one call in DeepSeek ``json_object``
  mode, returning parsed JSON.
* :meth:`DeepSeekBase.json_model` — call → parse JSON → strip unknown keys →
  validate to a pydantic model, with up to ``retries`` self-correction
  rounds (feeds the validation error back into the prompt).

DeepSeek's OpenAI-compatible endpoint supports ``response_format`` of type
``json_object`` (not strict ``json_schema``), so a schema is conveyed in the
prompt and validated downstream by pydantic. The method schemas use
``extra="forbid"``, so :func:`strip_unknown` recursively drops keys the model
does not recognise before validation.
"""

from __future__ import annotations

import json
import re
import typing
from typing import Any, Optional, Type, TypeVar

from pydantic import BaseModel, ValidationError

from k2_agentic.llm_client import ChatCompletion, ChatMessage, OpenAICompatibleLLMClient

T = TypeVar("T", bound=BaseModel)

_DEFAULT_TEMPERATURE = 0.2
_JSON_RETRIES = 2


class DeepSeekBase:
    """One OpenAI-compatible client + shared text/json helpers."""

    def __init__(
        self,
        client: OpenAICompatibleLLMClient,
        *,
        temperature: float = _DEFAULT_TEMPERATURE,
    ) -> None:
        self.client = client
        self.temperature = temperature

    # --- low-level chat ----------------------------------------------------

    def chat(
        self,
        messages: list[ChatMessage],
        *,
        tools: Optional[list[dict[str, Any]]] = None,
        tool_choice: Optional[str] = None,
        temperature: Optional[float] = None,
        response_format: Optional[dict[str, Any]] = None,
    ) -> ChatCompletion:
        return self.client.chat(
            messages,
            tools=tools,
            tool_choice=tool_choice,
            temperature=self.temperature if temperature is None else temperature,
            response_format=response_format,
        )

    def text(
        self,
        system: str,
        user: str,
        *,
        temperature: Optional[float] = None,
        tools: Optional[list[dict[str, Any]]] = None,
        tool_choice: Optional[str] = None,
    ) -> ChatCompletion:
        """One plain chat-completion call with a system + user turn."""
        return self.chat(
            [ChatMessage(role="system", content=system), ChatMessage(role="user", content=user)],
            tools=tools,
            tool_choice=tool_choice,
            temperature=temperature,
        )

    def json_object(
        self,
        system: str,
        user: str,
        *,
        temperature: Optional[float] = None,
        retries: int = _JSON_RETRIES,
    ) -> Any:
        """One call in ``json_object`` mode; return the parsed JSON value.

        Reasoning models occasionally return empty/garbage content; retry up to
        ``retries`` times (with a nudge) before raising.
        """
        err: Optional[BaseException] = None
        for attempt in range(retries + 1):
            prompt = user
            if err:
                prompt = (
                    f"{user}\n\nYour previous reply was empty or not valid JSON. "
                    "Reply with ONLY a JSON object, nothing else."
                )
            comp = self.chat(
                [ChatMessage(role="system", content=system), ChatMessage(role="user", content=prompt)],
                temperature=temperature,
                response_format={"type": "json_object"},
            )
            try:
                return json.loads(_extract_json(comp.content))
            except (json.JSONDecodeError, ValueError) as exc:
                err = exc
        raise ValueError(
            f"DeepSeek did not return valid JSON after {retries + 1} attempt(s): {err}"
        )

    def json_model(
        self,
        system: str,
        user: str,
        model_cls: Type[T],
        *,
        temperature: Optional[float] = None,
        retries: int = _JSON_RETRIES,
    ) -> T:
        """Call DeepSeek → parse JSON → strip unknown keys → validate.

        On a parse or validation failure the error is fed back into the next
        attempt so the model self-corrects. Raises ``ValueError`` if no
        attempt validates.
        """
        err: Optional[str] = None
        for attempt in range(retries + 1):
            prompt = user
            if err:
                prompt = (
                    f"{user}\n\nYour previous reply failed validation:\n{err}\n"
                    "Return ONLY a JSON object matching the schema exactly."
                )
            try:
                obj = self.json_object(system, prompt, temperature=temperature)
            except (json.JSONDecodeError, ValueError) as exc:
                err = f"invalid JSON: {exc}"
                continue
            cleaned = strip_unknown(obj, model_cls)
            try:
                return model_cls.model_validate(cleaned)
            except ValidationError as exc:
                err = _short_error(exc)
        raise ValueError(
            f"DeepSeek did not return a valid {model_cls.__name__} after "
            f"{retries + 1} attempt(s); last error: {err}"
        )


# --- JSON / schema helpers -------------------------------------------------

# Strip ```json ... ``` fences (open and close, multiline).
_FENCE_RE = re.compile(r"```(?:json)?", re.IGNORECASE)


def _extract_json(content: str) -> str:
    """Return the JSON substring of ``content`` (strip code fences / prose)."""
    text = _FENCE_RE.sub("", content).strip()
    if text and text[0] in "{[":
        return text
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


def _short_error(exc: ValidationError) -> str:
    lines = []
    for e in exc.errors()[:6]:
        loc = ".".join(str(x) for x in e.get("loc", ()))
        lines.append(f"{loc}: {e.get('msg')}")
    return "; ".join(lines)


def strip_unknown(obj: Any, model_cls: Type[BaseModel]) -> Any:
    """Recursively drop keys not declared on ``model_cls``.

    Lets LLM-generated JSON pass ``extra="forbid"`` schemas: unknown keys at
    any depth are removed, and nested pydantic models / lists / dicts of them
    are walked so their unknown keys are stripped too.
    """
    if not isinstance(obj, dict):
        return obj
    fields = model_cls.model_fields
    out: dict[str, Any] = {}
    for fname, finfo in fields.items():
        if fname not in obj:
            continue
        out[fname] = _strip_value(obj[fname], finfo.annotation)
    return out


def _strip_value(val: Any, annotation: Any) -> Any:
    inner = _unwrap_optional(annotation)
    origin = typing.get_origin(inner)
    args = typing.get_args(inner)
    if origin in (list, tuple, set, frozenset):
        item = args[0] if args else Any
        if isinstance(val, list):
            # LLMs often mix types in lists (e.g. numeric enums); stringify
            # list[str] elements (always-safe) so strict schemas accept them.
            if item is str:
                return [str(x) for x in val]
            return [_strip_value(v, item) for v in val]
        return val
    if origin is dict:
        val_ann = args[1] if len(args) >= 2 else Any
        return (
            {k: _strip_value(v, val_ann) for k, v in val.items()}
            if isinstance(val, dict)
            else val
        )
    if isinstance(inner, type) and issubclass(inner, BaseModel):
        return strip_unknown(val, inner) if isinstance(val, dict) else val
    return val


def _unwrap_optional(annotation: Any) -> Any:
    """``Optional[X]`` / ``Union[X, None]`` -> ``X``; else ``annotation``."""
    if typing.get_origin(annotation) is typing.Union:
        non_none = [a for a in typing.get_args(annotation) if a is not type(None)]
        if len(non_none) == 1:
            return non_none[0]
    return annotation


__all__ = ["DeepSeekBase", "strip_unknown"]
