"""LLM-JSON helpers: extraction (fences + prose + brace matching) and schema stripping.

Merges the four historical copies: k2 ``adapters/_base._extract_json``
(fence stripping), ToolACE ``tss/prompts._extract_json_object`` (brace
matching), ACEBench ``api_synthesis._llm_json`` and AgentInstruct
``tool_use._parse_api_list`` — into one implementation.
"""

from __future__ import annotations

import json
import re
import typing
from typing import Any, Type

from pydantic import BaseModel, ValidationError

# Strip ```json ... ``` fences (open and close, multiline).
_FENCE_RE = re.compile(r"```(?:json)?", re.IGNORECASE)


def extract_json_text(content: str) -> str:
    """Return the JSON substring of ``content`` (strip fences / surrounding prose).

    Tries object-then-array bracket matching over the fence-stripped text;
    falls back to the raw stripped text so the caller's ``json.loads``
    raises the real error.
    """
    text = _FENCE_RE.sub("", content).strip()
    for opener, closer in (("{", "}"), ("[", "]")):
        start = text.find(opener)
        end = text.rfind(closer)
        if start != -1 and end > start:
            return text[start : end + 1]
    return text


def parse_json_sloppy(content: str) -> Any:
    """``json.loads`` over :func:`extract_json_text`; raises ``ValueError`` on failure."""
    return json.loads(extract_json_text(content))


def short_validation_error(exc: ValidationError, *, limit: int = 6) -> str:
    """A compact one-line rendering of a pydantic validation error."""
    lines = []
    for e in exc.errors()[:limit]:
        loc = ".".join(str(x) for x in e.get("loc", ()))
        lines.append(f"{loc}: {e.get('msg')}")
    return "; ".join(lines)


def strip_unknown(obj: Any, model_cls: Type[BaseModel]) -> Any:
    """Recursively drop keys not declared on ``model_cls``.

    Lets LLM-generated JSON pass ``extra="forbid"`` schemas: unknown keys
    at any depth are removed, nested pydantic models / lists / dicts are
    walked, and ``list[str]`` elements are stringified (LLMs mix numeric
    enums into string lists).
    """
    if not isinstance(obj, dict):
        return obj
    out: dict[str, Any] = {}
    for fname, finfo in model_cls.model_fields.items():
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


__all__ = [
    "extract_json_text",
    "parse_json_sloppy",
    "short_validation_error",
    "strip_unknown",
]
