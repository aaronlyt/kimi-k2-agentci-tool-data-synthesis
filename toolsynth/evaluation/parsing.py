"""Shared AST/JSON parser for function-call grading.

Realizes the shared parsing utility used by:
- §2 / Alg-1 (Normal Evaluation, §3.2.1 lines 99-101 — "AST parsing")
- §2 / Alg-2 (Special Evaluation)
- §2 / Alg-9 (Automated Quality Inspection — executability_of_function_calls)

The parser turns a model's raw function-call text into a normalized list of
``Call`` nodes (``{"name": str, "arguments": dict}``) in source order. A
single-call answer is a len-1 list, a parallel-call answer is a len-n list
(§A.1 line 292), and a multi-turn answer is an ordered sequence (§A.1 line
294) — all representable by the same ``list[Call]`` return type.

Returns ``None`` on unparseable input; an empty list is never returned (None
signals "unparseable") so callers can distinguish "parsed to nothing" from
"could not parse".

Ported verbatim from ``2501.12851_ACEBench/src/eval/ast_utils.py`` into the
unified ``toolsynth.evaluation`` layer (docstrings and provenance tags
unchanged; only the module's import path moved).
"""

from __future__ import annotations

import ast
import json
import re
from typing import TypedDict


class Call(TypedDict):
    """A single normalized function call.

    Shared across the evaluation codebase (Normal / Special graders, Agent
    process logging, quality inspection). The ``arguments`` dict is
    key-order-canonical (see :func:`normalize_args`).
    """

    name: str
    arguments: dict


def normalize_args(d: dict) -> dict:
    """Return a key-order-canonical copy of ``d``.

    ``dict`` equality in Python is insertion-order-insensitive, but a stable
    canonical ordering makes deep-equality and set/multiset hashing
    deterministic across call sites (e.g. comparing a parsed call to a
    candidate call). Nested dicts and lists are normalized recursively so
    the canonical form is total.
    """
    if not isinstance(d, dict):
        return d
    return {key: normalize_args(value) if isinstance(value, dict) else value
            for key, value in sorted(d.items(), key=lambda kv: kv[0])}


def _literal(value: ast.AST) -> object:
    """Safely evaluate an AST literal node to a Python value.

    Uses :func:`ast.literal_eval` so only literals (numbers, strings, lists,
    dicts, bools, None) are accepted — no code execution. Falls back to
    returning the raw ``ast.unparse`` string when literal_eval rejects the
    node (e.g. a ``Name``), preserving the value textually.
    """
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return ast.unparse(value)


def _call_from_ast(node: ast.Call) -> Call:
    """Extract a :class:`Call` from an ``ast.Call`` node.

    ``name`` comes from ``func.id`` (the function being called); ``arguments``
    is built from keyword arguments. Positional arguments, if present, are
    ignored because ACEBench's function-call format emits arguments as a
    keyword/JSON-style dict (Figures 9 / 12 emit ``func|{"k": v}``).
    """
    func = node.func
    name = func.id if isinstance(func, ast.Name) else ast.unparse(func)
    arguments: dict = {}
    for kw in node.keywords:
        if kw.arg is None:  # **kwargs spread — capture under a stable key
            arguments["**"] = _literal(kw.value)
        else:
            arguments[kw.arg] = _literal(kw.value)
    return {"name": name, "arguments": normalize_args(arguments)}


def _try_ast(text: str) -> list[Call] | None:
    """Attempt to parse ``text`` via :func:`ast.parse` and collect all ``Call`` nodes.

    Returns the calls in SOURCE order (sorted by ``(lineno, col_offset)``), or
    ``None`` if ``text`` is not valid Python syntax or contains no ``Call``
    node. Source order matters for Multi-Turn grading (§A.1 line 294), where
    the call sequence is compared position-by-position; a plain ``ast.walk``
    is BFS and would yield an outer call before a nested inner one, so the
    collected nodes are explicitly re-sorted by position.
    """
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return None
    call_nodes = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
    if not call_nodes:
        return None
    call_nodes.sort(
        key=lambda n: (getattr(n, "lineno", 0), getattr(n, "col_offset", 0))
    )
    return [_call_from_ast(node) for node in call_nodes]


#: Figure 9 (paper.md line 357) construction/usage format:
#: ``<tool_usage>name|{"k": v}</tool_usage>``. The function name is the token
#: before the ``|``; the arguments are the JSON object after it. Dotted
#: namespaces (``travel.book_flight``) are accepted — ToolACE synthesizes them
#: and the repo's own seed pool uses them, so the previous ``[A-Za-z_]\w*``
#: pattern silently failed to parse a call the bare-pipe branch could read.
_TOOL_USAGE_RE = re.compile(
    r"<tool_usage>\s*([A-Za-z_][\w.]*)\s*\|(.*?)</tool_usage>",
    re.DOTALL,
)


def _try_tool_usage(text: str) -> list[Call] | None:
    """Attempt to parse ``text``'s ``<tool_usage>name|{json}</tool_usage>`` blocks.

    Matches the Figure 9 construction format (paper.md lines 357/377-378), one
    :class:`Call` per block in document order. The JSON payload after ``|`` may
    be empty (→ ``{}``); a present-but-malformed payload rejects the whole parse
    (→ ``None``) rather than silently dropping a call. Returns ``None`` when no
    ``<tool_usage>`` block is present.
    """
    calls: list[Call] = []
    for match in _TOOL_USAGE_RE.finditer(text):
        name = match.group(1)
        raw = match.group(2).strip()
        if not raw:
            args: dict = {}
        else:
            try:
                args = json.loads(raw)
            except (ValueError, SyntaxError):
                return None
        if not isinstance(args, dict):
            return None
        calls.append({"name": name, "arguments": normalize_args(args)})
    return calls if calls else None


#: ToolFlow's internal wire format (Tables 16-17): a bare ``name|{json}`` call
#: with NO surrounding ``<tool_usage>`` tags. The function name (``[A-Za-z_]\w*``
#: plus dotted namespaces like ``travel.book_flight``) is followed by ``|`` and a
#: JSON object. The JSON may nest braces / contain quoted ``}``, so it is read by
#: brace-balancing rather than a naive regex.
_PIPE_CALL_RE = re.compile(r"([A-Za-z_][\w.]*)\s*\|\s*(?=\{)")


def _try_pipe_format(text: str) -> list[Call] | None:
    """Attempt to parse ToolFlow's bare ``name|{json}`` pipe-format calls.

    ToolFlow's 3-agent protocol (Tables 16-17) emits tool calls inline as
    ``book_flight|{"from": "A", ...}`` — no ``<tool_usage>`` wrapper. Each match
    yields one :class:`Call` in document order. The JSON payload is extracted by
    balancing ``{}`` (so nested objects and quoted braces are handled correctly);
    a malformed payload rejects the whole parse (``None``) rather than silently
    dropping a call. Returns ``None`` when no ``name|{`` token is present.
    """
    calls: list[Call] = []
    for match in _PIPE_CALL_RE.finditer(text):
        name = match.group(1)
        start = match.end()  # index of the '{'
        end = _balance_braces(text, start)
        if end is None:
            return None
        try:
            args = json.loads(text[start:end])
        except (ValueError, SyntaxError):
            return None
        if not isinstance(args, dict):
            return None
        calls.append({"name": name, "arguments": normalize_args(args)})
    return calls if calls else None


def _balance_braces(text: str, start: int) -> int | None:
    """Return the index JUST PAST the ``}`` that closes the ``{`` at ``start``.

    Tracks string literals and escapes so a ``}`` inside a JSON string does not
    prematurely close the object. Returns ``None`` if the braces never balance
    (truncated payload).
    """
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return index + 1
    return None


def _try_json(text: str) -> list[Call] | None:
    """Attempt to parse ``text`` as JSON (the Alg-1 fallback).

    Two JSON shapes are accepted, both observed in the paper:

    - OpenAI-style ``{"name": <fn>, "arguments": {...}}`` (or a JSON array of
      such objects) — ``arguments`` defaults to ``{}`` when absent.
    - **Name-as-key** ``{"<fn>": {<args>}}`` (Figure 30, paper.md line 612:
      model output ``{"FontAdvisor_recommendDisplayFonts": {...}}``), where the
      function name is the object KEY and the value is the arguments dict. A
      JSON object / each array element is read as name-as-key when it has no
      ``"name"`` field; only dict-valued entries become calls (a scalar value
      cannot be an arguments dict and is skipped).

    A single JSON object becomes a list of one-or-more calls; a JSON array
    yields one-or-more calls per element. Returns ``None`` when no call can be
    derived.
    """
    try:
        data = json.loads(text)
    except (ValueError, SyntaxError):
        return None
    if isinstance(data, dict):
        items = [data]
    elif isinstance(data, list):
        items = data
    else:
        return None
    calls: list[Call] = []
    for item in items:
        if not isinstance(item, dict):
            return None
        if "name" in item:
            # OpenAI-style {"name": ..., "arguments": {...}}.
            args = item.get("arguments", {})
            if not isinstance(args, dict):
                return None
            calls.append({"name": item["name"],
                          "arguments": normalize_args(args)})
        else:
            # Name-as-key (Figure 30): {"<func_name>": {<args>}}.
            for func_name, args in item.items():
                if isinstance(args, dict):
                    calls.append({"name": func_name,
                                  "arguments": normalize_args(args)})
    if not calls:
        return None
    return calls


def parse_function_calls(text: str) -> list[Call] | None:
    """Parse a model's raw function-call text into a list of :class:`Call`.

    Procedure (§3.2.1 lines 99-101 "AST parsing"), trying each format in turn:
      1. ``ast.parse`` and collect every ``Call`` node in source order (the
         Python-call syntax ``name(k=v, ...)``).
      2. The Figure 9 ``<tool_usage>name|{json}</tool_usage>`` format.
      3. The ToolFlow bare ``name|{json}`` pipe format (Tables 16-17, no
         ``<tool_usage>`` wrapper) — added for Normal-data construction.
      4. ``json.loads`` — accepting BOTH the OpenAI ``{"name","arguments"}``
         shape and the Figure 30 name-as-key ``{"<fn>": {<args>}}`` shape.
      5. Return ``None`` if no path yields a call (never ``[]``).

    Empty / whitespace-only ``text`` is unparseable → ``None``.
    """
    if not isinstance(text, str) or not text.strip():
        return None
    parsed = _try_ast(text)
    if parsed is not None:
        return parsed
    parsed = _try_tool_usage(text)
    if parsed is not None:
        return parsed
    parsed = _try_pipe_format(text)
    if parsed is not None:
        return parsed
    return _try_json(text)


def parse_function_call(text: str) -> tuple[str, dict] | None:
    """Legacy single-tuple wrapper: return the FIRST call as ``(name, dict)``.

    Kept for Special-diagnosis parsing and the quality inspector's
    executability check (§2 / Alg-9) where a single function call is the unit
    of interest. Returns ``None`` when the text is unparseable.
    """
    calls = parse_function_calls(text)
    if calls is None:
        return None
    first = calls[0]
    return (first["name"], first["arguments"])
