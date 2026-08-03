"""Alg-5 Rule R2 -- Function Calling Executability.

This module realizes **Rule R2 (Function Calling Executability)** of the
Alg-5 rule verification layer (paper.md Sec. 2.3 lines 112-114; Appendix B /
Table 4 line 296). Table 4 enumerates the three R2 sub-rules verbatim:

* "Check if the API name is in the tool list."
* "Check if all required parameters are provided."
* "Check if all the parameter formats and patterns match the API definition."

The paper's Sec. 2.3 line 114 spells out how the third sub-rule is enforced:
"we use regular expressions to ensure that the parameter formats and patterns
adhere to those specified in the API documentation". This module therefore
matches each provided parameter value against the matched API's JSON-Schema
``properties[name]`` (pattern via stdlib :func:`re.fullmatch`, plus ``type`` /
``enum`` / nested ``items`` for ``array``, and ``properties`` for ``object`` --
including the nested list-of-lists / list-of-dicts types Alg-1's TSS is
explicitly built to produce, paper.md Sec. 2.1 line 60).

R2 is applied per assistant ``tool_call`` by
:class:`~toolace.dlv.rule_verifier.RuleVerifier`. A non-tool-use dialog has no
tool calls and R2 is vacuously satisfied (plan Alg-5 boundary condition).

Ties to: ``§2 / Alg-5`` (R2); ``§1 / regex`` (stdlib ``re.fullmatch`` against
the JSON-Schema Draft-7 ``pattern`` subset).
"""

from __future__ import annotations

import re
from typing import Any, Optional

from ...schemas import DialogSample, RuleVerdict

# Aspect name used in every R2 RuleVerdict.
ASPECT = "function_calling_executability"


def check(sample: DialogSample) -> list[RuleVerdict]:
    """Apply R2 to every assistant ``tool_call`` in ``sample`` (Sec. B line 296).

    Returns one :class:`RuleVerdict` per ``tool_call`` (a tool-calling turn
    may carry multiple calls -- parallel / dependent cases; plan Alg-5 Step R2
    applies R2 to each call independently). A non-tool-use sample returns an
    empty list (R2 is vacuously satisfied when there is nothing to execute).

    Each verdict's ``detail`` carries the ``api_name`` and the fired sub-rule
    so the aggregate verdict log is debuggable.
    """
    tool_names = {api.name for api in sample.api_pool_subset}
    api_by_name = {api.name: api for api in sample.api_pool_subset}
    verdicts: list[RuleVerdict] = []
    for turn in sample.dialog:
        if turn.role != "assistant" or not turn.tool_calls:
            continue
        for call in turn.tool_calls:
            verdicts.append(_check_one_call(call.api_name, call.arguments, tool_names, api_by_name))
    return verdicts


def _check_one_call(
    api_name: str,
    arguments: dict,
    tool_names: set[str],
    api_by_name: dict,
) -> RuleVerdict:
    """Apply R2.1 -> R2.2 -> R2.3 to one tool call (Sec. B line 296)."""
    # R2.1 -- "API name is in the tool list" (Sec. B line 296).
    if api_name not in tool_names:
        return RuleVerdict(
            aspect=ASPECT,
            rule="R2.1",
            passed=False,
            detail=f"API name {api_name!r} not in the tool list",
        )

    api = api_by_name[api_name]
    properties = api.parameters.get("properties") if isinstance(api.parameters, dict) else None
    properties = properties if isinstance(properties, dict) else {}

    # R2.2 -- "all required parameters are provided" (Sec. B line 296). A
    # required parameter is "provided" when it is present in ``arguments`` with
    # a non-None value (an explicit ``null`` would not satisfy executability).
    missing_required = [r for r in api.required if r not in arguments or arguments[r] is None]
    if missing_required:
        return RuleVerdict(
            aspect=ASPECT,
            rule="R2.2",
            passed=False,
            detail=(
                f"API {api_name!r} missing required parameter(s): "
                f"{', '.join(missing_required)}"
            ),
        )

    # R2.3 -- "all the parameter formats and patterns match the API definition"
    # (Sec. 2.3 line 114 / Sec. B line 296). Match each provided argument
    # against its declared sub-schema (pattern / type / enum, including nested
    # ``array`` and ``object`` items per Sec. 2.1 line 60).
    for name, value in arguments.items():
        sub = properties.get(name)
        if sub is None:
            # An undeclared parameter is not a pattern mismatch under R2.3
            # (the rule is about formats/patterns of DECLARED parameters); the
            # caller may emit extras and the rule layer stays silent on them.
            # (Executability is about whether the call can run against the
            # declared schema, not about rejecting undocumented extras.)
            continue
        mismatch = _match_value(value, sub, path=api_name + "." + name)
        if mismatch is not None:
            return RuleVerdict(
                aspect=ASPECT,
                rule="R2.3",
                passed=False,
                detail=mismatch,
            )

    return RuleVerdict(
        aspect=ASPECT,
        rule="R2",
        passed=True,
        detail=f"API {api_name!r}: name in tool list, required params present, "
        f"patterns/types match",
    )


# ---------------------------------------------------------------------------
# Value-vs-schema matching -- pattern (re.fullmatch) + type + enum + nested
# (Sec. 2.3 line 114; nested list-of-lists / list-of-dicts per Sec. 2.1 line 60)
# ---------------------------------------------------------------------------


def _match_value(value: Any, schema: dict, *, path: str) -> Optional[str]:
    """Return ``None`` if ``value`` matches ``schema`` else a human mismatch note.

    ``schema`` is a JSON-Schema Draft-7 sub-schema (the per-parameter
    ``properties[name]`` object, or an ``items`` sub-schema during recursion).
    The check enforces ``pattern`` (via :func:`re.fullmatch`, Sec. 2.3 line
    114), ``type``, ``enum``, and recurses into ``array`` ``items`` (including
    nested ``array`` / ``object`` items, Sec. 2.1 line 60) and ``object``
    ``properties``. Unknown constraints are ignored (the rule layer enforces
    the constraints the paper names; a stricter check would be a separate
    layer).
    """
    if not isinstance(schema, dict):
        # A non-dict sub-schema cannot declare any constraint the rule can
        # check; treat as a match (the surrounding R1 already validated that
        # the schema document is a legal Draft-7 schema).
        return None

    # ``enum`` (Sec. B line 296 "formats and patterns match"). Enforced before
    # ``type`` so an enum on a free-form value is caught even when the type is
    # also declared.
    if "enum" in schema and value not in schema["enum"]:
        return f"parameter {path}: value {value!r} not in declared enum {schema['enum']!r}"

    declared_type = schema.get("type")

    # ``type`` check. JSON-Schema types map to Python as below. ``bool`` is a
    # subclass of ``int`` in Python, so the ``integer`` branch must reject
    # ``bool`` explicitly (a ``true`` value bound to an ``integer`` parameter
    # is almost certainly a coercion bug).
    if declared_type is not None:
        type_err = _check_type(value, declared_type, path)
        if type_err is not None:
            return type_err

    # ``pattern`` -- Sec. 2.3 line 114: "we use regular expressions to ensure
    # that the parameter formats and patterns adhere to those specified in the
    # API documentation". Draft-7 patterns are anchored to the WHOLE string by
    # ``re.fullmatch``; only applied to string values (a non-string value with
    # a ``pattern`` is a type mismatch, already caught above when ``type`` is
    # ``string``; without a ``string`` type the pattern is not applicable).
    pattern = schema.get("pattern")
    if pattern is not None and isinstance(value, str):
        try:
            if re.fullmatch(pattern, value) is None:
                return (
                    f"parameter {path}: value {value!r} does not match declared "
                    f"pattern {pattern!r}"
                )
        except re.error:
            # An invalid pattern in the API definition is a documentation bug,
            # not a calling bug; we do not fail the sample for it (the call
            # itself may be perfectly executable). Logged via the detail of
            # the R1 schema check that SHOULD have caught it.
            return None

    # Nested ``array`` items -- recurses so list-of-lists and list-of-dicts
    # (Sec. 2.1 line 60) are validated element-wise.
    if declared_type == "array" and isinstance(value, list):
        items_schema = schema.get("items")
        if isinstance(items_schema, dict):
            for i, element in enumerate(value):
                err = _match_value(element, items_schema, path=f"{path}[{i}]")
                if err is not None:
                    return err

    # Nested ``object`` properties -- recurses so nested objects are validated
    # field-wise (a parameter whose value is a dict carries its own sub-schema
    # in ``properties``).
    if declared_type == "object" and isinstance(value, dict):
        obj_props = schema.get("properties")
        if isinstance(obj_props, dict):
            for key, sub_value in value.items():
                sub_schema = obj_props.get(key)
                if sub_schema is None:
                    continue
                err = _match_value(sub_value, sub_schema, path=f"{path}.{key}")
                if err is not None:
                    return err

    return None


# JSON-Schema Draft-7 ``type`` -> Python check. Each scalar type is checked
# against the natural Python equivalent; ``bool`` is a subclass of ``int`` so
# the integer branch rejects it explicitly.
_TYPE_CHECKERS = {
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: (isinstance(v, (int, float)) and not isinstance(v, bool)),
    "boolean": lambda v: isinstance(v, bool),
    "array": lambda v: isinstance(v, list),
    "object": lambda v: isinstance(v, dict),
    "null": lambda v: v is None,
}


def _check_type(value: Any, declared_type: str, path: str) -> Optional[str]:
    """Return ``None`` if ``value`` matches the JSON-Schema ``declared_type``.

    A list of types (Draft-7 allows ``"type": ["string", "null"]``) is also
    accepted -- the value passes when it matches ANY of the listed types.
    """
    if isinstance(declared_type, list):
        for one_type in declared_type:
            checker = _TYPE_CHECKERS.get(one_type)
            if checker is not None and checker(value):
                return None
        return (
            f"parameter {path}: value {value!r} does not match any declared "
            f"type {declared_type!r}"
        )
    checker = _TYPE_CHECKERS.get(declared_type)
    if checker is None:
        # Unknown / extended type keyword -- not enforceable by this rule
        # layer; defer to the R1 schema-validation check that the schema
        # document is itself legal Draft-7.
        return None
    if not checker(value):
        return (
            f"parameter {path}: value {value!r} does not match declared type "
            f"{declared_type!r}"
        )
    return None
