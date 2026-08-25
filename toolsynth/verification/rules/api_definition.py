"""Alg-5 Rule R1 -- API Definition Clarity.

ported from ToolACE/src/toolace/dlv/rules/api_definition.py, re-targeted onto
(ToolSpec, OpenAI-shaped messages): the check runs over a canonical
``toolsynth.schemas.tool_spec.ToolSpec`` instead of the legacy
``toolace.schemas.ApiDef``. Check logic (sub-rule order, thresholds, rule ids,
aspect name, detail strings) is ported verbatim.

This module realizes **Rule R1 (API Definition Clarity)** of the Alg-5 rule
verification layer (paper.md Sec. 2.3 line 112; Appendix B / Table 4 line 296).
Table 4 enumerates the two R1 sub-rules verbatim:

* "Check if the API definition complies with JSON Schema specifications."
* "Check if the API definition contains all necessary fields."

The first is realized via :meth:`jsonschema.Draft7Validator.check_schema` over
the tool's ``parameters`` and ``returns`` JSON Schemas (the context7-confirmed
``jsonschema`` API: ``check_schema`` raises :class:`SchemaError` on a
non-conforming schema). The second is realized via membership of the
``NECESSARY_API_FIELDS`` set (``name`` / ``description`` / ``parameters`` /
``required`` / ``returns``, ``[INFERRED, Sec. B line 296]``).

R1 is applied per-tool over the sample's ``tools`` list by
:class:`toolsynth.verification.rules.RuleLayer`.

Re-targeting decisions (ToolACE ApiDef -> canonical ToolSpec)
------------------------------------------------------------
* ``ApiDef.parameters`` (a full JSON Schema) has no canonical slot: the
  canonical :class:`Interface` holds ``parameters: dict[str, ParamSpec]`` +
  ``required`` + ``returns``. R1.1 therefore validates the JSON Schema
  *projected* from the interface -- ``{"type": "object", "properties":
  {name: {"type", "description?", "enum?", "pattern?", "default?"}}}`` -- using
  the exact projection :func:`toolsynth.schemas.legacy_adapters.
  toolspec_to_toolace_apidef` emits (so R1 behaves identically on a spec and on
  its ToolACE wire form). ``required`` lives as ``Interface.required`` and is
  checked structurally by R1.2, not embedded in the projected schema.
* ``NECESSARY_API_FIELDS`` keeps the five ToolACE names; each is read off the
  ToolSpec field layout: ``name``/``description`` from the root,
  ``parameters``/``required``/``returns`` from ``tool.interface``.
* Because ``ParamSpec.type`` is a free-form string, a union type flattened by
  the legacy adapters to ``"string|null"`` (or a ToolACE-vocabulary type like
  ``"float"`` / ``"dict"``) projects to a ``type`` value that is NOT a legal
  Draft-7 type name and therefore fails R1.1 -- the documented cost of the flat
  canonical schema (``legacy_adapters`` marks the ``"|"``-join as an
  approximation). This mirrors what ``toolspec_to_toolace_apidef`` would write
  to disk, where legacy R1.1 would equally reject it.

Ties to: ``§2 / Alg-5`` (R1); ``§1 / jsonschema``
(``Draft7Validator.check_schema`` / ``SchemaError``).
"""

from __future__ import annotations

from jsonschema import Draft7Validator
from jsonschema.exceptions import SchemaError

from toolsynth.schemas.tool_spec import Interface, ParamSpec, ToolSpec
from toolsynth.verification.verdicts import RuleVerdict

from .constants import NECESSARY_API_FIELDS

# Aspect name used in every R1 RuleVerdict. Pinned here so the rule-verifier
# entry and the per-rule modules agree on the spelling without a circular
# import.
ASPECT = "api_definition_clarity"


def check(tool: ToolSpec) -> RuleVerdict:
    """Apply R1 to one ``tool`` definition (Sec. B line 296).

    Runs the two R1 sub-rules in order and returns a :class:`RuleVerdict` that
    is failing (``passed=False``) on the first sub-rule that fires; when both
    pass the verdict is ``passed=True`` with an empty detail.
    """
    # R1.2 -- "contains all necessary fields" (Sec. B line 296). The five
    # ``NECESSARY_API_FIELDS`` are exactly the ``ApiDef`` dataclass fields; the
    # check additionally rejects empty ``name`` / ``description`` (a blank name
    # or description fails "all necessary fields" in spirit, since an empty
    # string carries no information) and mistyped ``parameters`` / ``returns``
    # / ``required``.
    missing = _missing_or_blank_fields(tool)
    if missing:
        return RuleVerdict(
            aspect=ASPECT,
            rule="R1.2",
            passed=False,
            detail=(
                "API definition is missing or blank necessary field(s): "
                f"{', '.join(sorted(missing))}"
            ),
        )

    # R1.1 -- "complies with JSON Schema specifications" (Sec. B line 296).
    # ``Draft7Validator.check_schema`` validates that a document is a legal
    # Draft-7 schema; it raises ``SchemaError`` on a non-conforming schema
    # (context7-confirmed ``jsonschema`` API).
    try:
        Draft7Validator.check_schema(parameters_json_schema(tool))
        Draft7Validator.check_schema(tool.interface.returns)
    except SchemaError as exc:
        return RuleVerdict(
            aspect=ASPECT,
            rule="R1.1",
            passed=False,
            detail=f"API definition does not comply with JSON Schema: {exc.message}",
        )

    return RuleVerdict(aspect=ASPECT, rule="R1", passed=True, detail="")


def parameters_json_schema(tool: ToolSpec) -> dict:
    """Project ``tool.interface`` onto the JSON Schema R1.1 / R2.3 operate on.

    Emits ``{"type": "object", "properties": {name: <ParamSpec projection>}}``
    with the exact per-property key set ``toolspec_to_toolace_apidef`` emits
    (``type`` always; ``description`` / ``enum`` / ``pattern`` / ``default``
    only when set), so the canonical spec and its ToolACE wire form validate
    identically.
    """
    properties: dict = {}
    parameters = tool.interface.parameters if isinstance(tool.interface, Interface) else {}
    for pname, pspec in (parameters or {}).items():
        properties[pname] = param_subschema(pspec)
    return {"type": "object", "properties": properties}


def param_subschema(pspec: ParamSpec) -> dict:
    """Project one :class:`ParamSpec` onto its JSON-Schema property dict."""
    sub: dict = {}
    if pspec is not None:
        if pspec.type is not None:
            sub["type"] = pspec.type
        if pspec.description is not None:
            sub["description"] = pspec.description
        if pspec.enum is not None:
            sub["enum"] = list(pspec.enum)
        if pspec.pattern is not None:
            sub["pattern"] = pspec.pattern
        if pspec.default is not None:
            sub["default"] = pspec.default
    return sub


def _missing_or_blank_fields(tool: ToolSpec) -> set[str]:
    """Return the subset of ``NECESSARY_API_FIELDS`` missing or blank on ``tool``.

    A field is "missing" when it is ``None``; "blank" when it is an empty
    string (``name`` / ``description``); "wrong type" when ``parameters`` /
    ``returns`` is not a dict or ``required`` is not a list. Each of these
    fails the Sec. B line 296 "contains all necessary fields" requirement.
    """
    interface = getattr(tool, "interface", None)
    values: dict[str, object] = {
        "name": getattr(tool, "name", None),
        "description": getattr(tool, "description", None),
        "parameters": getattr(interface, "parameters", None),
        "required": getattr(interface, "required", None),
        "returns": getattr(interface, "returns", None),
    }
    missing: set[str] = set()
    for field_name in NECESSARY_API_FIELDS:
        value = values.get(field_name)
        if value is None:
            missing.add(field_name)
            continue
        if field_name in {"name", "description"} and not isinstance(value, str):
            missing.add(field_name)
            continue
        if field_name in {"name", "description"} and not value.strip():
            missing.add(field_name)
            continue
        if field_name in {"parameters", "returns"} and not isinstance(value, dict):
            missing.add(field_name)
            continue
        if field_name == "required" and not isinstance(value, list):
            missing.add(field_name)
            continue
    return missing
