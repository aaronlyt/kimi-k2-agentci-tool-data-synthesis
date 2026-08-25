"""Adapters from the legacy per-paper tool-definition shapes into the canonical
``ToolSpec`` (and one reverse direction).

The canonical data contracts live in this package (:class:`ToolSpec` /
:class:`Interface` / :class:`ParamSpec`, ported from the k2-agentic
implementation). The five historical per-paper implementations each carried
their own tool-definition shape; three of them define *tool inventories* whose
on-disk artifacts predate the unified framework:

* **ToolACE** — ``ToolACE/src/toolace/schemas.py`` ``ApiDef`` dataclass. The
  dict shape is its ``to_json``/``from_json`` wire form: ``{"name",
  "description", "parameters" (a full JSON Schema), "required", "returns" (a
  JSON Schema), "diversity_level" (optional int)}``.
* **ACEBench** — ``2501.12851_ACEBench/src/data/api_synthesis.py``
  ``ApiDef``/``ApiParam`` TypedDicts: ``{"name", "description", "parameters"
  ({"type": "dict", "properties": {...}, "required": [...]})}`` with the
  optional ``results`` return-spec, and the ToolACE-flavoured type vocabulary
  ``integer`` / ``float`` / ``string`` / ``array`` / ``dict`` / ``bool``.
* **AgentInstruct** — ``2407.03502_AgentInstruct/src/llm_client.py``
  ``ApiSpec``/``ApiParameter`` pydantic models; the dict shape is their
  ``model_dump``: ``{"name", "description", "parameters" ({"type": "object",
  "properties": {...}}), "required"}``.

The adapters operate on **plain dicts** in those legacy JSON shapes: the new
core must not import the old per-project packages (which live outside
``toolsynth`` and pull in their own heavy dependencies). One reverse adapter
(:func:`toolspec_to_toolace_apidef`) reconstructs the ToolACE ``ApiDef`` dict
so M3 can keep ToolACE's on-disk JSONL format byte-compatible.

Type-vocabulary mapping
-----------------------
``ParamSpec.type`` is a free-form ``str`` holding a JSON-Schema type name (the
value ``ToolSpec.to_openai_schema`` emits verbatim). The legacy vocabularies
map as:

* ToolACE properties are already JSON-Schema typed (``"string"`` /
  ``"integer"`` / ``"number"`` / ``"array"`` / ``"object"`` / ``"boolean"``)
  — passed through unchanged.
* ACEBench uses ToolACE's five-type vocabulary; we apply the same rename table
  the legacy module itself uses (``_TOOLACE_TO_JSON_TYPE``): ``dict`` →
  ``object`` and ``float`` → ``number`` are the two non-identity mappings;
  ``integer`` / ``string`` / ``array`` / ``bool`` → ``boolean`` pass through.
* AgentInstruct properties are already JSON-ish (``"number"`` / ``"string"``)
  — passed through unchanged.

Defaults for operational semantics
----------------------------------
The canonical ``ToolSpec`` requires the operational-semantics fields
(``preconditions`` / ``effect`` / ``failure_modes`` — the declarative
transition ``δ`` the Alg-11 simulator consumes). None of the three legacy
shapes carries that information, so every forward adapter fills the schema's
documented defaults: ``preconditions=[]``, ``effect=[]``,
``failure_modes=[]`` (an empty ``failure_modes`` means the tool is
success-only, per the ``ToolSpec`` boundary conditions).

Information lost in adaptation (module-level note)
--------------------------------------------------
* **Operational semantics** — all three shapes lack preconditions / effects /
  failure modes; they are filled with the neutral defaults above. A converted
  legacy tool cannot fail or mutate state under the Alg-11 simulator until
  these are authored.
* **ToolACE** —
  - ``diversity_level`` (the TSS synthesis-time diversity metadata) has no
    canonical slot and is dropped.
  - JSON-Schema properties beyond the flat ``ParamSpec`` surface (nested
    ``properties``/``items``/``anyOf``/... ) are flattened away: only
    ``type``/``description``/``enum``/``pattern``/``default`` survive.
  - A JSON-Schema union ``type`` (a list, e.g. ``["string", "null"]``) is
    joined with ``|``; a property with no ``type`` gets ``"string"``. Both are
    approximations (``ParamSpec.type`` is a plain string).
* **ACEBench** —
  - Nested parameter structure is dropped: an ``array`` param's ``items`` and
    a ``dict`` param's nested ``properties``/``required`` have no flat
    ``ParamSpec`` slot (only the outer type name, mapped as above).
  - ToolACE embeds defaults/constraints inline in the description text (Fig
    15); there is no ``default`` field to map, so ``ParamSpec.default`` stays
    ``None``.
* **AgentInstruct** —
  - No return schema exists in the ``ApiSpec`` shape;
    ``Interface.returns`` is the empty dict.
  - Property objects are ``{type, description}`` leaves; no
    ``enum``/``pattern``/``default`` to map.
  - The legacy flow slugifies display names (``"Search Food Items"`` →
    ``search_Food_Items``) only for Chat-Completions dispatch; the adapter
    keeps the display name verbatim (``ToolSpec.name`` has no identifier
    pattern constraint), so slugification is the caller's concern.
* **All adapters** — when a legacy ``description`` is missing/blank (the
  canonical schema requires ``min_length=1``), it is back-filled with the
  tool name, mirroring ACEBench's ``_coerce_api_def`` / ToolACE's
  ``_api_def_to_tool_def`` fallback behaviour.
"""

from __future__ import annotations

from typing import Any

from toolsynth.schemas.tool_spec import Interface, ParamSpec, ToolSpec

# ToolACE(=ACEBench ToolACE-vocabulary) type-name -> JSON-Schema type-name.
# Verbatim from ``2501.12851_ACEBench/src/data/api_synthesis.py``
# (``_TOOLACE_TO_JSON_TYPE``): ``dict``→``object`` and ``float``→``number``
# are the two non-identity mappings; the rest pass through.
_TOOLACE_TO_JSON_TYPE: dict[str, str] = {
    "integer": "integer",
    "float": "number",
    "string": "string",
    "array": "array",
    "dict": "object",
    "bool": "boolean",
    "boolean": "boolean",
    "object": "object",
    "number": "number",
}


def _coerce_description(description: Any, name: str) -> str:
    """Return a non-blank description, falling back to the tool name.

    ``ToolSpec.description`` has ``min_length=1``; the legacy back-fill when a
    description is missing/blank is the tool's own name (the exact behaviour
    of ACEBench's ``_coerce_api_def`` and ``_api_def_to_tool_def``).
    """
    if isinstance(description, str) and description.strip():
        return description
    return name


def _coerce_type(type_name: Any, vocabulary: dict[str, str] | None = None) -> str:
    """Normalise a legacy ``type`` slot onto ``ParamSpec.type`` (a plain str).

    ``vocabulary`` optionally renames ToolACE-flavoured type names (``dict`` /
    ``float`` / ``bool``) onto their JSON-Schema equivalents; pass ``None`` for
    shapes that are already JSON-Schema typed. A JSON-Schema union type (a
    list) is joined with ``|``; a missing type falls back to ``"string"``.
    """
    if isinstance(type_name, (list, tuple)):
        return "|".join(_coerce_type(t, vocabulary) for t in type_name)
    if not isinstance(type_name, str) or not type_name.strip():
        return "string"
    if vocabulary is not None:
        return vocabulary.get(type_name, type_name)
    return type_name


def _param_spec_from_property(
    prop: Any, vocabulary: dict[str, str] | None = None
) -> ParamSpec:
    """Build a flat :class:`ParamSpec` from one legacy property dict.

    Only the ``ParamSpec`` surface survives (``type`` / ``description`` /
    ``enum`` / ``pattern`` / ``default``); every other JSON-Schema key the
    legacy property may carry (nested ``properties``, ``items``, ...) has no
    canonical slot and is dropped (see the module-level note).
    """
    prop = prop if isinstance(prop, dict) else {}
    enum = prop.get("enum")
    return ParamSpec(
        type=_coerce_type(prop.get("type"), vocabulary),
        description=prop.get("description"),
        enum=list(enum) if isinstance(enum, list) else None,
        pattern=prop.get("pattern"),
        default=prop.get("default"),
    )


def _interface_from_properties(
    properties: Any,
    required: Any,
    returns: Any = None,
    vocabulary: dict[str, str] | None = None,
) -> Interface:
    """Build an :class:`Interface` from a properties map + required list."""
    props = properties if isinstance(properties, dict) else {}
    req = [str(r) for r in required] if isinstance(required, (list, tuple)) else []
    return Interface(
        parameters={
            str(name): _param_spec_from_property(spec, vocabulary)
            for name, spec in props.items()
        },
        required=req,
        returns=dict(returns) if isinstance(returns, dict) else {},
    )


# --- ToolACE -------------------------------------------------------------------


def toolace_apidef_to_toolspec(d: dict) -> ToolSpec:
    """Convert a ToolACE ``ApiDef`` dict (its ``to_json`` wire shape) to a
    canonical :class:`ToolSpec`.

    ``name`` / ``description`` / ``required`` map directly;
    ``parameters["properties"]`` becomes ``Interface.parameters`` (already
    JSON-Schema typed — passed through, nested structure flattened) and
    ``returns`` becomes ``Interface.returns`` verbatim. ``diversity_level``
    and any nested property structure are dropped (see the module-level note).
    The operational-semantics fields get their documented empty defaults.
    """
    name = str(d["name"])
    parameters = d.get("parameters") or {}
    properties = parameters.get("properties") or {}
    interface = _interface_from_properties(
        properties, d.get("required"), returns=d.get("returns") or {}
    )
    return ToolSpec(
        name=name,
        description=_coerce_description(d.get("description"), name),
        interface=interface,
    )


def toolspec_to_toolace_apidef(spec: ToolSpec) -> dict:
    """Reconstruct the ToolACE ``ApiDef`` dict shape from a canonical
    :class:`ToolSpec`.

    Emits exactly the keys ``ApiDef.to_json`` emits so M3 keeps ToolACE's
    on-disk JSONL format unchanged: ``{"name", "description", "parameters"
    (full JSON Schema), "required", "returns", "diversity_level"}``.
    ``parameters`` is rebuilt as ``{"type": "object", "properties": {...}}``
    with each :class:`ParamSpec` projected back to its JSON-Schema keys; the
    top-level ``required`` list mirrors the observed ``ApiDef`` convention
    (``required`` is a sibling of ``parameters``, not nested inside it —
    ``ToolACE/examples/sample_pool.json``). ``diversity_level`` is always
    ``None``: the canonical spec has no slot for it.
    """
    properties: dict[str, Any] = {}
    for pname, pspec in spec.interface.parameters.items():
        entry: dict[str, Any] = {"type": pspec.type}
        if pspec.description is not None:
            entry["description"] = pspec.description
        if pspec.enum is not None:
            entry["enum"] = list(pspec.enum)
        if pspec.pattern is not None:
            entry["pattern"] = pspec.pattern
        if pspec.default is not None:
            entry["default"] = pspec.default
        properties[pname] = entry
    return {
        "name": spec.name,
        "description": spec.description,
        "parameters": {"type": "object", "properties": properties},
        "required": list(spec.interface.required),
        "returns": dict(spec.interface.returns),
        "diversity_level": None,
    }


# --- ACEBench -------------------------------------------------------------------


def acebench_apidef_to_toolspec(d: dict) -> ToolSpec:
    """Convert an ACEBench ``ApiDef`` dict (the ``ApiDef`` TypedDict shape) to
    a canonical :class:`ToolSpec`.

    ``name`` / ``description`` map directly. ``parameters`` is ToolACE's
    wrapper (``{"type": "dict", "properties": {...}, "required": [...]}``) —
    it is unwrapped, the ToolACE type vocabulary (``dict``/``float``/``bool``)
    is renamed onto JSON-Schema types with the legacy module's own mapping
    table, and the wrapper's inner ``required`` becomes
    ``Interface.required``. The optional ``results`` return-spec becomes
    ``Interface.returns`` verbatim (it is already stored in JSON-Schema form).
    Nested ``items``/``properties`` inside a param are dropped; the
    operational-semantics fields get their documented empty defaults.
    """
    name = str(d["name"])
    parameters = d.get("parameters") or {}
    properties = parameters.get("properties") or {}
    interface = _interface_from_properties(
        properties,
        parameters.get("required"),
        returns=d.get("results"),
        vocabulary=_TOOLACE_TO_JSON_TYPE,
    )
    return ToolSpec(
        name=name,
        description=_coerce_description(d.get("description"), name),
        interface=interface,
    )


# --- AgentInstruct ----------------------------------------------------------------


def agentinstruct_apispec_to_toolspec(d: dict) -> ToolSpec:
    """Convert an AgentInstruct ``ApiSpec`` dict (its ``model_dump`` shape) to
    a canonical :class:`ToolSpec`.

    ``name`` / ``description`` map directly (the display name is kept
    verbatim — slugification is the legacy dispatch layer's concern).
    ``parameters`` is already ``{"type": "object", "properties": {...}}``;
    each ``{type, description}`` leaf becomes a :class:`ParamSpec` (types are
    already JSON-ish and pass through). ``required`` is read from the top
    level, falling back to a ``required`` nested inside ``parameters`` — the
    same leniency the legacy model's ``_normalize_required`` validator
    applies. ``ApiSpec`` has no return schema, so ``Interface.returns`` is the
    empty dict; the operational-semantics fields get their documented empty
    defaults.
    """
    name = str(d["name"])
    parameters = d.get("parameters") or {}
    properties = parameters.get("properties") or {}
    required = d.get("required")
    if required is None:
        nested = parameters.get("required") if isinstance(parameters, dict) else None
        required = nested
    interface = _interface_from_properties(properties, required)
    return ToolSpec(
        name=name,
        description=_coerce_description(d.get("description"), name),
        interface=interface,
    )


__all__ = [
    "toolace_apidef_to_toolspec",
    "toolspec_to_toolace_apidef",
    "acebench_apidef_to_toolspec",
    "agentinstruct_apispec_to_toolspec",
]
