"""Tests for ``toolsynth.schemas`` — the ported canonical contracts, the
legacy-shape adapters, and the sandboxed predicate evaluator."""

from __future__ import annotations

import json

import pytest

from toolsynth.schemas import (
    Interface,
    ParamSpec,
    State,
    ToolSpec,
    acebench_apidef_to_toolspec,
    agentinstruct_apispec_to_toolspec,
    toolace_apidef_to_toolspec,
    toolspec_to_toolace_apidef,
)
from toolsynth.schemas.predicates import PredicateError, eval_predicate

# ---------------------------------------------------------------------------
# Fixtures — field names copied EXACTLY from the legacy sources:
#   * ToolACE     : ToolACE/src/toolace/schemas.py ``ApiDef.to_json`` wire
#                   shape (cf. ToolACE/examples/sample_pool.json)
#   * ACEBench    : 2501.12851_ACEBench/src/data/api_synthesis.py
#                   ``ApiDef``/``ApiParam`` TypedDicts
#   * AgentInstruct: 2407.03502_AgentInstruct/src/llm_client.py
#                   ``ApiSpec``/``ApiParameter`` ``model_dump`` shape
# ---------------------------------------------------------------------------

TOOLACE_API: dict = {
    "name": "get_weather",
    "description": "Get the current weather for a given location.",
    "parameters": {
        "type": "object",
        "properties": {
            "location": {"type": "string", "description": "City name or 'lat,long'."},
            "units": {
                "type": "string",
                "enum": ["celsius", "fahrenheit"],
                "description": "Temperature unit.",
            },
            "days": {
                "type": "integer",
                "description": "Forecast horizon in days.",
                "default": 5,
            },
        },
    },
    "required": ["location"],
    "returns": {
        "type": "object",
        "properties": {
            "temperature": {
                "type": "number",
                "description": "Degrees in the requested unit.",
            },
            "condition": {"type": "string"},
            "units": {"type": "string"},
        },
    },
    "diversity_level": 1,
}

ACEBENCH_API: dict = {
    "name": "finance.convert_currency",
    "description": "Convert an amount between two currencies.",
    "parameters": {
        "type": "dict",
        "properties": {
            "amount": {"type": "float", "description": "Amount in the source currency."},
            "from_currency": {"type": "string", "enum": ["USD", "EUR"]},
            "tags": {"type": "array", "items": {"type": "string"}},
            "notes": {
                "type": "dict",
                "properties": {"memo": {"type": "string"}},
                "required": ["memo"],
            },
        },
        "required": ["amount", "from_currency"],
    },
    "results": {"type": "object", "properties": {"converted": {"type": "number"}}},
}

AGENTINSTRUCT_API: dict = {
    "name": "Search Food Items",
    "description": "Search for food items matching a query.",
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "The search query."},
            "limit": {"type": "number", "description": "Maximum results."},
        },
    },
    "required": ["query"],
}


# ---------------------------------------------------------------------------
# ToolSpec.to_openai_schema
# ---------------------------------------------------------------------------


def _canonical_spec() -> ToolSpec:
    return ToolSpec(
        name="get_weather",
        description="Get the current weather for a given location.",
        interface=Interface(
            parameters={
                "location": ParamSpec(
                    type="string", description="City name or 'lat,long'."
                ),
                "units": ParamSpec(
                    type="string", enum=["celsius", "fahrenheit"], default="celsius"
                ),
            },
            required=["location"],
            returns={"type": "object", "properties": {"temperature": {"type": "number"}}},
        ),
    )


class TestOpenAiSchema:
    def test_shape(self) -> None:
        schema = _canonical_spec().to_openai_schema()
        assert schema["type"] == "function"
        assert set(schema.keys()) == {"type", "function"}
        function = schema["function"]
        assert set(function.keys()) == {"name", "description", "parameters"}
        assert function["name"] == "get_weather"
        assert function["description"] == "Get the current weather for a given location."
        parameters = function["parameters"]
        assert parameters["type"] == "object"
        assert parameters["required"] == ["location"]
        location = parameters["properties"]["location"]
        assert location["type"] == "string"
        assert location["description"] == "City name or 'lat,long'."
        units = parameters["properties"]["units"]
        assert units["enum"] == ["celsius", "fahrenheit"]
        assert units["default"] == "celsius"

    def test_round_trip_sanity(self) -> None:
        schema = _canonical_spec().to_openai_schema()
        # JSON-serializable and free of the executor-internal fields.
        blob = json.dumps(schema)
        assert "preconditions" not in blob and "failure_modes" not in blob
        parsed = json.loads(blob)
        assert parsed == schema
        # The schema is re-loadable into an equivalent canonical interface.
        fn = parsed["function"]
        rebuilt = ToolSpec(
            name=fn["name"],
            description=fn["description"],
            interface=Interface(
                parameters={
                    name: ParamSpec(
                        type=spec["type"],
                        description=spec.get("description"),
                        enum=spec.get("enum"),
                        pattern=spec.get("pattern"),
                        default=spec.get("default"),
                    )
                    for name, spec in fn["parameters"]["properties"].items()
                },
                required=fn["parameters"]["required"],
            ),
        )
        assert rebuilt.to_openai_schema() == schema

    def test_operational_defaults(self) -> None:
        spec = _canonical_spec()
        # Schema-documented neutral defaults: empty preconditions/effect/
        # failure_modes => success-only tool under the simulator.
        assert spec.preconditions == []
        assert spec.effect == []
        assert spec.failure_modes == []


# ---------------------------------------------------------------------------
# ToolACE adapter (forward + reverse)
# ---------------------------------------------------------------------------


class TestToolAceAdapter:
    def test_forward(self) -> None:
        spec = toolace_apidef_to_toolspec(TOOLACE_API)
        assert isinstance(spec, ToolSpec)
        assert spec.name == "get_weather"
        assert spec.description == "Get the current weather for a given location."
        assert spec.interface.required == ["location"]
        params = spec.interface.parameters
        assert set(params.keys()) == {"location", "units", "days"}
        assert params["location"].type == "string"
        assert params["location"].description == "City name or 'lat,long'."
        assert params["units"].type == "string"
        assert params["units"].enum == ["celsius", "fahrenheit"]
        assert params["days"].type == "integer"
        assert params["days"].default == 5
        assert spec.interface.returns == TOOLACE_API["returns"]
        # No operational semantics in the legacy shape -> documented defaults.
        assert spec.preconditions == [] and spec.effect == []
        assert spec.failure_modes == []

    def test_reverse_round_trip(self) -> None:
        spec = toolace_apidef_to_toolspec(TOOLACE_API)
        out = toolspec_to_toolace_apidef(spec)
        # The exact ApiDef.to_json key set.
        assert set(out.keys()) == {
            "name",
            "description",
            "parameters",
            "required",
            "returns",
            "diversity_level",
        }
        # Fields the DLV rules check (R1 necessary fields, R2.2 required,
        # R2.3 parameters schema incl. patterns) survive verbatim.
        assert out["name"] == TOOLACE_API["name"]
        assert out["description"] == TOOLACE_API["description"]
        assert out["required"] == TOOLACE_API["required"]
        assert out["parameters"]["type"] == "object"
        assert out["parameters"]["properties"]["location"] == {
            "type": "string",
            "description": "City name or 'lat,long'.",
        }
        assert out["parameters"]["properties"]["units"] == {
            "type": "string",
            "enum": ["celsius", "fahrenheit"],
            "description": "Temperature unit.",
        }
        assert out["parameters"]["properties"]["days"] == {
            "type": "integer",
            "description": "Forecast horizon in days.",
            "default": 5,
        }
        # Return schema — including any description inside it — is preserved.
        assert out["returns"] == TOOLACE_API["returns"]
        assert (
            out["returns"]["properties"]["temperature"]["description"]
            == "Degrees in the requested unit."
        )
        # Documented loss: the canonical spec has no diversity_level slot.
        assert out["diversity_level"] is None
        # Every required entry is still a declared property (R2-adjacent).
        assert all(r in out["parameters"]["properties"] for r in out["required"])

    def test_pattern_survives_round_trip(self) -> None:
        api = {
            "name": "book_flight",
            "description": "Book a flight by confirmation code.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "pattern": r"^[A-Z0-9]{6}$",
                    }
                },
            },
            "required": ["code"],
            "returns": {},
            "diversity_level": None,
        }
        out = toolspec_to_toolace_apidef(toolace_apidef_to_toolspec(api))
        assert out["parameters"]["properties"]["code"]["pattern"] == r"^[A-Z0-9]{6}$"
        assert out["parameters"]["properties"]["code"]["type"] == "string"


# ---------------------------------------------------------------------------
# ACEBench adapter
# ---------------------------------------------------------------------------


class TestAcebenchAdapter:
    def test_forward(self) -> None:
        spec = acebench_apidef_to_toolspec(ACEBENCH_API)
        assert isinstance(spec, ToolSpec)
        assert spec.name == "finance.convert_currency"
        assert spec.description == "Convert an amount between two currencies."
        assert spec.interface.required == ["amount", "from_currency"]
        params = spec.interface.parameters
        assert set(params.keys()) == {"amount", "from_currency", "tags", "notes"}
        # ToolACE type vocabulary -> JSON-Schema types (legacy rename table).
        assert params["amount"].type == "number"  # float -> number
        assert params["from_currency"].type == "string"
        assert params["from_currency"].enum == ["USD", "EUR"]
        assert params["tags"].type == "array"
        assert params["notes"].type == "object"  # dict -> object
        assert params["amount"].description == "Amount in the source currency."
        # results return-spec passes through verbatim.
        assert spec.interface.returns == ACEBENCH_API["results"]
        assert spec.preconditions == [] and spec.effect == []
        assert spec.failure_modes == []


# ---------------------------------------------------------------------------
# AgentInstruct adapter
# ---------------------------------------------------------------------------


class TestAgentInstructAdapter:
    def test_forward(self) -> None:
        spec = agentinstruct_apispec_to_toolspec(AGENTINSTRUCT_API)
        assert isinstance(spec, ToolSpec)
        # Display name kept verbatim (slugification is the dispatch layer's
        # concern in the legacy flow).
        assert spec.name == "Search Food Items"
        assert spec.description == "Search for food items matching a query."
        assert spec.interface.required == ["query"]
        params = spec.interface.parameters
        assert set(params.keys()) == {"query", "limit"}
        assert params["query"].type == "string"
        assert params["query"].description == "The search query."
        assert params["limit"].type == "number"
        # No return schema in the ApiSpec shape -> empty dict.
        assert spec.interface.returns == {}
        assert spec.preconditions == [] and spec.effect == []
        assert spec.failure_modes == []

    def test_nested_required_fallback(self) -> None:
        # The legacy model's _normalize_required pulls a ``required`` nested
        # under ``parameters`` when the top level omits it.
        d = {
            "name": "Search Food Items",
            "description": "Search for food items matching a query.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        }
        spec = agentinstruct_apispec_to_toolspec(d)
        assert spec.interface.required == ["query"]


# ---------------------------------------------------------------------------
# predicates.py — safe-evaluation smoke tests
# ---------------------------------------------------------------------------


class TestPredicates:
    def _state(self) -> State:
        return State(
            vars={"balance": 500.0, "order_status": "shipped"},
            instances={"o1": {"status": "shipped", "total": 42}},
            clock=3,
        )

    def test_passing_expression(self) -> None:
        state = self._state()
        assert (
            eval_predicate('state.vars["balance"] >= 100 and state.clock < 5', state, {})
            is True
        )
        assert (
            eval_predicate('args["amount"] <= state.vars["balance"]', state, {"amount": 250.0})
            is True
        )
        assert eval_predicate('state.instances["o1"]["status"] == "shipped"', state, {}) is True

    def test_rejecting_expression(self) -> None:
        state = self._state()
        # A well-formed but false predicate rejects (evaluates to False).
        assert eval_predicate('state.vars["balance"] < 100', state, {}) is False
        # Empty expression is the documented "always true" boundary condition.
        assert eval_predicate("", state, {}) is True
        assert eval_predicate('state.vars["order_status"] == "pending"', state, {}) is False

    def test_sandbox_refuses_disallowed_nodes(self) -> None:
        state = self._state()
        with pytest.raises(PredicateError):
            eval_predicate("__import__('os').system('true')", state, {})
        with pytest.raises(PredicateError):
            eval_predicate("[x for x in state.vars]", state, {})
        with pytest.raises(PredicateError):
            eval_predicate("open('/etc/passwd')", state, {})
        with pytest.raises(PredicateError):
            eval_predicate("state.vars['balance'] >=", state, {})  # syntax error
