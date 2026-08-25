"""Sandbox tests — the ported ACEBench three-component sandbox (§2 / Alg-6).

Adapted from ``2501.12851_ACEBench/tests/`` (the sandbox coverage lived in
``test_other_modules.py`` — scenario wiring tests 7-8 — and
``test_review_fixes.py`` — the ``_validate_arguments`` bool-rejection test),
plus a new end-to-end test that ``SandboxEnvironment.execute`` drives the
mobile scenario through the BaseEnvironment contract without any LLM.
"""

from __future__ import annotations

import json

import pytest

from toolsynth.environment.base import BaseEnvironment
from toolsynth.environment.sandbox.adapter import SandboxEnvironment
from toolsynth.environment.sandbox.base import (
    ExecutionMonitor,
    FunctionalInterface,
    Instance,
    PreconditionError,
    Sandbox,
    _schema_to_json_schema,
    _validate_arguments,
)
from toolsynth.environment.sandbox.registry import InterfaceRegistry
from toolsynth.environment.sandbox.scenarios import ScenarioRegistry
from toolsynth.environment.sandbox.scenarios.base import Scenario
from toolsynth.environment.sandbox.scenarios.financial import FinancialScenario
from toolsynth.environment.sandbox.scenarios.food_delivery import FoodDeliveryScenario
from toolsynth.environment.sandbox.scenarios.mobile import MobileScenario
from toolsynth.environment.sandbox.scenarios.travel import TravelScenario


# ----------------------------------------------------------------------------
# _validate_arguments — bool is not an integer / number (review Major 4)
# ----------------------------------------------------------------------------
def test_validate_arguments_bool_rejected_for_numeric_params() -> None:
    for type_name in ("integer", "number"):
        for value in (True, False):
            try:
                _validate_arguments({"x": value}, {"x": {"type": type_name}})
            except ValueError as exc:
                assert "bool" in str(exc)
            else:  # pragma: no cover
                raise AssertionError(
                    f"bool must not satisfy {type_name}")

    # The legitimate cases still pass.
    _validate_arguments({"x": 3}, {"x": {"type": "integer"}})
    _validate_arguments({"x": 3}, {"x": {"type": "number"}})
    _validate_arguments({"x": 3.5}, {"x": {"type": "number"}})
    _validate_arguments({"x": True}, {"x": {"type": "boolean"}})
    # ...and an int still does NOT satisfy `boolean`.
    try:
        _validate_arguments({"x": 1}, {"x": {"type": "boolean"}})
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("int must not satisfy boolean")


def test_validate_arguments_required_pattern_enum() -> None:
    # Missing required parameter.
    with pytest.raises(ValueError, match="missing required parameter"):
        _validate_arguments({}, {"x": {"type": "string", "required": True}})
    # Optional and absent — fine.
    _validate_arguments({}, {"x": {"type": "string"}})
    # Pattern (Special-Error constraint of Figures 11/19).
    with pytest.raises(ValueError, match="does not match pattern"):
        _validate_arguments({"x": "abc"}, {"x": {"type": "string",
                                                "pattern": r"\d+"}})
    _validate_arguments({"x": "123"}, {"x": {"type": "string", "pattern": r"\d+"}})
    # Enum.
    with pytest.raises(ValueError, match="not in enum"):
        _validate_arguments({"x": "nope"}, {"x": {"type": "string",
                                                  "enum": ["yes", "maybe"]}})


def test_schema_to_json_schema_shape() -> None:
    schema = _schema_to_json_schema({
        "a": {"type": "string", "required": True, "pattern": "p"},
        "b": {"type": "number", "enum": [1, 2], "description": "b"},
        "c": {"type": "string"},
    })
    assert schema == {
        "type": "object",
        "properties": {
            "a": {"type": "string", "pattern": "p"},
            "b": {"type": "number", "enum": [1, 2], "description": "b"},
            "c": {"type": "string"},
        },
        "required": ["a"],
    }


# ----------------------------------------------------------------------------
# InterfaceRegistry + Instance + monitor
# ----------------------------------------------------------------------------
def test_interface_registry() -> None:
    registry = InterfaceRegistry()
    iface = FunctionalInterface(
        name="f", params_schema={}, preconditions=None,
        handler=lambda instance, arguments: {"ok": True})
    assert registry.register(iface) is iface
    assert registry.get("f") is iface
    assert "f" in registry
    assert "g" not in registry
    assert len(registry) == 1
    assert registry.all() == [iface]
    with pytest.raises(KeyError):
        registry.get("g")


def test_instance_transition_log_and_snapshot() -> None:
    instance = Instance({"balance": 100})
    instance.apply_transition("balance", 90)
    instance.apply_transition("order", "placed")  # absent before → None old
    assert instance.transition_log == [
        ("balance", 100, 90),
        ("order", None, "placed"),
    ]
    snapshot = instance.snapshot()
    assert snapshot == {"balance": 90, "order": "placed"}
    # The snapshot is a copy — mutating it does not touch the instance.
    snapshot["balance"] = 0
    assert instance.attributes["balance"] == 90


def test_execution_monitor_records_and_process() -> None:
    monitor = ExecutionMonitor()
    monitor.log_call("f", {"x": 1}, result={"ok": True})
    monitor.log_call("g", {"y": 2}, error="boom")
    assert monitor.process() == [
        {"name": "f", "arguments": {"x": 1}},
        {"name": "g", "arguments": {"y": 2}},
    ]


# ----------------------------------------------------------------------------
# Sandbox.invoke failure taxonomy (never raises; every failure is logged)
# ----------------------------------------------------------------------------
def test_sandbox_invoke_unknown_function() -> None:
    sandbox = Sandbox()
    result = sandbox.invoke("nope", {"x": 1})
    assert result == {"error": "unknown function: nope"}
    assert sandbox.monitor.process() == [{"name": "nope", "arguments": {"x": 1}}]


def test_sandbox_invoke_handler_returned_error_dict_logged_as_failure() -> None:
    def handler(instance: Instance, arguments: dict) -> dict:
        return {"error": "boom"}

    sandbox = Sandbox()
    sandbox.register(FunctionalInterface(
        name="failing", params_schema={}, preconditions=None, handler=handler))
    result = sandbox.invoke("failing", {})
    assert result == {"error": "boom"}
    # Logged with error (not result) so PA / error_kind classify it as failed.
    assert sandbox.monitor._records == [
        {"name": "failing", "arguments": {}, "result": None, "error": "boom"}
    ]


def test_sandbox_invoke_handler_bug_does_not_raise() -> None:
    def handler(instance: Instance, arguments: dict) -> dict:
        raise RuntimeError("handler bug")

    sandbox = Sandbox()
    sandbox.register(FunctionalInterface(
        name="buggy", params_schema={}, preconditions=None, handler=handler))
    result = sandbox.invoke("buggy", {})
    assert result == {"error": "RuntimeError: handler bug"}
    assert sandbox.monitor.process() == [{"name": "buggy", "arguments": {}}]


def test_sandbox_invoke_precondition_guidance() -> None:
    def handler(instance: Instance, arguments: dict) -> dict:
        return {"ok": True}

    sandbox = Sandbox()
    sandbox.register(FunctionalInterface(
        name="guarded",
        params_schema={"x": {"type": "string"}},
        preconditions=(lambda instance, arguments: bool(arguments.get("x")),
                       "x is required; provide it and retry."),
        handler=handler,
    ))
    result = sandbox.invoke("guarded", {"x": ""})
    assert result == {"error": "x is required; provide it and retry."}
    assert sandbox.instance.attributes == {}  # state NOT mutated
    # The exception itself carries the guidance (App. B.1 line 342).
    with pytest.raises(PreconditionError, match="guidance"):
        raise PreconditionError("guidance")


# ----------------------------------------------------------------------------
# Scenario wiring (ported from test_other_modules.py test_7)
# ----------------------------------------------------------------------------
def test_scenarios_build_task_valid() -> None:
    """Each registered scenario's build_task ideal_process replays cleanly and
    its target equals a fresh replay snapshot."""
    for name in ScenarioRegistry.names():
        scenario = ScenarioRegistry.get(name)
        task = scenario.build_task()
        assert {"question", "scenario_prompt", "scenario_type",
                "ideal_process", "target"} <= set(task)
        assert task["scenario_type"] in ("multi_step", "multi_turn")
        # Replay on a FRESH sandbox; every call must succeed (no error logged).
        sandbox = scenario.build_sandbox()
        for call in task["ideal_process"]:
            res = sandbox.invoke(call["name"], call.get("arguments") or {})
            assert not (isinstance(res, dict) and res.get("error")), \
                f"{name}: {call['name']} failed -> {res}"
        # target is consistent with the sandbox's own state machine.
        assert sandbox.instance.snapshot() == task["target"], name


def test_scenario_registry_wiring() -> None:
    assert ScenarioRegistry.names() == [
        "financial", "food_delivery", "mobile", "travel"]
    assert isinstance(ScenarioRegistry.get("financial"), FinancialScenario)
    assert isinstance(ScenarioRegistry.get("food_delivery"), FoodDeliveryScenario)
    assert isinstance(ScenarioRegistry.get("mobile"), MobileScenario)
    assert isinstance(ScenarioRegistry.get("travel"), TravelScenario)
    with pytest.raises(ValueError, match="unknown scenario"):
        ScenarioRegistry.get("nope")
    # Sandbox construction registers every named functional module.
    sandbox = ScenarioRegistry.build_sandbox("mobile")
    assert [i.name for i in sandbox.registry.all()] == [
        "communication_services", "reminder_management",
        "memo_management", "alarm_configuration",
    ]


def test_scenario_base_validates_initial_state() -> None:
    class Incomplete(Scenario):
        core_state_variables = ["missing"]
        initial_state = {}

    with pytest.raises(ValueError, match="missing.*core state variables"):
        Incomplete()

    with pytest.raises(NotImplementedError):
        Scenario().build_task()


def test_mobile_scenario_semantics() -> None:
    sandbox = MobileScenario().build_sandbox()
    # Reminder create → delete round-trip (scheduling precision).
    sandbox.invoke("reminder_management",
                   {"action": "create", "title": "Buy milk"})
    assert sandbox.instance.attributes["reminders"] == [
        {"title": "Buy milk", "description": "", "time": ""}]
    sandbox.invoke("reminder_management",
                   {"action": "delete", "title": "Buy milk"})
    assert sandbox.instance.attributes["reminders"] == []
    # Memo save overwrites by title.
    sandbox.invoke("memo_management",
                   {"action": "save", "title": "shopping", "body": "milk"})
    sandbox.invoke("memo_management",
                   {"action": "save", "title": "shopping", "body": "eggs"})
    assert sandbox.instance.attributes["memos"] == {"shopping": "eggs"}


# ----------------------------------------------------------------------------
# SandboxEnvironment — the BaseEnvironment adapter, end-to-end, no LLM
# ----------------------------------------------------------------------------
def test_sandbox_environment_mobile_end_to_end() -> None:
    env = SandboxEnvironment(ScenarioRegistry.build_sandbox("mobile"))
    assert isinstance(env, BaseEnvironment)

    # (1) A successful call mutates state and is monitored.
    result = env.execute("reminder_management",
                         {"action": "create", "title": "Buy milk"})
    assert result == {"action": "create",
                      "reminder": {"title": "Buy milk", "description": "",
                                   "time": ""}}
    assert env.sandbox.instance.attributes["reminders"][0]["title"] == "Buy milk"
    assert env.sandbox.monitor.process() == [
        {"name": "reminder_management",
         "arguments": {"action": "create", "title": "Buy milk"}},
    ]

    # (2) Validation failure (missing required parameter) never raises.
    bad = env.execute("reminder_management", {"action": "create"})
    assert "missing required parameter" in bad["error"]

    # (3) Precondition failure with user guidance (App. B.1 line 342) —
    # logged as a failed call, state NOT mutated.
    guided = env.execute("alarm_configuration", {"action": "set", "time": ""})
    assert guided == {"error": "An alarm requires a time; please provide "
                               "the alarm time and retry."}
    assert env.sandbox.instance.attributes["alarms"] == {}
    assert env.sandbox.monitor.process()[-1]["name"] == "alarm_configuration"

    # (4) render_observation replicates the agent-loop tool-message content.
    assert env.render_observation(result) == json.dumps(
        result, ensure_ascii=False, default=str)
    assert env.render_observation(guided) == json.dumps(
        guided, ensure_ascii=False, default=str)

    # (5) tool_definitions: the DeepSeek tool list for the chat API.
    defs = env.tool_definitions()
    assert [d["function"]["name"] for d in defs] == [
        "communication_services", "reminder_management",
        "memo_management", "alarm_configuration",
    ]
    for d in defs:
        assert d["type"] == "function"
        assert d["function"]["parameters"]["type"] == "object"

    # (6) as_tool_executor bridges execute + render into the tool loop.
    rendered = env.as_tool_executor()(
        "memo_management", {"action": "save", "title": "t", "body": "b"})
    assert json.loads(rendered) == {"action": "save", "title": "t"}

    # (7) initialize() re-arms the sandbox: attributes + monitor reset.
    snapshot = env.initialize()
    assert snapshot == {"notifications": [], "reminders": [], "memos": {},
                        "alarms": {}}
    assert env.sandbox.instance.attributes == snapshot
    assert env.sandbox.monitor.process() == []
    assert env.sandbox.instance.transition_log == []


def test_sandbox_environment_reset_is_deep() -> None:
    env = SandboxEnvironment(ScenarioRegistry.build_sandbox("mobile"))
    env.execute("communication_services",
                {"action": "send", "recipient": "a", "content": "hi"})
    env.initialize()
    # The reset snapshot's containers must not alias the mutated live lists.
    env.execute("communication_services",
                {"action": "send", "recipient": "b", "content": "yo"})
    assert [n["recipient"] for n in env.sandbox.instance.attributes["notifications"]] \
        == ["b"]


# ----------------------------------------------------------------------------
# RealSandbox — import + Protocol assertions only (K8s not exercised)
# ----------------------------------------------------------------------------
def test_real_sandbox_module_imports_and_protocol_exists() -> None:
    from toolsynth.environment import real_sandbox

    assert hasattr(real_sandbox, "RealSandbox")
    assert hasattr(real_sandbox, "K8sSandboxLike")
    assert hasattr(real_sandbox, "execute_real")
    assert hasattr(real_sandbox, "K8sSandbox")
    assert hasattr(real_sandbox, "SandboxResult")
    assert hasattr(real_sandbox, "RoutingError")
    # The Protocol is a type exposing the minimal run(code, tests) surface.
    assert isinstance(real_sandbox.K8sSandboxLike, type)
    assert "run" in real_sandbox.K8sSandboxLike.__protocol_attrs__
    assert issubclass(real_sandbox.RealSandbox, BaseEnvironment)
    # Lazy kubernetes import: the module must import without the package
    # (importing this test file already proves it) and keep the dependency
    # out of module scope.
    import sys
    assert "kubernetes" not in vars(real_sandbox)
    assert "kubernetes" not in sys.modules
