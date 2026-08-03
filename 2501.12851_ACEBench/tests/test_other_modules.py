"""Offline tests for the non-`data/` module hardening (A1-A4, B1, C1-C3).

Runs with NO API key via async ``FakeClient`` stubs (the same pattern as
``test_normal_construction.py``). Runnable two ways:
  - ``python -m tests.test_other_modules`` (self-driving ``_run_all`` main)
  - ``pytest tests/test_other_modules.py`` (each ``test_*`` is a pytest case)

Covers:
  1. equality module (B1) + the A1 bool/int/float regression — distinct in BOTH
     ordered and multiset paths; nested deep_eq; callset multiset vs ordered;
     agent ``calls_equal`` now strict; ``evaluate_normal`` end-to-end.
  2. ``chat_complete`` (A4) — retry-on-transient then success; persistent
     transient -> ``LLMCallError``; non-transient -> ``LLMCallError`` fast;
     empty-``choices`` -> synthetic empty completion.
  3. agent loop (A2/A3) — always-tool_calls -> ``tool_rounds_exhausted`` sentinel
     + no spin; ``max_turns=0`` -> untouched sandbox, zero LLM calls.
  4. scenario wiring (C1-C3) — all 4 ``build_task`` ideal_processes replay with
     no failed calls and a consistent target; ``run_scenario('financial')``
     end-to-end grades ``process_acc=1.0, end_to_end_acc=1``.
"""

from __future__ import annotations

import asyncio
import types
from typing import Any

import src.llm as llm
from src.agent.loop import run_agent_dialogue
from src.agent.runner import run_scenario
from src.eval.ast_utils import Call  # noqa: F401  (re-exported shape for readers)
from src.eval.equality import callset_eq, calls_equal, deep_eq, freeze
from src.eval.normal import evaluate_normal
from src.llm import LLMCallError
from src.sandbox.base import Sandbox
from src.sandbox.scenarios import ScenarioRegistry


# ----------------------------------------------------------------------------
# FakeClient + completion helpers
# ----------------------------------------------------------------------------
def _completion(text: str = "", tool_calls: Any = None) -> types.SimpleNamespace:
    """An OpenAI-shaped completion with one choice."""
    return types.SimpleNamespace(choices=[
        types.SimpleNamespace(
            index=0,
            message=types.SimpleNamespace(content=text, tool_calls=tool_calls),
            finish_reason="stop" if not tool_calls else "tool_calls",
        )
    ])


def _tc(name: str, arguments: str = "{}") -> types.SimpleNamespace:
    """An OpenAI-shaped tool_call (arguments is a JSON string)."""
    return types.SimpleNamespace(
        id=f"call_{name}", type="function",
        function=types.SimpleNamespace(name=name, arguments=arguments),
    )


def _scripted_client(responses: list) -> tuple[Any, dict]:
    """A FakeClient whose ``create`` returns/raises ``responses`` in order.

    Each entry is either a ``BaseException`` (raised) or a completion object
    (returned). ``state['i']`` counts calls.
    """
    state = {"i": 0}

    async def create(**kwargs):
        idx = min(state["i"], len(responses) - 1)
        state["i"] += 1
        item = responses[idx]
        if isinstance(item, BaseException):
            raise item
        return item

    client = types.SimpleNamespace(
        chat=types.SimpleNamespace(
            completions=types.SimpleNamespace(create=create)))
    return client, state


def _patch_llm_errors(transient: type, api_error: type) -> tuple:
    """Point ``chat_complete``'s retry/except at fake exception classes + no delay.

    Lets the retry logic be exercised without constructing real ``openai``
    exceptions or sleeping. Returns ``(saved_delay, saved_retryable, saved_openai)``.
    """
    saved = (llm._backoff_delay, llm._RETRYABLE, llm.openai)
    llm._backoff_delay = lambda attempt: 0.0
    llm._RETRYABLE = (transient,)
    llm.openai = types.SimpleNamespace(APIError=api_error)
    return saved


def _restore_llm_errors(saved) -> None:
    llm._backoff_delay, llm._RETRYABLE, llm.openai = saved


# ----------------------------------------------------------------------------
# 1. equality (B1) + A1 regression
# ----------------------------------------------------------------------------
def test_1_equality() -> None:
    one = [{"name": "f", "arguments": {"x": 1}}]
    tru = [{"name": "f", "arguments": {"x": True}}]
    flt = [{"name": "f", "arguments": {"x": 1.0}}]

    # A1 regression: bool/int/float distinct in BOTH paths.
    assert callset_eq(one, tru, ordered=False) is False
    assert callset_eq(one, flt, ordered=False) is False
    assert callset_eq(one, one, ordered=False) is True
    assert callset_eq(one, tru, ordered=True) is False

    # freeze type-tags scalars so True / 1 / 1.0 do not collide.
    assert freeze(True) != freeze(1) != freeze(1.0)
    assert freeze(True) == freeze(True)

    # nested deep_eq.
    assert deep_eq({"a": [1, 2]}, {"a": [1, 2]}) is True
    assert deep_eq({"a": [1, 2]}, {"a": [1, 2.0]}) is False  # int vs float
    assert deep_eq({"a": 1}, {"a": True}) is False           # int vs bool

    # multiset is order-insensitive; ordered is not.
    a, b = [{"name": "f", "arguments": {"x": 1}}], \
        [{"name": "g", "arguments": {"y": 2}}]
    assert callset_eq(a + b, b + a, ordered=False) is True
    assert callset_eq(a + b, b + a, ordered=True) is False

    # agent calls_equal (B1 unification) is now strict on bool/int.
    assert calls_equal({"name": "f", "arguments": {"x": 1}},
                       {"name": "f", "arguments": {"x": 1}}) is True
    assert calls_equal({"name": "f", "arguments": {"x": 1}},
                       {"name": "f", "arguments": {"x": True}}) is False

    # evaluate_normal end-to-end: 1-vs-True was accuracy=1 (the bug), now 0.
    assert evaluate_normal('f|{"x": 1}', [[{"name": "f",
                                            "arguments": {"x": True}}]]
                          )["accuracy"] == 0
    assert evaluate_normal('f|{"x": 1}', [[{"name": "f",
                                            "arguments": {"x": 1}}]]
                          )["accuracy"] == 1


# ----------------------------------------------------------------------------
# 2-4. chat_complete (A4)
# ----------------------------------------------------------------------------
def test_2_chat_complete_retry_then_success() -> None:
    class MyTransient(Exception):
        pass

    class MyAPIError(Exception):
        pass

    saved = _patch_llm_errors(MyTransient, MyAPIError)
    try:
        client, state = _scripted_client(
            [MyTransient("rate"), _completion("ok")])
        result = asyncio.run(llm.chat_complete(
            client, [{"role": "user", "content": "x"}]))
        assert result.choices[0].message.content == "ok"
        assert state["i"] == 2  # one failure + one success
    finally:
        _restore_llm_errors(saved)


def test_3_chat_complete_persistent_and_nontransient() -> None:
    class MyTransient(Exception):
        pass

    class MyAPIError(Exception):
        pass

    saved = _patch_llm_errors(MyTransient, MyAPIError)
    try:
        # Persistent transient -> LLMCallError after _MAX_RETRIES+1 attempts.
        client, state = _scripted_client([MyTransient("rate")])
        try:
            asyncio.run(llm.chat_complete(
                client, [{"role": "user", "content": "x"}]))
            raise AssertionError("expected LLMCallError")
        except LLMCallError:
            pass
        assert state["i"] == llm._MAX_RETRIES + 1

        # Non-transient APIError -> LLMCallError immediately (1 attempt).
        client2, state2 = _scripted_client([MyAPIError("bad request")])
        try:
            asyncio.run(llm.chat_complete(
                client2, [{"role": "user", "content": "x"}]))
            raise AssertionError("expected LLMCallError")
        except LLMCallError:
            pass
        assert state2["i"] == 1
    finally:
        _restore_llm_errors(saved)


def test_4_chat_complete_empty_choices() -> None:
    empty = types.SimpleNamespace(choices=[])  # spec-violating safety response
    client, state = _scripted_client([empty])
    result = asyncio.run(llm.chat_complete(
        client, [{"role": "user", "content": "x"}]))
    # Normalized to a synthetic empty-text completion (no IndexError).
    assert result.choices[0].message.content == ""
    assert result.choices[0].message.tool_calls is None


# ----------------------------------------------------------------------------
# 5-6. agent loop (A2 / A3)
# ----------------------------------------------------------------------------
def _client_always_tool_calls() -> tuple[Any, dict]:
    """A FakeClient whose every call returns an assistant turn emitting a call."""
    return _scripted_client([_completion("calling", [_tc("ping")])] * 100)


def test_5_agent_loop_exhaustion_sentinel() -> None:
    client, state = _client_always_tool_calls()
    result = asyncio.run(run_agent_dialogue(
        "do a task", Sandbox(), client, max_turns=5, max_tool_rounds=3))
    # A2: sentinel set, no infinite spin. 1 seed + 3 tool rounds = 4 calls.
    assert result.get("tool_rounds_exhausted") is True
    assert state["i"] == 4


def test_6_agent_loop_max_turns_zero() -> None:
    client, state = _client_always_tool_calls()
    result = asyncio.run(run_agent_dialogue(
        "do a task", Sandbox(), client, max_turns=0))
    # A3: untouched sandbox, ZERO LLM calls, no sentinel.
    assert result["final_instance"] == {}
    assert result["actual_process"] == []
    assert "tool_rounds_exhausted" not in result
    assert state["i"] == 0


# ----------------------------------------------------------------------------
# 7-8. scenario wiring (C1-C3)
# ----------------------------------------------------------------------------
def test_7_scenarios_build_task_valid() -> None:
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


def test_8_run_scenario_end_to_end() -> None:
    """run_scenario('financial') drives the dialogue, grades PA=1.0 / EA=1."""
    # Scripted multi_turn dialogue that executes the ideal process.
    script = [
        _completion("Deposit 500 then transfer 200 to savings."),
        _completion("", [_tc("deposit", '{"amount": 500}')]),
        _completion("", [_tc(
            "fund_transfer", '{"recipient": "savings", "amount": 200}')]),
        _completion("Done."),
        _completion("finish conversation"),
    ]
    client, state = _scripted_client(script)
    result = asyncio.run(run_scenario("financial", client))
    assert result["scenario"] == "financial"
    assert result["process_acc"] == 1.0
    assert result["end_to_end_acc"] == 1
    assert result["error_kind"] is None
    assert result["tool_rounds_exhausted"] is False
    assert [(c["name"]) for c in result["actual_process"]] == \
        ["deposit", "fund_transfer"]
    assert result["final_instance"]["account_balance"] == 300
    assert state["i"] == 5  # seed + 2 tool + final text + finish


# ----------------------------------------------------------------------------
# Self-driving main
# ----------------------------------------------------------------------------
def _run_all() -> None:
    tests = [
        ("equality + A1 regression", test_1_equality),
        ("chat_complete retry-then-success", test_2_chat_complete_retry_then_success),
        ("chat_complete persistent + non-transient", test_3_chat_complete_persistent_and_nontransient),
        ("chat_complete empty-choices", test_4_chat_complete_empty_choices),
        ("agent loop exhaustion sentinel", test_5_agent_loop_exhaustion_sentinel),
        ("agent loop max_turns=0", test_6_agent_loop_max_turns_zero),
        ("scenarios build_task valid", test_7_scenarios_build_task_valid),
        ("run_scenario end-to-end", test_8_run_scenario_end_to_end),
    ]
    passed = 0
    for index, (label, fn) in enumerate(tests, 1):
        try:
            fn()
            print(f"  {index}. {label}: PASS")
            passed += 1
        except AssertionError as exc:
            print(f"  {index}. {label}: FAIL — {exc}")
        except Exception as exc:  # noqa: BLE001
            print(f"  {index}. {label}: ERROR — {type(exc).__name__}: {exc}")
    print(f"\n{passed}/{len(tests)} groups passed")
    if passed != len(tests):
        raise SystemExit(1)


if __name__ == "__main__":
    _run_all()
