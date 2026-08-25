"""Agent-loop + runner tests (offline, no API key).

Ported from ``2501.12851_ACEBench/tests/test_other_modules.py``, keeping the
three method-side groups:

  5. agent loop (A2/A3) — always-tool_calls -> ``tool_rounds_exhausted``
     sentinel + no spin; ``max_turns=0`` -> untouched sandbox, zero LLM calls;
  8. ``run_scenario('financial')`` end-to-end grades ``process_acc=1.0,
     end_to_end_acc=1``.

DROPPED as exact duplicates of the shared suites (their subjects moved out of
the method package when ``src/llm.py`` / ``src/eval/`` / ``src/sandbox/``
retired into the framework):

  - test_1 (equality + the A1 bool/int/float regression) —
    ``tests/evaluation/test_equality.py::test_equality_bool_int_float_boundaries``;
  - tests 2-4 (``chat_complete`` retry / typed failure / empty-``choices``
    normalization) — the client now lives in the framework and is covered by
    ``tests/test_llm.py::test_openai_compat_transient_retry_then_success`` /
    ``test_openai_compat_transient_exhaustion_raises_typed`` /
    ``test_openai_compat_empty_choices_normalized``;
  - test_7 (the four scenarios' ``build_task`` validity) —
    ``tests/test_sandbox.py::test_scenarios_build_task_valid``.

Run via ``pytest tests/acebench/``.
"""

from __future__ import annotations

import asyncio

from tests.acebench.fakes import ScriptedAsyncClient, completion, tool_call

from toolsynth.methods.acebench.agent.loop import run_agent_dialogue
from toolsynth.methods.acebench.agent.runner import run_scenario
from toolsynth.environment.sandbox.base import Sandbox


def _client_always_tool_calls() -> ScriptedAsyncClient:
    """A fake whose every call returns an assistant turn emitting a call."""
    return ScriptedAsyncClient(
        [completion("calling", [tool_call("ping")])] * 100)


def test_5_agent_loop_exhaustion_sentinel() -> None:
    client = _client_always_tool_calls()
    result = asyncio.run(run_agent_dialogue(
        "do a task", Sandbox(), client, max_turns=5, max_tool_rounds=3))
    # A2: sentinel set, no infinite spin. 1 seed + 3 tool rounds = 4 calls.
    assert result.get("tool_rounds_exhausted") is True
    assert client.state["i"] == 4


def test_6_agent_loop_max_turns_zero() -> None:
    client = _client_always_tool_calls()
    result = asyncio.run(run_agent_dialogue(
        "do a task", Sandbox(), client, max_turns=0))
    # A3: untouched sandbox, ZERO LLM calls, no sentinel.
    assert result["final_instance"] == {}
    assert result["actual_process"] == []
    assert "tool_rounds_exhausted" not in result
    assert client.state["i"] == 0


def test_8_run_scenario_end_to_end() -> None:
    """run_scenario('financial') drives the dialogue, grades PA=1.0 / EA=1."""
    # Scripted multi_turn dialogue that executes the ideal process.
    script = [
        completion("Deposit 500 then transfer 200 to savings."),
        completion("", [tool_call("deposit", '{"amount": 500}')]),
        completion("", [tool_call(
            "fund_transfer", '{"recipient": "savings", "amount": 200}')]),
        completion("Done."),
        completion("finish conversation"),
    ]
    client = ScriptedAsyncClient(script)
    result = asyncio.run(run_scenario("financial", client))
    assert result["scenario"] == "financial"
    assert result["process_acc"] == 1.0
    assert result["end_to_end_acc"] == 1
    assert result["error_kind"] is None
    assert result["tool_rounds_exhausted"] is False
    assert [(c["name"]) for c in result["actual_process"]] == \
        ["deposit", "fund_transfer"]
    assert result["final_instance"]["account_balance"] == 300
    assert client.state["i"] == 5  # seed + 2 tool + final text + finish


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__, "-v"]))
