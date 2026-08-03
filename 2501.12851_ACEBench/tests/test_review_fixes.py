"""Regression suite for the code-review findings (offline, no API key).

Each test pins one fix so the defect cannot silently return. Grouped by the
review's own numbering:

  P0 — silent dataset corruption
    1. ``_check_consistency`` lints only controlled fields, not model prose.
    2. Chitchat plan steps advance the pointer; a stubborn tool step is bounded.
    3. ``build_irrelevant_instance`` removes EVERY gold API and fails loudly;
       the quality gate rejects an Irrelevant sample whose removal is
       unverifiable.
  P1 — correctness
    4. ``bool`` is rejected for ``integer`` / ``number`` parameters.
    5. ``run_scenario`` forwards ``assistant_model`` / ``user_sim_model``.
  P2 + coverage gaps flagged by the review
    6. ``wrong_output_format`` reached THROUGH the classifier (not the early
       return); multi-call candidate pools in set and ordered modes; the
       type-vs-value priority with both wrong at once; ``_mirror_roles``
       exercised through the agent loop rather than in isolation.

Run: ``python -m tests.test_review_fixes`` (paper root) or ``pytest tests/``.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import types
from typing import Any

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.agent.runner import run_scenario  # noqa: E402
from src.data.construction import (  # noqa: E402
    IRRELEVANT_ANSWER,
    _correct_api_names,
    build_irrelevant_instance,
)
from src.data.normal_dialogue import synthesize_dialogue  # noqa: E402
from src.data.quality import _check_consistency, rule_based_check  # noqa: E402
from src.eval.normal import (  # noqa: E402
    WRONG_OUTPUT_FORMAT,
    WRONG_PARAM_TYPE,
    WRONG_PARAM_VALUE,
    _classify_mismatch,
    evaluate_normal,
)
from src.eval.special import evaluate_special  # noqa: E402
from src.sandbox.base import _validate_arguments  # noqa: E402

from tests.test_normal_construction import FakeClient  # noqa: E402


def _api(name: str, param: str = "x") -> dict:
    return {
        "name": name,
        "description": f"Do {name}.",
        "parameters": {"type": "object",
                       "properties": {param: {"type": "string"}},
                       "required": [param]},
    }


def _call(name: str, **arguments) -> dict:
    return {"name": name, "arguments": arguments}


# ----------------------------------------------------------------------------
# 1. Consistency lint is scoped to controlled fields (Major 2)
# ----------------------------------------------------------------------------
def test_1_consistency_lint_ignores_model_prose() -> None:
    """Free-form user prose must not be rejected as a "formatting error"."""
    prose_that_must_pass = [
        "Can you book me a flight? :)",          # emoticon -> unbalanced ')'
        "See (Appendix for details.",            # truncated open paren
        "I am so happy :-) thanks",              # emoticon again
        "Compare [A and B",                      # unbalanced bracket
        "Wait    what?",                         # 4-space run
        "The cost is 3) high and 4) slow.",      # enumerations
    ]
    for question in prose_that_must_pass:
        sample = {"question": question, "answer": 'f|{"x": 1}'}
        assert _check_consistency(sample) is True, question

    # ...but the gold ANSWER is still linted: its format is ours to control.
    assert _check_consistency(
        {"question": "q", "answer": 'f|{"x": 1'}) is False        # unbalanced
    assert _check_consistency(
        {"question": "q", "answer": 'f|{"x":    1}'}) is False    # ws run

    # Placeholder tokens are still caught anywhere, including inside a
    # candidate API definition (a template that leaked its scaffolding).
    assert _check_consistency(
        {"question": "TODO write this", "answer": 'f|{"x": 1}'}) is False
    leaky = {"question": "q", "answer": 'f|{"x": 1}',
             "candidate_apis": [{"name": "f", "description": "FIXME describe"}]}
    assert _check_consistency(leaky) is False

    # A sample with no text at all is still a reject.
    assert _check_consistency({"candidate_apis": []}) is False


# ----------------------------------------------------------------------------
# 2. Chitchat steps advance the pointer (Major 3)
# ----------------------------------------------------------------------------
_TAG_RE = re.compile(r"<(user|assistant|tool)>(.*?)</\1>", re.DOTALL)

_CHITCHAT_MARK = "JUST-CHATTING"


def _three_agent_client(user_turns: list[str], call_name: str = "t.do"):
    """Drive the 3-agent loop with a scripted sequence of user turns.

    The assistant emits a pipe-format call unless the LAST history block is a
    user turn carrying :data:`_CHITCHAT_MARK` (then it chats back with no call)
    or a tool return (then it narrates the follow-up).

    Returns ``(client, state)``. ``state["user_calls"]`` counts user-agent turns,
    which is the direct measure of how many times the loop served a plan step:
    a held pointer re-serves the SAME step and shows up here as an extra call.
    ``user_turns`` clamps to its last entry once exhausted.
    """
    state = {"user_calls": 0}

    def _r(messages, kwargs):
        sys_blob = "".join(m.get("content", "") for m in messages
                           if m.get("role") == "system")
        user_msg = next((m.get("content", "") for m in reversed(messages)
                         if m.get("role") == "user"), "")
        if "act as a tool" in user_msg:
            return json.dumps([{"name": call_name, "results": {"ok": True}}])
        if "experienced assistant" in sys_blob:
            blocks = _TAG_RE.findall(user_msg)
            role, content = blocks[-1] if blocks else ("", "")
            if role == "tool":
                return "Here you go."
            if role == "user" and _CHITCHAT_MARK in content:
                return "Ha, I'm doing great, thanks for asking!"
            return f'Calling now. {call_name}|{{"x": "v"}}'
        turn = user_turns[min(state["user_calls"], len(user_turns) - 1)]
        state["user_calls"] += 1
        return f"<user>{turn}</user>"

    return FakeClient(_r), state


def test_2_chitchat_step_advances_pointer() -> None:
    """A plan [tool, chitchat, tool] must reach step 3, not stall on step 2."""
    plan = [
        {"index": 1, "kind": "tool", "intent": "Ask for the thing."},
        {"index": 2, "kind": "chitchat", "intent": "Make small talk."},
        {"index": 3, "kind": "tool", "intent": "Ask for another thing."},
    ]
    client, state = _three_agent_client([
        "Please do the thing.",
        f"Thanks! {_CHITCHAT_MARK} how has your day been?",
        "Great — now please do the other thing.",
    ])
    result = asyncio.run(
        synthesize_dialogue([_api("t.do")], plan, client))

    # Exactly one user turn per plan step: the chitchat step is SATISFIED by the
    # assistant's no-call reply. Before the fix the pointer was held, the step
    # was re-served (a 4th user turn), and with an unbounded hold the loop spun
    # to turn_limit and step 3 was never reached at all.
    assert state["user_calls"] == 3, state
    assert result["steps_completed"] == 3
    assert result["truncated"] is False
    # Two tool steps -> two calls. The chitchat step contributes none.
    assert len(result["calls"]) == 2, result["calls"]
    # The chitchat exchange is in the dialogue, and carries no tool_calls.
    chat_turns = [t for t in result["dialogue"]
                  if t["role"] == "assistant" and not t.get("tool_calls")]
    assert any("doing great" in t["content"] for t in chat_turns)


def test_2b_stubborn_tool_step_is_bounded() -> None:
    """A tool step the assistant never serves advances after the retry budget."""
    plan = [
        {"index": 1, "kind": "tool", "intent": "Ask for the thing."},
        {"index": 2, "kind": "tool", "intent": "Ask for another thing."},
    ]
    # Every user turn is marked chitchat, so the assistant NEVER emits a call
    # even though both plan steps are Tool Call Requests.
    client, state = _three_agent_client([f"{_CHITCHAT_MARK} hello"])
    result = asyncio.run(
        synthesize_dialogue([_api("t.do")], plan, client,
                            turn_limit=100, max_step_retries=2))

    # Each step burns retries+1 attempts, then advances. The run ends by
    # exhausting the PLAN, not by hitting the 100-turn cap — before the fix an
    # unbounded hold would have run to turn_limit with steps_completed == 0.
    assert result["calls"] == []
    assert result["steps_completed"] == 2
    assert result["truncated"] is False
    assert state["user_calls"] == 2 * 3       # 2 steps x (1 try + 2 retries)
    assert len(result["dialogue"]) == 2 * 3 * 2   # each attempt = user+assistant


# ----------------------------------------------------------------------------
# 3. Irrelevant construction removes every gold API and fails loudly (Major 1)
# ----------------------------------------------------------------------------
def test_3_irrelevant_removes_all_gold_apis() -> None:
    """A parallel / multi-turn gold names several APIs; ALL must be removed."""
    pool = [_api("a"), _api("b"), _api("c")]
    normal = {
        "question": "do a and b",
        "candidate_apis": pool,
        "answer": 'a|{"x": "1"}\nb|{"x": "2"}',
        "reference": {"defect_type": None,
                      "ground_truth": [[_call("a", x="1"), _call("b", x="2")]]},
    }
    out = build_irrelevant_instance(normal)
    # Previously the two-name gold hit the `len(names) == 1` guard, NOTHING was
    # removed, and the sample was labelled Irrelevant with its gold APIs intact.
    assert [a["name"] for a in out["candidate_apis"]] == ["c"]
    assert out["reference"]["removed_apis"] == ["a", "b"]
    assert out["answer"] == IRRELEVANT_ANSWER
    assert rule_based_check(out)["pass"] is True
    assert evaluate_special(out["answer"], out["reference"])["accuracy"] == 1

    # The structured reference is authoritative even when the answer text is
    # unparseable prose (the review's "gold carried only in ground_truth" case).
    prose = dict(normal, answer="I will look both of those up for you.")
    assert _correct_api_names(prose) == {"a", "b"}
    assert [a["name"] for a in build_irrelevant_instance(prose)[
        "candidate_apis"]] == ["c"]


def test_3b_irrelevant_build_raises_when_nothing_removed() -> None:
    """A build that removed nothing is a construction failure, not a sample."""
    # No recoverable gold at all.
    for bad in (
        {"question": "q", "candidate_apis": [_api("a")],
         "answer": "no call here", "reference": {"defect_type": None}},
        {"question": "q", "candidate_apis": [_api("a")],
         "reference": {"defect_type": None}},
    ):
        try:
            build_irrelevant_instance(bad)
        except ValueError:
            pass
        else:  # pragma: no cover
            raise AssertionError("unresolvable gold must raise")

    # Gold resolves, but it is not in the pool -> nothing to remove.
    try:
        build_irrelevant_instance({
            "question": "q", "candidate_apis": [_api("b")],
            "answer": 'a|{"x": "1"}', "reference": {"defect_type": None}})
    except ValueError as exc:
        assert "nothing was removed" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("a no-op removal must raise")


def test_3c_gate_rejects_unverifiable_irrelevant() -> None:
    """An Irrelevant sample with no record of the removal cannot pass."""
    base = {
        "question": "What's the weather?",
        "candidate_apis": [_api("get_news", "topic")],
        "answer": IRRELEVANT_ANSWER,
        "reference": {"defect_type": "irrelevant"},
    }
    # No `removed_apis`, no `normal_answer` -> removal is unverifiable -> reject.
    # (Previously this returned True unconditionally, so a mislabelled Normal
    # sample whose correct API was still in the pool could clear the gate.)
    assert rule_based_check(base)["executability_of_function_calls"] is False

    # The builder's positive record makes it verifiable.
    recorded = dict(base, reference={"defect_type": "irrelevant",
                                     "removed_apis": ["get_weather"]})
    assert rule_based_check(recorded)["executability_of_function_calls"] is True

    # ...and the record has teeth: a "removed" API still in the pool fails.
    lying = dict(base, reference={"defect_type": "irrelevant",
                                  "removed_apis": ["get_news"]})
    assert rule_based_check(lying)["executability_of_function_calls"] is False

    # The legacy normal_answer path still works as a fallback.
    legacy = dict(base, normal_answer='get_weather|{"city": "SF"}')
    assert rule_based_check(legacy)["executability_of_function_calls"] is True


# ----------------------------------------------------------------------------
# 4. bool is not an integer / number (Major 4)
# ----------------------------------------------------------------------------
def test_4_bool_rejected_for_numeric_params() -> None:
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


# ----------------------------------------------------------------------------
# 5. run_scenario forwards the model overrides (Major 5)
# ----------------------------------------------------------------------------
def test_5_run_scenario_forwards_models() -> None:
    """Every assistant call uses assistant_model; every user call user_sim_model."""
    seen: list[tuple[str, bool]] = []
    script = [
        ("user", "Deposit 500 then transfer 200 to savings."),
        ("asst", [("deposit", '{"amount": 500}')]),
        ("asst", [("fund_transfer",
                   '{"recipient": "savings", "amount": 200}')]),
        ("asst", "Done."),
        ("user", "finish conversation"),
    ]
    state = {"i": 0}

    async def create(**kwargs):
        idx = min(state["i"], len(script) - 1)
        state["i"] += 1
        kind, payload = script[idx]
        seen.append((kwargs.get("model"), "tools" in kwargs))
        tool_calls = None
        text = ""
        if isinstance(payload, list):
            tool_calls = [
                types.SimpleNamespace(
                    id=f"call_{n}", type="function",
                    function=types.SimpleNamespace(name=n, arguments=a))
                for n, a in payload
            ]
        else:
            text = payload
        return types.SimpleNamespace(choices=[types.SimpleNamespace(
            index=0,
            message=types.SimpleNamespace(content=text, tool_calls=tool_calls),
            finish_reason="stop")])

    client = types.SimpleNamespace(chat=types.SimpleNamespace(
        completions=types.SimpleNamespace(create=create)))

    result = asyncio.run(run_scenario(
        "financial", client,
        assistant_model="model-under-test",
        user_sim_model="model-simulator"))

    assert result["end_to_end_acc"] == 1
    assert result["assistant_model"] == "model-under-test"
    # The peer is identified by whether the call carried `tools` (only the
    # assistant gets the sandbox interfaces).
    for model, had_tools in seen:
        expected = "model-under-test" if had_tools else "model-simulator"
        assert model == expected, (model, had_tools)
    # Both peers were actually exercised.
    assert {m for m, _ in seen} == {"model-under-test", "model-simulator"}


# ----------------------------------------------------------------------------
# 6. Coverage gaps flagged by the review
# ----------------------------------------------------------------------------
def test_6_wrong_output_format_through_classifier() -> None:
    """Reach the taxonomy's terminal branch, not evaluate_normal's early return.

    The existing suite only hits ``wrong_output_format`` via unparseable text,
    which short-circuits BEFORE ``_classify_mismatch``. Here the calls parse,
    the name matches, and every argument agrees — the only remaining
    divergence is structural, which is the branch under test.
    """
    parsed = [_call("f", x=1)]
    gt = [[_call("f", x=1), _call("g", y=2)]]
    assert _classify_mismatch(parsed, gt) == WRONG_OUTPUT_FORMAT


def test_6b_type_and_value_both_wrong_prefers_type() -> None:
    """§4.2 priority: function-name -> param-type -> param-value."""
    parsed = [_call("f", a="1", b=99)]      # a: type wrong, b: value wrong
    gt = [[_call("f", a=1, b=2)]]
    assert _classify_mismatch(parsed, gt) == WRONG_PARAM_TYPE
    # Value alone still reports value.
    assert _classify_mismatch([_call("f", a=1, b=99)], gt) == WRONG_PARAM_VALUE
    # A call-count mismatch on the same name is a value-level divergence, not
    # an output-format one (zip previously truncated the surplus away).
    assert _classify_mismatch(
        [_call("f", a=1, b=2), _call("f", a=1, b=2)], gt) == WRONG_PARAM_VALUE


def test_6c_multi_call_candidate_pool_matching() -> None:
    """Candidate pools with MULTI-call candidates, in set and ordered modes."""
    pool = [
        [_call("f", x=1), _call("g", y=2)],
        [_call("h", z=3), _call("i", w=4)],
    ]
    first = 'f|{"x": 1}\ng|{"y": 2}'
    second = 'h|{"z": 3}\ni|{"w": 4}'
    reversed_first = 'g|{"y": 2}\nf|{"x": 1}'

    # Set mode (single-turn): order within a candidate is irrelevant, and EITHER
    # candidate counts as correct.
    assert evaluate_normal(first, pool, multi_turn=False)["accuracy"] == 1
    assert evaluate_normal(second, pool, multi_turn=False)["accuracy"] == 1
    assert evaluate_normal(reversed_first, pool, multi_turn=False)["accuracy"] == 1
    # Mixing calls across two candidates is NOT a match.
    assert evaluate_normal('f|{"x": 1}\ni|{"w": 4}', pool,
                           multi_turn=False)["accuracy"] == 0

    # Ordered mode (multi-turn): order now matters, but both candidates remain
    # acceptable in their own order.
    assert evaluate_normal(first, pool, multi_turn=True)["accuracy"] == 1
    assert evaluate_normal(second, pool, multi_turn=True)["accuracy"] == 1
    assert evaluate_normal(reversed_first, pool, multi_turn=True)["accuracy"] == 0
    # A partial prefix of a candidate is not a match in either mode.
    assert evaluate_normal('f|{"x": 1}', pool, multi_turn=True)["accuracy"] == 0
    assert evaluate_normal('f|{"x": 1}', pool, multi_turn=False)["accuracy"] == 0


def test_6d_mirror_roles_exercised_through_the_loop() -> None:
    """The user-simulator must SEE the mirrored transcript, not the raw one.

    ``_mirror_roles`` was unit-tested but never exercised through the loop: the
    existing scripted client is message-blind, so the mirror could be deleted
    and the end-to-end test would still pass. This client inspects the messages
    it is handed and fails the run if the simulator is asked to continue the
    assistant position.
    """
    captured: dict[str, Any] = {}
    script = [
        ("user", "Deposit 500."),
        ("asst", [("deposit", '{"amount": 500}')]),
        ("asst", "Deposited 500."),
        ("user", "finish conversation"),
    ]
    state = {"i": 0}

    async def create(**kwargs):
        idx = min(state["i"], len(script) - 1)
        state["i"] += 1
        kind, payload = script[idx]
        if kind == "user" and idx > 0:
            # This is the simulator's turn AFTER the assistant replied. In its
            # own frame the assistant's text must arrive as an INCOMING `user`
            # message, and its own seed turn as `assistant`.
            body = [m for m in kwargs["messages"] if m["role"] != "system"]
            captured["roles"] = [m["role"] for m in body]
            captured["last"] = body[-1]
            captured["seed"] = body[0]
        tool_calls = None
        text = ""
        if isinstance(payload, list):
            tool_calls = [
                types.SimpleNamespace(
                    id=f"call_{n}", type="function",
                    function=types.SimpleNamespace(name=n, arguments=a))
                for n, a in payload
            ]
        else:
            text = payload
        return types.SimpleNamespace(choices=[types.SimpleNamespace(
            index=0,
            message=types.SimpleNamespace(content=text, tool_calls=tool_calls),
            finish_reason="stop")])

    client = types.SimpleNamespace(chat=types.SimpleNamespace(
        completions=types.SimpleNamespace(create=create)))
    asyncio.run(run_scenario("financial", client))

    assert captured, "the user-simulator was never re-invoked"
    # Mirrored: the simulator's own seed turn is `assistant`, the agent's reply
    # is the incoming `user` message. Un-mirrored this would be ["user",
    # "assistant"] and the last message would be the assistant's own text.
    assert captured["roles"] == ["assistant", "user"], captured["roles"]
    assert captured["seed"]["content"] == "Deposit 500."
    assert captured["last"]["content"] == "Deposited 500."


# ----------------------------------------------------------------------------
# Self-driving main
# ----------------------------------------------------------------------------
def _run_all() -> None:
    tests = [
        ("consistency lint scoping", test_1_consistency_lint_ignores_model_prose),
        ("chitchat advances pointer", test_2_chitchat_step_advances_pointer),
        ("stubborn tool step bounded", test_2b_stubborn_tool_step_is_bounded),
        ("irrelevant removes all gold", test_3_irrelevant_removes_all_gold_apis),
        ("irrelevant raises on no-op", test_3b_irrelevant_build_raises_when_nothing_removed),
        ("gate rejects unverifiable", test_3c_gate_rejects_unverifiable_irrelevant),
        ("bool is not a number", test_4_bool_rejected_for_numeric_params),
        ("run_scenario forwards models", test_5_run_scenario_forwards_models),
        ("wrong_output_format branch", test_6_wrong_output_format_through_classifier),
        ("type-over-value priority", test_6b_type_and_value_both_wrong_prefers_type),
        ("multi-call candidate pools", test_6c_multi_call_candidate_pool_matching),
        ("_mirror_roles through loop", test_6d_mirror_roles_exercised_through_the_loop),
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
