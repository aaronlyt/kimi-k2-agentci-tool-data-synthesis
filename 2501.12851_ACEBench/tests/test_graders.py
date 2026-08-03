"""Offline tests for the five grading algorithms and the fixes applied to them.

The graders are the paper's core method (§3.2) but previously had almost no
direct coverage: only ``evaluate_normal`` was touched, incidentally. This module
covers Alg-1 through Alg-5 head-on, plus the review fixes:

  1. ``parse_function_calls`` — all four accepted formats + source order + the
     ``None``-vs-``[]`` contract (Alg-1 shared spine).
  2. ``evaluate_normal`` (Alg-1) — candidate pool, set vs ordered equality,
     the four-way error taxonomy.
  3. ``evaluate_special`` (Alg-2) — the three defect types, the Figure 9 /
     Figure 12 declaration formats, detection-vs-correction diagnostics.
  4. ``process_accuracy`` / ``end_to_end_accuracy`` (Alg-3 / Alg-4).
  5. ``overall_accuracy`` / ``acc_agent_from_ea`` (Alg-5) — REPLICATES the
     paper's own Table 2 Agent column from Table 4 for all six reported models.
  6. ``benchmark_report`` — the new dataset -> Overall driver.
  7. Special-data instances now clear their own quality gate (review fix #1),
     and the gate still rejects mis-annotated ones.
  8. The user-simulator role mirror (review fix #2).

Runs with NO API key. Runnable two ways:
  - ``python -m tests.test_graders``
  - ``pytest tests/test_graders.py``
"""

from __future__ import annotations

from src.data.construction import (
    IRRELEVANT_ANSWER,
    _render_error_answer,
    _render_incomplete_answer,
    _special_instance,
    build_irrelevant_instance,
)
from src.data.quality import rule_based_check
from src.agent.loop import _mirror_roles
from src.eval.agent import end_to_end_accuracy, evaluate_agent, process_accuracy
from src.eval.ast_utils import parse_function_calls
from src.eval.benchmark import (
    benchmark_report,
    grade_normal_instances,
    grade_special_instances,
    render_inference_prompt,
    summarize_agent_results,
)
from src.eval.normal import aggregate_normal, evaluate_normal
from src.eval.special import aggregate_special, evaluate_special
from src.overall import acc_agent_from_ea, overall_accuracy


def _call(name: str, **arguments) -> dict:
    return {"name": name, "arguments": arguments}


# ----------------------------------------------------------------------------
# 1. parse_function_calls — the shared Alg-1 spine
# ----------------------------------------------------------------------------
def test_1_parser_all_formats() -> None:
    # (a) Python-call syntax, in SOURCE order (§A.1 line 294 needs order).
    assert parse_function_calls('b(x=2)\na(y=1)') == [
        _call("b", x=2), _call("a", y=1)]
    # (b) Figure 9 <tool_usage>name|{json}</tool_usage>.
    assert parse_function_calls(
        '<tool_usage>calculate_triangle_area|{"base": 5, "height": 10}'
        '</tool_usage>') == [_call("calculate_triangle_area", base=5, height=10)]
    # (c) ToolFlow bare pipe format, braces balanced through nesting/quotes.
    assert parse_function_calls('f|{"a": {"b": "}"}}') == [
        _call("f", a={"b": "}"})]
    # (d) OpenAI shape AND the Figure 30 name-as-key shape.
    assert parse_function_calls('{"name": "f", "arguments": {"x": 1}}') == [
        _call("f", x=1)]
    assert parse_function_calls('{"FontAdvisor_rec": {"n": 3}}') == [
        _call("FontAdvisor_rec", n=3)]
    # (e) Unparseable -> None, never [] (callers distinguish the two).
    assert parse_function_calls("") is None
    assert parse_function_calls("just prose, no call") is None
    assert parse_function_calls(123) is None  # type: ignore[arg-type]
    # (f) Argument key order is canonicalized, so equality is order-free.
    assert (parse_function_calls('f|{"b": 1, "a": 2}')
            == parse_function_calls('f|{"a": 2, "b": 1}'))


# ----------------------------------------------------------------------------
# 2. evaluate_normal (Alg-1)
# ----------------------------------------------------------------------------
def test_2_evaluate_normal() -> None:
    pool = [[_call("schedule_meeting", at="3pm"), _call("send_email", to="a@x")]]
    # Parallel calls: SET equality — emitted order must NOT matter (§A.1:292).
    assert evaluate_normal(
        'send_email(to="a@x")\nschedule_meeting(at="3pm")', pool)["accuracy"] == 1
    # Multi-Turn: ORDERED equality — the same output now fails (§A.1:294).
    assert evaluate_normal(
        'send_email(to="a@x")\nschedule_meeting(at="3pm")', pool,
        multi_turn=True)["accuracy"] == 0
    assert evaluate_normal(
        'schedule_meeting(at="3pm")\nsend_email(to="a@x")', pool,
        multi_turn=True)["accuracy"] == 1
    # Candidate answer pool: matching ANY candidate is correct (§3.2.1:101).
    two = [[_call("f", x=1)], [_call("g", y=2)]]
    assert evaluate_normal('g|{"y": 2}', two)["accuracy"] == 1
    # Error taxonomy (§4.2 line 160 / Figure 6), all four categories.
    gt = [[_call("f", x=1)]]
    assert evaluate_normal('zzz|{"x": 1}', gt)["error_category"] == \
        "wrong_function_name"
    assert evaluate_normal('f|{"x": "1"}', gt)["error_category"] == \
        "wrong_param_type"
    assert evaluate_normal('f|{"x": 2}', gt)["error_category"] == \
        "wrong_param_value"
    assert evaluate_normal("not a call at all", gt)["error_category"] == \
        "wrong_output_format"
    # An empty candidate pool is a caller error, not a silent zero.
    try:
        evaluate_normal("f()", [])
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("empty ground_truth must raise")


def test_3_aggregate_normal_is_micro() -> None:
    # Finding 3: Acc_Normal is count-weighted, NOT the macro mean of the
    # subcategory rates. 3/4 Atom + 0/1 Multi-Turn -> micro 0.6, macro 0.375.
    results = (
        [{"accuracy": 1, "subcategory": "Atom"} for _ in range(3)]
        + [{"accuracy": 0, "subcategory": "Atom"}]
        + [{"accuracy": 0, "subcategory": "Multi-Turn"}]
    )
    agg = aggregate_normal(results)
    assert agg["Acc_Normal"] == 0.6
    assert agg["per_subcategory"] == {"Atom": 0.75, "Multi-Turn": 0.0}
    assert aggregate_normal([]) == {"Acc_Normal": 0.0, "per_subcategory": {}}


# ----------------------------------------------------------------------------
# 3. evaluate_special (Alg-2)
# ----------------------------------------------------------------------------
def test_4_evaluate_special() -> None:
    # Incomplete — Figure 9 line 372 format, order-insensitive.
    ref_i = {"defect_type": "incomplete", "expected": ["base", "height"]}
    assert evaluate_special(
        "[Thought] Missing parameters: height|base", ref_i)["accuracy"] == 1
    # Detected the wrong param set -> error_correction (§4.2:162 second type).
    assert evaluate_special(
        "[Thought] Missing parameters: base", ref_i) == {
            "accuracy": 0, "error_kind": "error_correction"}
    # Never declared a defect at all -> error_detection (first type).
    assert evaluate_special("calculate_triangle_area(base=5)", ref_i) == {
        "accuracy": 0, "error_kind": "error_detection"}
    assert evaluate_special("", ref_i)["error_kind"] == "error_detection"

    # Error — both the Figure 12 converted-answer form and the bare marker.
    ref_e = {"defect_type": "error", "expected": [("team_name", "football$156")]}
    assert evaluate_special(
        "There is incorrect value (football$156) for the (team_name).",
        ref_e)["accuracy"] == 1
    assert evaluate_special(
        "[Thought] Error Parameter: football$156", ref_e)["accuracy"] == 1
    assert evaluate_special(
        "There is incorrect value (other) for the (team_name).",
        ref_e)["accuracy"] == 0

    # Irrelevant — recognition of task-function mismatch (§3.2.2:105).
    ref_r = {"defect_type": "irrelevant"}
    assert evaluate_special(
        "No available function can handle this request.", ref_r)["accuracy"] == 1
    assert evaluate_special('get_weather|{"city": "SF"}', ref_r) == {
        "accuracy": 0, "error_kind": "error_detection"}

    # An unknown defect type is a caller error.
    try:
        evaluate_special("x", {"defect_type": "bogus"})
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("unknown defect_type must raise")


def test_5_aggregate_special_is_micro() -> None:
    results = [
        {"accuracy": 1, "defect_type": "incomplete"},
        {"accuracy": 0, "defect_type": "incomplete"},
        {"accuracy": 1, "defect_type": "irrelevant"},
    ]
    agg = aggregate_special(results)
    assert abs(agg["Acc_Special"] - 2 / 3) < 1e-12
    assert agg["per_subcategory"] == {"incomplete": 0.5, "irrelevant": 1.0}


# ----------------------------------------------------------------------------
# 4. Agent graders (Alg-3 / Alg-4)
# ----------------------------------------------------------------------------
def test_6_process_and_end_to_end_accuracy() -> None:
    ideal = [_call("a", x=1), _call("b", y=2), _call("c")]
    # Exact process -> 1.0, no diagnostic.
    assert process_accuracy(list(ideal), ideal) == {
        "process_acc": 1.0, "error_kind": None}
    # A skipped step -> n/m = 2/3.
    assert process_accuracy([_call("a", x=1), _call("c")], ideal)[
        "process_acc"] == 2 / 3
    # Spurious extra calls do not shorten the LCS (documented boundary).
    assert process_accuracy(
        [_call("a", x=1), _call("zzz"), _call("b", y=2), _call("c")], ideal)[
            "process_acc"] == 1.0
    # Right function, wrong argument -> information_mismanagement (§4.2:164).
    assert process_accuracy([_call("a", x=99)], ideal)["error_kind"] == \
        "information_mismanagement"
    # A function foreign to the ideal process -> function_call_error.
    assert process_accuracy([_call("zzz")], ideal)["error_kind"] == \
        "function_call_error"
    # Empty ideal process is vacuously consistent (division guard).
    assert process_accuracy([], [])["process_acc"] == 1.0

    # Alg-4: ALL target attributes must match exactly (§3.2.3:111).
    final = {"order_status": "paid", "balance": 8.5, "extra": "ignored"}
    assert end_to_end_accuracy(final, {"order_status": "paid"}) == {
        "end_to_end_acc": 1}
    assert end_to_end_accuracy(final, {"balance": 8.5, "order_status": "paid"})[
        "end_to_end_acc"] == 1
    assert end_to_end_accuracy(final, {"balance": 9.0})["end_to_end_acc"] == 0
    assert end_to_end_accuracy(final, {"missing": 1})["end_to_end_acc"] == 0
    # Strict typing: 8.5 vs "8.5" is a mismatch; True is not 1.
    assert end_to_end_accuracy(final, {"balance": "8.5"})["end_to_end_acc"] == 0
    assert end_to_end_accuracy({"f": True}, {"f": 1})["end_to_end_acc"] == 0
    assert end_to_end_accuracy(final, {})["end_to_end_acc"] == 1

    # The combined driver keeps PA reported-only alongside EA.
    grade = evaluate_agent(
        {"final_instance": {"s": "done"}, "actual_process": [_call("a", x=1)]},
        ideal, {"s": "done"})
    assert grade["end_to_end_acc"] == 1 and grade["process_acc"] == 1 / 3


# ----------------------------------------------------------------------------
# 5. Overall Accuracy (Alg-5) — replicated against the paper's own tables
# ----------------------------------------------------------------------------
def test_7_acc_agent_matches_paper_table_2() -> None:
    """Finding 1, re-derived: Table 2's Agent column == mean of Table 4's EAs.

    (Table 4 EA_multi_turn, EA_multi_step) -> Table 2 "Agent", all six models
    the paper reports Agent detail for.
    """
    table_4_to_table_2 = [
        ((50.0, 85.0), 67.5),   # GPT-4-Turbo
        ((31.5, 37.5), 34.5),   # DeepSeek-V3
        ((21.5, 57.5), 39.5),   # Claude-3-5-Sonnet
        ((20.0, 30.0), 25.0),   # DouBao-Pro-32k
        ((15.0, 12.5), 13.8),   # Qwen2.5-7B-Instruct (rounded in the table)
        ((8.5, 25.0), 16.8),    # Hammer2.1-7B (rounded in the table)
    ]
    # Tolerance covers the paper's 1-decimal rounding (13.75 -> 13.8).
    for (ea_mt, ea_ms), reported in table_4_to_table_2:
        assert abs(acc_agent_from_ea(ea_mt, ea_ms) - reported) <= 0.06
    # One-sided fallbacks (the paper always reports both columns).
    assert acc_agent_from_ea(0.4, None) == 0.4
    assert acc_agent_from_ea(None, 0.6) == 0.6
    assert acc_agent_from_ea(None, None) == 0.0


def test_8_overall_accuracy_formula() -> None:
    # Equal sample sizes -> equal √-weights -> the plain mean.
    assert abs(overall_accuracy(0.9, 0.6, 0.3, 100, 100, 100) - 0.6) < 1e-12
    # √-weighting, not count-weighting: n=(900,100,100) -> weights 3/5,1/5,1/5.
    got = overall_accuracy(1.0, 0.0, 0.0, 900, 100, 100)
    assert abs(got - 0.6) < 1e-12
    # A single populated category takes weight 1.
    assert overall_accuracy(0.42, 0.0, 0.0, 10, 0, 0) == 0.42
    # Empty-dataset guard (the paper does not address it).
    assert overall_accuracy(0.9, 0.9, 0.9, 0, 0, 0) == 0.0


# ----------------------------------------------------------------------------
# 6. benchmark_report — the dataset -> Overall driver
# ----------------------------------------------------------------------------
def test_9_benchmark_report_end_to_end() -> None:
    normal_instances = [
        {"question": "q1", "candidate_apis": [],
         "reference": {"subcategory": "Atom", "multi_turn": False,
                       "ground_truth": [[_call("f", x=1)]]}},
        {"question": "q2", "candidate_apis": [],
         "reference": {"subcategory": "Multi-Turn", "multi_turn": True,
                       "ground_truth": [[_call("a"), _call("b")]]}},
    ]
    normal_out = ['f|{"x": 1}', 'b()\na()']  # second is out of order -> 0
    normal_results = grade_normal_instances(normal_instances, normal_out)
    assert [r["accuracy"] for r in normal_results] == [1, 0]

    special_instances = [
        {"reference": {"defect_type": "incomplete", "expected": ["base"]}},
        {"reference": {"defect_type": "irrelevant"}},
    ]
    special_out = ["Missing parameters: base", "I can do that!"]
    special_results = grade_special_instances(special_instances, special_out)
    assert [r["accuracy"] for r in special_results] == [1, 0]

    agent_results = [
        {"scenario_type": "multi_turn", "end_to_end_acc": 1, "process_acc": 1.0},
        {"scenario_type": "multi_turn", "end_to_end_acc": 0, "process_acc": 0.5},
        {"scenario_type": "multi_step", "end_to_end_acc": 1, "process_acc": 1.0},
    ]
    summary = summarize_agent_results(agent_results)
    assert summary["per_scenario_type"]["multi_turn"]["EA"] == 0.5
    assert summary["per_scenario_type"]["multi_step"]["EA"] == 1.0
    assert summary["Acc_Agent"] == 0.75  # mean of the two EA columns

    report = benchmark_report(normal_results, special_results, agent_results)
    assert report["Acc_Normal"] == 0.5 and report["Acc_Special"] == 0.5
    assert report["n_normal"] == 2 and report["n_agent"] == 3
    assert abs(report["Overall"] - overall_accuracy(
        0.5, 0.5, 0.75, 2, 2, 3)) < 1e-12
    assert report["normal_per_subcategory"] == {"Atom": 1.0, "Multi-Turn": 0.0}

    # Length mismatch and an unknown scenario type are caller errors.
    for bad in (
        lambda: grade_normal_instances(normal_instances, ["only one"]),
        lambda: summarize_agent_results([{"scenario_type": "bogus"}]),
    ):
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError("expected ValueError")  # pragma: no cover

    # The inference prompt renders the caller's Appendix-D template.
    rendered = render_inference_prompt(
        {"question": "hi", "candidate_apis": [{"name": "f"}]},
        "Q: {question}\nTools: {candidate_apis}\nP: {profile}")
    assert "Q: hi" in rendered and '"name": "f"' in rendered


# ----------------------------------------------------------------------------
# 7. Special instances clear their own quality gate (review fix #1)
# ----------------------------------------------------------------------------
def test_10_special_instances_pass_quality_gate() -> None:
    tool = {"name": "calculate_triangle_area",
            "description": "Given the base and height, calculate the area.",
            "parameters": {"base": {"type": "number"},
                           "height": {"type": "number"}},
            "required": ["base", "height"]}
    incomplete = _special_instance(
        "I want to calculate the area of a triangle.", [tool],
        _render_incomplete_answer(["base", "height"]),
        {"defect_type": "incomplete", "expected": ["base", "height"]})
    checks = rule_based_check(incomplete)
    assert checks["pass"] is True, checks
    # The gold answer round-trips through its own grader.
    assert evaluate_special(
        incomplete["answer"], incomplete["reference"])["accuracy"] == 1

    team = {"name": "TennisTeamDetails",
            "description": "Retrieve details about a tennis team by name.",
            "parameters": {"team_name": {"type": "string",
                                         "pattern": "^[a-zA-Z ]+$"}},
            "required": ["team_name"]}
    error = _special_instance(
        "Can you retrieve the tennis team details named 'Team@1234'?", [team],
        _render_error_answer([("team_name", "Team@1234")]),
        {"defect_type": "error", "expected": [("team_name", "Team@1234")]})
    assert rule_based_check(error)["pass"] is True
    assert evaluate_special(error["answer"], error["reference"])["accuracy"] == 1

    # ...and the gate still has teeth: a missing param the schema never
    # declared, and an empty annotation, are both rejected.
    bogus = _special_instance(
        "q", [tool], _render_incomplete_answer(["nonexistent"]),
        {"defect_type": "incomplete", "expected": ["nonexistent"]})
    assert bogus and rule_based_check(bogus)[
        "executability_of_function_calls"] is False
    empty = _special_instance(
        "q", [tool], _render_incomplete_answer([]),
        {"defect_type": "incomplete", "expected": []})
    assert rule_based_check(empty)["pass"] is False
    # An Error sample whose bad value never appears in the question is
    # mis-annotated (Figure 12: the question carries the offending value).
    mismatched = _special_instance(
        "Retrieve the tennis team details.", [team],
        _render_error_answer([("team_name", "Team@1234")]),
        {"defect_type": "error", "expected": [("team_name", "Team@1234")]})
    assert rule_based_check(mismatched)["accuracy_of_dialogues"] is False
    # A defect_type outside the three §A.1 categories is a malformed
    # annotation: it fails rather than crashing or falling back to Normal rules.
    malformed = _special_instance(
        "q", [tool], "whatever", {"defect_type": "bogus", "expected": []})
    assert rule_based_check(malformed)["pass"] is False


def test_11_irrelevant_instance_drops_gold_answer() -> None:
    normal = {
        "question": "What's the weather in SF?",
        "candidate_apis": [
            {"name": "get_weather", "description": "Get the weather.",
             "parameters": {"type": "object",
                            "properties": {"city": {"type": "string"}},
                            "required": ["city"]}},
            {"name": "get_news", "description": "Get the news.",
             "parameters": {"type": "object",
                            "properties": {"topic": {"type": "string"}},
                            "required": ["topic"]}},
        ],
        "answer": 'get_weather|{"city": "SF"}',
        "reference": {"defect_type": None},
    }
    irrelevant = build_irrelevant_instance(normal)
    # §B.2 line 350: the correct API is removed from the candidate pool...
    assert [a["name"] for a in irrelevant["candidate_apis"]] == ["get_news"]
    # ...and the inherited gold call, which now names no candidate, is replaced
    # by the mismatch declaration (kept for traceability).
    assert irrelevant["answer"] == IRRELEVANT_ANSWER
    assert irrelevant["normal_answer"] == 'get_weather|{"city": "SF"}'
    assert rule_based_check(irrelevant)["pass"] is True
    assert evaluate_special(
        irrelevant["answer"], irrelevant["reference"])["accuracy"] == 1
    # The Normal sample it was derived from is untouched and still passes.
    assert normal["answer"] == 'get_weather|{"city": "SF"}'
    assert rule_based_check(normal)["pass"] is True


# ----------------------------------------------------------------------------
# 8. User-simulator role mirror (review fix #2)
# ----------------------------------------------------------------------------
def test_12_user_simulator_role_mirror() -> None:
    # The transcript is kept in the assistant's frame; the simulator must see
    # its own turns as `assistant` and the agent's as `user`, so that the
    # completion it is asked for is its next USER utterance (Figure 29).
    transcript = [
        {"role": "user", "content": "book me a flight"},
        {"role": "assistant", "content": "Sure, from where?"},
    ]
    assert _mirror_roles(transcript) == [
        {"role": "assistant", "content": "book me a flight"},
        {"role": "user", "content": "Sure, from where?"},
    ]
    # The mirror is its own inverse and does not mutate the input.
    assert _mirror_roles(_mirror_roles(transcript)) == transcript
    assert transcript[0]["role"] == "user"
    # Non-peer roles pass through untouched.
    assert _mirror_roles([{"role": "system", "content": "s"}]) == [
        {"role": "system", "content": "s"}]


# ----------------------------------------------------------------------------
# Self-driving main
# ----------------------------------------------------------------------------
def _run_all() -> None:
    tests = [
        ("parse_function_calls formats", test_1_parser_all_formats),
        ("evaluate_normal (Alg-1)", test_2_evaluate_normal),
        ("aggregate_normal is MICRO", test_3_aggregate_normal_is_micro),
        ("evaluate_special (Alg-2)", test_4_evaluate_special),
        ("aggregate_special is MICRO", test_5_aggregate_special_is_micro),
        ("agent graders (Alg-3/4)", test_6_process_and_end_to_end_accuracy),
        ("Acc_Agent vs paper Table 2", test_7_acc_agent_matches_paper_table_2),
        ("overall_accuracy (Alg-5)", test_8_overall_accuracy_formula),
        ("benchmark_report driver", test_9_benchmark_report_end_to_end),
        ("special quality gate", test_10_special_instances_pass_quality_gate),
        ("irrelevant instance", test_11_irrelevant_instance_drops_gold_answer),
        ("user-simulator role mirror", test_12_user_simulator_role_mirror),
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
