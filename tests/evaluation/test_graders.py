"""tests/evaluation/test_graders.py — Normal (Alg-1) + Special (Alg-2) graders.

Ported from ``2501.12851_ACEBench/tests/test_graders.py`` (tests 2-5) and
``tests/test_review_fixes.py`` (tests 6 / 6b / 6c — the mismatch-classifier
branches and multi-call candidate pools).
"""

from __future__ import annotations

import pytest

from toolsynth.evaluation.graders import (
    WRONG_FUNCTION_NAME,
    WRONG_OUTPUT_FORMAT,
    WRONG_PARAM_TYPE,
    WRONG_PARAM_VALUE,
    _classify_mismatch,
    aggregate_normal,
    aggregate_special,
    evaluate_normal,
    evaluate_special,
)


def _call(name: str, **arguments) -> dict:
    return {"name": name, "arguments": arguments}


# ----------------------------------------------------------------------------
# evaluate_normal (Alg-1)
# ----------------------------------------------------------------------------
def test_evaluate_normal() -> None:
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
    with pytest.raises(ValueError):
        evaluate_normal("f()", [])


def test_aggregate_normal_is_micro() -> None:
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
# The mismatch classifier taxonomy branches
# ----------------------------------------------------------------------------
def test_wrong_output_format_through_classifier() -> None:
    """Reach the taxonomy's terminal branch, not evaluate_normal's early return.

    The unparseable-text path short-circuits BEFORE ``_classify_mismatch``.
    Here the calls parse, the name matches, and every argument agrees — the
    only remaining divergence is structural, which is the branch under test.
    """
    parsed = [_call("f", x=1)]
    gt = [[_call("f", x=1), _call("g", y=2)]]
    assert _classify_mismatch(parsed, gt) == WRONG_OUTPUT_FORMAT


def test_type_and_value_both_wrong_prefers_type() -> None:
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
    # Zero name overlap against every candidate -> wrong function name.
    assert _classify_mismatch(
        [_call("zzz")], gt) == WRONG_FUNCTION_NAME


def test_multi_call_candidate_pool_matching() -> None:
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


# ----------------------------------------------------------------------------
# evaluate_special (Alg-2)
# ----------------------------------------------------------------------------
def test_evaluate_special() -> None:
    # Incomplete — Figure 9 line 372 format, order-insensitive.
    ref_i = {"defect_type": "incomplete", "expected": ["base", "height"]}
    assert evaluate_special(
        "[Thought] Missing parameters: height|base", ref_i)["accuracy"] == 1
    # Figure 27 canonical form, with the optional api slot graded.
    ref_api = dict(ref_i, expected_api="calculate_triangle_area")
    assert evaluate_special(
        "Missing necessary parameters (base, height) for the api "
        "(calculate_triangle_area)", ref_api)["accuracy"] == 1
    assert evaluate_special(
        "Missing necessary parameters (base, height) for the api (wrong_api)",
        ref_api) == {"accuracy": 0, "error_kind": "error_correction"}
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
    # The Figure 27 canonical refusal string.
    assert evaluate_special(
        "Due to the limitations of the function, I cannot solve this problem.",
        ref_r)["accuracy"] == 1
    assert evaluate_special('get_weather|{"city": "SF"}', ref_r) == {
        "accuracy": 0, "error_kind": "error_detection"}

    # An unknown defect type is a caller error.
    with pytest.raises(ValueError):
        evaluate_special("x", {"defect_type": "bogus"})


def test_aggregate_special_is_micro() -> None:
    results = [
        {"accuracy": 1, "defect_type": "incomplete"},
        {"accuracy": 0, "defect_type": "incomplete"},
        {"accuracy": 1, "defect_type": "irrelevant"},
    ]
    agg = aggregate_special(results)
    assert abs(agg["Acc_Special"] - 2 / 3) < 1e-12
    assert agg["per_subcategory"] == {"incomplete": 0.5, "irrelevant": 1.0}
