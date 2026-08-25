"""tests/evaluation/test_benchmark.py — the dataset -> Overall driver + Alg-5.

Ported from ``2501.12851_ACEBench/tests/test_graders.py`` (tests 7-9) plus a
fresh hand-computed √-weighted overall_accuracy example for the unified layer.
"""

from __future__ import annotations

import pytest

from toolsynth.evaluation.benchmark import (
    acc_agent_from_ea,
    benchmark_report,
    grade_agent_dialogues,
    grade_normal_instances,
    grade_special_instances,
    overall_accuracy,
    render_inference_prompt,
    summarize_agent_results,
)


def _call(name: str, **arguments) -> dict:
    return {"name": name, "arguments": arguments}


# ----------------------------------------------------------------------------
# Acc_Agent (Alg-5 input) — replicated against the paper's own tables
# ----------------------------------------------------------------------------
def test_acc_agent_matches_paper_table_2() -> None:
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


# ----------------------------------------------------------------------------
# Overall Accuracy (Alg-5) — the √-weighted formula
# ----------------------------------------------------------------------------
def test_overall_accuracy_formula() -> None:
    # Equal sample sizes -> equal √-weights -> the plain mean.
    assert abs(overall_accuracy(0.9, 0.6, 0.3, 100, 100, 100) - 0.6) < 1e-12
    # √-weighting, not count-weighting: n=(900,100,100) -> weights 3/5,1/5,1/5.
    got = overall_accuracy(1.0, 0.0, 0.0, 900, 100, 100)
    assert abs(got - 0.6) < 1e-12
    # A single populated category takes weight 1.
    assert overall_accuracy(0.42, 0.0, 0.0, 10, 0, 0) == 0.42
    # Empty-dataset guard (the paper does not address it).
    assert overall_accuracy(0.9, 0.9, 0.9, 0, 0, 0) == 0.0


def test_overall_accuracy_hand_computed() -> None:
    """A fresh hand-computed example: n=(16, 4, 9) -> weights (4/9, 2/9, 3/9).

    denom = sqrt(16) + sqrt(4) + sqrt(9) = 4 + 2 + 3 = 9, so
    All Acc = (4*1.0 + 2*0.0 + 3*0.5) / 9 = 5.5/9 = 11/18 ≈ 0.6111.
    """
    got = overall_accuracy(1.0, 0.0, 0.5, 16, 4, 9)
    assert abs(got - 11 / 18) < 1e-12
    # The weights involve irrational √s that never cancel to a plain mean
    # unless the counts coincide: n=(2, 8, 18) -> denom √2+2√2+3√2 = 6√2.
    got2 = overall_accuracy(0.3, 0.6, 0.9, 2, 8, 18)
    assert abs(got2 - (0.3 + 2 * 0.6 + 3 * 0.9) / 6) < 1e-12


# ----------------------------------------------------------------------------
# benchmark_report — the dataset -> Overall driver
# ----------------------------------------------------------------------------
def test_benchmark_report_end_to_end() -> None:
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
    with pytest.raises(ValueError):
        grade_normal_instances(normal_instances, ["only one"])
    with pytest.raises(ValueError):
        summarize_agent_results([{"scenario_type": "bogus"}])

    # The inference prompt renders the caller's Appendix-D template.
    rendered = render_inference_prompt(
        {"question": "hi", "candidate_apis": [{"name": "f"}]},
        "Q: {question}\nTools: {candidate_apis}\nP: {profile}")
    assert "Q: hi" in rendered and '"name": "f"' in rendered


def test_grade_agent_dialogues_offline() -> None:
    """Saved dialogues re-score with no client: tasks + dialogue dicts only."""
    tasks = [
        {"ideal_process": [_call("a", x=1)], "target": {"s": "done"},
         "scenario_type": "multi_turn", "scenario": "scn1"},
        {"ideal_process": [_call("b", y=2)], "target": {},
         "scenario_type": "multi_step", "scenario": "scn2"},
    ]
    dialogues = [
        {"final_instance": {"s": "done"}, "actual_process": [_call("a", x=1)]},
        {"final_instance": {}, "actual_process": [_call("wrong")]},
    ]
    results = grade_agent_dialogues(tasks, dialogues)
    assert results[0] == {"process_acc": 1.0, "error_kind": None,
                          "end_to_end_acc": 1,
                          "scenario_type": "multi_turn", "scenario": "scn1"}
    assert results[1]["end_to_end_acc"] == 1  # empty target is vacuous
    assert results[1]["process_acc"] == 0.0
    assert results[1]["error_kind"] == "function_call_error"
    summary = summarize_agent_results(results)
    assert summary["n_agent"] == 2
    assert summary["Acc_Agent"] == 1.0
    with pytest.raises(ValueError):
        grade_agent_dialogues(tasks, dialogues[:1])
