"""Method-side graders tests — the quality gate + construction interplay.

Ported from ``2501.12851_ACEBench/tests/test_graders.py``. ONLY the three
method-side groups migrated (tests 10-12 of the historical file):

  10. Special instances clear their own quality gate (review fix #1);
  11. the Irrelevant builder drops the gold answer;
  12. the user-simulator role mirror (review fix #2).

The historical file's tests 1-9 (parser formats, ``evaluate_normal`` /
``evaluate_special`` / aggregations, Alg-3/4, Alg-5 + ``benchmark_report``)
are EXACT DUPLICATES of the shared evaluation layer's suite and were dropped
here — they now live in:

  - ``tests/evaluation/test_parsing.py::test_parser_all_formats`` (test 1)
  - ``tests/evaluation/test_graders.py::test_evaluate_normal`` /
    ``test_aggregate_normal_is_micro`` / ``test_evaluate_special`` /
    ``test_aggregate_special_is_micro`` (tests 2-5)
  - ``tests/evaluation/test_ea_pa.py`` (test 6)
  - ``tests/evaluation/test_benchmark.py::test_acc_agent_matches_paper_table_2`` /
    ``test_overall_accuracy_formula`` / ``test_benchmark_report_end_to_end``
    (tests 7-9)

Runs with NO API key.
"""

from __future__ import annotations

from toolsynth.methods.acebench.data.construction import (
    IRRELEVANT_ANSWER,
    _render_error_answer,
    _render_incomplete_answer,
    _special_instance,
    build_irrelevant_instance,
)
from toolsynth.methods.acebench.data.quality import rule_based_check
from toolsynth.methods.acebench.agent.loop import _mirror_roles
from toolsynth.evaluation import evaluate_special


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


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__, "-v"]))
