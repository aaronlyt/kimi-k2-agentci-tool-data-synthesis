"""tests/test_filters.py -- SelfInstruct Alg-6 filtering (ported to
toolsynth.verification.filters).

rouge_score IS installed in the shared venv, so the ROUGE-L gate runs for
real: a near-duplicate above the 0.7 threshold is filtered, a novel short
instruction passes, keyword-excluded instructions (image / picture / graph,
whole-word) are filtered, and the instance-level heuristics (dedup,
same-input-different-output, output-repeats-input, empty output, trailing
colon) behave per the reference repo.
"""

from __future__ import annotations

import importlib.util
import pathlib

try:
    from toolsynth.methods.self_instruct.data import Task
except Exception:  # pragma: no cover - fallback while a sibling module of the
    # self_instruct method package is mid-port (its package __init__ eagerly
    # imports every sibling; any sibling import error must not break THESE
    # tests). data.py itself imports only stdlib ``dataclasses`` -- load it
    # directly by path. The filters contract is duck-typed, so the loaded
    # class is structurally identical for this test's purposes.
    _data_path = (
        pathlib.Path(__file__).resolve().parents[1]
        / "toolsynth" / "methods" / "self_instruct" / "data.py"
    )
    _spec = importlib.util.spec_from_file_location("_self_instruct_data_for_tests", _data_path)
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    Task = _mod.Task

from toolsynth.verification.filters import (
    EXCLUDED_KEYWORDS,
    MAX_INSTRUCTION_WORDS,
    MIN_INSTRUCTION_WORDS,
    ROUGE_L_THRESHOLD,
    _contains_excluded_keyword,
    _filter_instances,
    _has_valid_instruction_length,
    filter_tasks,
    make_rouge_scorer,
)

_SCORER = make_rouge_scorer()

_POOL = [
    Task(
        id="seed_0",
        instruction="Write a summary of the given news article",
        instances=[("", "A short summary of the article.")],
    )
]


def _cand(instruction: str, instances=None, id: str = "m0") -> Task:
    if instances is None:
        instances = [("", "Some output text.")]
    return Task(id=id, instruction=instruction, instances=instances)


# ---------------------------------------------------------------------------
# make_rouge_scorer
# ---------------------------------------------------------------------------


def test_make_rouge_scorer_rouge_l():
    scorer = make_rouge_scorer()
    score = scorer.score("alpha beta gamma", "alpha beta gamma")["rougeL"]
    assert score.fmeasure == 1.0
    assert score.precision == 1.0 and score.recall == 1.0
    assert scorer.score("alpha beta gamma", "delta epsilon zeta")["rougeL"].fmeasure < 0.2


# ---------------------------------------------------------------------------
# ROUGE-L diversity gate (Alg-6 step 1)
# ---------------------------------------------------------------------------


def test_near_duplicate_above_threshold_is_filtered():
    # LCS of 7 of 8 tokens vs the pool instruction -> F-measure ~0.875 > 0.7.
    candidate = _cand("Write a summary of the given news article")  # exact dup
    assert filter_tasks([candidate], _POOL, _SCORER) == []


def test_paraphrase_duplicate_is_filtered():
    candidate = _cand("Write a summary of the given news story")
    accepted = filter_tasks([candidate], _POOL, _SCORER)
    # 7/7 vs 7/8 token LCS -- well above the threshold.
    assert accepted == []


def test_novel_instruction_passes():
    candidate = _cand("Sort the following list of numbers in ascending order",
                      instances=[("5 3 1", "1 3 5")])
    accepted = filter_tasks([candidate], _POOL, _SCORER)
    assert [t.id for t in accepted] == ["m0"]
    assert accepted[0].instances == [("5 3 1", "1 3 5")]


def test_incremental_intra_batch_dedup():
    # Two near-duplicates in the SAME batch: the first is accepted and folded
    # into the reference set, so the second is filtered against it.
    first = _cand("Convert the given temperature from Celsius to Fahrenheit",
                  id="m0")
    second = _cand("Convert the given temperature from Celsius to Fahrenheit",
                  id="m1")
    accepted = filter_tasks([first, second], [], _SCORER)
    assert [t.id for t in accepted] == ["m0"]


def test_empty_pool_first_candidate_passes():
    accepted = filter_tasks([_cand("Tell me the capital city of France")], [], _SCORER)
    assert [t.id for t in accepted] == ["m0"]


def test_rouge_threshold_constant():
    assert ROUGE_L_THRESHOLD == 0.7


# ---------------------------------------------------------------------------
# Keyword exclusion (Alg-6 step 2)
# ---------------------------------------------------------------------------


def test_excluded_keyword_list():
    assert EXCLUDED_KEYWORDS == ["image", "picture", "graph"]


def test_keyword_excluded_instructions_are_filtered():
    for instruction in (
        "Describe the image in one short sentence",       # "image"
        "Caption the given picture accurately",           # "picture"
        "Plot a graph of the yearly rainfall totals",     # "graph"
        "Analyze the IMAGE metadata provided",            # case-insensitive
    ):
        accepted = filter_tasks([_cand(instruction)], _POOL, _SCORER)
        assert accepted == [], instruction


def test_word_boundary_matching_does_not_over_reject():
    # "paragraph" / "imagine" contain the keywords as substrings but not as
    # whole words -- the reference repo's find_word_in_string behaviour.
    for instruction in (
        "Rewrite the paragraph in simpler language",
        "Imagine a story about a distant planet and write it down",
    ):
        accepted = filter_tasks([_cand(instruction)], _POOL, _SCORER)
        assert [t.id for t in accepted] == ["m0"], instruction


def test_contains_excluded_keyword_unit():
    assert _contains_excluded_keyword("make a graph here")
    # Plain word-boundary list: plurals do NOT match (the reference repo's
    # expanded list includes "graph(s)" etc., but the ported paper-named three
    # match as-is -- see the legacy filtering.py keyword comment).
    assert not _contains_excluded_keyword("the Graphs were plotted")
    assert not _contains_excluded_keyword("rewrite this paragraph please")
    assert not _contains_excluded_keyword("imagine dragons")


# ---------------------------------------------------------------------------
# Instruction-length bounds (Alg-6 step 4a)
# ---------------------------------------------------------------------------


def test_instruction_length_bounds():
    assert (MIN_INSTRUCTION_WORDS, MAX_INSTRUCTION_WORDS) == (4, 150)


def test_too_short_instruction_is_filtered():
    accepted = filter_tasks([_cand("Sort numbers.")], _POOL, _SCORER)  # 2 words
    assert accepted == []


def test_too_long_instruction_is_filtered():
    long_instruction = "word " * 151  # 151 words > 150
    assert not _has_valid_instruction_length(long_instruction)
    accepted = filter_tasks([_cand(long_instruction.strip())], _POOL, _SCORER)
    assert accepted == []


def test_minimal_length_instruction_passes():
    accepted = filter_tasks([_cand("Sum the two given numbers")], _POOL, _SCORER)  # 5 words
    assert [t.id for t in accepted] == ["m0"]


# ---------------------------------------------------------------------------
# Instance-level heuristics (Alg-6 steps 3-4b)
# ---------------------------------------------------------------------------


def test_exact_duplicate_instances_are_deduped():
    candidate = _cand("Uppercase the given word", instances=[("abc", "ABC"), ("abc", "ABC")])
    accepted = filter_tasks([candidate], _POOL, _SCORER)
    assert len(accepted) == 1
    assert accepted[0].instances == [("abc", "ABC")]


def test_same_input_different_output_drops_all_instances():
    candidate = _cand(
        "Translate the given word to French",
        instances=[("cat", "chat"), ("cat", "le chat")],
    )
    assert _filter_instances([("cat", "chat"), ("cat", "le chat")]) == []
    accepted = filter_tasks([candidate], _POOL, _SCORER)
    assert accepted == []


def test_empty_input_instances_do_not_trigger_same_input_rule():
    # X == "" is the legitimate no-input format (Sec. 2.1 line 31); the
    # same-input-different-output rule is guarded on X != "".
    instances = [("", "One answer."), ("", "Another answer.")]
    assert _filter_instances(instances) == instances
    accepted = filter_tasks([_cand("Name a color you like", instances=instances)], _POOL, _SCORER)
    assert accepted[0].instances == instances


def test_output_repeats_input_is_dropped():
    candidate = _cand("Repeat the given text", instances=[("same text", "same text")])
    accepted = filter_tasks([candidate], _POOL, _SCORER)
    assert accepted == []


def test_empty_output_is_dropped():
    candidate = _cand("Explain the term", instances=[("gravity", "")])
    accepted = filter_tasks([candidate], _POOL, _SCORER)
    assert accepted == []


def test_trailing_colon_is_dropped():
    candidate = _cand("Complete the prompt", instances=[("The answer:", "42"), ("ok", "done:")])
    accepted = filter_tasks([candidate], _POOL, _SCORER)
    assert accepted == []  # every instance was malformed


def test_task_with_no_surviving_instance_is_dropped():
    candidate = _cand("Do nothing useful", instances=[("x", "")])
    accepted = filter_tasks([candidate], _POOL, _SCORER)
    assert accepted == []


def test_original_candidate_instances_not_mutated():
    original = [("abc", "ABC"), ("abc", "ABC")]
    candidate = _cand("Uppercase the given word", instances=list(original))
    filter_tasks([candidate], _POOL, _SCORER)
    assert candidate.instances == original
