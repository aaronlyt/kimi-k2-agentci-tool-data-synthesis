"""tests/evaluation/test_ea_pa.py — Agent graders (Alg-3 / Alg-4), both strategies.

Ported from ``2501.12851_ACEBench/tests/test_graders.py`` (test_6) plus the
MatchingStrategy coverage new in the unified layer (the k2-agentic
IN_ORDER_SUBSET semantics and its KNOWN SEMANTIC DIVERGENCE from LCS).
"""

from __future__ import annotations

from toolsynth.evaluation.ea_pa import (
    MatchingStrategy,
    end_to_end_accuracy,
    evaluate_agent,
    process_accuracy,
)

LCS = MatchingStrategy.LCS
IOS = MatchingStrategy.IN_ORDER_SUBSET


def _call(name: str, **arguments) -> dict:
    return {"name": name, "arguments": arguments}


# ----------------------------------------------------------------------------
# Process Accuracy (Alg-3) — canonical LCS semantics (the default)
# ----------------------------------------------------------------------------
def test_process_accuracy_lcs() -> None:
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
    # Reordering recovers only ONE call (order-preserving match): the LCS of
    # [b, a] against [a, b, c] is a single call -> 1/3.
    assert process_accuracy(
        [_call("b", y=2), _call("a", x=1)], ideal)["process_acc"] == 1 / 3


# ----------------------------------------------------------------------------
# Process Accuracy (Alg-3) — k2-agentic IN_ORDER_SUBSET semantics
# ----------------------------------------------------------------------------
def test_process_accuracy_in_order_subset() -> None:
    ideal = [_call("a", x=1), _call("b", y=2)]
    # Exact process -> 1.0 under the subset strategy too.
    assert process_accuracy(list(ideal), ideal, strategy=IOS) == {
        "process_acc": 1.0, "error_kind": None}
    # A skipped step -> n/m = 1/2; the deviation is diagnosed as a skipped
    # necessary step (rule_violation).
    assert process_accuracy([_call("a", x=1)], ideal, strategy=IOS) == {
        "process_acc": 0.5, "error_kind": "rule_violation"}
    # Extra actual args are FINE (ideal-args subset semantics — k2 rubric).
    assert process_accuracy(
        [_call("a", x=1, note="extra"), _call("b", y=2)], ideal,
        strategy=IOS)["process_acc"] == 1.0
    # Unmatched actual calls are consumed and skipped, never penalized.
    assert process_accuracy(
        [_call("zzz"), _call("a", x=1), _call("b", y=2)], ideal,
        strategy=IOS)["process_acc"] == 1.0
    # The cursor is MONOTONIC: once a row matched, an earlier actual call
    # cannot serve a later ideal row.
    assert process_accuracy(
        [_call("a", x=1), _call("b", y=2), _call("a", x=1)], ideal,
        strategy=IOS)["process_acc"] == 1.0
    # Strict values under the subset predicate too: True is not 1 (the k2
    # helper used `==`; the unified port normalizes to deep_eq). Note the
    # failed row search CONSUMES the scanned actual calls, so both rows end
    # unmatched -> 0.0, not 0.5.
    assert process_accuracy(
        [_call("a", x=True), _call("b", y=2)], ideal,
        strategy=IOS)["process_acc"] == 0.0
    assert process_accuracy(
        [_call("a", x=True)], [_call("a", x=1)],
        strategy=IOS)["process_acc"] == 0.0
    # An ideal row with NO constrained args matches any same-name actual call.
    assert process_accuracy(
        [_call("a", x=1, anything="goes"), _call("b", y=2, z=9)],
        [_call("a"), _call("b")], strategy=IOS)["process_acc"] == 1.0
    # Empty ideal keeps the SAME uniform guard as LCS (k2's helper returned
    # 0.0 and compensated in its caller — see MatchingStrategy divergence
    # note 4; the unified grader keeps 1.0 for both strategies).
    assert process_accuracy([], [], strategy=IOS)["process_acc"] == 1.0


# ----------------------------------------------------------------------------
# The KNOWN SEMANTIC DIVERGENCE: LCS vs IN_ORDER_SUBSET give different n/m
# ----------------------------------------------------------------------------
def test_process_accuracy_strategies_diverge() -> None:
    # Same name, ideal args present, but the actual call carries an EXTRA
    # argument. Full-equality (LCS) cannot match the row; the subset
    # predicate (IN_ORDER_SUBSET) can.
    ideal = [_call("f", x=1)]
    actual = [_call("f", x=1, debug=True)]

    lcs = process_accuracy(actual, ideal, strategy=LCS)
    ios = process_accuracy(actual, ideal, strategy=IOS)
    assert lcs["process_acc"] == 0.0  # n=0, m=1
    assert lcs["error_kind"] == "information_mismanagement"  # right fn, wrong args
    assert ios["process_acc"] == 1.0  # n=1, m=1 — subset match
    assert ios["error_kind"] is None

    # The default (no strategy kwarg) is the canonical ACEBench LCS reading,
    # so existing callers keep unchanged behavior.
    assert process_accuracy(actual, ideal) == lcs

    # A SECOND divergence, this time in the alignment: the IOS scan consumes
    # every actual call it examines — even during a FAILED search — so an
    # unmatched ideal row starves every later row. Here the hunt for ideal
    # row "a" burns b, zzz AND c, while LCS still recovers the subsequence
    # [b, c].
    ideal4 = [_call("a", x=1), _call("b", y=2), _call("c")]
    actual4 = [_call("b", y=2), _call("zzz"), _call("c")]
    assert process_accuracy(actual4, ideal4, strategy=LCS)[
        "process_acc"] == 2 / 3
    assert process_accuracy(actual4, ideal4, strategy=IOS)[
        "process_acc"] == 0.0

    # When the unmatched ideal row is the LAST one, no later row is starved
    # and both strategies agree: 2 of 3 recovered.
    actual5 = [_call("a", x=1), _call("b", y=2), _call("zzz")]
    assert process_accuracy(actual5, ideal4, strategy=LCS)[
        "process_acc"] == 2 / 3
    assert process_accuracy(actual5, ideal4, strategy=IOS)[
        "process_acc"] == 2 / 3

    # Reordered processes agree under both (each recovers exactly one of two):
    ideal3 = [_call("a", x=1), _call("b", y=2)]
    reordered = [_call("b", y=2), _call("a", x=1)]
    assert process_accuracy(reordered, ideal3, strategy=LCS)[
        "process_acc"] == 0.5
    assert process_accuracy(reordered, ideal3, strategy=IOS)[
        "process_acc"] == 0.5


# ----------------------------------------------------------------------------
# End-to-End Accuracy (Alg-4)
# ----------------------------------------------------------------------------
def test_end_to_end_accuracy() -> None:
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


# ----------------------------------------------------------------------------
# Combined driver
# ----------------------------------------------------------------------------
def test_evaluate_agent() -> None:
    ideal = [_call("a", x=1), _call("b", y=2), _call("c")]
    # The combined driver keeps PA reported-only alongside EA.
    grade = evaluate_agent(
        {"final_instance": {"s": "done"}, "actual_process": [_call("a", x=1)]},
        ideal, {"s": "done"})
    assert grade["end_to_end_acc"] == 1 and grade["process_acc"] == 1 / 3

    # The strategy kwarg passes through to PA; EA is strategy-independent.
    actual = [_call("a", x=1, extra=0), _call("b", y=2), _call("c")]
    grade_lcs = evaluate_agent(
        {"final_instance": {}, "actual_process": actual}, ideal, {},
        strategy=LCS)
    grade_ios = evaluate_agent(
        {"final_instance": {}, "actual_process": actual}, ideal, {},
        strategy=IOS)
    assert grade_lcs["process_acc"] == 2 / 3  # the extra-arg row broke equality
    assert grade_ios["process_acc"] == 1.0    # subset accepts it
    assert grade_lcs["end_to_end_acc"] == 1   # empty target is vacuous
    assert grade_ios["end_to_end_acc"] == 1
