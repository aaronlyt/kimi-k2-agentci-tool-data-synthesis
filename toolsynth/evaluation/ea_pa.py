"""Agent Evaluation graders: Process Accuracy (Alg-3) + End-to-End Accuracy (Alg-4).

Realizes:
  - §2 / Alg-3 — Process Accuracy ``n/m`` (§3.2.3 line 113). REPORTED ONLY —
    NOT an input to Overall Accuracy (Finding 1: PA is excluded from
    ``acc_agent_from_ea``; the Table 2 "Agent" column is the mean of
    Multi-Turn EA and Multi-Step EA only).
  - §2 / Alg-4 — End-to-End Accuracy (§3.2.3 lines 111-113: "If all
    attributes match exactly, the Accuracy is 1; otherwise, the Accuracy is
    0"). EA is the SOLE input to ``Acc_Agent`` (Finding 1).

Process Accuracy matching rule (§2 / Alg-3): the paper states only ``n/m``
("m represents the ideal function call process, and n represents the degree
of match between the actual and ideal processes" — §3.2.3 line 113) and does
NOT define the matching predicate. The plan implements a
longest-common-subsequence interpretation:
``m = len(ideal_process)``; ``n = len(LCS(actual_process, ideal_process))``
by call-equality (name + deep-args); ``process_acc = n / m`` naturally in
``[0, 1]``. This is the documented ``[UNRESOLVED — §3.2.3, Appendix B]``
choice in the plan.

Ported from ``2501.12851_ACEBench/src/eval/agent.py`` (docstrings and
provenance tags unchanged). New in the unified ``toolsynth.evaluation`` layer:
:func:`process_accuracy` gained a ``strategy`` parameter so the two historical
implementations of the PA matching predicate — ACEBench's LCS and
k2-agentic's monotonic in-order subset match — coexist behind one signature;
see :class:`MatchingStrategy`.
"""

from __future__ import annotations

import enum
from typing import Any
from typing import Literal

from toolsynth.evaluation.equality import calls_equal, deep_eq
from toolsynth.evaluation.parsing import Call


class MatchingStrategy(enum.Enum):
    """The matching predicate behind Process Accuracy's ``n`` (Alg-3).

    The ACEBench paper (§3.2.3 line 113) says only that PA is ``n/m`` "where m
    represents the ideal function call process, and n represents the degree of
    match between the actual and ideal processes" — it does NOT define how a
    match is counted. The two historical implementations in this repo resolved
    that ambiguity differently, and both readings are preserved here:

    ``LCS`` (canonical, ACEBench semantics — the default):
        ``n = len(LCS(actual, ideal))`` under FULL call equality (same name
        AND deep-equal arguments). Reordering the actual calls can still
        recover every ideal call (any common subsequence counts), and every
        argument must match exactly.

    ``IN_ORDER_SUBSET`` (k2-agentic ``stage4/rejection_sample.py`` semantics):
        Ported from k2-agentic's ``process_accuracy`` / ``_calls_match``: the
        ideal rows are matched **in order** against the actual calls with a
        MONOTONIC cursor (once an ideal row matches an actual call, later
        ideal rows only see later actual calls), and a per-row match requires
        the same tool name plus the ideal argument dict being a SUBSET of the
        actual call's arguments (the actual call may carry additional args).
        ``n`` = number of ideal rows so matched; ``m = len(ideal)``.

    KNOWN SEMANTIC DIVERGENCE between the two historical implementations
    (both preserved deliberately; the default remains the ACEBench one so
    existing callers are unchanged):

    1. Per-row predicate — ``LCS`` demands full deep-argument equality;
       ``IN_ORDER_SUBSET`` accepts an actual call whose arguments merely
       CONTAIN the ideal's (k2's rubric ``ExpectedCall.arg_match`` constrains
       only the load-bearing arguments). A call with extra args therefore
       scores 1 under ``IN_ORDER_SUBSET`` but 0 under ``LCS``.
    2. Alignment — ``LCS`` is the global longest common subsequence;
       ``IN_ORDER_SUBSET`` is a greedy earliest-match scan whose cursor is
       NOT reset on a failed search: every actual call it examines is
       consumed permanently. An ideal row that matches NOTHING therefore
       starves every later row (later ideal rows can no longer see the
       actual calls the failed hunt burned through), while ``LCS`` still
       recovers them — e.g. ideal ``[a, b, c]`` vs actual ``[b, x, c]``
       scores 2/3 under ``LCS`` but 0/3 under ``IN_ORDER_SUBSET`` (the hunt
       for ``a`` consumes ``b``, ``x`` and ``c``). When the unmatched row is
       the LAST one, no later row is starved and the two agree.
    3. Value comparison — k2's ``_calls_match`` used ``==`` (conflating
       ``True``/``1``/``1.0``); the unified port normalizes it to the
       package-wide strict :func:`deep_eq` so BOTH strategies agree on the
       bool/int/float boundary documented in
       :mod:`toolsynth.evaluation.equality`.
    4. Empty ideal process — the ACEBench guard returns ``1.0``
       (vacuously consistent); k2's helper returned ``0.0`` and let its
       CALLER treat the empty rubric as a vacuous pass. The unified
       :func:`process_accuracy` keeps the ``1.0`` guard for BOTH strategies
       (a single uniform division guard, and the caller-side compensation is
       a k2 pipeline concern, not a grader concern).
    """

    LCS = "lcs"
    IN_ORDER_SUBSET = "in_order_subset"


# ----------------------------------------------------------------------------
# LCS helper (call equality comes from :mod:`toolsynth.evaluation.equality`)
# ----------------------------------------------------------------------------
def _lcs_length(actual: list[Call], ideal: list[Call]) -> int:
    """Length of the longest common subsequence of ``actual`` and ``ideal``.

    Order-preserving (the "degree of match" between the actual and ideal
    processes — §3.2.3 line 113). Standard O(n*m) dynamic-programming LCS;
    spurious extra calls in ``actual`` not in ``ideal`` do not reduce the
    match length (§2 / Alg-3 boundary conditions — penalizing extras is
    pending the Appendix B confirmation flagged in the plan).
    """
    n = len(actual)
    m = len(ideal)
    if n == 0 or m == 0:
        return 0
    # prev holds the previous row of the DP table (lengths along `ideal`).
    prev = [0] * (m + 1)
    for i in range(1, n + 1):
        curr = [0] * (m + 1)
        ai = actual[i - 1]
        for j in range(1, m + 1):
            if calls_equal(ai, ideal[j - 1]):
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = prev[j] if prev[j] >= curr[j - 1] else curr[j - 1]
        prev = curr
    return prev[m]


# ----------------------------------------------------------------------------
# In-order subset helper (k2-agentic rejection_sample semantics)
# ----------------------------------------------------------------------------
def _subset_match(actual: Call, ideal: Call) -> bool:
    """Return True iff ``actual`` matches the ``ideal`` row (k2 ``_calls_match``).

    A match requires:

    * same function name (k2: ``actual.tool != ideal.tool_name`` → False);
    * the ideal argument dict is a SUBSET of the actual call's arguments —
      every key in ``ideal["arguments"]`` is present in
      ``actual["arguments"]`` with an equal value. The ideal process names
      the load-bearing arguments it constrains; the actual call may carry
      additional args (subset, not equality).

    Values are compared with :func:`deep_eq` (the package-wide strict
    predicate). k2's original helper used ``==``, which conflates ``True`` /
    ``1`` / ``1.0``; normalizing to :func:`deep_eq` keeps the two
    :class:`MatchingStrategy` readings consistent on that boundary (see
    :class:`MatchingStrategy` divergence note 3). An ideal row with NO
    constrained arguments (``{}``) matches any actual call of the same name.
    """
    if actual.get("name") != ideal.get("name"):
        return False
    actual_args = actual.get("arguments") or {}
    for key, expected_val in (ideal.get("arguments") or {}).items():
        if key not in actual_args:
            return False
        if not deep_eq(actual_args[key], expected_val):
            return False
    return True


def _in_order_subset_length(actual: list[Call], ideal: list[Call]) -> int:
    """Count ideal rows matched IN ORDER by ``actual`` (k2 monotonic scan).

    Ported from k2-agentic ``stage4/rejection_sample.py``: walk the ideal
    rows in order with a single MONOTONIC cursor into the actual calls —
    once an ideal row matches an actual call, subsequent ideal rows match
    against later actual calls only (preserves the in-order semantics a
    "process" implies). Unmatched actual calls are consumed and skipped
    permanently; ``n`` counts matched IDEAL rows, never actual ones.
    """
    n = 0
    cursor = 0  # index into actual; monotonic (in-order match)
    for ideal_row in ideal:
        while cursor < len(actual):
            actual_call = actual[cursor]
            cursor += 1
            if _subset_match(actual_call, ideal_row):
                n += 1
                break
    return n


# ----------------------------------------------------------------------------
# §2 / Alg-3 — Process Accuracy (REPORTED ONLY)
# ----------------------------------------------------------------------------
def process_accuracy(
    actual_process: list[Call],
    ideal_process: list[Call],
    strategy: MatchingStrategy = MatchingStrategy.LCS,
) -> dict[str, Any]:
    """Process Accuracy ``n/m`` (§3.2.3 line 113; §2 / Alg-3).

    ``m = len(ideal_process)``; ``n = len(LCS(actual_process, ideal_process))``
    by call-equality (name + deep-args); ``process_acc = n / m`` naturally in
    ``[0, 1]``. ``m == 0`` → ``1.0`` (vacuously consistent — guard against
    division by zero, §2 / Alg-3 boundary conditions).

    Parameters
    ----------
    actual_process:
        The calls the model-under-test actually emitted, in execution order.
    ideal_process:
        The ideal function-call process (``m``).
    strategy:
        Which historical matching predicate computes ``n`` —
        :attr:`MatchingStrategy.LCS` (default; the canonical ACEBench
        semantics, unchanged from the original port) or
        :attr:`MatchingStrategy.IN_ORDER_SUBSET` (the k2-agentic
        rejection-sample semantics — monotonic in-order scan with
        ideal-args-subset matching; a KNOWN SEMANTIC DIVERGENCE, see
        :class:`MatchingStrategy`). The strategy affects only how ``n`` is
        counted; ``m``, the ``[0, 1]`` range, the ``m == 0 → 1.0`` guard and
        the return shape are identical.

    Returns
    -------
    dict
        ``{"process_acc": float, "error_kind": str | None}``. ``error_kind``
        is an OPTIONAL Agent-error-taxonomy diagnostic (§4.2 line 164),
        emitted ONLY when ``process_acc < 1``: one of
        ``"function_call_error"`` | ``"rule_violation"`` |
        ``"information_mismanagement"``.

    REPORTED ONLY — Finding 1: this metric is NOT consumed by
    :func:`toolsynth.evaluation.benchmark.acc_agent_from_ea`; PA is reported
    per scenario (Table 4) but excluded from Overall Accuracy.
    """
    m = len(ideal_process)
    if m == 0:
        return {"process_acc": 1.0, "error_kind": None}

    if strategy is MatchingStrategy.IN_ORDER_SUBSET:
        n = _in_order_subset_length(list(actual_process), list(ideal_process))
    else:
        n = _lcs_length(list(actual_process), list(ideal_process))
    process_acc = n / m  # both n/m forms are bounded in [0, 1] (n <= m).

    error_kind: str | None = None
    if process_acc < 1.0:
        error_kind = _classify_deviation(actual_process, ideal_process)

    return {"process_acc": process_acc, "error_kind": error_kind}


def _classify_deviation(
    actual_process: list[Call],
    ideal_process: list[Call],
) -> str:
    """Classify the first deviation into the Agent error taxonomy (§4.2 line 164).

    §4.2 line 164 (verbatim taxonomy):
      - **function call errors** — "the model fails to select the appropriate
        function or provide parameters that do not meet the required
        specifications".
      - **rule violations** — "the model disregards predefined scene rules,
        skipping necessary steps or breaking key task logic".
      - **information mismanagement** — "the model's inability to correctly
        record or process contextual information during multi-turn
        interactions".

    Heuristic mapping (the paper does not give a deterministic classifier;
    this is a diagnostic, never a correctness input):
      1. If, at the first non-matching position, the ACTUAL call's name is the
         name of some LATER ideal call (the assistant jumped ahead / skipped a
         step) OR the IDEAL call's name is the name of some later actual call
         (the assistant deferred a required step) → ``rule_violation``
         (out-of-order execution / skipped necessary step).
      2. Else if the ACTUAL call's name does not appear anywhere in the ideal
         process (a genuinely wrong or spurious function was selected) →
         ``function_call_error``.
      3. Else if a call with the right NAME appears but its ARGUMENTS differ
         (right function, wrong params) → ``information_mismanagement``
         (lost/wrong context recorded into the call).
      4. Otherwise → ``rule_violation`` (the catch-all for order/precondition
         breaks that do not fit 1-3).

    NOTE (unified layer): the classifier walks the two sequences lockstep
    under FULL call equality regardless of the :class:`MatchingStrategy` used
    to compute ``n`` — it is a name/argument diagnostic, not part of the
    score, so it is shared by both strategies.
    """
    actual = list(actual_process)
    ideal = list(ideal_process)
    ideal_names = {c.get("name") for c in ideal}
    # Walk both sequences in lockstep to the first divergence.
    i = j = 0
    while i < len(actual) and j < len(ideal):
        if calls_equal(actual[i], ideal[j]):
            i += 1
            j += 1
            continue
        # Divergence at (i, j).
        actual_name = actual[i].get("name")
        ideal_name = ideal[j].get("name")
        if actual_name != ideal_name:
            # Did the assistant jump ahead (actual_name belongs to a later
            # ideal call) or defer a step (ideal_name belongs to a later
            # actual call)? Either is an ordering / step-skip problem.
            later_actual_names = {c.get("name") for c in actual[i + 1:]}
            later_ideal_names = {c.get("name") for c in ideal[j + 1:]}
            if ideal_name in later_actual_names or actual_name in later_ideal_names:
                return "rule_violation"
            # Otherwise the actual call name is genuinely absent from the
            # ideal process → wrong function selected.
            if actual_name not in ideal_names:
                return "function_call_error"
            return "rule_violation"
        # Same name, different arguments → context recorded wrongly.
        return "information_mismanagement"
    # If actual ran past ideal (extra trailing calls) the LCS still fell
    # short; classify the surplus by whether the extra call is foreign to
    # the ideal process (wrong function) or a redundant repeat of an ideal
    # call (rule violation).
    if i < len(actual):
        extra_name = actual[i].get("name")
        if extra_name not in ideal_names:
            return "function_call_error"
        return "rule_violation"
    # If ideal has unmatched trailing calls (assistant stopped early) the
    # assistant skipped required steps.
    return "rule_violation"


# ----------------------------------------------------------------------------
# §2 / Alg-4 — End-to-End Accuracy
# ----------------------------------------------------------------------------
def end_to_end_accuracy(
    final_instance: dict[str, Any],
    target: dict[str, Any],
) -> dict[str, Literal[0, 1]]:
    """End-to-End Accuracy (§3.2.3 lines 111-113; §2 / Alg-4).

    §3.2.3 line 111-113 verbatim: "End-to-End Accuracy is evaluated by
    comparing the instance attributes of the corresponding class with the
    target. If all attributes match exactly, the Accuracy is 1; otherwise,
    the Accuracy is 0."

    ALL target keys must match the final instance exactly — deep, type-
    sensitive equality (:func:`deep_eq`, consistent with Alg-1) → 1, else 0.
    Attributes present in ``final_instance`` but NOT in ``target`` are ignored
    (only target attributes are scored — §2 / Alg-4 pseudocode step 4). Empty
    ``target`` → ``1`` (vacuous — §2 / Alg-4 boundary conditions).

    Returns
    -------
    dict
        ``{"end_to_end_acc": 0 | 1}``. Averaged within Multi-Turn /
        Multi-Step (§A.1 lines 316-318) to produce the two EA columns that
        :func:`toolsynth.evaluation.benchmark.acc_agent_from_ea` consumes
        (Finding 1: EA is the SOLE input to ``Acc_Agent``).
    """
    if not target:
        return {"end_to_end_acc": 1}
    for key, expected in target.items():
        if key not in final_instance:
            return {"end_to_end_acc": 0}
        if not deep_eq(final_instance[key], expected):
            return {"end_to_end_acc": 0}
    return {"end_to_end_acc": 1}


# ----------------------------------------------------------------------------
# Combined driver
# ----------------------------------------------------------------------------
def evaluate_agent(
    dialogue_result: dict[str, Any],
    ideal_process: list[Call],
    target: dict[str, Any],
    strategy: MatchingStrategy = MatchingStrategy.LCS,
) -> dict[str, Any]:
    """Grade one Agent dialogue with PA (Alg-3) + EA (Alg-4).

    Consumes the dict a dialogue runner returns
    (``{"final_instance": dict, "actual_process": list[Call]}``) and returns
    both metrics plus their diagnostics:

    ``{"process_acc": float, "error_kind": str | None,
       "end_to_end_acc": 0 | 1}``.

    Only ``end_to_end_acc`` feeds Overall Accuracy (Finding 1);
    ``process_acc`` is a reported-only diagnostic. ``strategy`` selects the
    Process-Accuracy matching predicate (:class:`MatchingStrategy`; default
    ``LCS``, the canonical ACEBench semantics — see :func:`process_accuracy`).
    """
    final_instance = dialogue_result.get("final_instance", {}) or {}
    actual_process = dialogue_result.get("actual_process", []) or []
    pa = process_accuracy(actual_process, ideal_process, strategy=strategy)
    ea = end_to_end_accuracy(final_instance, target)
    return {
        "process_acc": pa["process_acc"],
        "error_kind": pa["error_kind"],
        "end_to_end_acc": ea["end_to_end_acc"],
    }
