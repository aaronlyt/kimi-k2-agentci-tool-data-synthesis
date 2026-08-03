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
"""

from __future__ import annotations

from typing import Any
from typing import Literal

from src.eval.ast_utils import Call
from src.eval.equality import calls_equal, deep_eq


# ----------------------------------------------------------------------------
# LCS helper (call equality comes from :mod:`src.eval.equality`)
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
# §2 / Alg-3 — Process Accuracy (REPORTED ONLY)
# ----------------------------------------------------------------------------
def process_accuracy(
    actual_process: list[Call],
    ideal_process: list[Call],
) -> dict[str, Any]:
    """Process Accuracy ``n/m`` (§3.2.3 line 113; §2 / Alg-3).

    ``m = len(ideal_process)``; ``n = len(LCS(actual_process, ideal_process))``
    by call-equality (name + deep-args); ``process_acc = n / m`` naturally in
    ``[0, 1]``. ``m == 0`` → ``1.0`` (vacuously consistent — guard against
    division by zero, §2 / Alg-3 boundary conditions).

    Returns
    -------
    dict
        ``{"process_acc": float, "error_kind": str | None}``. ``error_kind``
        is an OPTIONAL Agent-error-taxonomy diagnostic (§4.2 line 164),
        emitted ONLY when ``process_acc < 1``: one of
        ``"function_call_error"`` | ``"rule_violation"`` |
        ``"information_mismanagement"``.

    REPORTED ONLY — Finding 1: this metric is NOT consumed by
    :func:`src.overall.acc_agent_from_ea`; PA is reported per scenario
    (Table 4) but excluded from Overall Accuracy.
    """
    m = len(ideal_process)
    if m == 0:
        return {"process_acc": 1.0, "error_kind": None}

    n = _lcs_length(list(actual_process), list(ideal_process))
    process_acc = n / m  # LCS n/m is already bounded in [0, 1] (n <= m).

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
        :func:`src.overall.acc_agent_from_ea` consumes (Finding 1: EA is the
        SOLE input to ``Acc_Agent``).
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
) -> dict[str, Any]:
    """Grade one Agent dialogue with PA (Alg-3) + EA (Alg-4).

    Consumes the dict returned by
    :func:`src.agent.loop.run_agent_dialogue`
    (``{"final_instance": dict, "actual_process": list[Call]}``) and returns
    both metrics plus their diagnostics:

    ``{"process_acc": float, "error_kind": str | None,
       "end_to_end_acc": 0 | 1}``.

    Only ``end_to_end_acc`` feeds Overall Accuracy (Finding 1);
    ``process_acc`` is a reported-only diagnostic.
    """
    final_instance = dialogue_result.get("final_instance", {}) or {}
    actual_process = dialogue_result.get("actual_process", []) or []
    pa = process_accuracy(actual_process, ideal_process)
    ea = end_to_end_accuracy(final_instance, target)
    return {
        "process_acc": pa["process_acc"],
        "error_kind": pa["error_kind"],
        "end_to_end_acc": ea["end_to_end_acc"],
    }
