"""Alg-13 — rejection_sample (the acceptance test A of rejection sampling).

Realises ``pipeline_reconstruction.md §4`` (lines 369–401) and the plan
§2 Alg-13 entry. kimi-k2.md §3.1.1 (lines 274, 278) says:

    *"An LLM-based judge evaluates each trajectory against the task
    rubrics. Only trajectories that meet the success criteria are
    retained … effectively implements **large-scale rejection
    sampling**."*

The reconstruction-doc §4 formalises the accepted set as samples from
the proposal ``Q(trajectory | agent, task)`` conditioned on passing the
acceptance test ``A(trajectory) ∈ {0,1}`` — i.e. exact samples from
``Q(· | A=1)`` (textbook rejection sampling). This module IS ``A``.

**Three layers, AND-ed** (reconstruction-doc §4 lines 387–401, verbatim
structure):

1. **Rule layer** (ToolACE DLV, no execution) — delegated to
   :func:`k2_agentic.stage4.rule_layer.rule_layer`. Early-false: a rule
   failure skips the expensive model layer.
2. **Model layer** (ToolACE DLV decomposed sub-queries, each a ToolEval
   ≥4/8 vote) — three sub-queries, ``n_votes`` calls each, all three
   must reach the ``threshold`` majority. The sub-queries are the three
   ToolACE-DLV expert sub-agents (ancestor ``refs/ToolACE/paper.md``
   §2.3 / Appendix B):
   * ``hallucination_detection`` — are parameter values fabricated?
   * ``consistency_validation`` — does the response complete the task
     under the constraints?
   * ``tool_response_check`` — do simulated results match the API def?
3. **State / process layer** (ACEBench EA + PA) —
   :func:`target_matches` exact-match on every
   :class:`~k2_agentic.schemas.rubric.TargetState` (EA = 1 iff ALL
   match); :func:`process_accuracy` returns the ACEBench ``n/m`` ratio
   and the trajectory passes iff it is ``>= tau_process_accuracy``.

**Ancestor anchors (verbatim).**

* ToolEval (``refs/2307.16789_ToolLLM/paper.md`` §A.5 line 344): *"For
  every solution path, we instruct the ChatGPT evaluator to generate
  multiple (≥ 4) predictions and perform a majority vote to derive the
  final pass rate."* The reconstruction-doc §4 line 387 records the
  concrete value as ``≥4-of-8``; ``n_votes=8``, ``threshold=4`` are the
  doc-stated values (plan §2 Alg-13 hyperparameters).
* ACEBench (``refs/2501.12851_ACEBench/paper.md`` §3.2.3 line 111): *"If
  all attributes match exactly, the Accuracy is 1; otherwise, the
  Accuracy is 0."* (EA); line 113: *"It is expressed as n/m, where m
  represents the ideal function call process, and n represents the
  degree of match between the actual and ideal processes."* (PA).
"""

from __future__ import annotations

from typing import Any, Sequence

from k2_agentic.llm_client import Judge
from k2_agentic.schemas.rubric import ExpectedCall, TargetState
from k2_agentic.schemas.state import State
from k2_agentic.schemas.trajectory import Trajectory
from k2_agentic.stage4.rule_layer import rule_layer

# --- ToolEval ≥4/8 vote (ancestor ToolLLM §A.5; reconstruction §4 line 387) -
#
# ``refs/2307.16789_ToolLLM/paper.md`` §A.5 line 344, verbatim: *"For every
# solution path, we instruct the ChatGPT evaluator to generate multiple
# (≥ 4) predictions and perform a majority vote."* The reconstruction-doc
# §4 line 387 + §7 row "judge vote threshold & criteria" record the
# concrete count as 8 votes with a 4-vote threshold (the "≥4-of-8
# majority" the doc names verbatim). These are doc/ancestor-stated — not
# invented defaults.
N_VOTES: int = 8
THRESHOLD: int = 4

# --- ToolACE-DLV decomposed model sub-queries (ancestor ToolACE §2.3) ------
#
# The three expert sub-agents ToolACE DLV names (ancestor
# ``refs/ToolACE/paper.md`` §2.3 + Appendix B Table 4): hallucination
# detection, consistency validation, tool-response check. The
# reconstruction-doc §4 lines 392–395 carries these verbatim:
#
#   votes = {q: [judge.sub_query(traj, q) for _ in range(n_votes)] for q in
#            ["hallucination_detection",        # ToolACE sub-query 1
#             "consistency_validation",          # ToolACE sub-query 2
#             "tool_response_check"]}            # ToolACE sub-query 3
#
# Each sub-query is scored by its own ≥4/8 majority (ToolEval); all three
# must pass for ``pass_judge`` to hold.
HALLUCINATION_DETECTION: str = "hallucination_detection"
CONSISTENCY_VALIDATION: str = "consistency_validation"
TOOL_RESPONSE_CHECK: str = "tool_response_check"
SUB_QUERIES: tuple[str, ...] = (
    HALLUCINATION_DETECTION,
    CONSISTENCY_VALIDATION,
    TOOL_RESPONSE_CHECK,
)

# ``[UNRESOLVED — pipeline_reconstruction.md §4 line 399 / §7 row "judge
# vote threshold & criteria": the doc names PA ≥ τ but does not fix τ;
# ACEBench §3.2.3 reports PA as a raw n/m ratio without a pass/fail cut
# (ACEBench paper.md line 113)]``. Required parameter on
# :func:`rejection_sample`; no invented default.


# =====================================================================
# Alg-13 — rejection_sample
# =====================================================================


def rejection_sample(
    traj: Trajectory,
    judge: Judge,
    *,
    tau_process_accuracy: float,
    n_votes: int = N_VOTES,
    threshold: int = THRESHOLD,
    tool_specs: Sequence[Any] | None = None,
) -> bool:
    """Return True iff ``traj`` passes the acceptance test A (Alg-13).

    The reconstruction-doc §4 lines 387–401 procedure, verbatim shape:

    1. **Rule layer** (ToolACE DLV, no execution) —
       :func:`~k2_agentic.stage4.rule_layer.rule_layer`. On failure,
       return False immediately (skip the expensive model layer).
    2. **Model layer** (ToolACE DLV decomposed sub-queries, each a
       ToolEval ≥4/8 vote) — for each of the three sub-queries in
       :data:`SUB_QUERIES`, call ``judge.sub_query(traj, q)``
       ``n_votes`` times; the sub-query passes iff at least ``threshold``
       of the votes return True. All three must pass.
    3. **State / process layer** (ACEBench EA + PA) — every
       :class:`~k2_agentic.schemas.rubric.TargetState` in
       ``traj.task.rubric.success_criteria`` must exact-match the
       trajectory's final state (EA = 1 iff all match); the
       :func:`process_accuracy` ``n/m`` ratio must be ``>=
       tau_process_accuracy`` (PA gate).

    Returns ``pass_judge and pass_state and pass_process``.

    Args:
        traj: the rolled-out :class:`Trajectory` to judge.
        judge: the :class:`~k2_agentic.llm_client.Judge` protocol — one
            ``judge.sub_query(traj, q)`` call casts one boolean vote.
        tau_process_accuracy: the PA threshold. ``[UNRESOLVED]`` — the
            doc names PA ≥ τ but does not fix τ; ACEBench reports PA as
            a raw ``n/m`` ratio with no pass/fail cut. Required, no
            invented default.
        n_votes: votes per sub-query (ToolEval §A.5 "≥4"; doc-stated 8).
        threshold: majority threshold per sub-query (doc-stated 4, i.e.
            the "≥4-of-8" the doc names).
        tool_specs: optional ``name → ToolSpec``-indexable sequence
            attached to the trajectory for the rule layer's required /
            pattern checks. The :class:`Trajectory` schema (Alg-2) does
            not carry the repo; when the caller (Alg-14) attaches the
            specs here, the rule layer's executability aspect runs the
            full required/pattern checks. When ``None``, the rule layer
            degrades to the name-in-tool-list + name-shape check (the
            reconstruction-doc's "name ∈ tool list" reading).

    Boundary conditions (plan §2 line 601):

    * Rule-layer failure ⇒ immediate reject (the expensive model layer
      is skipped).
    * ``rubric.expected_tool_use`` empty ⇒ ``process_accuracy`` is
      undefined; treated as ``pass_process = True`` (the task had no
      process constraint). Documented in
      :func:`process_accuracy`.
    * The judge's per-vote result is a categorical ``{True=PASS,
      False=FAIL}``; exactly ``threshold`` of ``n_votes`` (i.e. 4 of 8)
      counts as PASS per the doc's "≥4-of-8 majority".
    """
    # (a) RULE LAYER — early False (reconstruction §4 line 389).
    if not rule_layer(traj):
        return False

    # (b) MODEL LAYER — decomposed sub-queries, each a ≥threshold/n_votes
    # majority (reconstruction §4 lines 391–396).
    pass_judge = _model_layer(traj, judge, n_votes=n_votes, threshold=threshold)
    if not pass_judge:
        return False

    # (c) STATE / PROCESS — ACEBench EA + PA (reconstruction §4 lines
    # 397–399).
    success_criteria = traj.task.rubric.success_criteria
    pass_state = all(
        target_matches(traj.final_state, target) for target in success_criteria
    )
    if not pass_state:
        return False
    expected_tool_use = traj.task.rubric.expected_tool_use
    if not expected_tool_use:
        # No process constraint — PA gate vacuously passes (plan §2 line 601).
        return True
    pass_process = (
        process_accuracy(traj, expected_tool_use) >= tau_process_accuracy
    )
    return pass_process


def _model_layer(
    traj: Trajectory,
    judge: Judge,
    *,
    n_votes: int,
    threshold: int,
) -> bool:
    """Run the three ToolACE-DLV sub-queries, each as a ≥threshold vote.

    Reconstruction §4 lines 391–396, verbatim shape::

        votes = {q: [judge.sub_query(traj, q) for _ in range(n_votes)]
                 for q in SUB_QUERIES}
        pass_judge = all(sum(v for v in votes[q]) >= threshold
                         for q in SUB_QUERIES)

    Each sub-query is the ToolACE-DLV decomposed model layer (ancestor
    ToolACE §2.3 + Appendix B Table 4); the majority is the ToolEval
    ≥4-of-8 vote (ancestor ToolLLM §A.5 line 344). All three must pass.
    """
    if n_votes <= 0:
        raise ValueError(
            f"rejection_sample: n_votes ({n_votes}) must be >= 1 "
            "(ToolEval §A.5: 'multiple (>= 4) predictions')."
        )
    if threshold <= 0 or threshold > n_votes:
        raise ValueError(
            f"rejection_sample: threshold ({threshold}) must be in "
            f"[1, n_votes={n_votes}] (ToolEval §A.5 majority vote)."
        )
    for query in SUB_QUERIES:
        votes = [judge.sub_query(traj, query) for _ in range(n_votes)]
        n_pass = sum(1 for v in votes if v)
        if n_pass < threshold:
            return False
    return True


# =====================================================================
# ACEBench EA / PA helpers (ancestor ACEBench §3.2.3 lines 111–113)
# =====================================================================


def target_matches(state: State, target: TargetState) -> bool:
    """Return True iff ``state`` exactly matches ``target`` (ACEBench EA row).

    ACEBench §3.2.3 (ancestor ``refs/2501.12851_ACEBench/paper.md`` line
    111), verbatim: *"End-to-End Accuracy is evaluated by comparing the
    instance attributes of the corresponding class with the target. If
    all attributes match exactly, the Accuracy is 1; otherwise, the
    Accuracy is 0."*

    The :class:`TargetState` carries ``instance_id`` (which
    ``State.instances`` entry to read, or ``None`` for a ``State.vars``
    lookup), ``attribute``, and ``expected_value``. The match is
    *exact* (``==``); the EA scorer (Alg-13) AND-s this over every
    target in ``rubric.success_criteria``.

    Args:
        state: the trajectory's final :class:`State`.
        target: one row of ``rubric.success_criteria``.

    Returns:
        True iff the looked-up value ``== target.expected_value``.
        ``False`` if the attribute is absent (EA = 0 on any missing
        target — ACEBench's "if all attributes match exactly" implies a
        missing attribute is a failure).
    """
    if target.instance_id is not None:
        instance = state.instances.get(target.instance_id)
        if instance is None:
            return False
        actual = instance.get(target.attribute)
    else:
        actual = state.vars.get(target.attribute)
    return actual == target.expected_value


def process_accuracy(traj: Trajectory, expected: Sequence[ExpectedCall]) -> float:
    """Return the ACEBench PA ``n/m`` ratio for ``traj`` (Alg-13 helper).

    ACEBench §3.2.3 (ancestor ``refs/2501.12851_ACEBench/paper.md`` line
    113), verbatim: *"Process Accuracy is determined by the consistency
    between the actual function call process and the ideal process. It
    is expressed as n/m, where m represents the ideal function call
    process, and n represents the degree of match between the actual and
    ideal processes."*

    * ``m = len(expected)`` — the ideal process length (the rubric's
      ``expected_tool_use`` sequence).
    * ``n`` — the number of ideal calls matched **in order** by the
      trajectory's actual tool calls. A match is per-row: same
      ``tool_name`` AND the ideal ``arg_match`` dict is a subset of the
      actual call's ``args`` (ACEBench's "degree of match" — the ideal
      process names the load-bearing arguments; the actual call must
      supply them with the expected values). The match is monotonic:
      once an ideal row matches an actual call, subsequent ideal rows
      match against later actual calls only (preserves the in-order
      semantics ACEBench's "process" implies).

    Args:
        traj: the trajectory whose actual tool calls are scored.
        expected: the ideal process (``rubric.expected_tool_use``).

    Returns:
        ``n / m``. ``expected`` empty ⇒ returns ``0.0`` by convention
        (caller — :func:`rejection_sample` — treats an empty
        ``expected_tool_use`` as a vacuous PA pass via the early return
        before this function is called).
    """
    m = len(expected)
    if m == 0:
        return 0.0
    # Sort the ideal process by ``order`` (1-indexed position) so the
    # match is in-order regardless of the rubric's storage order.
    ordered_expected = sorted(expected, key=lambda e: e.order)
    actual_calls = traj.tool_calls()
    n = 0
    cursor = 0  # index into actual_calls; monotonic (in-order match)
    for ideal in ordered_expected:
        while cursor < len(actual_calls):
            actual = actual_calls[cursor]
            cursor += 1
            if _calls_match(actual, ideal):
                n += 1
                break
    return n / m


def _calls_match(actual: Any, ideal: ExpectedCall) -> bool:
    """Return True iff ``actual`` :class:`ToolCall` matches the ``ideal`` row.

    A match requires:

    * same ``tool_name`` (the call's ``tool``);
    * the ideal ``arg_match`` dict is a subset of the actual ``args`` —
      every key in ``ideal.arg_match`` is present in ``actual.args``
      with an equal value. ACEBench's "degree of match" names the
      load-bearing arguments the ideal process constrains; the actual
      call may carry additional args (subset, not equality).

    The subset reading is the faithful one: the rubric's
    ``ExpectedCall.arg_match`` is the "ideal process entry" (Alg-2
    schema), not a full argument spec — it constrains only the
    arguments the rubric cares about.
    """
    if actual.tool != ideal.tool_name:
        return False
    for key, expected_val in ideal.arg_match.items():
        if key not in actual.args:
            return False
        if actual.args[key] != expected_val:
            return False
    return True


__all__ = [
    "N_VOTES",
    "THRESHOLD",
    "HALLUCINATION_DETECTION",
    "CONSISTENCY_VALIDATION",
    "TOOL_RESPONSE_CHECK",
    "SUB_QUERIES",
    "rejection_sample",
    "process_accuracy",
    "target_matches",
]
