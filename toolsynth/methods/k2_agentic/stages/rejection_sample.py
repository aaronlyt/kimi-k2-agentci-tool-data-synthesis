"""Alg-13 — rejection_sample (the acceptance test A of rejection sampling).

Ported from ``k2-agentic/src/k2_agentic/stage4/rejection_sample.py`` with
three RETIRES onto core:

* the 873-line local rule layer RETIRES onto
  :class:`toolsynth.verification.rules.RuleLayer` through
  :mod:`.rule_bridge` (the neutral-sample bridge; the repo index is
  attached so core R2 runs the REAL required/pattern executability
  checks — see the bridge docstring for the deliberate strictening);
* the ≥4/8 vote loop RETIRES onto
  :func:`toolsynth.verification.judges.n_judge_votes` (one primitive for
  the three historical votes; k2's acceptance is
  ``threshold=n_votes // 2``, i.e. >= 4 of 8);
* the EA / PA scorers RETIRE onto
  :func:`toolsynth.evaluation.ea_pa.end_to_end_accuracy` /
  :func:`toolsynth.evaluation.ea_pa.process_accuracy` — the latter with
  ``MatchingStrategy.IN_ORDER_SUBSET``, the strategy ported FROM this
  method's historical ``process_accuracy`` / ``_calls_match`` (monotonic
  in-order scan, ideal-args-subset per-row match). Known normalizations
  the unified port documents: ``deep_eq`` instead of ``==`` on argument
  values, and the EA row lookup feeding
  ``end_to_end_accuracy(final_instance, target)`` one row at a time
  (each row is a 0/1; the historical ``all(target_matches(...))`` AND is
  preserved by AND-ing the rows).

**Three layers, AND-ed** (reconstruction-doc §4 lines 387–401, verbatim
structure): rule layer (early-false) → model layer (three ToolACE-DLV
decomposed sub-queries, each a ToolEval ≥4/8 vote, all three must pass)
→ state/process layer (ACEBench EA exact-match on every ``TargetState`` +
PA ``n/m`` >= ``tau_process_accuracy``).
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

from toolsynth.evaluation.ea_pa import (
    MatchingStrategy,
    end_to_end_accuracy,
)
from toolsynth.evaluation.ea_pa import process_accuracy as _core_process_accuracy
from toolsynth.evaluation.parsing import Call
from toolsynth.schemas.rubric import ExpectedCall, TargetState
from toolsynth.schemas.state import State
from toolsynth.schemas.trajectory import Trajectory
from toolsynth.schemas.tool_spec import ToolSpec
from toolsynth.verification.judges import n_judge_votes

from .rule_bridge import rule_layer as _bridge_rule_layer

#: The judge protocol object (duck-typed): ``sub_query(traj, query) -> bool``.
AnyJudge = Any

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
# detection, consistency validation, tool-response check.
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
# ACEBench §3.2.3 reports PA as a raw n/m ratio without a pass/fail cut]``.
# Required parameter on :func:`rejection_sample`; no invented default.


# =====================================================================
# Alg-13 — rejection_sample
# =====================================================================


def rejection_sample_with_reason(
    traj: Trajectory,
    judge: AnyJudge,
    *,
    tau_process_accuracy: float,
    n_votes: int = N_VOTES,
    threshold: int = THRESHOLD,
    repo_indexed: Optional[Mapping[str, ToolSpec]] = None,
) -> "tuple[bool, dict]":
    """:func:`rejection_sample` plus the accepting/rejecting layer, for the
    ``debug/rejections.jsonl`` observability stream (Alg-13 has three
    reject points; a rejected rollout record otherwise says nothing about
    which one fired)."""
    # (a) RULE LAYER — early False (reconstruction §4 line 389).
    if not _bridge_rule_layer(traj, repo_indexed):
        return False, {"layer": "rule", "detail": "DLV rule layer failed (R1-R4 via rule_bridge)"}
    # (b) MODEL LAYER — decomposed sub-queries, each a ≥threshold/n_votes
    # majority (reconstruction §4 lines 391–396).
    if not _model_layer(traj, judge, n_votes=n_votes, threshold=threshold):
        return False, {
            "layer": "model",
            "detail": f"a sub-query failed its {threshold}/{n_votes} vote majority",
        }
    # (c) STATE / PROCESS — ACEBench EA + PA (reconstruction §4 lines
    # 397–399).
    success_criteria = traj.task.rubric.success_criteria
    for i, target in enumerate(success_criteria):
        if not target_matches(traj.final_state, target):
            return False, {
                "layer": "ea",
                "detail": f"success_criteria[{i}] not matched by the final state",
            }
    expected_tool_use = traj.task.rubric.expected_tool_use
    if not expected_tool_use:
        # No process constraint — PA gate vacuously passes (plan §2 line 601).
        return True, {"layer": None, "detail": "accepted (no process constraint)"}
    pa = process_accuracy(traj, expected_tool_use)
    if pa >= tau_process_accuracy:
        return True, {"layer": None, "detail": f"accepted (PA={pa:.3f} >= tau)"}
    return False, {
        "layer": "pa",
        "detail": f"PA={pa:.3f} < tau={tau_process_accuracy}",
    }


def rejection_sample(
    traj: Trajectory,
    judge: AnyJudge,
    *,
    tau_process_accuracy: float,
    n_votes: int = N_VOTES,
    threshold: int = THRESHOLD,
    repo_indexed: Optional[Mapping[str, ToolSpec]] = None,
) -> bool:
    """Return True iff ``traj`` passes the acceptance test A (Alg-13).

    The reconstruction-doc §4 lines 387–401 procedure, verbatim shape:

    1. **Rule layer** (ToolACE DLV via :mod:`.rule_bridge`; the core
       ``RuleLayer`` behind it). On failure, return False immediately
       (skip the expensive model layer).
    2. **Model layer** (ToolACE DLV decomposed sub-queries, each a
       ToolEval ≥threshold/n_votes vote via
       :func:`toolsynth.verification.judges.n_judge_votes`) — for each of
       the three sub-queries in :data:`SUB_QUERIES`, ``judge.sub_query``
       casts ``n_votes`` votes; the sub-query passes iff at least
       ``threshold`` return True. All three must pass.
    3. **State / process layer** (ACEBench EA + PA, both via
       ``toolsynth.evaluation.ea_pa``) — every
       :class:`~toolsynth.schemas.rubric.TargetState` in
       ``traj.task.rubric.success_criteria`` must exact-match the
       trajectory's final state (EA = 1 iff all match); the
       ``process_accuracy`` ``n/m`` ratio (IN_ORDER_SUBSET strategy —
       this method's historical PA semantics) must be ``>=
       tau_process_accuracy``.

    Args:
        traj: the rolled-out :class:`Trajectory` to judge.
        judge: the judge object — one ``judge.sub_query(traj, q)`` call
            casts one boolean vote.
        tau_process_accuracy: the PA threshold. ``[UNRESOLVED]`` — the doc
            names PA ≥ τ but does not fix τ; required, no invented default.
        n_votes: votes per sub-query (ToolEval §A.5 "≥4"; doc-stated 8).
        threshold: majority threshold per sub-query (doc-stated 4, i.e.
            the "≥4-of-8" the doc names).
        repo_indexed: the Alg-14 ``name → ToolSpec`` map; attached to the
            rule-layer bridge so core R2 runs the full required/pattern
            checks (when ``None`` the sample carries no tool list and R2
            reports every call as not-in-list).

    Boundary conditions (plan §2 line 601):

    * Rule-layer failure ⇒ immediate reject (the expensive model layer
      is skipped).
    * ``rubric.expected_tool_use`` empty ⇒ ``process_accuracy`` is
      undefined; treated as ``pass_process = True`` (the task had no
      process constraint).
    * The judge's per-vote result is a categorical ``{True=PASS,
      False=FAIL}``; exactly ``threshold`` of ``n_votes`` (i.e. 4 of 8)
      counts as PASS per the doc's "≥4-of-8 majority".
    """
    return rejection_sample_with_reason(
        traj,
        judge,
        tau_process_accuracy=tau_process_accuracy,
        n_votes=n_votes,
        threshold=threshold,
        repo_indexed=repo_indexed,
    )[0]


def _model_layer(
    traj: Trajectory,
    judge: AnyJudge,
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
    ≥4-of-8 vote (ancestor ToolLLM §A.5 line 344), cast through the core
    :func:`toolsynth.verification.judges.n_judge_votes` primitive. All
    three must pass.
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
        result = n_judge_votes(
            lambda q=query: judge.sub_query(traj, q),
            n_votes=n_votes,
            threshold=threshold,
        )
        if not result.passed:
            return False
    return True


# =====================================================================
# ACEBench EA / PA helpers (ancestor ACEBench §3.2.3 lines 111–113)
# =====================================================================


def target_matches(state: State, target: TargetState) -> bool:
    """Return True iff ``state`` exactly matches ``target`` (ACEBench EA row).

    One ``end_to_end_accuracy`` call per target row (the core EA scorer;
    ``deep_eq`` on values — see :mod:`toolsynth.evaluation.equality` for
    the bool/int boundary). The historical row lookup is preserved:
    ``instance_id`` selects a ``State.instances`` entry (a missing
    instance or attribute fails), ``None`` reads ``State.vars``.
    """
    if target.instance_id is not None:
        instance = state.instances.get(target.instance_id)
        if instance is None:
            return False
        final_instance = instance
    else:
        final_instance = state.vars
    return (
        end_to_end_accuracy(final_instance, {target.attribute: target.expected_value})[
            "end_to_end_acc"
        ]
        == 1
    )


def process_accuracy(traj: Trajectory, expected: Sequence[ExpectedCall]) -> float:
    """Return the ACEBench PA ``n/m`` ratio for ``traj`` (Alg-13 helper).

    Delegates to :func:`toolsynth.evaluation.ea_pa.process_accuracy` with
    ``MatchingStrategy.IN_ORDER_SUBSET`` — the strategy ported FROM this
    method's historical implementation (monotonic in-order scan over the
    ideal rows; per-row match = same tool name + the ideal ``arg_match``
    dict a SUBSET of the actual call's args). ``expected`` empty ⇒ the
    caller (:func:`rejection_sample`) never reaches this function (the
    vacuous-pass early return); the core scorer's ``m == 0 → 1.0`` guard
    applies if called directly.
    """
    # Sort the ideal process by ``order`` (1-indexed position) so the
    # match is in-order regardless of the rubric's storage order.
    ordered_expected = sorted(expected, key=lambda e: e.order)
    ideal: list[Call] = [
        {"name": e.tool_name, "arguments": dict(e.arg_match)} for e in ordered_expected
    ]
    actual: list[Call] = [
        {"name": c.tool, "arguments": dict(c.args)} for c in traj.tool_calls()
    ]
    return _core_process_accuracy(
        actual, ideal, strategy=MatchingStrategy.IN_ORDER_SUBSET
    )["process_acc"]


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
