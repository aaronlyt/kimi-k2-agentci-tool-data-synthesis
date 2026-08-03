"""Normal Evaluation: AST-based function-call-set grading.

Realizes §2 / Alg-1 (Normal Evaluation). The model's emitted function-call
output is parsed into a call-set and compared against the candidate answer
pool (a pool of call-sets) under the equality semantics dictated by the
Normal subcategory:

- Single-Turn (single + parallel calls, §A.1 line 292): SET equality — the
  emitted calls must match the candidate calls as an unordered multiset.
- Multi-Turn (§A.1 line 294): ORDERED-sequence equality — the emitted calls
  must match the candidate calls position-by-position.
- Single-call answers are the len-1 special case of both.

A correct grade (§3.2.1 line 101) is accuracy = 1 when the parsed call-set
matches ANY candidate in the pool; otherwise 0 with an optional error-
category diagnostic drawn from the Normal error taxonomy (§4.2 line 160:
function name / param type / param value / output format).

Category aggregation is MICRO (Finding 3): ``Acc_Normal`` is the count-
weighted ``#correct / #instances`` over all Normal instances — NOT the macro
mean of subcategory rates. Per-subcategory rates are still reported.
"""

from __future__ import annotations

from typing import Any

from src.eval.ast_utils import Call, parse_function_calls
from src.eval.equality import callset_eq, deep_eq


# Normal error-taxonomy categories (§4.2 line 160).
WRONG_FUNCTION_NAME = "wrong_function_name"
WRONG_PARAM_TYPE = "wrong_param_type"
WRONG_PARAM_VALUE = "wrong_param_value"
WRONG_OUTPUT_FORMAT = "wrong_output_format"


def _classify_mismatch(
    parsed: list[Call], ground_truth: list[list[Call]]
) -> str:
    """Classify a zero-accuracy grade into the Normal error taxonomy.

    Picks the best-matching candidate (most names in common with the emitted
    calls) and applies the §4.2 line 160 / Figure 6 priority:
    function-name → param-type → param-value → output-format.
    """
    emitted_names = {c["name"] for c in parsed}
    best_cand: list[Call] | None = None
    best_overlap = -1
    for cand in ground_truth:
        cand_names = {c["name"] for c in cand}
        overlap = len(emitted_names & cand_names)
        if overlap > best_overlap:
            best_overlap = overlap
            best_cand = cand
    if best_cand is None or best_overlap == 0:
        return WRONG_FUNCTION_NAME

    # Name overlap exists: compare arguments name-by-name against the
    # best candidate's matching calls.
    emitted_by_name: dict[str, list[dict]] = {}
    for c in parsed:
        emitted_by_name.setdefault(c["name"], []).append(c["arguments"])
    cand_by_name: dict[str, list[dict]] = {}
    for c in best_cand:
        cand_by_name.setdefault(c["name"], []).append(c["arguments"])

    type_mismatch = False
    value_mismatch = False
    for name in emitted_by_name:
        if name not in cand_by_name:
            continue
        # Emitting a different NUMBER of calls to the same function than the
        # candidate expects is itself a value-level divergence. ``zip`` stops at
        # the shorter list, so without this the surplus calls are dropped and a
        # pure count mismatch falls through to ``wrong_output_format``.
        if len(emitted_by_name[name]) != len(cand_by_name[name]):
            value_mismatch = True
        for em_args, cand_args in zip(emitted_by_name[name],
                                      cand_by_name[name]):
            for key in set(em_args) & set(cand_args):
                ev, cv = em_args[key], cand_args[key]
                if type(ev) is not type(cv):
                    type_mismatch = True
                elif not deep_eq(ev, cv):
                    value_mismatch = True
            extra_missing = (set(em_args) ^ set(cand_args))
            if extra_missing:
                value_mismatch = True
    if type_mismatch:
        return WRONG_PARAM_TYPE
    if value_mismatch:
        return WRONG_PARAM_VALUE
    return WRONG_OUTPUT_FORMAT


def evaluate_normal(
    model_output: str,
    ground_truth: list[list[Call]],
    *,
    multi_turn: bool = False,
) -> dict:
    """Grade a Normal instance (§2 / Alg-1).

    Parameters
    ----------
    model_output:
        Raw text the model-under-test emitted.
    ground_truth:
        The candidate answer pool. Each entry is a candidate call-set, i.e. a
        ``list[Call]``. Pool length ≥ 1 (§3.2.1 line 101). A single-call
        candidate is a len-1 list.
    multi_turn:
        Selects the equality semantics. ``True`` → ordered-sequence equality
        (Multi-Turn, §A.1 line 294). ``False`` (default) → set-equality
        (Single-Turn single + parallel, §A.1 line 292). The strictest
        faithful reading of the paper leaves the turn-structure flag as a
        caller-supplied selector (plan.md [UNRESOLVED — §A.1 line 292]).

    Returns
    -------
    dict
        ``{"accuracy": 0|1, "parsed": list[Call]|None,
        "error_category": str|None}``. ``error_category`` is set only when
        ``accuracy == 0``.
    """
    if not ground_truth:
        raise ValueError("ground_truth candidate pool must be non-empty")

    parsed = parse_function_calls(model_output)
    if parsed is None:
        # Unparseable / empty → output-format error (§4.2 line 160).
        return {"accuracy": 0, "parsed": None,
                "error_category": WRONG_OUTPUT_FORMAT}

    for cand in ground_truth:
        if callset_eq(parsed, cand, ordered=multi_turn):
            return {"accuracy": 1, "parsed": parsed, "error_category": None}

    return {"accuracy": 0, "parsed": parsed,
            "error_category": _classify_mismatch(parsed, ground_truth)}


def aggregate_normal(instance_results: list[dict]) -> dict:
    """MICRO-aggregate per-INSTANCE Normal results (Finding 3).

    Each entry of ``instance_results`` is a dict carrying at least
    ``accuracy`` (0|1) and, optionally, ``subcategory`` (one of ``Atom``,
    ``Single-Turn``, ``Multi-Turn``, ``Similar API``, ``Preference`` per
    §A.1 lines 288-300).

    Returns ``{"Acc_Normal": float, "per_subcategory": {<subcat>: rate}}``
    where ``Acc_Normal`` is the count-weighted micro mean (#correct /
    #instances) — the figure that feeds Overall (Alg-5) — and
    ``per_subcategory`` holds the macro rate within each reported subcategory
    (the Table 2 Normal subcolumns).
    """
    n_total = len(instance_results)
    if n_total == 0:
        return {"Acc_Normal": 0.0, "per_subcategory": {}}

    n_correct = sum(1 for r in instance_results if r.get("accuracy") == 1)
    per_sub: dict[str, list[int]] = {}
    for r in instance_results:
        sub = r.get("subcategory")
        if sub is None:
            continue
        per_sub.setdefault(sub, [0, 0])  # [correct, total]
        per_sub[sub][1] += 1
        if r.get("accuracy") == 1:
            per_sub[sub][0] += 1
    per_subcategory = {sub: correct / total if total else 0.0
                       for sub, (correct, total) in per_sub.items()}
    return {"Acc_Normal": n_correct / n_total,
            "per_subcategory": per_subcategory}
