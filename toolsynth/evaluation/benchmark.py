"""The end-to-end benchmark driver: dataset -> per-category accuracy -> Overall.

Realizes the composition §3.2 describes but that no single module owned: the
three graders (§2 / Alg-1, Alg-2, Alg-3/4) each grade ONE instance, and
:func:`overall_accuracy` (Alg-5) consumes three scalars — nothing joined the
two ends. This module is that join:

    instances + model outputs
        ─▶ grade_normal_instances   (Alg-1) ─▶ aggregate_normal  ─▶ Acc_Normal
        ─▶ grade_special_instances  (Alg-2) ─▶ aggregate_special ─▶ Acc_Special
        ─▶ summarize_agent_results  (Alg-3/4) ─▶ acc_agent_from_ea ─▶ Acc_Agent
        ─▶ benchmark_report ─▶ overall_accuracy (Alg-5) ─▶ All Acc

:func:`benchmark_report` reproduces the full Table 2 row for one model: the five
Normal subcolumns, the Normal Summary, Special, Agent, and Overall — plus the
Table 3 (Special subcategory) and Table 4 (Agent PA/EA per scenario type)
breakdowns.

Purity. The grading + aggregation half is stdlib-only and does NO I/O, so a
saved run can be scored fully offline.

[UNRESOLVED — Appendix D.1 / D.2, Figures 23, 24, 27] — the paper's evaluation
inference prompts are rendered as IMAGES and are not machine-readable, exactly
like the Figure 28 assistant prompt. They are therefore accepted as a caller
supplied ``prompt_template`` (the same convention the agent dialogue runner uses
for ``scenario_prompt``) rather than guessed at. §4.3 / Appendix D.4's Standard /
Condensed / Minimal variants are three different values for that same parameter;
choosing between them is the caller's, since the prompting-strategy comparison
itself (Table 6) is a RESULT, out of method scope.

Ported from ``2501.12851_ACEBench/src/eval/benchmark.py`` (aggregation / report
functions, docstrings and provenance tags unchanged) and
``2501.12851_ACEBench/src/overall.py`` (the Alg-5 √-weighted Overall Accuracy
formula, in the second half of this module). The source's two networked
inference helpers (``run_normal_inference`` / ``run_special_inference`` and
their lazy ``src.llm`` import) are deliberately NOT ported: this module must
stay pure + stdlib-only with no legacy imports; callers collect model outputs
through the unified ``toolsynth.llm`` client layer themselves and feed the raw
strings into :func:`grade_normal_instances` / :func:`grade_special_instances`.
The pure :func:`render_inference_prompt` they shared IS ported.
"""

from __future__ import annotations

import json
import math
from typing import Any, Iterable, Sequence

from toolsynth.evaluation.ea_pa import evaluate_agent
from toolsynth.evaluation.graders import (
    aggregate_normal,
    aggregate_special,
    evaluate_normal,
    evaluate_special,
)

#: The two Agent scenario types (§A.1 lines 316-318) — the two Table 4 column
#: pairs. ``multi_step``: the user participates in a single interaction;
#: ``multi_turn``: the user engages repeatedly.
AGENT_SCENARIO_TYPES: tuple[str, ...] = ("multi_turn", "multi_step")


# ----------------------------------------------------------------------------
# Grading (Alg-1 / Alg-2) — pure, offline
# ----------------------------------------------------------------------------
def grade_normal_instances(
    instances: Sequence[dict[str, Any]],
    model_outputs: Sequence[str],
) -> list[dict[str, Any]]:
    """Grade a Normal dataset with Alg-1, one result per instance.

    Each instance carries the reference shape the data constructor emits:
    ``reference["ground_truth"]`` is the candidate answer pool (§3.2.1 line
    101) and ``reference["multi_turn"]`` selects ordered-sequence vs set
    equality (§A.1 lines 292-294). The returned dicts carry the
    ``subcategory`` tag :func:`aggregate_normal` reports per Table-2 subcolumn.

    ``model_outputs[i]`` is the raw text the model under test emitted for
    ``instances[i]``; the two sequences must be the same length.
    """
    if len(instances) != len(model_outputs):
        raise ValueError(
            f"instances ({len(instances)}) and model_outputs "
            f"({len(model_outputs)}) must be the same length")
    results: list[dict[str, Any]] = []
    for instance, output in zip(instances, model_outputs):
        reference = instance.get("reference") or {}
        result = evaluate_normal(
            output,
            reference.get("ground_truth") or [],
            multi_turn=bool(reference.get("multi_turn")),
        )
        result["subcategory"] = reference.get("subcategory")
        result["language"] = reference.get("language")
        results.append(result)
    return results


def grade_special_instances(
    instances: Sequence[dict[str, Any]],
    model_outputs: Sequence[str],
) -> list[dict[str, Any]]:
    """Grade a Special dataset with Alg-2, one result per instance.

    Each instance carries ``reference = {"defect_type", "expected"}`` from
    the construction side. The ``defect_type`` is tagged onto the result so
    :func:`aggregate_special` reports the Table-3 columns (Incomplete /
    Error / Irrelevant).
    """
    if len(instances) != len(model_outputs):
        raise ValueError(
            f"instances ({len(instances)}) and model_outputs "
            f"({len(model_outputs)}) must be the same length")
    results: list[dict[str, Any]] = []
    for instance, output in zip(instances, model_outputs):
        reference = instance.get("reference") or {}
        result = evaluate_special(output, reference)
        result["defect_type"] = reference.get("defect_type")
        result["language"] = reference.get("language")
        results.append(result)
    return results


def grade_agent_dialogues(
    tasks: Sequence[dict[str, Any]],
    dialogue_results: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Grade Agent dialogues with Alg-3 + Alg-4, one result per task.

    ``tasks[i]`` is a scenario ``build_task`` payload (``ideal_process``,
    ``target``, ``scenario_type``); ``dialogue_results[i]`` is the
    corresponding dialogue-runner return value. Results are tagged with
    ``scenario_type`` so :func:`summarize_agent_results` can split the two
    Table-4 column pairs.

    Grading is fully offline — saved dialogues can be re-scored with no client.
    """
    if len(tasks) != len(dialogue_results):
        raise ValueError(
            f"tasks ({len(tasks)}) and dialogue_results "
            f"({len(dialogue_results)}) must be the same length")
    results: list[dict[str, Any]] = []
    for task, dialogue in zip(tasks, dialogue_results):
        grade = evaluate_agent(
            dialogue, task.get("ideal_process") or [], task.get("target") or {})
        grade["scenario_type"] = task.get("scenario_type")
        grade["scenario"] = task.get("scenario")
        results.append(grade)
    return results


# ----------------------------------------------------------------------------
# Aggregation (Alg-3/4 columns + Alg-5)
# ----------------------------------------------------------------------------
def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def summarize_agent_results(
    agent_results: Iterable[dict[str, Any]],
) -> dict[str, Any]:
    """Reduce per-dialogue Agent grades to the Table 4 columns + ``Acc_Agent``.

    Splits on ``scenario_type`` (§A.1 lines 316-318) and averages End-to-End
    Accuracy (Alg-4) and Process Accuracy (Alg-3) within each half, giving the
    four Table 4 cells. ``Acc_Agent`` is then
    :func:`acc_agent_from_ea` over the two EA columns — PA is REPORTED ONLY
    and is not an Overall input (Finding 1, verified against all six Table 4
    models).

    A scenario type with no instances yields ``None`` for its columns, and
    ``acc_agent_from_ea`` falls back to the populated half. A result carrying a
    ``scenario_type`` outside :data:`AGENT_SCENARIO_TYPES` raises — silently
    bucketing it would let ``n_agent`` count instances that no EA column
    reflects, skewing the Alg-5 weight.
    """
    results = list(agent_results)
    by_type: dict[str, list[dict[str, Any]]] = {
        name: [] for name in AGENT_SCENARIO_TYPES}
    for result in results:
        scenario_type = result.get("scenario_type")
        if scenario_type not in by_type:
            raise ValueError(
                f"agent result has scenario_type {scenario_type!r}; expected "
                f"one of {AGENT_SCENARIO_TYPES}")
        by_type[scenario_type].append(result)
    columns: dict[str, Any] = {}
    for name in AGENT_SCENARIO_TYPES:
        bucket = by_type.get(name) or []
        columns[name] = {
            "n": len(bucket),
            "EA": _mean([float(r.get("end_to_end_acc", 0)) for r in bucket]),
            "PA": _mean([float(r.get("process_acc", 0.0)) for r in bucket]),
        }
    acc_agent = acc_agent_from_ea(
        columns["multi_turn"]["EA"], columns["multi_step"]["EA"])
    return {
        "Acc_Agent": acc_agent,
        "per_scenario_type": columns,
        "n_agent": len(results),
    }


def benchmark_report(
    normal_results: Sequence[dict[str, Any]],
    special_results: Sequence[dict[str, Any]],
    agent_results: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Compose one model's full ACEBench score sheet (the Table 2 row).

    MICRO-aggregates Normal (Alg-1) and Special (Alg-2) — count-weighted
    ``#correct / #instances``, Finding 3 — reduces the Agent grades to the two
    EA columns, and feeds the three category accuracies plus their sample sizes
    into the Appendix E √-weighted formula (Alg-5).

    Returns
    -------
    dict
        ``{"Acc_Normal", "Acc_Special", "Acc_Agent", "Overall",
        "n_normal", "n_special", "n_agent",
        "normal_per_subcategory", "special_per_subcategory",
        "agent_per_scenario_type"}``. Accuracies are in ``[0, 1]``; multiply by
        100 for the paper's percentage tables.
    """
    normal = aggregate_normal(list(normal_results))
    special = aggregate_special(list(special_results))
    agent = summarize_agent_results(agent_results)

    n_normal = len(normal_results)
    n_special = len(special_results)
    n_agent = agent["n_agent"]
    return {
        "Acc_Normal": normal["Acc_Normal"],
        "Acc_Special": special["Acc_Special"],
        "Acc_Agent": agent["Acc_Agent"],
        "Overall": overall_accuracy(
            acc_normal=normal["Acc_Normal"],
            acc_special=special["Acc_Special"],
            acc_agent=agent["Acc_Agent"],
            n_normal=n_normal,
            n_special=n_special,
            n_agent=n_agent,
        ),
        "n_normal": n_normal,
        "n_special": n_special,
        "n_agent": n_agent,
        "normal_per_subcategory": normal["per_subcategory"],
        "special_per_subcategory": special["per_subcategory"],
        "agent_per_scenario_type": agent["per_scenario_type"],
    }


# ----------------------------------------------------------------------------
# Inference prompt rendering (pure; the networked half is NOT ported — see
# the module docstring) — Appendix D.1 / D.2 prompts
# ----------------------------------------------------------------------------
def render_inference_prompt(
    instance: dict[str, Any], prompt_template: str,
) -> str:
    """Render a caller-supplied evaluation prompt for ``instance``.

    ``prompt_template`` is a :meth:`str.format` template over the slots
    ``{question}``, ``{candidate_apis}`` (the candidate pool as indented JSON),
    and ``{profile}`` (the Preference user-profile block, §A.1 line 298 /
    Figure 24; empty string when the instance carries none). Unknown slots in
    the template raise :class:`KeyError`, which is the intended signal that
    the template and the instance shape disagree.

    [UNRESOLVED — Appendix D.1 / D.2] — Figures 23, 24 and 27 are images; the
    template is the caller's transcription (see the module docstring).
    """
    profile = instance.get("profile")
    return prompt_template.format(
        question=instance.get("question", ""),
        candidate_apis=json.dumps(
            instance.get("candidate_apis") or [], ensure_ascii=False, indent=2),
        profile=(json.dumps(profile, ensure_ascii=False, indent=2)
                 if profile else ""),
    )


# ============================================================================
# Overall Accuracy — ported verbatim from ``2501.12851_ACEBench/src/overall.py``
# ============================================================================
# Original module docstring (verbatim):
#
# """Overall Accuracy: the square-root-weighted sum across the three categories.
#
# Realizes §2 / Alg-5. The formula is transcribed VERBATIM from Appendix E
# (lines 469-485):
#
#     All Acc = A * Acc_Normal + B * Acc_Special + C * Acc_Agent
#
# where
#
#     denom = sqrt(n_Normal) + sqrt(n_Special) + sqrt(n_Agent)
#     A     = sqrt(n_Normal)  / denom
#     B     = sqrt(n_Special) / denom
#     C     = sqrt(n_Agent)   / denom
#
# (§3.2.4 line 117: "weights are determined by the square roots of their
# respective sample sizes"; Appendix E lines 473-487).
#
# ``Acc_Agent`` is resolved by the Table 2 + Table 4 cross-check (Finding 1):
# ``Acc_Agent = (EA_multi_turn + EA_multi_step) / 2`` — i.e. the mean of the
# Multi-Turn EA and Multi-Step EA columns. Process Accuracy (§3.2.3 line 113)
# is reported per scenario but is NOT an input to Overall Accuracy.
# """


def acc_agent_from_ea(ea_multi_turn: float, ea_multi_step: float) -> float:
    """Derive ``Acc_Agent`` from the two End-to-End-Accuracy columns.

    Per Finding 1 (Table 2 "Agent" column == mean of the Multi-Turn EA and
    Multi-Step EA columns in Table 4, verified for all six models reported
    there): ``Acc_Agent = (ea_multi_turn + ea_multi_step) / 2``. Process
    Accuracy is NOT a parameter.

    If exactly one scenario type has samples (the other EA passed as a
    sentinel such as ``None`` or ``NaN``), fall back to the available
    scenario's EA alone — a documented choice; the paper's Table 4 always
    reports both columns.
    """
    has_mt = ea_multi_turn is not None and not _is_nan(ea_multi_turn)
    has_ms = ea_multi_step is not None and not _is_nan(ea_multi_step)
    if has_mt and has_ms:
        return (ea_multi_turn + ea_multi_step) / 2.0
    if has_mt:
        return float(ea_multi_turn)
    if has_ms:
        return float(ea_multi_step)
    return 0.0


def _is_nan(value: float) -> bool:
    return isinstance(value, float) and math.isnan(value)


def overall_accuracy(
    acc_normal: float,
    acc_special: float,
    acc_agent: float,
    n_normal: int,
    n_special: int,
    n_agent: int,
) -> float:
    """Compute Overall Accuracy (Appendix E formula, verbatim).

    Parameters
    ----------
    acc_normal, acc_special, acc_agent:
        The three category accuracies in ``[0, 1]``. ``acc_normal`` and
        ``acc_special`` arrive MICRO-aggregated from Alg-1 / Alg-2 (Finding
        3); ``acc_agent`` arrives from :func:`acc_agent_from_ea` (Finding 1).
    n_normal, n_special, n_agent:
        The three category sample sizes (Appendix E line 487), each ``>= 0``.

    Returns
    -------
    float
        ``All Acc``. If all three sample sizes are 0 the denominator is 0 and
        ``0.0`` is returned (empty-dataset guard; the paper does not address
        this case). If exactly one category has samples its weight becomes 1
        and ``All Acc`` equals that category's accuracy.

    Design seam (preserved from the source): ``overall_accuracy`` operates on
    SCALARS ONLY — the three category accuracies plus the three counts. It
    never sees per-instance results; the micro-aggregation that produces its
    inputs lives in :func:`toolsynth.evaluation.graders.aggregate_normal` /
    ``aggregate_special`` and :func:`summarize_agent_results`.
    """
    denom = (math.sqrt(n_normal) + math.sqrt(n_special)
             + math.sqrt(n_agent))
    if denom == 0:
        return 0.0
    a = math.sqrt(n_normal) / denom
    b = math.sqrt(n_special) / denom
    c = math.sqrt(n_agent) / denom
    return a * acc_normal + b * acc_special + c * acc_agent
