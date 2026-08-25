"""toolsynth.evaluation — the canonical ACEBench evaluation layer.

Pure, stdlib-only ports of the ACEBench grading stack
(``2501.12851_ACEBench/src/eval/*`` + ``src/overall.py``), unified for all
five method implementations:

* :mod:`toolsynth.evaluation.parsing` — the 4-format function-call parsing
  spine (``Call`` / ``parse_function_calls``).
* :mod:`toolsynth.evaluation.equality` — strict, type-sensitive equality
  (``deep_eq`` / ``callset_eq`` / ``freeze`` / ``call_key``).
* :mod:`toolsynth.evaluation.ea_pa` — Agent End-to-End + Process Accuracy
  (Alg-4 / Alg-3) with the :class:`MatchingStrategy` dispatch (ACEBench LCS
  semantics — the default — and k2-agentic's in-order subset semantics).
* :mod:`toolsynth.evaluation.graders` — Normal (Alg-1) and Special (Alg-2)
  graders + their MICRO aggregations and error taxonomies.
* :mod:`toolsynth.evaluation.benchmark` — the dataset -> Table 2 driver
  (``benchmark_report``) and the Alg-5 √-weighted ``overall_accuracy``.
"""

from __future__ import annotations

from toolsynth.evaluation.benchmark import (
    AGENT_SCENARIO_TYPES,
    acc_agent_from_ea,
    benchmark_report,
    grade_agent_dialogues,
    grade_normal_instances,
    grade_special_instances,
    overall_accuracy,
    render_inference_prompt,
    summarize_agent_results,
)
from toolsynth.evaluation.ea_pa import (
    MatchingStrategy,
    end_to_end_accuracy,
    evaluate_agent,
    process_accuracy,
)
from toolsynth.evaluation.equality import (
    call_key,
    callset_eq,
    calls_equal,
    deep_eq,
    freeze,
    single_eq,
)
from toolsynth.evaluation.graders import (
    ERROR,
    ERROR_CORRECTION,
    ERROR_DETECTION,
    INCOMPLETE,
    IRRELEVANT,
    WRONG_FUNCTION_NAME,
    WRONG_OUTPUT_FORMAT,
    WRONG_PARAM_TYPE,
    WRONG_PARAM_VALUE,
    aggregate_normal,
    aggregate_special,
    evaluate_normal,
    evaluate_special,
)
from toolsynth.evaluation.parsing import (
    Call,
    normalize_args,
    parse_function_call,
    parse_function_calls,
)

__all__ = [
    "AGENT_SCENARIO_TYPES",
    "Call",
    "ERROR",
    "ERROR_CORRECTION",
    "ERROR_DETECTION",
    "INCOMPLETE",
    "IRRELEVANT",
    "MatchingStrategy",
    "WRONG_FUNCTION_NAME",
    "WRONG_OUTPUT_FORMAT",
    "WRONG_PARAM_TYPE",
    "WRONG_PARAM_VALUE",
    "acc_agent_from_ea",
    "aggregate_normal",
    "aggregate_special",
    "benchmark_report",
    "call_key",
    "calls_equal",
    "callset_eq",
    "deep_eq",
    "end_to_end_accuracy",
    "evaluate_agent",
    "evaluate_normal",
    "evaluate_special",
    "freeze",
    "grade_agent_dialogues",
    "grade_normal_instances",
    "grade_special_instances",
    "normalize_args",
    "overall_accuracy",
    "parse_function_call",
    "parse_function_calls",
    "process_accuracy",
    "render_inference_prompt",
    "single_eq",
    "summarize_agent_results",
]
