"""Overall Accuracy: the square-root-weighted sum across the three categories.

Realizes §2 / Alg-5. The formula is transcribed VERBATIM from Appendix E
(lines 469-485):

    All Acc = A * Acc_Normal + B * Acc_Special + C * Acc_Agent

where

    denom = sqrt(n_Normal) + sqrt(n_Special) + sqrt(n_Agent)
    A     = sqrt(n_Normal)  / denom
    B     = sqrt(n_Special) / denom
    C     = sqrt(n_Agent)   / denom

(§3.2.4 line 117: "weights are determined by the square roots of their
respective sample sizes"; Appendix E lines 473-487).

``Acc_Agent`` is resolved by the Table 2 + Table 4 cross-check (Finding 1):
``Acc_Agent = (EA_multi_turn + EA_multi_step) / 2`` — i.e. the mean of the
Multi-Turn EA and Multi-Step EA columns. Process Accuracy (§3.2.3 line 113)
is reported per scenario but is NOT an input to Overall Accuracy.
"""

from __future__ import annotations

import math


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
    """
    denom = (math.sqrt(n_normal) + math.sqrt(n_special)
             + math.sqrt(n_agent))
    if denom == 0:
        return 0.0
    a = math.sqrt(n_normal) / denom
    b = math.sqrt(n_special) / denom
    c = math.sqrt(n_agent) / denom
    return a * acc_normal + b * acc_special + c * acc_agent
