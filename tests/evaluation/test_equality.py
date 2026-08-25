"""tests/evaluation/test_equality.py — strict-equality primitives.

Ported from ``2501.12851_ACEBench/tests/test_other_modules.py`` (test_1).
"""

from __future__ import annotations

from toolsynth.evaluation.equality import (
    callset_eq,
    calls_equal,
    deep_eq,
    freeze,
)
from toolsynth.evaluation.graders import evaluate_normal


def test_equality_bool_int_float_boundaries() -> None:
    one = [{"name": "f", "arguments": {"x": 1}}]
    tru = [{"name": "f", "arguments": {"x": True}}]
    flt = [{"name": "f", "arguments": {"x": 1.0}}]

    # A1 regression: bool/int/float distinct in BOTH paths.
    assert callset_eq(one, tru, ordered=False) is False
    assert callset_eq(one, flt, ordered=False) is False
    assert callset_eq(one, one, ordered=False) is True
    assert callset_eq(one, tru, ordered=True) is False

    # freeze type-tags scalars so True / 1 / 1.0 do not collide.
    assert freeze(True) != freeze(1) != freeze(1.0)
    assert freeze(True) == freeze(True)

    # nested deep_eq.
    assert deep_eq({"a": [1, 2]}, {"a": [1, 2]}) is True
    assert deep_eq({"a": [1, 2]}, {"a": [1, 2.0]}) is False  # int vs float
    assert deep_eq({"a": 1}, {"a": True}) is False           # int vs bool

    # multiset is order-insensitive; ordered is not.
    a, b = [{"name": "f", "arguments": {"x": 1}}], \
        [{"name": "g", "arguments": {"y": 2}}]
    assert callset_eq(a + b, b + a, ordered=False) is True
    assert callset_eq(a + b, b + a, ordered=True) is False

    # agent calls_equal (B1 unification) is now strict on bool/int.
    assert calls_equal({"name": "f", "arguments": {"x": 1}},
                       {"name": "f", "arguments": {"x": 1}}) is True
    assert calls_equal({"name": "f", "arguments": {"x": 1}},
                       {"name": "f", "arguments": {"x": True}}) is False

    # evaluate_normal end-to-end: 1-vs-True was accuracy=1 (the bug), now 0.
    assert evaluate_normal('f|{"x": 1}', [[{"name": "f",
                                            "arguments": {"x": True}}]]
                          )["accuracy"] == 0
    assert evaluate_normal('f|{"x": 1}', [[{"name": "f",
                                            "arguments": {"x": 1}}]]
                          )["accuracy"] == 1
