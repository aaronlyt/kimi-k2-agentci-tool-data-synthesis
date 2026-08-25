"""Shared strict-equality primitives for the graders (Alg-1 / Alg-2 / Alg-3 / Alg-4).

The three graders (Normal / Special / Agent — historically ``src.eval.normal``,
``src.eval.special``, ``src.eval.agent``) previously each carried a private copy
of ``_deep_eq`` and (Normal vs Agent) two *different* call-equality
canonicalizations. This module is the single source of truth for the package's
strict, type-sensitive equality, so a fix lands once and propagates everywhere.

Strictness contract (§3.2.1 / §3.2.3 line 111 "match exactly"; Figures 23-24 in
``plan.md``): ``True`` and ``1`` are DISTINCT (bool vs int); ``1`` and ``1.0`` are
DISTINCT (int vs float); nested dict/list compare key/element-wise. This is
stricter than Python's ``==`` (which treats ``True == 1`` and ``1 == 1.0`` as
equal) and is the predicate every grader's docstring already promised.

[UNRESOLVED — §3.2.1 / Appendix D.1 Figures 23-24] — the paper's exact param-
comparison rule is not fixed; strict structural equality (no numeric coercion,
bool distinct from int) is the literal reading of "match exactly".

Bug fixed here (the multiset path): the prior ``_freeze`` returned raw scalars, so
the multiset ``Counter(call_key(...))`` collapsed ``True`` / ``1`` / ``1.0``
(identical hashes) — Single-Turn graded them equal while Multi-Turn (via
``deep_eq``) graded them distinct. :func:`freeze` now type-tags scalars, so the
ordered and unordered paths agree.

Ported verbatim from ``2501.12851_ACEBench/src/eval/equality.py`` into the
unified ``toolsynth.evaluation`` layer (docstrings and provenance tags
unchanged; only the ``Call`` import moved to :mod:`toolsynth.evaluation.parsing`).
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from toolsynth.evaluation.parsing import Call


def deep_eq(a: Any, b: Any) -> bool:
    """Deep, type-sensitive equality (bool distinct from int; int from float)."""
    if isinstance(a, bool) or isinstance(b, bool):
        # bool is a subclass of int; require both bool and equal.
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a.keys()) != set(b.keys()):
            return False
        return all(deep_eq(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(deep_eq(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) or isinstance(b, dict):
        return False
    if isinstance(a, list) or isinstance(b, list):
        return False
    return type(a) is type(b) and a == b


def freeze(value: Any) -> Any:
    """Render ``value`` as a hashable, order-canonical, **type-tagged** structure.

    Dicts become a sorted tuple of ``(key, frozen_value)`` pairs; lists become a
    tagged tuple of frozen elements; scalars become ``(type_tag, value)`` so that
    ``True`` / ``1`` / ``1.0`` produce distinct hashable keys (matching
    :func:`deep_eq`'s contract). This is the canonical form :func:`call_key` hashes
    for multiset (:func:`callset_eq` unordered) comparison.
    """
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, dict):
        return ("__dict__", tuple(sorted(
            (key, freeze(val)) for key, val in value.items()
        )))
    if isinstance(value, list):
        return ("__list__", tuple(freeze(item) for item in value))
    # JSON scalars (int / float / str / None) — tag by type so int 1, float 1.0
    # are distinct (bool already handled above).
    return (type(value).__name__, value)


def call_key(call: Call) -> tuple[Any, ...]:
    """A hashable canonical key for a :class:`Call` for multiset comparison.

    ``(name, freeze(arguments))``. Order-canonical (``freeze`` sorts dict keys) so
    two calls with the same name + same arguments in different key order share a
    key; type-tagged so ``True``/``1``/``1.0`` do not collide.
    """
    return (call["name"], freeze(call.get("arguments") or {}))


def single_eq(a: Call, b: Call) -> bool:
    """Strict equality of two calls: same name AND deep-equal arguments."""
    return a.get("name") == b.get("name") and deep_eq(
        a.get("arguments") or {}, b.get("arguments") or {})


def calls_equal(a: Call, b: Call) -> bool:
    """Alias of :func:`single_eq` — the canonical call-equality predicate.

    Provided under the name the Agent grader (Alg-3 LCS) uses, so call sites read
    naturally; identical to :func:`single_eq`.
    """
    return single_eq(a, b)


def callset_eq(
    emitted: list[Call], cand: list[Call], *, ordered: bool,
) -> bool:
    """Equality of two call-sets under the Alg-1 semantics.

    ``ordered=True``  → Multi-Turn (§A.1 line 294): position-by-position via
    :func:`single_eq`.
    ``ordered=False`` → Single-Turn single/parallel (§A.1 line 292): multiset via
    :func:`call_key`. Both paths share :func:`deep_eq` / :func:`freeze`, so they
    agree on the bool/int/float boundary.
    """
    if len(emitted) != len(cand):
        return False
    if ordered:
        return all(single_eq(emitted[i], cand[i]) for i in range(len(emitted)))
    return (Counter(call_key(c) for c in emitted)
            == Counter(call_key(c) for c in cand))
