"""Sandboxed predicate / value-expression evaluator.

Infrastructure module on the Alg-11 dependency chain (and Alg-13, Alg-9).
Consumed by:

* ``stage3/world_model.py`` (Alg-11): step 1 evaluates ``ToolSpec.preconditions``
  via :func:`eval_predicate`; step 5 (``apply_effect``) evaluates each
  :class:`~k2_agentic.schemas.tool_spec.StateMutation`'s ``condition`` via
  :func:`eval_predicate` and its ``value_expr`` via :func:`eval_value_expr`.
* ``stage4/rejection_sample.py`` (Alg-13): the checkpoint gate evaluates
  each :class:`~k2_agentic.schemas.rubric.Checkpoint`'s ``predicate``.
* ``stage2/generate_tasks.py`` (Alg-9): rubric-checkpoint validation.

The evaluator is a hand-rolled AST walker with a restricted node whitelist.
There is **no** ``eval``/``exec`` of arbitrary strings — only the node kinds
needed to express state/args/obs/outcome lookups, comparisons, boolean
composition, indexing, attribute access, and arithmetic. ``__builtins__`` is
not exposed.
"""

from __future__ import annotations

import ast
import operator
from types import MappingProxyType
from typing import Any, Optional, TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - typing only
    from k2_agentic.schemas.observation import Obs
    from k2_agentic.schemas.state import State


# --- operator tables ---------------------------------------------------------

_BIN_OPS: dict[type, Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type, Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
    ast.Not: operator.not_,
    ast.Invert: operator.invert,
}

_BOOL_OPS: dict[type, Any] = {
    ast.And: all,
    ast.Or: any,
}

# ``==``, ``!=``, ``<``, ``<=``, ``>``, ``>=``, ``in``, ``not in``.
_COMPARE_OPS: dict[type, Any] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
}


class PredicateError(ValueError):
    """Raised when an expression is rejected by the sandbox (parse or eval)."""


# --- AST walker --------------------------------------------------------------

class _SandboxEvaluator(ast.NodeVisitor):
    """Walks a parsed expression under a fixed namespace.

    The exposed namespace is the read-only ``(state, args, obs, outcome)``
    quadruple plus ``state.vars`` / ``state.instances`` / ``state.clock``
    access. ``args`` is the call's argument dict; ``state`` is a
    :class:`~k2_agentic.schemas.state.State`; ``obs`` / ``outcome`` are the
    just-produced observation / outcome tag (value-expr context only).
    """

    def __init__(
        self,
        state: "State",
        args: dict[str, Any],
        obs: Optional["Obs"] = None,
        outcome: Optional[str] = None,
    ) -> None:
        # MappingProxyType makes the namespace read-only to the walker.
        self._ns = MappingProxyType(
            {
                "state": state,
                "args": args,
                "obs": obs,
                "outcome": outcome,
                # Common conveniences for predicate authors; nothing that
                # touches the filesystem, imports, or introspection.
                "len": len,
                "abs": abs,
                "min": min,
                "max": max,
                "sum": sum,
                "round": round,
                "True": True,
                "False": False,
                "None": None,
            }
        )

    # entry point
    def evaluate(self, expr: str) -> Any:
        try:
            tree = ast.parse(expr, mode="eval")
        except SyntaxError as exc:  # malformed predicate string
            raise PredicateError(f"failed to parse expression: {exc!s}") from exc
        return self.visit(tree.body)

    # --- leaf nodes ---
    def visit_Constant(self, node: ast.Constant) -> Any:
        return node.value

    def visit_Name(self, node: ast.Name) -> Any:
        # Only the exposed namespace; no ``__builtins__`` lookup.
        if node.id not in self._ns:
            raise PredicateError(f"unknown name in expression: {node.id!r}")
        return self._ns[node.id]

    def visit_Attribute(self, node: ast.Attribute) -> Any:
        value = self.visit(node.value)
        # Restrict to the documented attribute surface of each namespace
        # member. ``state`` exposes ``vars``/``instances``/``clock``; ``obs``
        # exposes the Obs fields; ``args``/``outcome`` are leaves.
        allowed = _ALLOWED_ATTRS.get(type(value).__name__, ())
        if allowed and node.attr not in allowed:
            raise PredicateError(
                f"attribute access not allowed: {node.attr!r} on {type(value).__name__}"
            )
        try:
            return getattr(value, node.attr)
        except AttributeError as exc:
            raise PredicateError(str(exc)) from exc

    def visit_Subscript(self, node: ast.Subscript) -> Any:
        value = self.visit(node.value)
        key = self.visit(node.slice)
        try:
            return value[key]
        except (KeyError, IndexError, TypeError) as exc:
            raise PredicateError(f"subscript failed: {exc!s}") from exc

    # --- composition nodes ---
    def visit_BoolOp(self, node: ast.BoolOp) -> Any:
        combiner = _BOOL_OPS[type(node.op)]
        # ``all``/``any`` short-circuit, evaluating operands lazily.
        return combiner(self.visit(v) for v in node.values)

    def visit_UnaryOp(self, node: ast.UnaryOp) -> Any:
        op = _UNARY_OPS.get(type(node.op))
        if op is None:
            raise PredicateError(f"unary op not allowed: {type(node.op).__name__}")
        return op(self.visit(node.operand))

    def visit_BinOp(self, node: ast.BinOp) -> Any:
        op = _BIN_OPS.get(type(node.op))
        if op is None:
            raise PredicateError(f"binary op not allowed: {type(node.op).__name__}")
        left = self.visit(node.left)
        right = self.visit(node.right)
        return op(left, right)

    def visit_Compare(self, node: ast.Compare) -> Any:
        left = self.visit(node.left)
        result = True
        # Chained comparisons (``a < b < c``) — left-to-right, AND-ed.
        for op, comparator in zip(node.ops, node.comparators):
            fn = _COMPARE_OPS.get(type(op))
            if fn is None:
                raise PredicateError(f"compare op not allowed: {type(op).__name__}")
            right = self.visit(comparator)
            result = result and bool(fn(left, right))
            if not result:
                return False
            left = right
        return result

    def visit_IfExp(self, node: ast.IfExp) -> Any:
        # ``a if cond else b`` — handy in value_expr for conditional installs.
        if self.visit(node.test):
            return self.visit(node.body)
        return self.visit(node.orelse)

    def visit_Call(self, node: ast.Call) -> Any:
        # Only the whitelisted builtins (len/abs/min/max/sum/round) and only
        # as direct Name calls with positional args — no kwargs, no stars.
        if not isinstance(node.func, ast.Name):
            raise PredicateError("only direct builtin Name calls are allowed")
        fn_name = node.func.id
        if fn_name not in {"len", "abs", "min", "max", "sum", "round"}:
            raise PredicateError(f"call not allowed: {fn_name!r}")
        if node.keywords:
            raise PredicateError("keyword arguments are not allowed in predicates")
        fn = self._ns[fn_name] if fn_name in self._ns else _BUILTIN_FUNCS[fn_name]
        args = [self.visit(a) for a in node.args]
        return fn(*args)

    def generic_visit(self, node: ast.AST) -> Any:
        # Any node kind outside the whitelist (imports, comprehensions,
        # lambdas, assignments, etc.) is refused.
        raise PredicateError(f"disallowed expression node: {type(node).__name__}")


# Attribute surfaces exposed to predicate/value expressions. Keyed by the
# *type name* (string) so we don't need to import Obs/State at runtime here
# (keeps this module free of the schemas import cycle). ``args`` and
# ``outcome`` are dict/str/None respectively — leaves, no allowed attrs.
_ALLOWED_ATTRS: dict[str, tuple[str, ...]] = {
    "State": ("vars", "instances", "clock"),
    "Obs": ("error", "response", "outcome", "pass_rate"),
}

# Standalone table so Call can resolve builtins even though they're also in
# ``_ns`` (defensive — keeps the path explicit).
_BUILTIN_FUNCS: dict[str, Any] = {
    "len": len,
    "abs": abs,
    "min": min,
    "max": max,
    "sum": sum,
    "round": round,
}


# --- public API --------------------------------------------------------------

def eval_predicate(expr: str, state: "State", args: dict[str, Any]) -> bool:
    """Evaluate a predicate string over ``(state, args)`` and return bool.

    Used for ``ToolSpec.preconditions`` (Alg-11 step 1),
    ``StateMutation.condition`` (Alg-11 step 5), and
    ``Checkpoint.predicate`` (Alg-13). An empty expression is treated as
    "always true" — the boundary condition the simulator relies on for
    preconditions/effects that have no condition string.

    Raises:
        PredicateError: if ``expr`` uses a disallowed node or names a
            symbol outside the namespace.
    """
    if expr is None or expr.strip() == "":
        return True
    result = _SandboxEvaluator(state, args).evaluate(expr)
    return bool(result)


def eval_value_expr(
    expr: str,
    state: "State",
    args: dict[str, Any],
    obs: Optional["Obs"] = None,
    outcome: Optional[str] = None,
) -> Any:
    """Evaluate a value expression over ``(state, args, obs, outcome)``.

    Used by ``apply_effect`` (Alg-11 step 5) to compute the right-hand side
    of each :class:`~k2_agentic.schemas.tool_spec.StateMutation` — the
    declarative transition ``δ``'s value slot. ``obs`` and ``outcome`` are
    the just-produced observation and outcome tag, so effects can branch on
    them (e.g. install a different balance on ``outcome == "partial_failure"``).

    Raises:
        PredicateError: on disallowed nodes / names / attribute access.
    """
    if expr is None or expr.strip() == "":
        raise PredicateError("value_expr must be a non-empty expression")
    return _SandboxEvaluator(state, args, obs=obs, outcome=outcome).evaluate(expr)
