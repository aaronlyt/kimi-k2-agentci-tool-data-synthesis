"""Scenario state — the ACEBench-generalized world-model state container.

Realizes the ``State`` half of **Alg-2** (``plan.md §2``), grounded in:

* ACEBench §3.1.1 (line 67): *"specify each scenario's core state variables
  (e.g., order status, account balance) and intrinsic property sets."*
* ACEBench §3.1.1 (line 69) / §B.1: the three-component sandbox —
  *"standardized functional interfaces with well-defined input/output
  specifications and preconditions, a dynamic attribute management system
  for real-time state transition monitoring, and an execution monitoring
  module that logs invocation processes."*
* ``pipeline_reconstruction.md §3.2 "Primitive A"`` (lines 240–247): the
  generalized ``(vars, instances, clock)`` triple, generalised so any tool
  repo domain can instantiate it.

``clock`` is the turn counter that indexes ``outcome_dist`` (Alg-7 / Alg-11
step 3). Transitions are written by ``apply_effect`` (Alg-11 step 5);
``clock`` is incremented once per executed call (Alg-11 step 6).
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class State(BaseModel):
    """ACEBench-generalized scenario state.

    Attributes:
        vars: core state variables — typed name→value pairs (e.g.
            ``{"balance": 1000.0, "order_status": "shipped"}``). The
            ACEBench "core state variables" half.
        instances: the ACEBench "intrinsic property sets", keyed by instance
            id; each value is an ``attr → value`` dict. This is the
            half the EA scorer reads (Alg-13).
        clock: turn counter; indexes ``outcome_dist`` (Alg-11 step 3) and
            the execution-monitoring log order (ACEBench §B.1).
    """

    model_config = ConfigDict(extra="forbid")

    vars: dict[str, Any] = Field(default_factory=dict)
    instances: dict[str, dict[str, Any]] = Field(default_factory=dict)
    clock: int = 0

    def copy(self, deep: bool = True) -> "State":
        """Return a snapshot of this state.

        Used by the execution-monitoring log (Alg-11 step 6 appends
        ``state.copy(deep=True)`` so each logged entry is independent of
        later transitions — ACEBench §B.1's "execution monitoring module
        that logs invocation processes").
        """
        if not deep:
            return State(
                vars=self.vars,
                instances=self.instances,
                clock=self.clock,
            )
        return self.model_copy(deep=True)
