"""The :class:`Scenario` base class (§2 / Alg-6 + Alg-8).

Each Agent scenario (§A.1 lines 320-330) is a concrete subclass that supplies:
  - :attr:`core_state_variables` — the scenario's named state variables
    (§3.1.1 line 67 e.g. "order status, account balance"; per-scenario lists
    in §A.1 lines 322-328).
  - :attr:`initial_state` — the starting attribute dict for a fresh
    :class:`Instance` (Alg-6 component b; consumed as the pre-dialogue
    state).
  - :attr:`interfaces` — the named functional modules (§A.1 lines 322-328)
    as :class:`FunctionalInterface` objects (Alg-6 component a).

The base class provides :meth:`build_instance` (Alg-6 component b
construction) and :meth:`build_sandbox` (Alg-6 orchestrator construction —
register interfaces, own an Instance + monitor).

Ported nearly verbatim from ``2501.12851_ACEBench/src/sandbox/scenarios/
base.py`` (import paths remapped to ``toolsynth.environment.sandbox``).
"""

from __future__ import annotations

from typing import Any

from toolsynth.environment.sandbox.base import FunctionalInterface
from toolsynth.environment.sandbox.base import Instance
from toolsynth.environment.sandbox.base import Sandbox


class Scenario:
    """Per-scenario contract for a sandbox + initial instance (Alg-6/Alg-8).

    Subclasses set :attr:`core_state_variables`, :attr:`initial_state`, and
    :attr:`interfaces` (a list of :class:`FunctionalInterface`), then call
    ``super().__init__()`` which validates that every declared core state
    variable has an entry in :attr:`initial_state` (so the attribute set the
    scenario grades against — Alg-4 End-to-End Accuracy, §3.2.3 lines
    111-113 — is fully populated). The construction methods
    (:meth:`build_instance`, :meth:`build_sandbox`) are concrete and shared.
    Paper citation: §3.1.1 lines 64-72 (sandbox construction); §A.1 lines
    320-330 (the four scenarios).
    """

    #: The scenario's named core state variables (§3.1.1 line 67 + §A.1
    #: lines 322-328). Concrete subclasses populate this list.
    core_state_variables: list[str] = []

    #: The starting attribute dict for a fresh Instance (Alg-6 component b).
    #: Concrete subclasses populate this dict with every core_state_variable's
    #: initial value.
    initial_state: dict[str, Any] = {}

    #: The named functional modules (§A.1 lines 322-328) as
    #: :class:`FunctionalInterface` objects (Alg-6 component a). Concrete
    #: subclasses populate this list.
    interfaces: list[FunctionalInterface] = []

    def __init__(self) -> None:
        """Validate that the subclass declared a complete initial state.

        Every name in :attr:`core_state_variables` must appear in
        :attr:`initial_state`; a missing entry raises :class:`ValueError`
        (it would make End-to-End Accuracy, Alg-4 / §3.2.3 lines 111-113,
        grade against an attribute that never gets a starting value).
        """
        missing = [v for v in self.core_state_variables if v not in self.initial_state]
        if missing:
            raise ValueError(
                f"scenario {type(self).__name__} initial_state is missing "
                f"core state variables: {missing}")

    def build_instance(self) -> Instance:
        """Construct a fresh :class:`Instance` from :attr:`initial_state`.

        Only :attr:`core_state_variables` keys are retained from
        :attr:`initial_state`, so the instance carries exactly the scenario's
        declared state variables (Alg-6 component b; the attribute set scored
        by End-to-End Accuracy, Alg-4 / §3.2.3 lines 111-113).
        """
        attributes = {
            key: self.initial_state[key]
            for key in self.core_state_variables
        }
        return Instance(attributes)

    def build_sandbox(self) -> Sandbox:
        """Construct a :class:`Sandbox` with this scenario's interfaces + instance.

        Alg-6 orchestrator construction: instantiate the Instance, build a
        Sandbox, and register every named functional module (§A.1 lines
        322-328) so the assistant can call them via
        :meth:`Sandbox.tool_definitions` (feeds §2 / Alg-7).
        """
        sandbox = Sandbox(instance=self.build_instance())
        for iface in self.interfaces:
            sandbox.register(iface)
        return sandbox

    def _replay_to_target(
        self, ideal_process: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Replay ``ideal_process`` through a fresh sandbox to derive the
        Alg-4 target (the expected final instance snapshot).

        Guarantees the target is consistent with the sandbox's own state
        machine — the same handlers that judge End-to-End Accuracy produce the
        reference, so an assistant that executes ``ideal_process`` scores
        ``end_to_end_acc = 1`` by construction. The throwaway replay sandbox is
        discarded; only its final ``Instance.snapshot`` is kept.
        """
        sandbox = self.build_sandbox()
        for call in ideal_process:
            sandbox.invoke(call["name"], call.get("arguments") or {})
        return sandbox.instance.snapshot()

    def build_task(self) -> dict[str, Any]:
        """Return one Agent task for this scenario.

        ``{"question": str, "scenario_prompt": str, "scenario_type": str,
        "ideal_process": list[Call], "target": dict}`` — the references Alg-3
        (Process Accuracy, §3.2.3 line 113) and Alg-4 (End-to-End Accuracy,
        §3.2.3 line 111) grade against.

        [UNRESOLVED — §A.1 lines 320-330 / Appendix D.3 Figures 28-29] — the
        paper's agent task instances (questions, gold processes, gold final
        states, Figure 28 scenario prompts) are NOT released. Concrete
        subclasses return ONE minimal coherent task derivable from their own
        interfaces + initial state; the MECHANISM (scenario → sandbox + gradeable
        references) is what becomes consistent, not a faithful paper task.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement build_task()")
