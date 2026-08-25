"""Concrete Agent scenarios as sandbox classes (§2 / Alg-8) + the registry
that wires them into the agent-eval pipeline.

Four scenarios transcribed from §A.1 lines 320-330:
  - :mod:`mobile`         — Mobile Application Simulation (§A.1 line 322)
  - :mod:`food_delivery`  — Food Delivery Platform (§A.1 line 324)
  - :mod:`financial`      — Financial Services Scenario (§A.1 line 326)
  - :mod:`travel`         — Travel Booking Platform (§A.1 line 328)

:class:`ScenarioRegistry` is the single wiring point connecting the scenario
classes to :func:`src.agent.runner.run_scenario` (Alg-7 agent eval): it maps a
scenario name to its class and builds the sandbox + the gradeable task
references (Alg-3 ``ideal_process``, Alg-4 ``target``) the runner consumes.

Ported nearly verbatim from ``2501.12851_ACEBench/src/sandbox/scenarios/
__init__.py`` (import paths remapped to ``toolsynth.environment.sandbox``).
"""

from __future__ import annotations

from toolsynth.environment.sandbox.base import Sandbox
from toolsynth.environment.sandbox.scenarios.base import Scenario
from toolsynth.environment.sandbox.scenarios.financial import FinancialScenario
from toolsynth.environment.sandbox.scenarios.food_delivery import FoodDeliveryScenario
from toolsynth.environment.sandbox.scenarios.mobile import MobileScenario
from toolsynth.environment.sandbox.scenarios.travel import TravelScenario


class ScenarioRegistry:
    """Name → scenario-class map (the Alg-7 agent-eval wiring point).

    ``ScenarioRegistry.build_sandbox(name)`` produces the initialized sandbox
    (interfaces + initial instance) the assistant calls against;
    ``ScenarioRegistry.build_task(name)`` produces the gradeable references
    (question, scenario_prompt, scenario_type, ideal_process, target). Both
    delegate to :class:`~toolsynth.environment.sandbox.scenarios.base.Scenario`;
    a new scenario is wired in by subclassing ``Scenario`` and registering it
    here.
    """

    SCENARIOS: dict[str, type[Scenario]] = {
        "financial": FinancialScenario,
        "food_delivery": FoodDeliveryScenario,
        "mobile": MobileScenario,
        "travel": TravelScenario,
    }

    @classmethod
    def names(cls) -> list[str]:
        """The registered scenario names."""
        return list(cls.SCENARIOS)

    @classmethod
    def get(cls, scenario_name: str) -> Scenario:
        """Instantiate the registered scenario ``scenario_name``."""
        scenario_cls = cls.SCENARIOS.get(scenario_name)
        if scenario_cls is None:
            raise ValueError(
                f"unknown scenario {scenario_name!r}; registered: "
                f"{cls.names()}")
        return scenario_cls()

    @classmethod
    def build_sandbox(cls, scenario_name: str) -> Sandbox:
        """Build the initialized sandbox for ``scenario_name``."""
        return cls.get(scenario_name).build_sandbox()

    @classmethod
    def build_task(cls, scenario_name: str) -> dict:
        """Build the gradeable task references for ``scenario_name``."""
        return cls.get(scenario_name).build_task()
