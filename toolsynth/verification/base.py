"""The BaseVerifier framework + the rule→model composite cascade.

Unifies the four historical verification stacks (ToolACE DLV's
``RuleVerifier`` + ``ModelVerifier`` cascade, k2's ``rule_layer`` +
``rejection_sample``, ACEBench's ``automated_quality_inspection`` rule
gate short-circuiting the LLM judges, SelfInstruct's filtering) onto one
contract: ``verify(sample) -> Verdict``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Sequence

from toolsynth.verification.verdicts import Verdict


class BaseVerifier(ABC):
    """One verification layer over one sample."""

    name: str = ""

    @abstractmethod
    def verify(self, sample: Any) -> Verdict:
        """Return the layer's verdict; ``Verdict.passed`` False on violation."""


class CompositeVerifier(BaseVerifier):
    """A cascade of verifiers: conjunctive, short-circuiting.

    Layers run in order (rule layers first — they are cheap and LLM-free —
    then model layers); the FIRST failing layer ends the cascade so an
    LLM judge never runs on a rule-violating sample (ToolACE Alg-5→Alg-6
    and ACEBench's rule-gate-before-judges semantics). The aggregate
    verdict carries every layer's verdicts produced so far.
    """

    def __init__(self, layers: Sequence[BaseVerifier]) -> None:
        self.layers = list(layers)

    def verify(self, sample: Any) -> Verdict:
        rule_verdicts: list = []
        aspect_verdicts: list = []
        passed = True
        for layer in self.layers:
            verdict = layer.verify(sample)
            rule_verdicts.extend(verdict.rule_verdicts)
            aspect_verdicts.extend(verdict.aspect_verdicts)
            if not verdict.passed:
                passed = False
                break  # short-circuit: later (expensive) layers never run
        return Verdict(passed=passed, rule_verdicts=rule_verdicts,
                       aspect_verdicts=aspect_verdicts)


__all__ = ["BaseVerifier", "CompositeVerifier"]
