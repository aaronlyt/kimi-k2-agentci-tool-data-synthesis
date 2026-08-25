"""Verdict records (canonical, ToolACE Alg-5/Alg-6 output shapes).

Field names and JSON shapes are identical to the historical ToolACE
``schemas.RuleVerdict / AspectVerdict / Verdict`` dataclasses so existing
artifacts round-trip unchanged; the only change is pydantic v2 backing.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class RuleVerdict(BaseModel):
    """Result of one rule check (R1.x / R2.x / R3.x / R4.x) on one sample.

    ``passed`` is False when the rule fires; ``rule`` is the rule id
    (e.g. ``"R1.1"``); ``aspect`` the aspect name; ``detail`` the
    human-readable violation (empty when passed).
    """

    aspect: str
    rule: str
    passed: bool
    detail: str = ""


class AspectVerdict(BaseModel):
    """Result of one LLM-expert aspect (hallucination / consistency / tool response)."""

    aspect: str
    passed: bool
    reason: str = ""


class Verdict(BaseModel):
    """Aggregate verification verdict for one sample (conjunctive)."""

    passed: bool
    rule_verdicts: list[RuleVerdict] = Field(default_factory=list)
    aspect_verdicts: list[AspectVerdict] = Field(default_factory=list)

    @property
    def failures(self) -> list[str]:
        """Compact ``rule-id: detail`` list of every violation."""
        out = [
            f"{rv.rule}: {rv.detail}"
            for rv in self.rule_verdicts
            if not rv.passed
        ]
        out.extend(f"{av.aspect}: {av.reason}" for av in self.aspect_verdicts if not av.passed)
        return out


__all__ = ["AspectVerdict", "RuleVerdict", "Verdict"]
