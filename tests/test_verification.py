"""tests/test_verification.py — verdicts, composite cascade, judge voting, environments."""

from __future__ import annotations

import pytest

from toolsynth.environment import BaseEnvironment, StaticResponseEnvironment
from toolsynth.verification import (
    AspectVerdict,
    BaseVerifier,
    CompositeVerifier,
    RuleVerdict,
    Verdict,
    n_judge_votes,
)


class _PassVerifier(BaseVerifier):
    name = "pass"

    def verify(self, sample) -> Verdict:
        return Verdict(passed=True, rule_verdicts=[RuleVerdict(aspect="a", rule="R0.1", passed=True)])


class _FailVerifier(BaseVerifier):
    name = "fail"
    calls = 0

    def verify(self, sample) -> Verdict:
        type(self).calls += 1
        return Verdict(
            passed=False,
            rule_verdicts=[RuleVerdict(aspect="a", rule="R0.1", passed=False, detail="boom")],
        )


def test_composite_short_circuits():
    _FailVerifier.calls = 0
    cascade = CompositeVerifier([_FailVerifier(), _PassVerifier()])
    verdict = cascade.verify("sample")
    assert verdict.passed is False
    assert verdict.failures == ["R0.1: boom"]
    assert _FailVerifier.calls == 1


def test_composite_all_pass():
    cascade = CompositeVerifier([_PassVerifier(), _PassVerifier()])
    verdict = cascade.verify("sample")
    assert verdict.passed is True and len(verdict.rule_verdicts) == 2


def test_verdict_failure_listing():
    v = Verdict(
        passed=False,
        rule_verdicts=[RuleVerdict(aspect="x", rule="R2.1", passed=False, detail="bad args")],
        aspect_verdicts=[AspectVerdict(aspect="hallucination", passed=False, reason="made up")],
    )
    assert v.failures == ["R2.1: bad args", "hallucination: made up"]


def test_n_judge_votes_thresholds():
    votes = iter([True, False, True])
    result = n_judge_votes(lambda: next(votes), n_votes=3, threshold=2)
    assert result.passed and result.n_pass == 2
    # k2 ToolEval semantics: >= 4 of 8 accepts (half, not strict majority)
    votes8 = [True] * 4 + [False] * 4
    it = iter(votes8)
    assert n_judge_votes(lambda: next(it), n_votes=8, threshold=4).passed
    # ACEBench tie-reject: strict majority = n//2 + 1
    tie = iter([True, False])
    assert not n_judge_votes(lambda: next(tie), n_votes=2, threshold=2).passed


def test_n_judge_votes_validation():
    with pytest.raises(ValueError):
        n_judge_votes(lambda: True, n_votes=0, threshold=1)
    with pytest.raises(ValueError):
        n_judge_votes(lambda: True, n_votes=3, threshold=4)


# --- environments ---------------------------------------------------------------


def test_static_response_environment():
    env = StaticResponseEnvironment(
        {"fixed": "always", "computed": lambda args: f"got {args['q']}"}
    )
    assert env.execute("fixed", {}) == "always"
    assert env.execute("computed", {"q": "x"}) == "got x"
    with pytest.raises(KeyError):
        env.execute("nope", {})
    executor = env.as_tool_executor()
    assert executor("fixed", {}) == "always"
    assert env.tool_definitions() is None


class _Obs:
    def __init__(self, error: str, response: str):
        self.error, self.response = error, response


class _ObsEnvironment(BaseEnvironment):
    def execute(self, tool_name: str, arguments):
        return _Obs("", "ok") if arguments.get("good") else _Obs("E1", "partial")

    def render_observation(self, result):
        return result.response if result.error == "" else f"error={result.error}: {result.response}"


def test_env_render_observation_override():
    env = _ObsEnvironment()
    assert env.as_tool_executor()("t", {"good": True}) == "ok"
    assert env.as_tool_executor()("t", {}) == "error=E1: partial"
