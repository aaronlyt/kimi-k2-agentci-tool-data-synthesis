"""Verification: verdict records, the BaseVerifier framework, composite cascades, judge voting, the ToolACE rule layer, SelfInstruct filters."""

from toolsynth.verification.base import BaseVerifier, CompositeVerifier
from toolsynth.verification.judges import MajorityResult, n_judge_votes
from toolsynth.verification.verdicts import AspectVerdict, RuleVerdict, Verdict

# ToolACE DLV rule layer (R1-R4, canonical) -- imports the verdict records
# above first, so this ordering is load-bearing.
from toolsynth.verification.rules import RuleLayer, RuleSample, verify_rules

# SelfInstruct Alg-6 filtering (ROUGE-L dedup etc.) -- rouge_score import is
# lazy, so this is safe without the optional dependency.
from toolsynth.verification.filters import filter_tasks, make_rouge_scorer

__all__ = [
    "AspectVerdict",
    "BaseVerifier",
    "CompositeVerifier",
    "MajorityResult",
    "RuleLayer",
    "RuleSample",
    "RuleVerdict",
    "Verdict",
    "filter_tasks",
    "make_rouge_scorer",
    "n_judge_votes",
    "verify_rules",
]
