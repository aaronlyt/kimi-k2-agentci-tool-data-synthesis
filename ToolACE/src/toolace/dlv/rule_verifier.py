"""Alg-5 entry -- Rule Verification Layer (the rule checker).

This module is the **Implemented-in owner** of ``§2 / Alg-5`` (paper.md
Sec. 2.3 lines 110-114; Appendix B / Table 4 line 296). It applies the four
rule aspects in order -- R1 (API Definition Clarity), R2 (Function Calling
Executability), R3 (Dialog Correctness), R4 (Data Sample Consistency) -- to
each candidate :class:`~toolace.schemas.DialogSample` and drops any sample
with at least one violation (Sec. 2.3 line 110: "DLV filters the data").

Per Sec. 2.3 line 114 the rule layer makes **no LLM call** -- "These
procedures allow us to validate the correctness and executability of function
calls without the need for actual execution, which enhances efficiency and
reduces deployment overhead." The only non-rule artifact this entry touches
is the OPTIONAL ``AutoTokenizer`` Alg-3 already loads for the LOCAL evaluator
``M``; it is passed straight through to the R3.2 length rule, which otherwise
has no token-counting unit (``[INFERRED, Sec. B line 296]``).

The four rule modules each return either a single :class:`RuleVerdict` (R1)
or a list of them (R2 / R3 / R4 -- one per call / sub-rule). This entry
flattens them into the aggregate :class:`~toolace.schemas.Verdict`, which is
``passed`` iff every rule verdict is ``passed`` (Sec. 2.3 line 112: "covering
four key aspects"). The full violation list is preserved for logging / a run
manifest.

Ties to: ``§2 / Alg-5`` (Implemented-in owner); ``§1 / jsonschema`` (via
``rules/api_definition.py``); ``§1 / regex`` (via
``rules/executability.py``).
"""

from __future__ import annotations

import logging
from typing import Any

from ..config import (
    MAX_RESPONSE_LENGTH,
    SYSTEM_PROMPT_CONSTRAINTS,
)
from ..schemas import DialogSample, RuleVerdict, Verdict
from .rules import api_definition, consistency, dialog_correctness, executability

logger = logging.getLogger(__name__)


class RuleVerifier:
    """Alg-5 entry -- apply R1-R4 to one :class:`DialogSample`.

    Parameters
    ----------
    max_response_length:
        The R3.2 length ceiling in tokens (``MAX_RESPONSE_LENGTH``, plan Alg-5
        Method hyperparameters). Passed straight through to
        :func:`dialog_correctness.check`.
    tokenizer:
        The OPTIONAL ``AutoTokenizer`` Alg-3 already loads for ``M``. When
        supplied, R3.2 measures response length in the evaluator's tokens;
        when ``None`` the rule degrades to a characters-per-token estimate
        (this module has no tokenizer of its own).
    constraints:
        The set of system-prompt constraints R4.2 enforces
        (``SYSTEM_PROMPT_CONSTRAINTS``). Allows a caller to disable a
        constraint without patching the module.
    """

    def __init__(
        self,
        *,
        max_response_length: int = MAX_RESPONSE_LENGTH,
        tokenizer: Any = None,
        constraints=SYSTEM_PROMPT_CONSTRAINTS,
    ) -> None:
        self.max_response_length = max_response_length
        self.tokenizer = tokenizer
        self.constraints = constraints

    def verify(self, sample: DialogSample) -> Verdict:
        """Apply R1 -> R4 to ``sample`` and return the aggregate
        :class:`Verdict` (Sec. 2.3 lines 112-114; Sec. B Table 4 line 296).

        ``Verdict.passed`` is ``True`` iff every rule verdict passed. The
        ``rule_verdicts`` list carries every per-rule result (one for R1, one
        per call for R2, one per sub-rule for R3 / R4) so the caller can log
        the full violation detail without re-running the checks.
        """
        all_rule_verdicts: list[RuleVerdict] = []

        # R1 (API Definition Clarity) -- per-API over the dialog's tool list.
        for api in sample.api_pool_subset:
            all_rule_verdicts.append(api_definition.check(api))

        # R2 (Function Calling Executability) -- one verdict per assistant
        # tool_call (Sec. 2.3 line 114; plan Alg-5 boundary: apply R2 to each
        # call independently).
        all_rule_verdicts.extend(executability.check(sample))

        # R3 (Dialog Correctness) -- necessary fields, length, invalid chars,
        # mixed-language, completeness.
        all_rule_verdicts.extend(
            dialog_correctness.check(
                sample,
                max_response_length=self.max_response_length,
                tokenizer=self.tokenizer,
            )
        )

        # R4 (Data Sample Consistency) -- call/response name match, system-
        # prompt conflicts, role ordering, tool-response-follows-call.
        all_rule_verdicts.extend(consistency.check(sample, constraints=self.constraints))

        passed = all(rv.passed for rv in all_rule_verdicts)
        if not passed:
            n_failed = sum(1 for rv in all_rule_verdicts if not rv.passed)
            logger.debug(
                "Alg-5 rule verifier: sample FAILED %d/%d rule verdicts",
                n_failed, len(all_rule_verdicts),
            )
        return Verdict(passed=passed, rule_verdicts=all_rule_verdicts, aspect_verdicts=[])
