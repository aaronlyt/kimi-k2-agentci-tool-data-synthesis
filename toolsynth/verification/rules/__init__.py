"""ToolACE DLV rule layer -- the CANONICAL rule verifier (Alg-5, R1-R4).

ported from ToolACE/src/toolace/dlv/rules/{api_definition,executability,
dialog_correctness,consistency}.py + ``rule_verifier.py`` (the R1->R4
cascade), re-targeted onto (ToolSpec, OpenAI-shaped messages). ToolACE is the
canonical source for check logic; the input contract is neutral:

* ``tools: list[toolsynth.schemas.ToolSpec]`` -- the sample's tool list
  (ToolACE's ``DialogSample.api_pool_subset``).
* ``messages: list[dict]`` in OpenAI chat shape: each ``{"role":
  "system"|"user"|"assistant"|"tool", "content": str, "tool_calls":
  [{"id", "type", "function": {"name", "arguments" (json str)}}] (assistant
  only), "tool_call_id" (tool only)}`` (ToolACE's ``DialogSample.dialog``).
* ``system_prompt: str`` -- the first system message's content, also passed
  separately because R4.2 reads it (ToolACE's
  ``DialogSample.system_prompt``).

Per ToolACE Sec. 2.3 line 114 the rule layer makes **no LLM call** -- "These
procedures allow us to validate the correctness and executability of function
calls without the need for actual execution, which enhances efficiency and
reduces deployment overhead." The only non-rule artifact this layer touches
is the OPTIONAL ``AutoTokenizer`` (R3.2's token-counting unit).

The four rule modules each return either a single :class:`RuleVerdict` (R1)
or a list of them (R2 / R3 / R4). :meth:`RuleLayer.verify` flattens them into
the aggregate :class:`toolsynth.verification.verdicts.Verdict`, which is
``passed`` iff every rule verdict is ``passed`` (Sec. 2.3 line 112: "covering
four key aspects"). The full violation list is preserved for logging / a run
manifest.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List

from toolsynth.schemas.tool_spec import ToolSpec
from toolsynth.verification.base import BaseVerifier
from toolsynth.verification.verdicts import RuleVerdict, Verdict

from . import api_definition, consistency, dialog_correctness, executability
from .constants import MAX_RESPONSE_LENGTH, SYSTEM_PROMPT_CONSTRAINTS

__all__ = [
    "RuleLayer",
    "RuleSample",
    "verify_rules",
    "api_definition",
    "consistency",
    "dialog_correctness",
    "executability",
]


@dataclass
class RuleSample:
    """The neutral rule-layer input: tools + OpenAI-shaped messages + system
    prompt.

    ``system_prompt`` may be left empty; :meth:`RuleLayer.verify` then resolves
    it from the first ``system`` message's ``content``.
    """

    tools: List[ToolSpec] = field(default_factory=list)
    messages: List[dict] = field(default_factory=list)
    system_prompt: str = ""


def _coerce_sample(sample: Any) -> tuple[list, list, str]:
    """Read ``(tools, messages, system_prompt)`` off a :class:`RuleSample` or
    any duck-typed object exposing those attributes."""
    if isinstance(sample, RuleSample):
        return sample.tools, sample.messages, sample.system_prompt
    if all(hasattr(sample, attr) for attr in ("tools", "messages", "system_prompt")):
        return sample.tools, sample.messages, sample.system_prompt
    raise TypeError(
        f"RuleLayer.verify expects a RuleSample (or an object with "
        f".tools/.messages/.system_prompt); got {type(sample).__name__}"
    )


def _resolve_system_prompt(messages: list, system_prompt: str) -> str:
    """Prefer the explicit ``system_prompt``; else read the first ``system``
    message's content (the neutral contract states they are the same string)."""
    if system_prompt:
        return system_prompt
    for message in messages:
        if isinstance(message, dict) and message.get("role") == "system":
            content = message.get("content")
            return content if isinstance(content, str) else ""
    return ""


class RuleLayer(BaseVerifier):
    """Alg-5 entry -- apply R1-R4 to one neutral rule sample.

    ported from ToolACE/src/toolace/dlv/rule_verifier.py ``RuleVerifier``,
    re-targeted onto (ToolSpec, OpenAI-shaped messages).

    Parameters
    ----------
    max_response_length:
        The R3.2 length ceiling in tokens (``MAX_RESPONSE_LENGTH``, plan Alg-5
        Method hyperparameters; ``[INFERRED -- single-turn length ceiling in
        tokens, Sec. B line 296]``, default ``2048``). Passed straight through
        to :func:`dialog_correctness.check`.
    tokenizer:
        The OPTIONAL ``AutoTokenizer`` Alg-3 already loads for ``M``. When
        supplied, R3.2 measures response length in the evaluator's tokens;
        when ``None`` the rule degrades to a characters-per-token estimate
        (``CHARS_PER_TOKEN = 4``, ``[INFERRED -- tokenizer-free length
        approximation, Sec. B line 296]``).
    constraints:
        The set of system-prompt constraints R4.2 enforces
        (``SYSTEM_PROMPT_CONSTRAINTS``; ``[INFERRED -- checkable system-prompt
        requirements, Sec. B line 296]``, default all four). Allows a caller
        to disable a constraint without patching the module.
    """

    name = "toolace_dlv_rules"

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

    def verify(self, sample: Any) -> Verdict:
        """Apply R1 -> R4 to ``sample`` and return the aggregate
        :class:`Verdict` (Sec. 2.3 lines 112-114; Sec. B Table 4 line 296).

        ``Verdict.passed`` is ``True`` iff every rule verdict passed. The
        ``rule_verdicts`` list carries every per-rule result (one for R1, one
        per call for R2, one per sub-rule for R3 / R4) so the caller can log
        the full violation detail without re-running the checks.
        """
        tools, messages, system_prompt = _coerce_sample(sample)
        system_prompt = _resolve_system_prompt(messages, system_prompt)
        all_rule_verdicts: list[RuleVerdict] = []

        # R1 (API Definition Clarity) -- per-tool over the sample's tool list.
        for tool in tools:
            all_rule_verdicts.append(api_definition.check(tool))

        # R2 (Function Calling Executability) -- one verdict per assistant
        # tool_call (Sec. 2.3 line 114; plan Alg-5 boundary: apply R2 to each
        # call independently).
        all_rule_verdicts.extend(executability.check(tools, messages))

        # R3 (Dialog Correctness) -- necessary fields, length, invalid chars,
        # mixed-language, completeness.
        all_rule_verdicts.extend(
            dialog_correctness.check(
                messages,
                max_response_length=self.max_response_length,
                tokenizer=self.tokenizer,
            )
        )

        # R4 (Data Sample Consistency) -- call/response name match, system-
        # prompt conflicts, role ordering, tool-response-follows-call.
        all_rule_verdicts.extend(
            consistency.check(tools, messages, system_prompt, constraints=self.constraints)
        )

        passed = all(rv.passed for rv in all_rule_verdicts)
        return Verdict(passed=passed, rule_verdicts=all_rule_verdicts, aspect_verdicts=[])


def verify_rules(
    tools: list,
    messages: list,
    system_prompt: str = "",
    **kwargs: Any,
) -> Verdict:
    """Convenience one-shot: build a :class:`RuleLayer` from ``kwargs`` and
    verify ``(tools, messages, system_prompt)`` directly."""
    return RuleLayer(**kwargs).verify(
        RuleSample(tools=tools, messages=messages, system_prompt=system_prompt)
    )
