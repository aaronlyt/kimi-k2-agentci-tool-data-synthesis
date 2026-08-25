"""DLV bridge -- Alg-5 rule verification via the CANONICAL core RuleLayer.

RETIREMENT NOTE: this module replaces the legacy
``ToolACE/src/toolace/dlv/rule_verifier.py`` + ``dlv/rules/*`` (the R1-R4
cascade). The check logic now lives canonically in
:mod:`toolsynth.verification.rules` (``RuleLayer`` R1-R4, re-targeted onto the
neutral input contract), and this bridge converts a ToolACE
:class:`~..schemas.DialogSample` into that neutral
:class:`~toolsynth.verification.rules.RuleSample`:

* ``tools``: each ``sample.api_pool_subset`` entry's ``to_json()`` dict is
  converted with
  :func:`toolsynth.schemas.legacy_adapters.toolace_apidef_to_toolspec`
  (plain-dict based; the canonical ``ToolSpec``).
* ``messages``: the legacy ``Turn`` list mapped onto OpenAI-shaped chat
  messages (see :func:`dialog_sample_to_rule_sample` for the exact mapping).
* ``system_prompt``: ``sample.system_prompt`` verbatim.

The legacy Turn -> OpenAI message mapping
-----------------------------------------
The legacy :class:`~..schemas.Turn` shape is
``{"role": "user"|"assistant"|"tool", "content": str, "tool_calls":
[{"api_name", "arguments" (dict)}] (assistant only), "tool_responses":
[dict, ...] (tool only)}`` (``Turn.to_json``). The neutral contract speaks the
OpenAI chat shape (``tool_calls`` entries carry
``{"id", "type", "function": {"name", "arguments" (JSON str)}}``; tool
responses are their own ``role="tool"`` messages linked by ``tool_call_id``).
The mapping:

* a ``user`` / ``assistant`` turn WITHOUT tool calls ->
  ``{"role": ..., "content": ...}`` verbatim;
* an ``assistant`` turn WITH tool calls -> one message with
  ``content`` verbatim and one ``tool_calls`` entry per legacy
  :class:`~..schemas.ToolCall`::

        {"id": "call_<k>", "type": "function",
         "function": {"name": <tc.api_name>,
                      "arguments": json.dumps(<tc.arguments>)}}

  where ``k`` numbers the calls in dialog order (the legacy ``ToolCall`` had
  no id slot; the bridge mints deterministic sequential ids);
* a ``tool`` turn -> ONE ``{"role": "tool", ...}`` message PER non-empty
  ``tool_responses`` entry (the legacy batched a parallel call's responses
  into one turn; the neutral shape emits one tool message per call --
  ``R4.4`` counts one response per tool message, which reproduces the legacy
  ``n_responses += len(tool_responses)`` exactly). Each message carries:

  - ``tool_call_id``: the next pending minted call id, consumed in dialog
    order (this reproduces the legacy R4.1 pairing, where the i-th call in
    dialog order pairs with the i-th response); responses beyond the pending
    calls get synthetic orphan ids (``R4.4``'s count mismatch fires on them,
    exactly as the legacy count check did);
  - ``name``: the response entry's ``api_name`` key when present (the exact
    counterpart of the legacy ``tool_responses[i]["api_name"]`` -- ``R4.1``
    skips pairs without a comparable name);
  - ``content``: the legacy turn's ``content`` verbatim.

* a ``tool`` turn whose ``tool_responses`` is ``None``/empty emits NO
  message: the legacy R4.4 counted ``len(turn.tool_responses or []) == 0``
  responses for it, and R4.3's adjacency requirements hold identically
  without the phantom message.

Known parity edges (documented divergences of the neutral contract, neither
reachable from pipeline-generated samples): the neutral role whitelist
admits ``"system"`` (legacy fired R3.1 on it), and R1.1 validates the JSON
Schema *projected* from the canonical ``ToolSpec`` (flat ``ParamSpec``
surface) rather than the legacy nested schema (a projection that validates
also validates nested; the flat projection merely stops enforcing nested
``items``).
"""

from __future__ import annotations

import json
from typing import Any, Iterator

from toolsynth.schemas.legacy_adapters import toolace_apidef_to_toolspec
from toolsynth.verification.rules import RuleLayer, RuleSample
from toolsynth.verification.verdicts import Verdict

from ..constants import (
    MAX_RESPONSE_LENGTH,
    SYSTEM_PROMPT_CONSTRAINTS,
)
from ..schemas import DialogSample, Turn


def dialog_sample_to_rule_sample(sample: DialogSample) -> RuleSample:
    """Convert one ToolACE :class:`DialogSample` into a neutral ``RuleSample``.

    See the module docstring for the exact Turn -> message mapping and the
    R1-R4 parity notes.
    """
    tools = [toolace_apidef_to_toolspec(api.to_json()) for api in sample.api_pool_subset]
    messages = list(turns_to_messages(sample.dialog))
    return RuleSample(
        tools=tools, messages=messages, system_prompt=sample.system_prompt or ""
    )


def turns_to_messages(dialog: list[Turn]) -> Iterator[dict[str, Any]]:
    """Yield the OpenAI-shaped messages for a legacy ``Turn`` list.

    Mints ``call_<k>`` ids for assistant tool calls in dialog order and pairs
    them FIFO with the tool messages emitted for the responses (see the
    module docstring).
    """
    next_call_id = 0
    pending_call_ids: list[str] = []
    orphan_id = 0
    for turn in dialog:
        if turn.role == "assistant":
            message: dict[str, Any] = {"role": "assistant", "content": turn.content or ""}
            if turn.tool_calls:
                calls = []
                for tc in turn.tool_calls:
                    calls.append(
                        {
                            "id": f"call_{next_call_id}",
                            "type": "function",
                            "function": {
                                "name": tc.api_name,
                                "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                            },
                        }
                    )
                    pending_call_ids.append(f"call_{next_call_id}")
                    next_call_id += 1
                message["tool_calls"] = calls
            yield message
        elif turn.role == "tool":
            responses = turn.tool_responses or []
            if not responses:
                # A tool turn with no responses contributes no tool message
                # (legacy counted 0 responses for R4.4).
                continue
            for resp in responses:
                if pending_call_ids:
                    call_id = pending_call_ids.pop(0)
                else:
                    call_id = f"orphan_{orphan_id}"
                    orphan_id += 1
                message = {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": turn.content or "",
                }
                if isinstance(resp, dict) and isinstance(resp.get("api_name"), str):
                    message["name"] = resp["api_name"]
                yield message
        else:
            yield {"role": turn.role, "content": turn.content or ""}


class RuleVerifier:
    """Alg-5 entry -- apply R1-R4 to one :class:`DialogSample` (legacy API).

    Port of the legacy ``toolace.dlv.rule_verifier.RuleVerifier`` onto the
    canonical core :class:`~toolsynth.verification.rules.RuleLayer`: the
    constructor parameters and the ``verify(sample) -> Verdict`` surface are
    unchanged; each call bridges the sample and delegates.

    Parameters
    ----------
    max_response_length:
        The R3.2 length ceiling in tokens (``MAX_RESPONSE_LENGTH``, plan Alg-5
        Method hyperparameters). Passed straight through to the core layer.
    tokenizer:
        The OPTIONAL ``AutoTokenizer`` Alg-3 already loads for ``M``. When
        supplied, R3.2 measures response length in the evaluator's tokens;
        when ``None`` the rule degrades to a characters-per-token estimate.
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
        self._layer = RuleLayer(
            max_response_length=max_response_length,
            tokenizer=tokenizer,
            constraints=constraints,
        )

    def verify(self, sample: DialogSample) -> Verdict:
        """Apply R1 -> R4 to ``sample`` and return the aggregate
        :class:`Verdict` (Sec. 2.3 lines 112-114; Sec. B Table 4 line 296).

        ``Verdict.passed`` is ``True`` iff every rule verdict passed. The
        ``rule_verdicts`` list carries every per-rule result (one for R1, one
        per call for R2, one per sub-rule for R3 / R4) so the caller can log
        the full violation detail without re-running the checks.
        """
        return self._layer.verify(dialog_sample_to_rule_sample(sample))


__all__ = ["RuleVerifier", "dialog_sample_to_rule_sample", "turns_to_messages"]
