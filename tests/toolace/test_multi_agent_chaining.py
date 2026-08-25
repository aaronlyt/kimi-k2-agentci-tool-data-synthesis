"""Multi-step dependent tool-chaining tests for Alg-2 (Algorithm 6 lines 9-10).

Port of the legacy ``ToolACE/tests/test_multi_agent_chaining.py`` adapted to
the toolsynth ToolACE method package: the agents hold a
:class:`toolsynth.llm.BaseLLMClient` (driven by a scripted fake below) and the
R4 rule check runs through the core rule layer's ``consistency`` module over
the DLV bridge's neutral mapping.

These tests drive :class:`MultiAgentDialogGenerator` with a scripted fake
client (no network) and assert the tool-segment sub-loop behavior:

* the ``dependent`` type produces a real sequential chain
  ``assistant(callA) -> tool -> assistant(callB uses A) -> tool -> assistant(summary)``
  where call B's arguments bind a value from call A's simulated result;
* the ``single`` type still emits exactly one tool turn (no chaining);
* the per-type chain cap (``MAX_TOOL_STEPS_PER_SEGMENT``) bounds an assistant
  that never volunteers ``summarize`` mid-chain;
* a chained dialog passes DLV rules R4.3 (role order) and R4.4
  (call/response count) -- the chain is permitted by the rule checker.

The fake client subclasses :class:`BaseLLMClient`: each ``chat`` call pops one
canned string, and ``chat_n`` (the consistency-vote surface) returns that ONE
canned completion repeated ``n`` times so the vote is unanimous -- the exact
semantics of the legacy test's ``ScriptedClient.generate``.
"""

from __future__ import annotations

from collections import deque
from typing import List, Sequence

from toolsynth.llm.base import BaseLLMClient, ChatCompletion, ChatMessage
from toolsynth.methods.toolace.constants import MAX_TOOL_STEPS_PER_SEGMENT
from toolsynth.methods.toolace.dlv.bridge import dialog_sample_to_rule_sample
from toolsynth.methods.toolace.sdg.agents import AssistantAgent, ToolAgent, UserAgent
from toolsynth.methods.toolace.sdg.multi_agent import MultiAgentDialogGenerator
from toolsynth.methods.toolace.schemas import ApiDef
from toolsynth.verification.rules import consistency as r4_rules


class ScriptedClient(BaseLLMClient):
    """Fake :class:`BaseLLMClient`: pops one canned string per ``chat`` call.

    ``chat_n`` returns the single popped completion repeated ``n`` times so a
    multi-sample (``n>1``) consistency vote is unanimous on the canned action.
    """

    def __init__(self, scripts: List[str]):
        self._scripts = deque(scripts)

    def chat(self, messages: Sequence[ChatMessage], **kwargs) -> ChatCompletion:
        text = self._scripts.popleft()
        return ChatCompletion(content=text)

    def chat_n(self, messages, *, n: int, **kwargs) -> List[ChatCompletion]:
        one = self.chat(messages)
        return [one] * max(1, n)


def _apis() -> List[ApiDef]:
    """A minimal two-API pool: search_city -> {city_id}; get_weather(city_id)."""
    return [
        ApiDef(
            name="search_city",
            description="Look up a city id by name.",
            parameters={
                "type": "object",
                "properties": {"name": {"type": "string"}},
            },
            required=["name"],
            returns={"type": "object", "properties": {"city_id": {"type": "integer"}}},
        ),
        ApiDef(
            name="get_weather",
            description="Get the weather for a city id.",
            parameters={
                "type": "object",
                "properties": {"city_id": {"type": "integer"}},
            },
            required=["city_id"],
            returns={"type": "object", "properties": {"temp": {"type": "integer"}}},
        ),
    ]


def _assistant_json(action_obj: str) -> str:
    """Wrap an ``action`` object in the structured-thinking JSON envelope."""
    return '{"intent":"x","tool_plan":"y","action":' + action_obj + "}"


def _build(scripts: List[str], dialog_type: str, target_turn_length: int = 8):
    client = ScriptedClient(scripts)
    gen = MultiAgentDialogGenerator(
        UserAgent(client),
        AssistantAgent(client),
        ToolAgent(client),
        target_turn_length=target_turn_length,
    )
    return gen.generate(_apis(), dialog_type, guidance=None)


def _r4_verdicts(sample):
    """Run the core R4 rule (via the DLV bridge) on a generated sample."""
    rule_sample = dialog_sample_to_rule_sample(sample)
    return r4_rules.check(
        rule_sample.tools, rule_sample.messages, rule_sample.system_prompt
    )


def test_dependent_chain_uses_prior_result():
    """call B's arguments bind call A's REAL simulated result (city_id=42)."""
    sample = _build(
        [
            # 1. user initiates
            "Where can I travel and what's the weather?",
            # 2. assistant decides: call search_city("Paris")
            _assistant_json(
                '{"type":"call_api","tool_calls":[{"api_name":"search_city",'
                '"arguments":{"name":"Paris"}}]}'
            ),
            # 3. tool result: city_id = 42
            '{"results":[{"api_name":"search_city","result":{"city_id":42}}]}',
            # 4. mid-chain re-decision: call get_weather(city_id=42)  <- uses A
            _assistant_json(
                '{"type":"call_api","tool_calls":[{"api_name":"get_weather",'
                '"arguments":{"city_id":42}}]}'
            ),
            # 5. tool result: temp = 20
            '{"results":[{"api_name":"get_weather","result":{"temp":20}}]}',
            # 6. mid-chain re-decision: close the segment (summarize)
            _assistant_json(
                '{"type":"summarize","summary":"Paris is 20C."}'
            ),
            # 7. segment-closing summary generation
            "Paris has city id 42 and it is 20C there.",
            # 8. user continues
            "Great, thanks!",
        ],
        dialog_type="dependent",
        target_turn_length=7,
    )
    assert sample is not None
    roles = [t.role for t in sample.dialog]
    # Expected order: user, asst(callA), tool, asst(callB), tool, asst(summary), user
    assert roles == [
        "user", "assistant", "tool", "assistant", "tool", "assistant", "user",
    ], roles

    tool_turns = [t for t in sample.dialog if t.role == "tool"]
    assert len(tool_turns) == 2  # one chain step per call -> 2 tool turns

    # The dependent call (get_weather) bound city_id from search_city's result.
    asst_calls = [t for t in sample.dialog if t.role == "assistant" and t.tool_calls]
    assert len(asst_calls) == 2
    assert asst_calls[0].tool_calls[0].api_name == "search_city"
    assert asst_calls[1].tool_calls[0].api_name == "get_weather"
    assert asst_calls[1].tool_calls[0].arguments == {"city_id": 42}


def test_dependent_chain_passes_r4_rules():
    """The chained turn order is permitted by DLV R4.3 and R4.4."""
    sample = _build(
        [
            "Plan a trip and tell me the weather.",
            _assistant_json(
                '{"type":"call_api","tool_calls":[{"api_name":"search_city",'
                '"arguments":{"name":"Lyon"}}]}'
            ),
            '{"results":[{"api_name":"search_city","result":{"city_id":7}}]}',
            _assistant_json(
                '{"type":"call_api","tool_calls":[{"api_name":"get_weather",'
                '"arguments":{"city_id":7}}]}'
            ),
            '{"results":[{"api_name":"get_weather","result":{"temp":15}}]}',
            _assistant_json('{"type":"summarize","summary":"Lyon is 15C."}'),
            "Lyon (id 7) is 15C.",
            "Thanks!",
        ],
        dialog_type="dependent",
        target_turn_length=7,
    )
    assert sample is not None
    verdicts = _r4_verdicts(sample)
    failed = [v for v in verdicts if not v.passed]
    assert not failed, [(v.rule, v.detail) for v in failed]


def test_single_type_does_not_chain():
    """``single`` caps the segment at one tool call (no mid-chain re-decision)."""
    sample = _build(
        [
            "What's the weather in Paris?",
            _assistant_json(
                '{"type":"call_api","tool_calls":[{"api_name":"get_weather",'
                '"arguments":{"city_id":1}}]}'
            ),
            '{"results":[{"api_name":"get_weather","result":{"temp":18}}]}',
            # No mid-chain decide is called (cap reached at step 1) -- the next
            # pop is the segment-closing summary.
            "It is 18C.",
            "Thanks!",
        ],
        dialog_type="single",
        target_turn_length=5,
    )
    assert sample is not None
    assert sum(1 for t in sample.dialog if t.role == "tool") == 1


def test_chain_cap_bounds_runaway_chaining():
    """An assistant that never volunteers ``summarize`` is stopped by the cap."""
    cap = MAX_TOOL_STEPS_PER_SEGMENT["dependent"]
    assert cap >= 2
    scripts = ["Find cities and their weather."]
    # The first decision calls search_city; every mid-chain re-decision calls
    # search_city again (never summarize). The cap must terminate the chain.
    scripts.append(
        _assistant_json(
            '{"type":"call_api","tool_calls":[{"api_name":"search_city",'
            '"arguments":{"name":"City0"}}]}'
        )
    )
    for i in range(1, cap + 2):  # more than enough to exceed the cap
        scripts.append(
            '{"results":[{"api_name":"search_city","result":{"city_id":%d}}]}' % i
        )
        scripts.append(
            _assistant_json(
                '{"type":"call_api","tool_calls":[{"api_name":"search_city",'
                '"arguments":{"name":"City%d"}}]}' % i
            )
        )
    scripts.append("Summary of all cities.")  # closing summary
    scripts.append("Thanks!")  # user continue (may be unused)

    # One full segment = user + cap*(call+tool) + summary = 2*cap + 2 turns.
    # Setting the budget to exactly that stops the dialog right after the
    # segment's summary, so the outer loop does not start a second segment.
    # The cap (not the budget) ends the chain: the last tool turn lands at
    # len 2*cap+1 < 2*cap+2, so the inner budget check never fires early.
    sample = _build(scripts, dialog_type="dependent", target_turn_length=2 * cap + 2)
    assert sample is not None
    # Exactly ``cap`` tool turns: the cap, not the script length, ends the chain.
    n_tool = sum(1 for t in sample.dialog if t.role == "tool")
    assert n_tool == cap, (n_tool, cap)
