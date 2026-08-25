"""tests/test_rules.py -- ToolACE DLV rule layer (R1-R4) on the neutral input.

One passing and one failing fixture per R1.x / R2.x / R3.x / R4.x sub-rule,
built directly on ``toolsynth.schemas.ToolSpec`` + OpenAI-shaped message
dicts, plus a legacy round-trip sanity (ToolACE ``ApiDef`` dict ->
``toolace_apidef_to_toolspec`` -> new R1 vs. legacy R1 on the same data).
"""

from __future__ import annotations

import json
import pathlib
import sys

import pytest

from toolsynth.schemas import (
    Interface,
    ParamSpec,
    ToolSpec,
    toolace_apidef_to_toolspec,
)
from toolsynth.verification import RuleLayer, RuleSample, verify_rules
from toolsynth.verification.rules import (
    api_definition,
    consistency,
    dialog_correctness,
    executability,
)

# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = "You are a helpful weather assistant."


def make_tool(
    name: str = "get_weather",
    description: str = "Get the current weather for a city.",
    parameters: dict | None = None,
    required: list | None = None,
    returns: dict | None = None,
) -> ToolSpec:
    if parameters is None:
        parameters = {"city": ParamSpec(type="string", description="City name.")}
    if required is None:
        required = ["city"]
    return ToolSpec(
        name=name,
        description=description,
        interface=Interface(
            parameters=parameters, required=required, returns=returns or {"type": "object"}
        ),
    )


def assistant_call(call_id: str, name: str, arguments) -> dict:
    """One assistant message issuing a single OpenAI-shaped tool call."""
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}
        ],
    }


def tool_msg(call_id: str, content: str, *, name: str | None = None) -> dict:
    msg = {"role": "tool", "tool_call_id": call_id, "content": content}
    if name is not None:
        msg["name"] = name
    return msg


def good_messages() -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "What is the weather in Paris today?"},
        assistant_call("c1", "get_weather", json.dumps({"city": "Paris"})),
        tool_msg("c1", '{"temp": 20}'),
        {"role": "assistant", "content": "It is 20 degrees in Paris today."},
    ]


def failed_rules(verdicts):
    return [rv for rv in verdicts if not rv.passed]


def first_failed_rule(verdicts) -> str:
    return failed_rules(verdicts)[0].rule


# ---------------------------------------------------------------------------
# R1 -- API Definition Clarity
# ---------------------------------------------------------------------------


def test_r1_passes_valid_tool():
    verdict = api_definition.check(make_tool())
    assert verdict.passed is True
    assert verdict.rule == "R1"
    assert verdict.aspect == "api_definition_clarity"


def test_r1_1_fails_non_json_schema_type():
    # "float" is a ToolACE-vocabulary type, not a legal Draft-7 type name.
    tool = make_tool(
        parameters={"limit": ParamSpec(type="float")},
        required=[],
    )
    verdict = api_definition.check(tool)
    assert verdict.passed is False
    assert verdict.rule == "R1.1"
    assert "does not comply with JSON Schema" in verdict.detail


def test_r1_1_fails_bad_returns_schema():
    tool = make_tool(returns={"type": 123})
    verdict = api_definition.check(tool)
    assert verdict.passed is False
    assert verdict.rule == "R1.1"


def test_r1_2_fails_blank_description():
    # ``min_length=1`` on ToolSpec admits a whitespace-only description; the
    # ported blank-field check still rejects it.
    tool = make_tool(description="   ")
    verdict = api_definition.check(tool)
    assert verdict.passed is False
    assert verdict.rule == "R1.2"
    assert "description" in verdict.detail


# ---------------------------------------------------------------------------
# R2 -- Function Calling Executability
# ---------------------------------------------------------------------------


def test_r2_passes_valid_call():
    verdicts = executability.check(
        [make_tool()], good_messages(),
    )
    assert len(verdicts) == 1
    assert verdicts[0].passed is True
    assert verdicts[0].rule == "R2"
    assert verdicts[0].aspect == "function_calling_executability"


def test_r2_1_fails_unknown_api_name():
    messages = [
        {"role": "user", "content": "hi"},
        assistant_call("c1", "not_a_tool", json.dumps({"city": "Paris"})),
    ]
    verdicts = executability.check([make_tool()], messages)
    assert verdicts[0].passed is False
    assert verdicts[0].rule == "R2.1"
    assert "not in the tool list" in verdicts[0].detail


def test_r2_2_fails_missing_required_param():
    messages = [
        {"role": "user", "content": "hi"},
        assistant_call("c1", "get_weather", json.dumps({})),
    ]
    verdicts = executability.check([make_tool()], messages)
    assert verdicts[0].passed is False
    assert verdicts[0].rule == "R2.2"
    assert "missing required parameter(s): city" in verdicts[0].detail


def test_r2_2_fails_null_required_param():
    messages = [
        {"role": "user", "content": "hi"},
        assistant_call("c1", "get_weather", json.dumps({"city": None})),
    ]
    verdicts = executability.check([make_tool()], messages)
    assert verdicts[0].passed is False
    assert verdicts[0].rule == "R2.2"


def test_r2_2_fails_unparseable_arguments():
    # Neutral-input decision: a JSON-string arguments slot that does not
    # decode to an object fails R2.2 (required parameters cannot be checked).
    messages = [
        {"role": "user", "content": "hi"},
        assistant_call("c1", "get_weather", "{not json"),
    ]
    verdicts = executability.check([make_tool()], messages)
    assert verdicts[0].passed is False
    assert verdicts[0].rule == "R2.2"
    assert "not a well-formed JSON object" in verdicts[0].detail

    messages[1] = assistant_call("c1", "get_weather", "[1, 2]")
    verdicts = executability.check([make_tool()], messages)
    assert verdicts[0].rule == "R2.2"
    assert verdicts[0].passed is False


def test_r2_3_fails_type_mismatch():
    tool = make_tool(
        parameters={"days": ParamSpec(type="integer", description="Forecast days.")},
        required=["days"],
    )
    messages = [
        {"role": "user", "content": "hi"},
        assistant_call("c1", "get_weather", json.dumps({"days": "five"})),
    ]
    verdicts = executability.check([tool], messages)
    assert verdicts[0].passed is False
    assert verdicts[0].rule == "R2.3"
    assert "does not match declared type 'integer'" in verdicts[0].detail


def test_r2_3_fails_bool_bound_to_integer():
    tool = make_tool(
        parameters={"days": ParamSpec(type="integer")}, required=["days"]
    )
    messages = [
        {"role": "user", "content": "hi"},
        assistant_call("c1", "get_weather", json.dumps({"days": True})),
    ]
    verdicts = executability.check([tool], messages)
    assert verdicts[0].passed is False
    assert verdicts[0].rule == "R2.3"


def test_r2_3_fails_pattern_mismatch():
    tool = make_tool(
        parameters={
            "city": ParamSpec(type="string", description="City name.", pattern="^[A-Z][a-z]+$")
        },
        required=["city"],
    )
    messages = [
        {"role": "user", "content": "hi"},
        assistant_call("c1", "get_weather", json.dumps({"city": "paris"})),
    ]
    verdicts = executability.check([tool], messages)
    assert verdicts[0].passed is False
    assert verdicts[0].rule == "R2.3"
    assert "does not match declared pattern" in verdicts[0].detail


def test_r2_3_fails_enum_mismatch():
    tool = make_tool(
        parameters={"unit": ParamSpec(type="string", enum=["celsius", "fahrenheit"])},
        required=["unit"],
    )
    messages = [
        {"role": "user", "content": "hi"},
        assistant_call("c1", "get_weather", json.dumps({"unit": "kelvin"})),
    ]
    verdicts = executability.check([tool], messages)
    assert verdicts[0].passed is False
    assert verdicts[0].rule == "R2.3"
    assert "not in declared enum" in verdicts[0].detail


# ---------------------------------------------------------------------------
# R3 -- Dialog Correctness
# ---------------------------------------------------------------------------


def test_r3_passes_clean_dialog():
    verdicts = dialog_correctness.check(good_messages())
    assert len(verdicts) == 1
    assert verdicts[0].passed is True
    assert verdicts[0].rule == "R3"
    assert verdicts[0].aspect == "dialog_correctness"
    # No tokenizer injected -> the char-estimate fallback is recorded.
    assert "CHARS_PER_TOKEN fallback" in verdicts[0].detail


def test_r3_1_fails_missing_content():
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant"},  # no content key at all
    ]
    verdicts = dialog_correctness.check(messages)
    assert first_failed_rule(verdicts) == "R3.1"
    assert "missing necessary field 'content'" in failed_rules(verdicts)[0].detail


def test_r3_1_fails_null_content():
    # OpenAI producers sometimes emit content=None; the neutral contract
    # requires a (possibly empty) string.
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": None},
    ]
    verdicts = dialog_correctness.check(messages)
    assert first_failed_rule(verdicts) == "R3.1"


def test_r3_1_fails_invalid_role():
    messages = [{"role": "bot", "content": "hello there"}]
    verdicts = dialog_correctness.check(messages)
    assert first_failed_rule(verdicts) == "R3.1"
    assert "invalid role 'bot'" in failed_rules(verdicts)[0].detail


def test_r3_1_fails_misplaced_tool_calls():
    messages = [
        {"role": "user", "content": "hi", "tool_calls": [{"id": "c1"}]},
    ]
    verdicts = dialog_correctness.check(messages)
    assert first_failed_rule(verdicts) == "R3.1"
    assert "user role carries tool_calls" in failed_rules(verdicts)[0].detail


def test_r3_1_fails_tool_role_with_tool_calls():
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "tool", "tool_call_id": "c1", "content": "x", "tool_calls": [{"id": "c1"}]},
    ]
    verdicts = dialog_correctness.check(messages)
    assert first_failed_rule(verdicts) == "R3.1"


def test_r3_2_fails_overlong_response():
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "x" * 40},  # 40 // 4 = 10 est. tokens
    ]
    verdicts = dialog_correctness.check(messages, max_response_length=5)
    assert first_failed_rule(verdicts) == "R3.2"
    assert "response too long: 10 chars/4" in failed_rules(verdicts)[0].detail


def test_r3_2_fails_with_tokenizer_unit():
    class _Tok:
        def __call__(self, text, return_tensors=None):
            class _Out:
                input_ids = text.split()

            return _Out()

    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "one two three four"},
    ]
    verdicts = dialog_correctness.check(messages, max_response_length=3, tokenizer=_Tok())
    assert first_failed_rule(verdicts) == "R3.2"
    assert "4 tokens" in failed_rules(verdicts)[0].detail


def test_r3_3_fails_invalid_characters():
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "broken \x00 reply"},
    ]
    verdicts = dialog_correctness.check(messages)
    assert first_failed_rule(verdicts) == "R3.3"
    assert "U+0000" in failed_rules(verdicts)[0].detail

    messages[1] = {"role": "assistant", "content": "broken \ufffd reply"}
    verdicts = dialog_correctness.check(messages)
    assert first_failed_rule(verdicts) == "R3.3"
    assert "U+FFFD" in failed_rules(verdicts)[0].detail


def test_r3_4_fails_mixed_language():
    # Latin + Han spans: unified Han ideographs bucket as "other" under the
    # ported name-substring classifier (see the R4.2 quirk test), so the two
    # >=10% shares are latin + other.
    messages = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": (
                "The weather forecast for tomorrow looks quite sunny and warm overall "
                "明天的天气预报显示晴朗温暖适合户外出行活动"
            ),
        },
    ]
    verdicts = dialog_correctness.check(messages)
    assert first_failed_rule(verdicts) == "R3.4"
    assert "mixed-language" in failed_rules(verdicts)[0].detail


def test_r3_5_fails_mid_code_fence():
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "Here is the code:\n```python\nprint(1)"},
    ]
    verdicts = dialog_correctness.check(messages)
    assert first_failed_rule(verdicts) == "R3.5"
    assert "ends mid-code-fence" in failed_rules(verdicts)[0].detail


def test_r3_5_fails_open_brace_and_mid_tool_call_list():
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "The result payload was {"},
    ]
    assert first_failed_rule(dialog_correctness.check(messages)) == "R3.5"

    messages[1] = {"role": "assistant", "content": "I will call [get_weather("}
    verdicts = dialog_correctness.check(messages)
    assert first_failed_rule(verdicts) == "R3.5"
    assert "mid-tool-call-list" in failed_rules(verdicts)[0].detail


# ---------------------------------------------------------------------------
# R4 -- Data Sample Consistency
# ---------------------------------------------------------------------------


def test_r4_passes_consistent_sample():
    messages = [
        {"role": "user", "content": "Weather in Paris?"},
        assistant_call("c1", "get_weather", json.dumps({"city": "Paris"})),
        tool_msg("c1", '{"temp": 20}', name="get_weather"),
        {"role": "assistant", "content": "It is 20 degrees today."},
    ]
    verdicts = consistency.check([make_tool()], messages, SYSTEM_PROMPT)
    assert len(verdicts) == 1 and verdicts[0].passed is True and verdicts[0].rule == "R4"


def test_r4_1_fails_name_mismatch():
    messages = [
        {"role": "user", "content": "Weather in Paris?"},
        assistant_call("c1", "get_weather", json.dumps({"city": "Paris"})),
        tool_msg("c1", '{"temp": 20}', name="get_forecast"),  # wrong API name
        {"role": "assistant", "content": "It is 20 degrees today."},
    ]
    verdicts = consistency.check([make_tool()], messages, SYSTEM_PROMPT)
    assert first_failed_rule(verdicts) == "R4.1"
    assert "API name mismatch" in failed_rules(verdicts)[0].detail


def test_r4_1_skips_unnamed_tool_messages():
    # A tool message without the optional "name" slot is skipped, exactly as
    # the source skips tool_responses entries without an "api_name" key.
    messages = [
        {"role": "user", "content": "Weather in Paris?"},
        assistant_call("c1", "get_weather", json.dumps({"city": "Paris"})),
        tool_msg("c1", '{"temp": 20}'),
        {"role": "assistant", "content": "It is 20 degrees today."},
    ]
    verdicts = consistency.check([make_tool()], messages, SYSTEM_PROMPT)
    assert not any(rv.rule == "R4.1" and not rv.passed for rv in verdicts)


def test_r4_2_tool_list_closure_fires():
    messages = [
        {"role": "user", "content": "Weather in Paris?"},
        assistant_call("c1", "unknown_tool", json.dumps({"city": "Paris"})),
        tool_msg("c1", "{}", name="unknown_tool"),
        {"role": "assistant", "content": "Done."},
    ]
    verdicts = consistency.check([make_tool()], messages, SYSTEM_PROMPT)
    fired = {rv.rule for rv in failed_rules(verdicts)}
    assert "R4.2.tool_list_closure" in fired


def test_r4_2_call_format_conformance_fires():
    messages = [
        {"role": "user", "content": "Weather in Paris?"},
        assistant_call("c1", "", json.dumps({})),
    ]
    verdicts = consistency.check([make_tool()], messages, SYSTEM_PROMPT)
    fired = [rv for rv in failed_rules(verdicts) if rv.rule == "R4.2.call_format_conformance"]
    assert any("missing/invalid api_name" in rv.detail for rv in fired)

    messages = [
        {"role": "user", "content": "Weather in Paris?"},
        assistant_call("c1", "get_weather", "[1, 2]"),
    ]
    verdicts = consistency.check([make_tool()], messages, SYSTEM_PROMPT)
    fired = [rv for rv in failed_rules(verdicts) if rv.rule == "R4.2.call_format_conformance"]
    assert any("arguments is not a dict" in rv.detail for rv in fired)


def test_r4_2_declared_language_conformance_fires():
    system_prompt = "You must always respond in Chinese when answering the user."
    messages = [
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "content": "The weather in Paris is sunny and warm today."},
    ]
    verdicts = consistency.check([make_tool()], messages, system_prompt)
    assert first_failed_rule(verdicts) == "R4.2.declared_language_conformance"


def test_r4_2_declared_language_passes_when_matching():
    system_prompt = "You must always reply in English when answering the user."
    messages = [
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "content": "The weather in Paris is sunny and warm today."},
    ]
    verdicts = consistency.check([make_tool()], messages, system_prompt)
    assert not any(rv.rule.startswith("R4.2") and not rv.passed for rv in verdicts)


def test_r4_2_han_ideographs_bucket_as_other_source_quirk():
    # Source quirk preserved verbatim: the ported _script_bucket classifies by
    # substring of the unicodedata NAME, and unified Han ideographs are named
    # "CJK UNIFIED IDEOGRAPH-XXXX" -- which contains no "HAN"/"HIRAGANA"/
    # "KATAKANA"/"HANGUL" substring -- so pure-Chinese text buckets as
    # "other", and its plurality never equals the "cjk" declared language.
    system_prompt = "You must always respond in Chinese when answering the user."
    messages = [
        {"role": "user", "content": "巴黎天气如何？"},
        {"role": "assistant", "content": "今天巴黎的天气晴朗温暖，适合出行。"},
    ]
    verdicts = consistency.check([make_tool()], messages, system_prompt)
    assert first_failed_rule(verdicts) == "R4.2.declared_language_conformance"


def test_r4_2_no_tool_use_declaration_fires():
    system_prompt = "You have no tools available for this task."
    messages = [
        {"role": "user", "content": "hi"},
        assistant_call("c1", "get_weather", json.dumps({"city": "Paris"})),
    ]
    verdicts = consistency.check([], messages, system_prompt)
    fired = {rv.rule for rv in failed_rules(verdicts)}
    assert "R4.2.no_tool_use_declaration" in fired


def test_r4_3_fails_first_role_not_user():
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "assistant", "content": "Hello, how can I help you today?"},
    ]
    verdicts = consistency.check([make_tool()], messages, SYSTEM_PROMPT)
    assert first_failed_rule(verdicts) == "R4.3"
    assert "expected 'user'" in failed_rules(verdicts)[0].detail


def test_r4_3_fails_tool_not_preceded_by_call():
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "Let me check."},
        tool_msg("c1", "result"),
    ]
    verdicts = consistency.check([make_tool()], messages, SYSTEM_PROMPT)
    fired = [rv for rv in failed_rules(verdicts) if rv.rule == "R4.3"]
    assert fired and "not immediately preceded by an assistant tool-call turn" in fired[0].detail


def test_r4_3_fails_tool_not_followed_by_assistant():
    messages = [
        {"role": "user", "content": "hi"},
        assistant_call("c1", "get_weather", json.dumps({"city": "Paris"})),
        tool_msg("c1", '{"temp": 20}'),
        {"role": "user", "content": "thanks"},
    ]
    verdicts = consistency.check([make_tool()], messages, SYSTEM_PROMPT)
    fired = [rv for rv in failed_rules(verdicts) if rv.rule == "R4.3"]
    assert fired and "not immediately followed by an assistant turn (got 'user')" in fired[0].detail


def test_r4_3_allows_parallel_tool_messages():
    # One assistant turn with two parallel calls -> two consecutive tool
    # messages -> one collapsed logical tool turn (re-targeting decision).
    messages = [
        {"role": "user", "content": "Weather in Paris and Lyon?"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": json.dumps({"city": "Paris"})}},
                {"id": "c2", "type": "function", "function": {"name": "get_weather", "arguments": json.dumps({"city": "Lyon"})}},
            ],
        },
        tool_msg("c1", '{"temp": 20}'),
        tool_msg("c2", '{"temp": 22}'),
        {"role": "assistant", "content": "Paris is 20 degrees and Lyon is 22 degrees."},
    ]
    verdicts = consistency.check([make_tool()], messages, SYSTEM_PROMPT)
    assert not any(rv.rule == "R4.3" and not rv.passed for rv in verdicts)


def test_r4_4_fails_count_mismatch():
    messages = [
        {"role": "user", "content": "hi"},
        assistant_call("c1", "get_weather", json.dumps({"city": "Paris"})),
        {"role": "assistant", "content": "Never mind, I cannot check that."},
    ]
    verdicts = consistency.check([make_tool()], messages, SYSTEM_PROMPT)
    fired = [rv for rv in failed_rules(verdicts) if rv.rule == "R4.4"]
    assert fired and "count mismatch: 1 calls vs 0 responses" in fired[0].detail


def test_r4_4_fails_response_before_call():
    messages = [
        {"role": "user", "content": "hi"},
        tool_msg("c0", "orphan result"),
        assistant_call("c1", "get_weather", json.dumps({"city": "Paris"})),
        tool_msg("c1", '{"temp": 20}'),
        {"role": "assistant", "content": "It is 20 degrees."},
    ]
    verdicts = consistency.check([make_tool()], messages, SYSTEM_PROMPT)
    fired = [rv for rv in failed_rules(verdicts) if rv.rule == "R4.4"]
    assert any("precedes first tool_call" in rv.detail for rv in fired)


# ---------------------------------------------------------------------------
# RuleLayer aggregate + convenience entry
# ---------------------------------------------------------------------------


def test_rule_layer_good_sample_passes():
    verdict = RuleLayer().verify(RuleSample(tools=[make_tool()], messages=good_messages()))
    assert verdict.passed is True
    assert verdict.aspect_verdicts == []
    assert [rv.rule for rv in verdict.rule_verdicts] == ["R1", "R2", "R3", "R4"]
    assert all(rv.passed for rv in verdict.rule_verdicts)


def test_rule_layer_failing_sample_aggregates_conjunctively():
    # One R2.2 violation is enough to fail the whole sample (conjunctive).
    messages = [
        {"role": "user", "content": "hi"},
        assistant_call("c1", "get_weather", json.dumps({})),  # missing required
        tool_msg("c1", '{"temp": 20}'),
        {"role": "assistant", "content": "It is 20 degrees today."},
    ]
    verdict = RuleLayer().verify(RuleSample(tools=[make_tool()], messages=messages))
    assert verdict.passed is False
    assert "R2.2: API 'get_weather' missing required parameter(s): city" in verdict.failures


def test_rule_layer_resolves_system_prompt_from_message():
    # system_prompt field left empty -> resolved from the first system
    # message; the no-tool-use constraint then fires.
    messages = [
        {"role": "system", "content": "You have no tools available for this task."},
        {"role": "user", "content": "hi"},
        assistant_call("c1", "get_weather", json.dumps({"city": "Paris"})),
    ]
    verdict = RuleLayer().verify(RuleSample(tools=[], messages=messages))
    assert verdict.passed is False
    assert any(f.startswith("R4.2.no_tool_use_declaration") for f in verdict.failures)


def test_rule_layer_rejects_wrong_sample_type():
    with pytest.raises(TypeError):
        RuleLayer().verify("not a sample")


def test_verify_rules_convenience():
    verdict = verify_rules([make_tool()], good_messages(), SYSTEM_PROMPT)
    assert verdict.passed is True
    # kwargs pass through to RuleLayer.
    verdict = verify_rules([make_tool()], good_messages(), SYSTEM_PROMPT, max_response_length=1)
    assert verdict.passed is False
    assert any(f.startswith("R3.2") for f in verdict.failures)


def test_rule_layer_empty_sample_fails_r4_3_like_toolace():
    # ToolACE's R4.3 flags an empty dialog ("dialog is empty"); the aggregate
    # is conjunctive so the empty sample fails. (R1/R2 contribute nothing --
    # vacuously satisfied -- and R3 emits its passed verdict.)
    verdict = RuleLayer().verify(RuleSample())
    assert verdict.passed is False
    rules = [(rv.rule, rv.passed) for rv in verdict.rule_verdicts]
    assert ("R3", True) in rules
    assert ("R4.3", False) in rules


# ---------------------------------------------------------------------------
# Round-trip sanity: legacy ToolACE ApiDef -> ToolSpec -> new R1
# (skipped once the legacy ToolACE implementation is removed post-migration)
# ---------------------------------------------------------------------------

_REPO = pathlib.Path(__file__).resolve().parents[1]
_LEGACY_SRC = _REPO / "ToolACE" / "src"

_legacy_available = _LEGACY_SRC.is_dir()
if _legacy_available and str(_LEGACY_SRC) not in sys.path:
    sys.path.insert(0, str(_LEGACY_SRC))

if _legacy_available:
    from toolace.dlv.rules import api_definition as legacy_api_definition  # noqa: E402
    from toolace.schemas import ApiDef  # noqa: E402

else:
    # Legacy tree removed: define do-nothing stand-ins so the module still
    # collects; every test below is skipped via the marker.
    legacy_api_definition = None  # type: ignore[assignment]
    ApiDef = None  # type: ignore[assignment]

pytestmark_legacy_roundtrip = pytest.mark.skipif(
    not _legacy_available, reason="legacy ToolACE implementation removed post-migration"
)


def _good_apidef() -> dict:
    return {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string", "description": "City name."}},
        },
        "required": ["city"],
        "returns": {"type": "object"},
    }


@pytestmark_legacy_roundtrip
def test_roundtrip_good_apidef_passes_both_r1():
    apidef = _good_apidef()
    legacy_verdict = legacy_api_definition.check(ApiDef.from_json(apidef))
    new_verdict = api_definition.check(toolace_apidef_to_toolspec(apidef))
    assert legacy_verdict.passed is True
    assert new_verdict.passed is True
    assert new_verdict.rule == legacy_verdict.rule == "R1"


@pytestmark_legacy_roundtrip
def test_roundtrip_failing_apidef_fires_same_rule_id():
    # A non-Draft-7 type name ("float") fails legacy R1.1 on the ApiDef and,
    # after conversion, fails the ported R1.1 with the same rule id.
    apidef = _good_apidef()
    apidef["parameters"] = {
        "type": "object",
        "properties": {"limit": {"type": "float", "description": "Row limit."}},
    }
    apidef["required"] = []
    legacy_verdict = legacy_api_definition.check(ApiDef.from_json(apidef))
    new_verdict = api_definition.check(toolace_apidef_to_toolspec(apidef))
    assert legacy_verdict.passed is False and legacy_verdict.rule == "R1.1"
    assert new_verdict.passed is False and new_verdict.rule == "R1.1"


@pytestmark_legacy_roundtrip
def test_roundtrip_blank_description_is_backfilled_by_adapter():
    # DOCUMENTED adapter leniency (legacy_adapters._coerce_description): a
    # blank legacy description fails legacy R1.2, but the canonical adapter
    # back-fills it with the tool name (ToolSpec.description has
    # min_length=1), so the converted spec PASSES the ported R1. This pins
    # the divergence instead of silently ignoring it.
    apidef = _good_apidef()
    apidef["description"] = ""
    legacy_verdict = legacy_api_definition.check(ApiDef.from_json(apidef))
    assert legacy_verdict.passed is False and legacy_verdict.rule == "R1.2"

    spec = toolace_apidef_to_toolspec(apidef)
    assert spec.description == "get_weather"  # back-filled with the name
    new_verdict = api_definition.check(spec)
    assert new_verdict.passed is True


def test_roundtrip_blank_description_directly_on_toolspec_fails_r1_2():
    # A whitespace-only description that DID make it into a ToolSpec (bypassing
    # the adapter, which only guards empty/blank legacy values by back-fill)
    # still fails R1.2 -- the check itself is ported intact.
    tool = ToolSpec(
        name="get_weather",
        description=" ",
        interface=Interface(parameters={}, required=[], returns={}),
    )
    verdict = api_definition.check(tool)
    assert verdict.passed is False and verdict.rule == "R1.2"
