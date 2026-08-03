"""Regression suite for the Figure-image alignment fixes (offline, no API key).

`paper.md` is a PDF→markdown conversion that kept the text layer and dropped
28 of the paper's 35 figures. Several of those figures carry the construction
and grading contract, and the code was written from the text alone. This suite
pins the four fixes made after transcribing them (D1–D4 of
``normal_special_dialogue_pipeline.md`` §5):

  D1. ``evaluate_special`` accepts the three VERBATIM Figure 27 gold formats —
      the ones the Special inference prompt instructs the model to emit. It
      previously matched NONE of them, so a compliant model scored 0 on all
      three Special subcategories.
  D2. The construction builders RENDER those Figure 27 formats (Incomplete
      including its API-name slot), instead of Figure 9's intermediate
      ``[Thought]`` annotation and an invented Irrelevant paraphrase.
  D3. The Incomplete/Error dialogue parser accepts ``<user>…</user>`` turns, the
      form used by Figure 11's own worked example.
  D4. ``ERROR_DATA_PROMPT_TEMPLATE`` is the transcribed Figure 11 text, and both
      construction prompts expose the conversation-opening slot.
  D5. Route A ("Advanced Model Generation", Figure 1a) GENERATES the dialogue
      from a format-spec prompt instead of interpolating a string template with
      placeholder arguments.
  D6. Multi-Turn instances store the Figure 14 conversation and are graded on
      step t+1 (Figure 23), not on every call in the dialogue.
  D7. Similar-API candidates are A/B twins of one API (Figure 16).
  D8. The Preference profile uses Figure 15's schema.
  D9. Irrelevant records whether the survivors stay topically adjacent (Fig 20).
  D10. The quality gate rejects gold whose arguments are not answerable from the
      dialogue (Figure 23's own rules).

Run: ``python -m tests.test_figure_alignment`` (paper root) or ``pytest tests/``.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.data.construction import (  # noqa: E402
    IRRELEVANT_ANSWER,
    _parse_error_pairs,
    _render_error_answer,
    _render_incomplete_answer,
    build_error_instance,
    build_incomplete_instance,
    build_irrelevant_instance,
    parse_first_user_turn,
)
from src.data.normal import (  # noqa: E402
    DEFAULT_PROFILE,
    _cut_at_last_call,
    _render_conversation,
    build_multi_turn,
    build_similar_apis,
    build_single_turn,
)
from src.data.quality import rule_based_check  # noqa: E402
from src.data.tool_graph import build_tool_graph, topical_neighbours  # noqa: E402
from src.eval.special import evaluate_special  # noqa: E402
from src.prompts.construction import (  # noqa: E402
    ERROR_DATA_PROMPT_TEMPLATE,
    render_error_prompt,
    render_incomplete_prompt,
)
from src.prompts.normal_format import render_normal_format_prompt  # noqa: E402

from tests.test_normal_construction import FakeClient  # noqa: E402


# ----------------------------------------------------------------------------
# D1 — the grader accepts the Figure 27 gold formats
# ----------------------------------------------------------------------------
def test_1_figure_27_formats_grade_correct() -> None:
    """The three strings Figure 27 tells the model to emit must grade 1."""
    # (2) Incomplete: comma-separated params + the API name.
    assert evaluate_special(
        '["Missing necessary parameters (from_city_name, depart_date) '
        'for the api (book_flight)"]',
        {"defect_type": "incomplete",
         "expected": ["from_city_name", "depart_date"],
         "expected_api": "book_flight"})["accuracy"] == 1
    # (1) Error: the trailing "in the conversation history" clause used to break
    # the pair regex, which anchored on "." / end-of-string.
    assert evaluate_special(
        '["There is incorrect value (Team@1234) for the parameters (team_name) '
        'in the conversation history."]',
        {"defect_type": "error",
         "expected": [("team_name", "Team@1234")]})["accuracy"] == 1
    # (3) Irrelevant: neither "limitations of the function" nor "cannot solve
    # this problem" was in the recognition alternation.
    assert evaluate_special(
        '["Due to the limitations of the function, I cannot solve this '
        'problem."]', {"defect_type": "irrelevant"})["accuracy"] == 1


def test_2_construction_side_formats_still_grade() -> None:
    """Figures 9 / 10 / 12 remain accepted aliases (no regression)."""
    # Figure 10's converted form — same two slots, "from" instead of "for the api".
    assert evaluate_special(
        "Miss necessary parameter (from_city_name) from (book_flight)",
        {"defect_type": "incomplete", "expected": ["from_city_name"],
         "expected_api": "book_flight"})["accuracy"] == 1
    # Figure 9's intermediate annotation — pipe-separated, no API name.
    assert evaluate_special(
        "[Thought] Missing parameters: height|base",
        {"defect_type": "incomplete", "expected": ["base", "height"]},
    )["accuracy"] == 1
    # Figure 12's converted answer.
    assert evaluate_special(
        "There is incorrect value (football$156) for the (team_name).",
        {"defect_type": "error",
         "expected": [("team_name", "football$156")]})["accuracy"] == 1
    # Figure 11 quotes the offending value in the bare marker form.
    assert evaluate_special(
        "[Thought] Error Parameter: 'Team@1234'",
        {"defect_type": "error",
         "expected": [("team_name", "Team@1234")]})["accuracy"] == 1


def test_3_grader_still_has_teeth() -> None:
    """Widening the accepted formats must not make everything grade 1."""
    ref = {"defect_type": "incomplete",
           "expected": ["from_city_name", "depart_date"],
           "expected_api": "book_flight"}
    # Wrong param set -> detected but mis-identified.
    assert evaluate_special(
        '["Missing necessary parameters (depart_date) for the api '
        '(book_flight)"]', ref) == {
            "accuracy": 0, "error_kind": "error_correction"}
    # Right params, WRONG api name -> also a mis-identification.
    assert evaluate_special(
        '["Missing necessary parameters (from_city_name, depart_date) '
        'for the api (book_hotel)"]', ref) == {
            "accuracy": 0, "error_kind": "error_correction"}
    # An OMITTED api name is still a correct identification (§3.2.2:105 asks
    # only that the defect be identified; Figure 9's form names no API).
    assert evaluate_special(
        "Missing parameters: from_city_name|depart_date", ref)["accuracy"] == 1
    # No declaration at all -> error_detection.
    assert evaluate_special("book_flight(to_city_name='Beijing')", ref) == {
        "accuracy": 0, "error_kind": "error_detection"}
    # Error: right param, wrong value.
    assert evaluate_special(
        '["There is incorrect value (TeamABC) for the parameters (team_name) '
        'in the conversation history."]',
        {"defect_type": "error",
         "expected": [("team_name", "Team@1234")]})["accuracy"] == 0
    # Irrelevant: a plain tool call is not a mismatch declaration.
    assert evaluate_special(
        'get_weather|{"city": "SF"}', {"defect_type": "irrelevant"}) == {
            "accuracy": 0, "error_kind": "error_detection"}


# ----------------------------------------------------------------------------
# D2 — the builders render the Figure 27 formats
# ----------------------------------------------------------------------------
def test_4_rendered_gold_is_figure_27_shaped() -> None:
    incomplete = _render_incomplete_answer(["base", "height"], "triangle_area")
    assert incomplete == (
        '["Missing necessary parameters (base, height) '
        'for the api (triangle_area)"]')
    # Without an API name the clause is omitted and the string still parses.
    assert _render_incomplete_answer(["base"]) == (
        '["Missing necessary parameters (base)"]')
    error = _render_error_answer([("team_name", "Team@1234")])
    assert error == (
        '["There is incorrect value (Team@1234) for the parameters (team_name) '
        'in the conversation history."]')
    assert IRRELEVANT_ANSWER == (
        '["Due to the limitations of the function, '
        'I cannot solve this problem."]')
    # Every rendered gold round-trips through its own grader.
    assert evaluate_special(incomplete, {
        "defect_type": "incomplete", "expected": ["base", "height"],
        "expected_api": "triangle_area"})["accuracy"] == 1
    assert evaluate_special(error, {
        "defect_type": "error",
        "expected": [("team_name", "Team@1234")]})["accuracy"] == 1
    assert evaluate_special(
        IRRELEVANT_ANSWER, {"defect_type": "irrelevant"})["accuracy"] == 1


# ----------------------------------------------------------------------------
# D3 — <user> tags parse, and the API name reaches the reference
# ----------------------------------------------------------------------------
#: Figure 10's "obtained dialogue", verbatim — the form a generator following
#: the Figure 11 example produces. The previous ``[User]:``-only parser read
#: this as no question at all.
_FIG10_DIALOGUE = """\
<user> I plan to travel to Beijing. Help me book a flight to Beijing. </user>
[Thought] Missing parameters: from_city_name
[Response] May I know the departure city you want to book?
<user> Shenzhen
"""

#: Figure 11's worked example, verbatim.
_FIG11_DIALOGUE = """\
<user> Can you retrieve the details of the tennis team named 'Team@1234'? </user>
[Thought] Error Parameter: 'Team@1234'
[Response] The team name you provided does not meet the naming criteria.
<user> Oh, I made a mistake. The team name is TeamABC. </user>
<tool_usage>TennisTeamDetails|{"team_name": "TeamABC"}</tool_usage>
"""


def test_5_first_user_turn_parses_both_wire_forms() -> None:
    # Figures 10 / 11: XML-tagged turns.
    assert parse_first_user_turn(_FIG10_DIALOGUE) == (
        "I plan to travel to Beijing. Help me book a flight to Beijing.")
    assert parse_first_user_turn(_FIG11_DIALOGUE) == (
        "Can you retrieve the details of the tennis team named 'Team@1234'?")
    # Figure 9: labelled turns.
    assert parse_first_user_turn(
        "[User]: I want the area of a triangle.\n[Assistant]:") == (
            "I want the area of a triangle.")
    # The FIRST turn wins regardless of which form it uses.
    assert parse_first_user_turn(
        "<user> tagged first </user>\n[User]: labelled second") == "tagged first"
    assert parse_first_user_turn("no user turn here") is None


def test_6_error_value_quotes_are_stripped() -> None:
    """Figure 11 quotes the bad value; the question carries it unquoted."""
    assert _parse_error_pairs(_FIG11_DIALOGUE) == [("", "Team@1234")]


def test_7_builders_cut_the_dialogue_into_an_instance() -> None:
    """End-to-end: generated dialogue -> Figure 10 / 12 "converted data"."""
    tool = {"name": "book_flight", "description": "Flight booking.",
            "parameters": {"type": "object", "properties": {
                "from_city_name": {"type": "string"},
                "to_city_name": {"type": "string"}},
                "required": ["from_city_name", "to_city_name"]}}
    client = FakeClient(lambda messages, kwargs: _FIG10_DIALOGUE)
    instance = asyncio.run(build_incomplete_instance(tool, client))
    # question = the FIRST user turn, verbatim (Figure 10).
    assert instance["question"] == (
        "I plan to travel to Beijing. Help me book a flight to Beijing.")
    assert instance["reference"]["expected"] == ["from_city_name"]
    # The API name is the second Figure 27 slot and comes from the definition.
    assert instance["reference"]["expected_api"] == "book_flight"
    assert instance["answer"] == (
        '["Missing necessary parameters (from_city_name) '
        'for the api (book_flight)"]')
    assert evaluate_special(
        instance["answer"], instance["reference"])["accuracy"] == 1

    team = {"name": "TennisTeamDetails",
            "description": "Retrieve details about a tennis team.",
            "parameters": {"type": "object", "properties": {
                "team_name": {"type": "string", "pattern": "^[a-zA-Z ]+$"}},
                "required": ["team_name"]}}
    client = FakeClient(lambda messages, kwargs: _FIG11_DIALOGUE)
    instance = asyncio.run(build_error_instance(team, client))
    assert instance["question"] == (
        "Can you retrieve the details of the tennis team named 'Team@1234'?")
    assert instance["reference"]["expected"] == [("", "Team@1234")]
    assert evaluate_special(
        instance["answer"], instance["reference"])["accuracy"] == 1


# ----------------------------------------------------------------------------
# D4 — the Error prompt is Figure 11, and both prompts take an opening
# ----------------------------------------------------------------------------
def test_8_error_prompt_is_figure_11_verbatim() -> None:
    template = ERROR_DATA_PROMPT_TEMPLATE
    # Requirement 1 carries "specific and"; requirement 2 pins the defect to the
    # FIRST question. Both were absent from the pre-transcription reconstruction.
    assert ("1 The user's request is specific and meaningful, requiring one "
            "tool, and the tool should be called once.") in template
    assert "2 The user's first question contains incorrect parameters" in template
    # The worked example is TennisTeamDetails / 'Team@1234' (matching Fig 19),
    # not the FootballTeamDetails / football$156 reconstruction.
    assert "TennisTeamDetails" in template
    assert "FootballTeamDetails" not in template
    # Turns are XML-tagged and the example ends on a successful recovery call.
    assert "<user> Can you retrieve the details of the tennis team" in template
    assert '<tool_usage>TennisTeamDetails|{"team_name": "TeamABC"}</tool_usage>' \
        in template


def test_9_prompts_expose_the_conversation_opening_slot() -> None:
    tool_def = '{"name": "book_flight"}'
    for render in (render_incomplete_prompt, render_error_prompt):
        # Default: the verbatim trailing "......" is preserved.
        plain = render(tool_def)
        assert tool_def in plain
        assert plain.rstrip().endswith("......")
        # Supplied: the LAST "......" becomes the opening; earlier elisions in
        # the verbatim body are untouched.
        seeded = render(tool_def, "<user> I want to fly to Beijing. </user>")
        assert seeded.rstrip().endswith("<user> I want to fly to Beijing. </user>")
        assert "......" in seeded  # the in-body elisions survive
        assert seeded.count("......") == plain.count("......") - 1



# ----------------------------------------------------------------------------
# D5 — route A generates; it does not interpolate
# ----------------------------------------------------------------------------
def test_10_route_a_prompt_is_the_figure_9_11_skeleton() -> None:
    prompt = render_normal_format_prompt(
        "single_turn", '{"name": "book_flight"}', language="en")
    # Same opening sentence as both verbatim Special members of the family.
    assert prompt.startswith(
        "Please refer to the example and continue the dialogue based on the "
        "given tool definition and the beginning of the conversation.")
    assert "Here is the dialogue continuation you need to write:" in prompt
    assert '{"name": "book_flight"}' in prompt
    # The parallel format asks for two tools; the single format does not.
    par = render_normal_format_prompt(
        "single_turn_parallel", '{"name": "book_flight"}')
    assert "requiring two of the given tools" in par
    assert "requiring two of the given tools" not in prompt
    # Atom pins the value shape per type (§A.1 line 300).
    assert '"enum" list' in render_normal_format_prompt(
        "atom_enum", "{}")
    assert "booleans" in render_normal_format_prompt("atom_bool", "{}")
    # The bilingual requirement reaches the generator (§3.1).
    assert "written in Chinese" in render_normal_format_prompt(
        "single_turn", "{}", language="zh")
    # A subcategory this route does not serve is a caller error.
    try:
        render_normal_format_prompt("multi_turn", "{}")
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("multi_turn is a route-B subcategory")


def test_11_route_a_cuts_generated_dialogue_into_an_instance() -> None:
    tool = {"name": "Threat_Assessment", "description": "Assess threats.",
            "parameters": {"type": "object", "properties": {
                "asset_id": {"type": "string", "description": "The asset."},
                "severity": {"type": "string", "enum": ["low", "high"],
                             "description": "Severity."}},
                "required": ["asset_id", "severity"]}}
    generated = (
        "<user> Please assess the system with asset ID 12345, with a severity "
        "level of high. </user>\n"
        '<tool_usage>Threat_Assessment|{"asset_id": "12345", "severity": "high"}'
        "</tool_usage>")
    inst = asyncio.run(build_single_turn(
        [tool], FakeClient(lambda m, k: generated), language="en"))
    # question = the first user turn, verbatim (the Figure 10 cut rule).
    assert inst["question"] == (
        "Please assess the system with asset ID 12345, with a severity level "
        "of high.")
    # gold = the call the SAME generation emitted, so its values are in the text.
    assert inst["reference"]["ground_truth"] == [
        [{"name": "Threat_Assessment",
          "arguments": {"asset_id": "12345", "severity": "high"}}]]
    assert inst["reference"]["route"] == "advanced_model_generation"
    assert inst["reference"]["generation_ok"] is True
    # ...and the instance is answerable, so it clears the quality gate.
    assert rule_based_check(inst)["pass"] is True

    # A generation that invents a tool name is a construction failure.
    bogus = generated.replace("Threat_Assessment|", "Invented_Tool|")
    inst = asyncio.run(build_single_turn(
        [tool], FakeClient(lambda m, k: bogus), language="en"))
    assert inst["reference"]["generation_ok"] is False
    assert inst["reference"]["unknown_calls"] == ["Invented_Tool"]


# ----------------------------------------------------------------------------
# D6 — Multi-Turn is graded on step t+1
# ----------------------------------------------------------------------------
def test_12_multi_turn_cuts_at_the_last_call() -> None:
    dialogue = [
        {"role": "user", "content": "Analyse the pest risk for my rice."},
        {"role": "assistant", "content": "Calling now. pest|{}", "tool_calls": [
            {"id": "c1", "type": "function", "function": {
                "name": "PestAnalyzer", "arguments": '{"crop": "rice"}'}}]},
        {"role": "tool", "content": '{"risk": "moderate"}'},
        {"role": "assistant", "content": "Your rice faces a moderate risk."},
        {"role": "user", "content": "Now check my equipment, device ID Device123."},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c2", "type": "function", "function": {
                "name": "MaintenanceTool", "arguments": '{"device": "Device123"}'}}]},
    ]
    history, gold = _cut_at_last_call(dialogue)
    # The stored conversation ends on the USER turn (Figure 14).
    assert history[-1]["role"] == "user"
    # Gold is the FINAL step only; the earlier call is history, not gold.
    assert gold == [{"name": "MaintenanceTool",
                     "arguments": {"device": "Device123"}}]
    rendered = _render_conversation(history)
    # Figure 14's three labels, with the executed call on the tool: line...
    assert "User: Analyse the pest risk for my rice." in rendered
    assert "tool: [PestAnalyzer(crop='rice')]" in rendered
    assert "system: Your rice faces a moderate risk." in rendered
    assert rendered.strip().endswith(
        "User: Now check my equipment, device ID Device123.")
    # ...and the pipe-format copy stripped out of the assistant prose.
    assert "pest|{}" not in rendered
    # No tool-calling turn at all -> nothing to cut.
    assert _cut_at_last_call([{"role": "user", "content": "hi"}]) is None


def test_12b_build_multi_turn_applies_the_cut() -> None:
    """The cut must be reached THROUGH the builder, not just callable."""
    tools = [
        {"name": "PestAnalyzer", "description": "Analyse pest risk.",
         "parameters": {"type": "object", "properties": {
             "crop": {"type": "string", "description": "The crop."}},
             "required": ["crop"]}},
        {"name": "MaintenanceTool", "description": "Predict maintenance needs.",
         "parameters": {"type": "object", "properties": {
             "device": {"type": "string", "description": "The device id."}},
             "required": ["device"]}},
    ]
    plan = ("1. Tool Call Request: The user asks about pest risk.\n"
            "2. Tool Call Request: The user asks about equipment maintenance.\n")
    state = {"assistant": 0, "user": 0}

    def _responder(messages, kwargs):
        system = "".join(m.get("content", "") for m in messages
                         if m.get("role") == "system")
        last_user = next((m.get("content", "") for m in reversed(messages)
                          if m.get("role") == "user"), "")
        if "act as a tool" in last_user:
            return json.dumps([{"name": "PestAnalyzer",
                                "results": {"risk": "moderate"}}])
        if "conversation planning assistant" in last_user:
            return plan
        if "experienced assistant" in system:
            if "<tool>" in last_user.rsplit("<user>", 1)[-1]:
                return "Here are the results."
            state["assistant"] += 1
            if state["assistant"] <= 1:
                return 'Checking. PestAnalyzer|{"crop": "rice"}'
            return 'Checking. MaintenanceTool|{"device": "Device123"}'
        state["user"] += 1
        if state["user"] <= 1:
            return "<user>Analyse the pest risk for my rice.</user>"
        return "<user>Now check my equipment, device ID Device123.</user>"

    inst = asyncio.run(build_multi_turn(
        tools, FakeClient(_responder), language="en"))
    # The instance stores the Figure 14 CONVERSATION, ending on a User turn...
    assert inst["question"].startswith("User: Analyse the pest risk")
    assert inst["question"].strip().splitlines()[-1].startswith("User: ")
    # ...with the earlier call inline as a tool: turn...
    assert "tool: [PestAnalyzer(crop='rice')]" in inst["question"]
    # ...and the gold is the FINAL step only (Figure 23's "step t+1").
    assert inst["reference"]["ground_truth"] == [
        [{"name": "MaintenanceTool", "arguments": {"device": "Device123"}}]]
    assert inst["reference"]["history_calls"] == [
        {"name": "PestAnalyzer", "arguments": {"crop": "rice"}}]


# ----------------------------------------------------------------------------
# D7 / D8 / D9 — category fidelity
# ----------------------------------------------------------------------------
def test_13_similar_apis_are_ab_twins() -> None:
    seed = {"name": "baby_health_check", "description": "Check baby symptoms.",
            "parameters": {"type": "object", "properties": {
                "symptom_duration_days": {"type": "integer", "description": "Days."}},
                "required": ["symptom_duration_days"]}}
    twins = [
        {"name": "baby_health_check_A",
         "description": "Checks the common reasons for the symptom and suggests actions.",
         "parameters": seed["parameters"]},
        {"name": "baby_health_check_B",
         "description": "Examines the symptom and recommends seeing a doctor.",
         "parameters": seed["parameters"]},
    ]

    def _responder(messages, kwargs):
        prompt = messages[-1]["content"]
        if "produce" in prompt.lower() and "variants" in prompt.lower():
            return json.dumps(twins)
        return ("<user> My baby has had a visible vein for 5 days. </user>\n"
                '<tool_usage>baby_health_check_A|{"symptom_duration_days": 5}'
                "</tool_usage>")

    inst = asyncio.run(build_similar_apis(
        [seed], FakeClient(_responder), language="en"))
    names = [a["name"] for a in inst["candidate_apis"]]
    assert names == ["baby_health_check_A", "baby_health_check_B"]
    assert inst["reference"]["twins_synthesized"] is True
    assert inst["reference"]["subcategory"] == "Similar API"
    # An unparseable twin generation degrades visibly instead of silently.
    inst = asyncio.run(build_similar_apis(
        [seed], FakeClient(lambda m, k: "sorry, no"), language="en"))
    assert inst["reference"]["twins_synthesized"] is False


def test_14_preference_profile_is_figure_15() -> None:
    assert set(DEFAULT_PROFILE) == {"basic_features", "user_history"}
    assert set(DEFAULT_PROFILE["basic_features"]) == {
        "UserName", "UserEmail", "UserHomeLocation", "UserBirthday",
        "UserLanguage", "UserTimeZone"}
    assert set(DEFAULT_PROFILE["user_history"]) == {"shopping", "takeout"}
    # Values are Figure 15's, so a profile-mined gold is checkable against them.
    assert DEFAULT_PROFILE["basic_features"]["UserEmail"] == (
        "mike.smith@example.com")
    assert DEFAULT_PROFILE["basic_features"]["UserHomeLocation"] == (
        "Los Angeles, CA")


def test_15_irrelevant_records_topical_adjacency() -> None:
    normal = {
        "question": "Could you help me find available restaurants in New York City?",
        "candidate_apis": [
            {"name": "Find_Restaurants", "description": "Find restaurants.",
             "parameters": {"type": "object", "properties": {
                 "city": {"type": "string", "description": "City."}},
                 "required": ["city"]}},
            {"name": "Get_Weather_Report", "description": "Weather report.",
             "parameters": {"type": "object", "properties": {
                 "location": {"type": "string", "description": "Location."}},
                 "required": ["location"]}},
        ],
        "answer": 'Find_Restaurants|{"city": "New York City"}',
        "reference": {"defect_type": None},
    }
    # Survivor IS in the removed API's neighbourhood -> Figure 20 shape.
    out = build_irrelevant_instance(
        dict(normal), topical_neighbours={"Get_Weather_Report"})
    assert out["reference"]["topical_adjacency"] is True
    # Survivor is unrelated -> the sample is trivially recognisable, flagged.
    out = build_irrelevant_instance(
        dict(normal), topical_neighbours={"Something_Else"})
    assert out["reference"]["topical_adjacency"] is False
    # No neighbourhood supplied -> the check is marked unperformed, not assumed.
    out = build_irrelevant_instance(dict(normal))
    assert out["reference"]["topical_adjacency"] is None


def test_16_topical_neighbours_reads_the_graph() -> None:
    tools = [
        {"name": "Find_Restaurants", "description": "Find restaurants in a city.",
         "parameters": {"type": "object", "properties": {
             "city": {"type": "string", "description": "The city name."}},
             "required": ["city"]}},
        {"name": "Get_Weather_Report", "description": "Weather for a city.",
         "parameters": {"type": "object", "properties": {
             "city": {"type": "string", "description": "The city name."}},
             "required": ["city"]}},
    ]
    graph = build_tool_graph(tools)
    # Identical param descriptions -> a P-P edge -> each is the other's neighbour.
    assert topical_neighbours(graph, {"Find_Restaurants"}) == {
        "Get_Weather_Report"}
    assert topical_neighbours(graph, {"nonexistent"}) == set()


# ----------------------------------------------------------------------------
# D10 — the quality gate rejects unanswerable gold
# ----------------------------------------------------------------------------
def _threat_sample(question: str, answer: str) -> dict:
    return {
        "question": question,
        "candidate_apis": [{
            "name": "Threat_Assessment", "description": "Assess threats.",
            "parameters": {"type": "object", "properties": {
                "asset_id": {"type": "string", "description": "The asset."},
                "severity": {"type": "string", "description": "Severity."},
                "notes": {"type": "string", "description": "Optional notes."}},
                "required": ["asset_id", "severity"]}}],
        "answer": answer,
        "reference": {"defect_type": None},
    }


def test_17_answerability_checks() -> None:
    grounded = 'Threat_Assessment|{"asset_id": "12345", "severity": "high"}'
    # Figure 13 shape: the question carries every value -> answerable.
    assert rule_based_check(_threat_sample(
        "Please assess the system with asset ID 12345, with a severity level "
        "of high.", grounded))["pass"] is True
    # The OLD placeholder-template output: the question names the tool and the
    # gold is placeholders. Nothing links them -> no model can answer it.
    assert rule_based_check(_threat_sample(
        "Please use the following tool(s) to complete the task: "
        "Threat_Assessment.",
        'Threat_Assessment|{"asset_id": "example", "severity": "low"}',
    ))["accuracy_of_dialogues"] is False
    # A value that appears nowhere in the question.
    assert rule_based_check(_threat_sample(
        "Please assess asset ID 12345 at high severity.",
        'Threat_Assessment|{"asset_id": "99999", "severity": "high"}',
    ))["accuracy_of_dialogues"] is False
    # An OPTIONAL parameter the user never mentioned (Figure 23: "if not
    # mentioned, they do not need to be included").
    assert rule_based_check(_threat_sample(
        "Please assess asset ID 12345 at high severity.",
        'Threat_Assessment|{"asset_id": "12345", "severity": "high", '
        '"notes": "urgent follow-up"}',
    ))["accuracy_of_dialogues"] is False
    # ...but the same optional parameter IS allowed once the user mentions it.
    assert rule_based_check(_threat_sample(
        "Assess asset ID 12345 at high severity; add the notes: urgent "
        "follow-up.",
        'Threat_Assessment|{"asset_id": "12345", "severity": "high", '
        '"notes": "urgent follow-up"}',
    ))["pass"] is True
    # Booleans are expressed in prose, so they are never rejected on text match.
    assert rule_based_check({
        "question": "Please turn the notifications on for asset 12345.",
        "candidate_apis": [{"name": "Toggle", "description": "Toggle a flag.",
                            "parameters": {"type": "object", "properties": {
                                "enabled": {"type": "boolean", "description": "Flag."}},
                                "required": ["enabled"]}}],
        "answer": 'Toggle|{"enabled": true}',
        "reference": {"defect_type": None},
    })["pass"] is True


if __name__ == "__main__":  # pragma: no cover
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
    print("\nall figure-alignment tests passed")
