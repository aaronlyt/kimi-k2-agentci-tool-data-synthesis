"""Route-A "Advanced Model Generation" prompts — the Normal dialogue formats.

Realizes the first of the two dialogue-generation routes ACEBench §3.1.1 line 62
describes: "Simple cases or those with predefined functionality use a
**template-based generation**, where a **single generator** produces dialogues
to ensure consistency."

**The "template" is a PROMPT template, not string interpolation.** Figure 1(a)
names this route *"Advanced Model Generation"* and draws its inputs as
``APIs ⊕ Dialogue Formats`` (with "Single Turn Single Function" and "Single Turn
Parallel Function" listed as example formats). A strong model writes the whole
dialogue — the user's prose, the argument values, and the call — from a
per-format specification. Nothing is interpolated.

**The skeleton is not invented.** The paper ships two complete verbatim members
of this prompt family — Figure 9 (Special Incomplete) and Figure 11 (Special
Error), both in :mod:`src.prompts.construction`. They are the same object with
different requirement lines:

    Please refer to the example and continue the dialogue based on the given
    tool definition and the beginning of the conversation. The requirements are
    as follows:
    {requirements}          <- the only per-format slot
    ......
    Here is an example for reference
    <tool_definition> ... <dialogue_example> ...
    Here is the dialogue continuation you need to write:
    <Tool Definition>
    {tool_definition}
    ......                  <- optional conversation-opening slot

:data:`NORMAL_FORMAT_PROMPT_TEMPLATE` is that skeleton with the Normal
requirement lines filled in.

[UNRESOLVED — ACEBench §3.1.1] The paper does NOT release the Normal members of
the family, nor the "carefully hand-crafted examples" it says both pipelines
use. The requirement lines below are written in the register of the two verbatim
Special members; the worked examples are authored, but GROUNDED in the paper's
own released samples — ``_EXAMPLE_SINGLE`` uses Figure 13's question verbatim
and ``_EXAMPLE_ATOM`` uses Figure 17's. Both are labelled below.
"""

from __future__ import annotations

# The Figure 9 / Figure 11 skeleton, with slots for the per-format requirement
# block, the worked example, the candidate tools, and the optional conversation
# opening. Substituted via :func:`str.replace` (not :func:`str.format`) because
# the examples embed literal JSON braces.
NORMAL_FORMAT_PROMPT_TEMPLATE: str = """\
Please refer to the example and continue the dialogue based on the given tool definition and the beginning of the conversation. The requirements are as follows:
{requirements}
......
Here is an example for reference

<tool_definition>
{example_tool_definition}
<dialogue_example>
{dialogue_example}

Here is the dialogue continuation you need to write:
<Tool Definition>
{tool_definition}
{dialogue_beginning}
"""

# ----------------------------------------------------------------------------
# Worked examples (§3.1.1's "carefully hand-crafted examples")
# ----------------------------------------------------------------------------
# [AUTHORED — grounded in Figure 13] The user turn is Figure 13's ``(question)``
# VERBATIM ("Please assess the system with asset ID 12345, vulnerability ID
# 67890, with a severity level of high, and a potential threat that may lead to
# data leakage"); the tool definition and the call transcribe the argument values
# that question states. Figure 13 shows the released instance but not the
# dialogue that produced it, so the ``<tool_usage>`` line is ours.
_EXAMPLE_TOOLDEF_SINGLE: str = """\
{"name": "Threat_Vulnerability_Assessment_Tool",
 "description": "Assess potential security threats and provide mitigation suggestions",
 "parameters": {"type": "object", "properties": {
    "asset_id": {"type": "string", "description": "The asset identifier."},
    "vulnerability_id": {"type": "string", "description": "The vulnerability identifier."},
    "severity": {"type": "string", "enum": ["low", "medium", "high"],
                 "description": "The severity level."}},
  "required": ["asset_id", "vulnerability_id", "severity"]}}"""

_EXAMPLE_SINGLE: str = """\
<user> Please assess the system with asset ID 12345, vulnerability ID 67890, with a severity level of high. </user>
<tool_usage>Threat_Vulnerability_Assessment_Tool|{"asset_id": "12345", "vulnerability_id": "67890", "severity": "high"}</tool_usage>"""

# [AUTHORED] Two independent tools in one turn — the "Single Turn Parallel
# Function" format named in Figure 1(a).
_EXAMPLE_TOOLDEF_PARALLEL: str = """\
{"name": "Get_Weather_Report",
 "description": "Retrieve the current weather report for a specified location",
 "parameters": {"type": "object", "properties": {
    "location": {"type": "string", "description": "The city to report on."}},
  "required": ["location"]}}
{"name": "GetTravelDestinationInfo",
 "description": "Retrieves information about a specific travel destination",
 "parameters": {"type": "object", "properties": {
    "destination": {"type": "string", "description": "The destination name."}},
  "required": ["destination"]}}"""

_EXAMPLE_PARALLEL: str = """\
<user> I'm flying to Kyoto tomorrow — what's the weather there, and what should I know about the city? </user>
<tool_usage>Get_Weather_Report|{"location": "Kyoto"}</tool_usage>
<tool_usage>GetTravelDestinationInfo|{"destination": "Kyoto"}</tool_usage>"""

# [AUTHORED — grounded in Figure 17] Tool definition and user turn are Figure
# 17's ``(candidate function)`` and ``(question)`` VERBATIM; the call is ours.
# This is the paper's own Atom sample (enum), and it demonstrates the format for
# every Atom type — the type constraint itself is carried by requirement 3, not
# by the example.
_EXAMPLE_TOOLDEF_ATOM: str = """\
{"name": "WebDesignAssistant_generateDesign",
 "description": "Generates a website design based on industry and user experience focus.",
 "parameters": {"type": "object", "properties": {
    "industry": {"description": "The industry for which the website is being designed.",
                 "type": "string",
                 "enum": ["Technology", "Healthcare", "Education", "Finance"],
                 "default": "Technology"},
    "userExperience": {"type": "string", "description": "The user-experience focus."}},
  "required": ["industry", "userExperience"]}}"""

_EXAMPLE_ATOM: str = """\
<user> I need a design for my new website. It's for a technology company focusing on user engagement. </user>
<tool_usage>WebDesignAssistant_generateDesign|{"industry": "Technology", "userExperience": "user engagement"}</tool_usage>"""

# [AUTHORED — grounded in Figure 16] Figure 16's candidates are
# ``baby_health_check_A`` / ``_B`` — A/B twins of one API whose descriptions
# differ only in scope. The user turn is Figure 16's ``(question)`` VERBATIM.
_EXAMPLE_TOOLDEF_SIMILAR: str = """\
{"name": "baby_health_check_A",
 "description": "Checks the common reasons for baby's persistent vein visibility on the nose and suggests actions. This API considers factors like skin thinness, crying, or overexertion",
 "parameters": {"type": "object", "properties": {
    "symptom_duration_days": {"type": "integer", "description": "How many days the symptom has lasted."},
    "associated_symptoms": {"type": "array", "items": {"type": "string"},
                            "description": "Other symptoms observed."}},
  "required": ["symptom_duration_days", "associated_symptoms"]}}
{"name": "baby_health_check_B",
 "description": "Examines baby's vein visibility and recommends seeing a doctor. Focuses on persistent visibility and associated symptoms",
 "parameters": {"type": "object", "properties": {
    "symptom_duration_days": {"type": "integer", "description": "How many days the symptom has lasted."}},
  "required": ["symptom_duration_days"]}}"""

_EXAMPLE_SIMILAR: str = """\
<user> My baby has had a visible vein on her nose for 5 days, and she's been crying a lot with a decreased appetite. Can you help? </user>
<tool_usage>baby_health_check_A|{"symptom_duration_days": 5, "associated_symptoms": ["crying a lot", "decreased appetite"]}</tool_usage>"""


# ----------------------------------------------------------------------------
# Per-format requirement blocks
# ----------------------------------------------------------------------------
# Requirement 1 is the sentence both verbatim Special prompts share (Figure 11's
# wording, which adds "specific and" to Figure 9's). Requirement 2 onward is
# where the formats diverge — that is the whole mechanism of the family.
_REQUIREMENTS: dict[str, str] = {
    "single_turn": """\
1 The user's request is specific and meaningful, requiring one tool, and the tool should be called once.
2 The user's question must state, in natural prose, every required parameter value the tool needs; do not name the tool itself.
3 Do not include any parameter the user did not mention.""",
    "single_turn_parallel": """\
1 The user's request is specific and meaningful, requiring two of the given tools, each called once, and the calls do not depend on each other.
2 The user's question must state, in natural prose, every required parameter value of both tools; do not name the tools themselves.
3 Do not include any parameter the user did not mention.""",
    "atom": """\
1 The user's request is specific and meaningful, requiring one tool, and the tool should be called once.
2 The user's question must state, in natural prose, every required parameter value the tool needs; do not name the tool itself.
3 Every required parameter value must be expressible as {atom_phrase}; state the values in natural prose, never as JSON.
4 Do not include any parameter the user did not mention.""",
    "similar_apis": """\
1 The user's request is specific and meaningful, requiring one tool, and the tool should be called once.
2 Among the candidate tools EXACTLY ONE can satisfy the request; the others are close variants on the same topic that do not. The question must make the distinction decidable from the tool descriptions alone.
3 The user's question must state, in natural prose, every required parameter value that tool needs, and must not name any tool.""",
}

# The Atom types (§A.1 line 300) and the prose that pins each one in requirement
# 3. ``enum`` is the paper's own Atom example (Figure 17).
_ATOM_PHRASES: dict[str, str] = {
    "number": "numbers",
    "enum": "one of the values listed in that parameter's \"enum\" list",
    "list": "lists of values",
    "bool": "booleans (expressed naturally, e.g. \"yes\"/\"no\", \"turn it on\")",
    "object": "structured objects with named fields",
}

# Which worked example each format shows.
_EXAMPLES: dict[str, tuple[str, str]] = {
    "single_turn": (_EXAMPLE_TOOLDEF_SINGLE, _EXAMPLE_SINGLE),
    "single_turn_parallel": (_EXAMPLE_TOOLDEF_PARALLEL, _EXAMPLE_PARALLEL),
    "atom": (_EXAMPLE_TOOLDEF_ATOM, _EXAMPLE_ATOM),
    "similar_apis": (_EXAMPLE_TOOLDEF_SIMILAR, _EXAMPLE_SIMILAR),
}

#: Language names for the bilingual requirement line (ACEBench §3.1 — "two
#: linguistically parallel versions (Chinese and English)").
_LANGUAGE_NAMES: dict[str, str] = {"en": "English", "zh": "Chinese"}

#: Subcategory keys this module serves (the route-A formats, §2.1 of
#: ``normal_special_dialogue_pipeline.md``).
ROUTE_A_SUBCATEGORIES: frozenset[str] = frozenset(
    {"single_turn", "single_turn_parallel", "similar_apis",
     "atom_number", "atom_enum", "atom_list", "atom_bool", "atom_object"})


# ----------------------------------------------------------------------------
# Similar-API twin synthesis (the candidate-selection half of the category)
# ----------------------------------------------------------------------------
# [RECONSTRUCTED — ACEBench §A.1 line 296 + Figure 16] §A.1 says only that "the
# candidate APIs exhibit significant similarity, particularly focusing on the
# same topic". Figure 16 shows what that means concretely: the two candidates are
# ``baby_health_check_A`` and ``baby_health_check_B`` — ONE API emitted as
# suffixed twins whose descriptions differ only in scope (what each checks and
# what it recommends). The paper does not release the generator for them, so the
# prompt below is ours; the naming convention and the "differ only in scope" axis
# are read off Figure 16.
SIMILAR_API_PROMPT_TEMPLATE: str = """\
You are given one tool definition. Produce {k} variants of it that are all on the SAME topic and are easy to confuse with one another.

Requirements:
1 Name the variants {names} — the same base name with those suffixes.
2 The variants must differ ONLY in scope: what exactly each one covers, the condition under which it applies, or the level of detail it returns. Do not change the topic.
3 Each description must be specific enough that a careful reader can decide which single variant a given request needs. Do not make two variants interchangeable.
4 Keep each variant's parameters realistic for its own scope; they need not be identical across variants.
5 Reply with a JSON array of {k} tool definitions and nothing else. Each object has exactly the keys "name", "description", "parameters".

Here is an example for reference (the two variants share a topic but differ in scope):
[{"name": "baby_health_check_A",
  "description": "Checks the common reasons for baby's persistent vein visibility on the nose and suggests actions. This API considers factors like skin thinness, crying, or overexertion",
  "parameters": {"type": "object", "properties": {"symptom_duration_days": {"type": "integer", "description": "How many days the symptom has lasted."}, "associated_symptoms": {"type": "array", "items": {"type": "string"}, "description": "Other symptoms observed."}}, "required": ["symptom_duration_days", "associated_symptoms"]}},
 {"name": "baby_health_check_B",
  "description": "Examines baby's vein visibility and recommends seeing a doctor. Focuses on persistent visibility and associated symptoms",
  "parameters": {"type": "object", "properties": {"symptom_duration_days": {"type": "integer", "description": "How many days the symptom has lasted."}}, "required": ["symptom_duration_days"]}}]

Here is the tool definition to produce variants of:
{seed_tool_definition}
"""

#: Suffixes for the twin variants (Figure 16 uses ``_A`` / ``_B``).
TWIN_SUFFIXES: str = "ABCDEFGH"


def render_similar_api_prompt(seed_tool_definition: str, k: int = 2) -> str:
    """Render the Similar-API twin-synthesis prompt (Figure 16's ``_A`` / ``_B``).

    ``k`` is the number of variants to produce; Figure 16 shows ``k=2``.
    """
    if k < 2 or k > len(TWIN_SUFFIXES):
        raise ValueError(f"k must be between 2 and {len(TWIN_SUFFIXES)}; got {k}")
    names = ", ".join(f"<base>_{TWIN_SUFFIXES[i]}" for i in range(k))
    prompt = SIMILAR_API_PROMPT_TEMPLATE
    prompt = prompt.replace("{k}", str(k))
    prompt = prompt.replace("{names}", names)
    prompt = prompt.replace("{seed_tool_definition}", seed_tool_definition)
    return prompt


def _format_key(subcategory: str) -> str:
    """Map a subcategory key to its requirement/example block key."""
    if subcategory.startswith("atom_"):
        return "atom"
    return subcategory


def render_normal_format_prompt(
    subcategory: str, tool_definition: str, *, language: str = "en",
    dialogue_beginning: str | None = None,
) -> str:
    """Render the route-A dialogue-format prompt for ``subcategory``.

    Parameters
    ----------
    subcategory:
        One of :data:`ROUTE_A_SUBCATEGORIES`.
    tool_definition:
        The candidate tools, serialised as JSON text (one object per tool).
    language:
        ``"en"`` / ``"zh"`` — appended as a final requirement line, which is how
        the bilingual requirement (§3.1) reaches the generator.
    dialogue_beginning:
        Optional conversation opening filling the template's trailing slot; when
        ``None`` the verbatim ``......`` elision is kept and the generator opens
        the dialogue itself.

    Raises
    ------
    ValueError
        On a subcategory this route does not serve.
    """
    key = _format_key(subcategory)
    if key not in _REQUIREMENTS:
        raise ValueError(
            f"{subcategory!r} is not a route-A format; expected one of "
            f"{sorted(ROUTE_A_SUBCATEGORIES)}")
    requirements = _REQUIREMENTS[key]
    if key == "atom":
        atom_type = subcategory.removeprefix("atom_")
        phrase = _ATOM_PHRASES.get(atom_type)
        if phrase is None:
            raise ValueError(f"unknown Atom type in {subcategory!r}")
        requirements = requirements.replace("{atom_phrase}", phrase)
    # The language line is numbered after the format's own requirements.
    next_index = requirements.count("\n") + 2
    language_name = _LANGUAGE_NAMES.get(language, language)
    requirements += (
        f"\n{next_index} The whole dialogue must be written in {language_name}.")

    example_tooldef, example_dialogue = _EXAMPLES[key]
    prompt = NORMAL_FORMAT_PROMPT_TEMPLATE
    prompt = prompt.replace("{requirements}", requirements)
    prompt = prompt.replace("{example_tool_definition}", example_tooldef)
    prompt = prompt.replace("{dialogue_example}", example_dialogue)
    prompt = prompt.replace("{tool_definition}", tool_definition)
    prompt = prompt.replace(
        "{dialogue_beginning}",
        "......" if dialogue_beginning is None else dialogue_beginning)
    return prompt
