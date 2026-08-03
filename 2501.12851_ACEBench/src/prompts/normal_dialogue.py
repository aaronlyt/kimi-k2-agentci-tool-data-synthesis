"""ToolFlow dialogue prompts — Tables 14, 16, 17, 18 transcribed VERBATIM.

Unlike :mod:`src.prompts.api_synthesis` (ToolACE §2.1 prose, reconstructed),
ToolFlow's prompt templates (Appendix A.5, pp.14-18) are **full text in the
paper**. They are transcribed here character-for-character from
``refs/toolflow_prompts.md`` (itself extracted via ``pdftotext -layout``) — NOT
authored from the §3.3 prose.

Substitution uses :func:`str.replace` (not :func:`str.format`) because the
templates embed literal JSON braces in their example bodies; slots are the
paper's own square-bracket tokens: ``[tool_defs]``, ``[tgt_turn_num]``,
``[style]``, ``[tool_definition]``, ``[conversation_plan]``,
``[conversation_begin]``, ``[tool_calls]``.

Internal wire-format notes (Tables 16-17): turns are XML-tagged
(``<user>``, ``<assistant>``, ``<tool>``) and tool calls are **pipe-format**
``name|{json}`` (NOT OpenAI ``tool_calls``); OpenAI Function Calling (Fig 2) is
the OUTPUT normalisation only — applied in
:func:`src.data.normal_dialogue.synthesize_dialogue`.
"""

from __future__ import annotations

# ----------------------------------------------------------------------------
# Table 14 — Prompt for Plan Generation (VERBATIM, Appendix A.5 p.14)
# ----------------------------------------------------------------------------
PLAN_GENERATION_PROMPT_TEMPLATE: str = """\
You are a conversation planning assistant. Given an available tools list and the target turn, you need to devise a dialogue flow
between the user and the assistant centered around the use of these tools.

Here are definitions of the tools:
[tool_defs]

The number of target turns: [tgt_turn_num]

The planned conversation flow should adhere to the following requirements:

1. Only output the user's general requests for each interaction, without specifying the names of tools to be called, allowing
users the freedom to expand upon their requests.
2. Each request must be categorized as one of the following types: a tool call request or chitchat.
3. Not every user request can be a tool call request; Chitchat can be appropriately included as a transition between
conversations. But be careful not to include too much chitchat.
4. There must be a connection between consecutive requests, ensuring a smooth progression of the conversation. For instance,
initiating with a request to book a meeting room, followed by request to send meeting invitation emails.
5. Please try to design more complex requests, which either calls multiple tools or requires multiple calls to resolve.
6. The outputted conversation flow must align with the anticipated number of turns for the interaction.

Here is an example:
The number of target turns: 5
The planned conversation flow:
1. Tool Call Request: The user expresses the need to reserve a meeting room.
2. Tool Call Request: The user requests to modify the reserved meeting room.
3. Chitchat: The user engages in casual conversation with the assistant about the topic of having too many meetings.
4. Tool Call Request: The user wishes to book multiple meetings, add corresponding schedules, and then send email reminders
to the meeting participants.

Please directly output your planned dialogue flow without any additional analysis or explanation:
1. ...
2. ...
...
"""


def render_plan_prompt(tool_defs: str, tgt_turn_num: int) -> str:
    """Render the Table 14 plan-generation prompt.

    ``[tool_defs]`` is the candidate tools' JSON text; ``[tgt_turn_num]`` is the
    target turn count (the slot the paper's prompt takes).
    """
    return (
        PLAN_GENERATION_PROMPT_TEMPLATE
        .replace("[tool_defs]", tool_defs)
        .replace("[tgt_turn_num]", str(tgt_turn_num))
    )


# ----------------------------------------------------------------------------
# Table 16 — Prompt for User Agent (VERBATIM, Appendix A.5 p.16)
# ----------------------------------------------------------------------------
USER_AGENT_PROMPT_TEMPLATE: str = """\
Please continue the next turn of dialogue based on the given tool definitions, the history of the dialogue, and the dialogue flow
plan.
The requirements are as follows:
1. Only continue one turn, and the turn to be continued must be a user turn.
2. If the last turn of the history is the assistant asking for clarification, the user turn to be continued must provide the necessary
parameters for the tool call as much as possible.
3. If the last turn of the history is the assistant fulfilling the requirement and returning the result, the user should make a new
requirement. The new requirement should strictly adhere to the planned dialogue flow.
4. Please use [style] language style for the user turn to be continued. You can use references, transitions, and other methods to
make the conversation more natural.
5. The requirement for the user turn to be continued must be clear and a problem that the assistant can immediately solve using
the tool. The necessary parameters for the assistant to ask for clarification should also be provided immediately and not later.
6. Before continuing the writing, please clarify which step of the planned dialogue flow the current conversation is in, and
output it.

Here is an example for reference:
<Start of Tool Definition>
{"name": "book_flight", "description": "Flight booking tools", "arguments": {"type": "object", "properties":
{"from_city_name": {"description": "departure city", "type": "string"}, "to_city_name": {"description": "arrival city",
"type": "string"}, "depart_date": {"description": "Departure date, in the format of YYYY-MM-dd, for example: 2024-02-24",
"type": "string"}, "flightNo": {"description": "flight number", "type": "string"}, "carbinClass": {"description": "Class of
service, such as Economy Class Y", "type": "string"}}, "required": ["from_city_name", "to_city_name", "depart_date"]}}
<End of Tool Definition>
<Start of Dialogue Flow Plan>
1. Tool call requirement: The user proposes a request to book a flight ticket.
2. Tool call requirement: The user adds a request to book a flight ticket.
3. Chitchat: The user chats with the assistant about business trip issues.
<End of Dialogue Flow Plan>
<Start of Dialogue History>
<system>The current time is 2023-5-24 08:00:00.</system>
<system>The user is currently in Shenzhen.</system>
<user>I need help booking a flight to Beijing on June 1st. Can you assist me?</user>
<assistant>Sure, I will help you book a flight. Please wait a moment. book_flight|{"from_city_name": "Shenzhen",
"to_city_name": "Beijing", "depart_date": "2023-06-01"}</assistant>
<tool>{"flight_message": "Flight booking successful. The details are as follows: Flight number YX002, flight time 2023-06-
01 11:00:00 -- 15:00:00, from Shenzhen Bao'an Airport to Beijing Capital International Airport."}</tool>
<assistant>I have booked a flight for you on June 1st, 2023, from 11:00 AM to 3:00 PM, from Shenzhen Bao'an Airport to
Beijing Capital International Airport. The flight number is YX002.</assistant>
<End of Dialogue History>

The expected output in this example is as follows:
<Start of Completed Process>
1. Tool call requirement: User requests to book a flight ticket.
<End of Completed Process>
<Start of Current Process>
2. Tool call requirement: User needs to add a flight ticket booking requirement.
<End of Current Process>
<Start of Continuation>
<user>Please book another return ticket, coming back on June 5th.</user>
<End of Continuation>

Here is the dialogue you need to continue:
<Start of Tool Definition>
[tool_definition]
<End of Tool Definition>
<Start of Dialogue Flow Plan>
[conversation_plan]
<End of Dialogue Flow Plan>
<Start of Dialogue History>
[conversation_begin]
<End of Dialogue History>
"""


def render_user_agent_prompt(
    style: str, tool_definition: str, conversation_plan: str,
    conversation_begin: str, profile: dict | None = None,
) -> str:
    """Render the Table 16 user-agent prompt.

    ``[style]`` is the requested language style (also the bilingual knob —
    ``"Chinese"`` / ``"English"``). ``[tool_definition]``, ``[conversation_plan]``,
    ``[conversation_begin]`` are the candidate tools JSON, the plan, and the
    XML-tagged history blob respectively.

    ``profile`` (ACEBench §A.1 line 298, Preference) — when supplied, a
    supplementary user-profile block is appended verbatim (the paper states the
    assistant "is provided with supplementary user profile data" and "mine
    user-specific factors … to generate argument values"). The block carries an
    explicit instruction that any argument value derivable from the profile must
    be OMITTED from the user turn, so the assistant is forced to mine the profile
    rather than read the value off the user's request. Backward compatible:
    ``profile=None`` renders the unmodified Table 16 prompt.
    """
    prompt = (
        USER_AGENT_PROMPT_TEMPLATE
        .replace("[style]", style)
        .replace("[tool_definition]", tool_definition)
        .replace("[conversation_plan]", conversation_plan)
        .replace("[conversation_begin]", conversation_begin)
    )
    if profile:
        import json as _json
        profile_blob = _json.dumps(profile, ensure_ascii=False, indent=2)
        prompt += (
            "\n\n<Start of Supplementary User Profile>\n"
            f"{profile_blob}\n"
            "<End of Supplementary User Profile>\n"
            "Note (Preference category): the user profile above is known to the "
            "assistant. When continuing the user turn, you MUST OMIT from the "
            "user's request any argument value that can be mined from the profile "
            "(e.g. timezone, language preference, dietary restriction) — state "
            "only the high-level intent; the assistant must derive those values "
            "from the profile, not read them off the user turn."
        )
    return prompt


# ----------------------------------------------------------------------------
# Table 17 — Prompt for Assistant Agent (VERBATIM, Appendix A.5 p.17)
# ----------------------------------------------------------------------------
# No slots — a static system prompt (examples + guidelines). Exposed via
# render_assistant_prompt() for API symmetry with the other agents.
ASSISTANT_AGENT_PROMPT_TEMPLATE: str = """\
You are an experienced assistant who resolves user issues by calling tools when necessary, and responds appropriately when
tool call is not required. When you receive the return value from the tool, reply to the user based on the return value.

There are three examples,

Example 1.
<user>I need help booking a flight to Beijing on June 1st. Can you assist me?</user>
<assistant>Sure, I will help you book a flight. Please wait a moment. book_flight|{"from_city_name": "Shenzhen",
"to_city_name": "Beijing", "depart_date": "2023-06-01"}</assistant>

Example 2.
<tool>{"flight_message": "Flight booking successful. The details are as follows: Flight number YX002, flight time 2023-06-
01 11:00:00 -- 15:00:00, from Shenzhen Bao'an Airport to Beijing Capital International Airport."}</tool>
<assistant>I have booked a flight for you on June 1st, 2023, from 11:00 AM to 3:00 PM, from Shenzhen Bao'an Airport to
Beijing Capital International Airport. The flight number is YX002.</assistant>

Example 3.
<user> All this traveling recently is really taking a toll on my sleep. </user>
<assistant>This might be due to jet lag. It could be helpful if you rest a bit earlier tonight. Before going to bed, you might want
to try some relaxing activities, like reading a physical book, listening to gentle music, or practicing meditation, to help ease the
stress that has built up during the day. </assistant>

Here are the guidelines for tool calls:
1. Inquiry for missing required parameters from the user only when necessary. If the required parameters are either empty or
fully provided, proceed with the tool call directly.',
2. Do not fabricate information for historical data or parameters not specified by the system or the user. Avoid using any vague
pronouns such as "my XX," "the user," etc.',
3. Any information already provided by the user should be included as parameter values where applicable, even if they are
optional parameters.
"""


def render_assistant_prompt() -> str:
    """Return the Table 17 assistant-agent system prompt (no slots)."""
    return ASSISTANT_AGENT_PROMPT_TEMPLATE


# ----------------------------------------------------------------------------
# Table 18 — Prompt for Tool Agent (VERBATIM, Appendix A.5 p.18)
# ----------------------------------------------------------------------------
TOOL_AGENT_PROMPT_TEMPLATE: str = """\
Now, you are to act as a tool. Given the definition of the tool and the corresponding tool call statement, you need to simulate
the tool's response based on your own knowledge, and then return the result to the user in a specific format.

Here is the definition of the tool:
[tool_defs]

The tool call statement you receive is as follows:
[tool_calls]

Please return the simulated tool-generated response in the following JSON format, where each list element represents the
return of a single call. Ensure the entire result can be read by json.loads. Please don't output any additional analysis or
explanation.
[
   {
       "name": ...,
       "results": ...
   },
   {
       "name": ...,
       "results": ...
   }
   ...
]
"""


def render_tool_agent_prompt(tool_defs: str, tool_calls: str) -> str:
    """Render the Table 18 tool-agent prompt.

    ``[tool_defs]`` is the called tool's definition JSON; ``[tool_calls]`` is the
    ``name|{json}`` call statement. The tool agent returns a JSON list of
    ``{"name", "results"}`` (parseable by ``json.loads``).
    """
    return (
        TOOL_AGENT_PROMPT_TEMPLATE
        .replace("[tool_defs]", tool_defs)
        .replace("[tool_calls]", tool_calls)
    )
