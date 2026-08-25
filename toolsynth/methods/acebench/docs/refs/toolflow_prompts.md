# ToolFlow — Verbatim Prompt Templates (Tables 14–18) + Fig 2

Transcribed verbatim from `refs/ToolFlow_2410.18447.pdf` (Appendix A.5, pp.14–18) via
`pdftotext -layout`. These are **full text in the paper**, NOT images — the `normal_data_construction.md`
plan transcribes them directly rather than authoring from the §3.3 prose.

Slot placeholders are preserved exactly as printed: `[tool_defs]`, `[tgt_turn_num]`, `[style]`,
`[tool_definition]`, `[conversation_plan]`, `[conversation_begin]`, `[tool_calls]`.

---

## Table 14 — Prompt for Plan Generation

```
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
```

**Schema implied (NOT a JSON object):** a numbered plain-text list; each line
`<n>. Tool Call Request | Chitchat : <user-intent prose>`. Input slots: `[tool_defs]` and a
**target turn count `[tgt_turn_num]`**.

---

## Table 15 — Prompt for GPT-4 Data Evaluation

```
You are asked to evaluate some synthetic dialogue data. These synthetic dialogue occur between the user, the AI assistant, and
the tool. Please evaluate the data based on the following criteria, assigning a score from 1 to 5 for each category. Use the
detailed descriptions below to guide your assessment:
- Naturalness (1-5 points): Only evaluate whether the user's request and response is natural and realistic. Focus more on the
natural flow of the conversation and less on the choice of words. For example, pay attention to whether users will ask similar
questions in real scenarios. And assess whether user behavior is natural. For example, real users rarely ask similar questions
consecutively or ask longer questions.
- Coherence (1-5 points): Evaluate the overall flow and logical connection between the turns in the conversation. Focus on
checking whether the user's previous and subsequent rounds of requests are relevant.
- Helpfulness (1-5 points): Determine the effectiveness and value of the AI assistant's responses in addressing the user's needs.
- Accuracy (1-5 points): Check for the accuracy and consistency of the information provided. Everything returned by the tool
is assumed to be accurate.
Please use a more **CRITICAL** and **STRICT** evaluation method. After scoring, please provide brief comments or
feedback for each category to explain your ratings.

Please provide your evaluation in the following format:

Evaluation of Synthetic Dialogue Data

1. Naturalness: [Score] / 5
- Comments: [Brief comments or feedback]

2. Coherence: [Score] / 5
- Comments: [Brief comments or feedback]

3. Helpfulness: [Score] / 5
- Comments: [Brief comments or feedback]

4. Accuracy: [Score] / 5
- Comments: [Brief comments or feedback]

The dialogue you need to evaluate are as follows:
```

(Used for the GPT-4 data-evaluation / filtering step, §3.3. Scores Naturalness/Coherence/Helpfulness/Accuracy 1–5.)

---

## Table 16 — Prompt for User Agent

```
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
```

**Key fidelity points:** internal turns are XML-tagged (`<user>…</user>`, `<assistant>…</assistant>`,
`<tool>…</tool>`); tool calls are **pipe-format** `name|{json}` (NOT OpenAI `tool_calls`); the user
agent first states which plan step it is on, then emits one `<user>` turn; the `[style]` slot carries
the requested language style.

---

## Table 17 — Prompt for Assistant Agent

```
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
```

---

## Table 18 — Prompt for Tool Agent

```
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
```

**Return shape:** a JSON list of `{"name": <tool>, "results": <simulated value>}`. Tools therefore
carry a `results` schema (see Fig 2 below), which the tool agent uses to make the simulated return
schema-consistent.

---

## Figure 2 — Example tool in JSON format (OpenAI Function Calling + `results`)

```json
{
  "type": "function",
  "function": {
    "name": "getcurrency",
    "description": "Get the current exchange rate for a specific currency pair",
    "parameters": {
      "type": "object",
      "properties": {
        "basecurrency": {"type": "string", "description": "The base currency code, e.g., USD"},
        "targetcurrency": {"type": "string", "description": "The target currency code, e.g., EUR"}
      },
      "required": ["basecurrency", "targetcurrency"]
    },
    "results": {
      "type": "object",
      "properties": {
        "exchangerate": {"type": "number", "description": "The current exchange rate from base currency to target currency"},
        "last_updated": {"type": "string", "description": "The date and time when the exchange rate was last updated"}
      }
    }
  }
}
```

Note the **`results`** block alongside `parameters` — ToolFlow tools declare both an input
(`parameters`) and output (`results`) schema.
