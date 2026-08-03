"""Prompt builders for the SDG (Alg-2) user / assistant / tool agents.

Per addendum D2, the paper's Appendix F ("Prompting Templates", paper.md
Sec. F line 390) contains **no** agent prompts -- only benchmark examples --
and the user directive forbids fetching any external "official repo". The
templates below are therefore **reconstructed faithfully from the paper's
own prose** (Sec. 2.2.1 lines 72 / 74) so each realizes exactly the agent
behaviour the paper describes. Every template is annotated with the exact
paper sentence it is anchored on.

These are REAL, RUNNABLE templates -- they run end-to-end against the
OpenAI-compatible generation client (``LLMClient.generate``, default model
``deepseek-v4-flash`` per addendum D1 line 26). Only their exact wording is
reconstructed; the role / task / output contract each template asserts is
mandated by Sec. 2.2.1.

The assistant prompt also embeds the paper's "specialized and structured
thinking process specifically designed for function calls" (Sec. 2.2.1
line 72) -- a 3-step scaffold (``intent`` / ``tool_plan`` / ``action``) the
model emits before its final action, reconstructed here verbatim into the
prompt's output contract.

The ``guidance`` argument (from Alg-3, ``ComplexityGuidance | None``) is
rendered into the user prompts so the self-guided complication loop of
Sec. 2.2.3 (Alg-4) can steer query difficulty inside the same template
(when ``user_instruction`` -- the Alg-4 rewrite -- is supplied to the
dialog driver it REPLACES the base instruction wholesale; when it is
``None`` the base template here is used, with ``guidance`` as the only
difficulty signal).

Ties to: ``§2 / Alg-2`` (user / assistant / tool agent prompts + the
structured-thinking scaffold); ``§1 / openai`` (the chat-completions client
that runs these prompts).
"""

from __future__ import annotations

import json

from ..schemas import ApiDef, ComplexityGuidance, Turn


# ---------------------------------------------------------------------------
# Shared serializations
# ---------------------------------------------------------------------------


def _format_api_list(apis: list[ApiDef]) -> str:
    """Render the per-dialog tool list as a JSON block.

    The assistant and tool agents both consume the full ``ApiDef`` (the
    ``description`` drives tool selection, the ``parameters`` schema drives
    argument binding, and the ``returns`` schema drives the tool agent's
    simulated execution result, Sec. 2.2.1 line 72). A compact JSON dump is
    the faithful serialization -- it preserves every field the agents need
    and lets the LLM parse it directly.
    """
    return json.dumps(
        [
            {
                "name": a.name,
                "description": a.description,
                "parameters": a.parameters,
                "required": a.required,
                "returns": a.returns,
            }
            for a in apis
        ],
        ensure_ascii=False,
        indent=2,
    )


def _format_dialog(dialog: list[Turn]) -> str:
    """Render the dialog-so-far as a turn-by-turn transcript.

    Each turn is emitted with its ``role`` and a content string. Tool calls
    and tool responses are inlined as JSON so the assistant / user can read
    the full state when planning the next turn.
    """
    lines: list[str] = []
    for turn in dialog:
        content = turn.content or ""
        if turn.tool_calls:
            calls = [
                {"api_name": tc.api_name, "arguments": tc.arguments}
                for tc in turn.tool_calls
            ]
            content = f"{content}\n[tool_calls]: {json.dumps(calls, ensure_ascii=False)}".strip()
        if turn.tool_responses:
            content = (
                f"{content}\n[tool_responses]: "
                f"{json.dumps(turn.tool_responses, ensure_ascii=False)}"
            ).strip()
        lines.append(f"[{turn.role}]: {content}")
    return "\n".join(lines)


def _render_guidance(guidance: ComplexityGuidance | None) -> str:
    """Render the Alg-3 ``ComplexityGuidance`` into a prompt-facing note.

    When ``guidance`` is ``None`` (the very first turn -- Alg-3 has not yet
    scored a draft, Sec. 2.2 line 66 / Sec. 2.2.3 line 106) no difficulty
    signal is shown. Otherwise the loss / range / relative-position is
    surfaced so the user agent can calibrate query difficulty (Alg-4 reads
    the same flags to produce its rewrite directive, Sec. 2.2.3 line 106).
    """
    if guidance is None or guidance.loss is None:
        return ""
    return (
        "Complexity feedback from the model to be tuned (use this to calibrate "
        "the difficulty of your next query):\n"
        f"- loss = {guidance.loss:.4f}\n"
        f"- suitable range = [{guidance.range[0]:.4f}, {guidance.range[1]:.4f}]\n"
        f"- relative position: "
        + ("TOO SIMPLE (below the suitable range)"
           if guidance.too_simple
           else "TOO COMPLEX (above the suitable range)"
           if guidance.too_complex
           else "in the suitable range")
        + "\n"
    )


# ---------------------------------------------------------------------------
# Step A1 -- user-init prompt
# ---------------------------------------------------------------------------


def build_user_init_prompt(
    apis: list[ApiDef],
    dialog_type: str,
    guidance: ComplexityGuidance | None,
    *,
    user_instruction: str | None = None,
) -> str:
    """Build the user agent's FIRST-turn prompt (Alg-2 Step A1).

    Role: a user with a need. Task: emit one realistic user request that the
    given APIs could address, calibrated to ``guidance`` if present. The
    request is turn 0 of the dialog.

    [INFERRED from §2.2.1, line 74 -- "the user agent initiates a request
    related to the given sampled APIs"]

    When ``user_instruction`` is supplied (the Alg-4 rewrite, Sec. 2.2.3
    line 106), it REPLACES the base role/task instruction verbatim; the API
    list and ``guidance`` are still appended so the user agent can ground its
    request in the actual tools. When it is ``None`` (first generation round)
    the base instruction below is used.
    """
    # For a non_tool_use dialog the assistant answers WITHOUT any tool call, so
    # the user's request must be answerable without an API (otherwise the
    # assistant's no-tool answer cannot complete the task and Alg-6's
    # consistency expert rejects it). Tool-use types keep the API-grounded ask.
    if dialog_type == "non_tool_use":
        answerability = (
            "This is a NON-TOOL-USE conversation: the assistant will answer "
            "your message directly WITHOUT calling any API. So ask something "
            "that needs no tool -- general knowledge, advice, an opinion, or a "
            "clarification -- NOT something that requires looking up data via "
            "the listed APIs."
        )
    else:
        answerability = "The request should be answerable using one or more of the listed APIs."
    base_instruction = (
        "You are a USER role-playing a realistic conversation with a "
        "tool-augmented assistant. You have a genuine need. Write ONE natural "
        "user message that opens the conversation. The request must be "
        "something a real user would say and reference concrete details "
        "(names, dates, quantities, locations) where appropriate. "
        f"{answerability} "
        "Do not mention the APIs by their internal names -- speak as a user "
        f"who only knows what they want done.\n\n"
        f"Dialog type for this conversation: {dialog_type} (single function call "
        "/ parallel function calls / dependent function calls / non-tool-use "
        "query, Sec. 2.2.1 line 70). Shape your request to invite that kind of "
        "interaction.\n"
    )
    instruction = user_instruction if user_instruction is not None else base_instruction
    api_block = _format_api_list(apis) if apis else "(no tools available for this dialog)"
    guidance_block = _render_guidance(guidance)
    return (
        f"{instruction}\n\n"
        f"Available APIs (the assistant may call these on your behalf):\n"
        f"{api_block}\n\n"
        f"{guidance_block}"
        "Respond with ONLY the user's opening message, no role label, no "
        "explanation, no JSON.\n"
    )


# ---------------------------------------------------------------------------
# Step A3 -- user-continue prompt
# ---------------------------------------------------------------------------


def build_user_continue_prompt(
    dialog: list[Turn],
    guidance: ComplexityGuidance | None,
    *,
    user_instruction: str | None = None,
) -> str:
    """Build the user agent's CONTINUATION prompt (Alg-2 Step A3).

    Role: the same user as turn 0, now reacting to the assistant's latest
    turn. Task: ask a follow-up question, supply the additional information
    the assistant requested, or close the loop -- exactly one of the three
    "querying again or responding to the assistant's question" behaviours.

    [INFERRED from §2.2.1, line 74 -- "The generation process continues with "
    "the user agent querying again or responding to the assistant's question"]

    When ``user_instruction`` is supplied (Alg-4 rewrite) it REPLACES the
    base role/task instruction verbatim, exactly as in
    :func:`build_user_init_prompt`; this is how the self-guided complication
    loop of Sec. 2.2.3 propagates a difficulty nudge into the next
    regenerate round (plan Alg-4 Step G3 -> Alg-2 ``generate(...,
    user_instruction=...)``).
    """
    base_instruction = (
        "You are the SAME USER continuing the conversation below. React to "
        "the assistant's latest turn as a real user would: if the assistant "
        "asked you for more information, provide it; if the assistant "
        "summarized a result, acknowledge it and ask the natural next "
        "question; if the assistant answered directly, follow up with a "
        "related request or close the conversation. Keep the message natural "
        "and grounded in the same concrete details as your earlier turns.\n"
    )
    instruction = user_instruction if user_instruction is not None else base_instruction
    guidance_block = _render_guidance(guidance)
    transcript = _format_dialog(dialog)
    return (
        f"{instruction}\n\n"
        f"{guidance_block}"
        "Conversation so far:\n"
        "----------------\n"
        f"{transcript}\n"
        "----------------\n\n"
        "Respond with ONLY your next user message, no role label, no "
        "explanation, no JSON.\n"
    )


# ---------------------------------------------------------------------------
# Step A2 -- assistant prompt (+ structured-thinking scaffold)
# ---------------------------------------------------------------------------


def build_assistant_prompt(
    apis: list[ApiDef],
    dialog: list[Turn],
    complexity_guidance: ComplexityGuidance | None,
    dialog_type: str = "single",
    *,
    mid_chain: bool = False,
) -> str:
    """Build the assistant agent prompt for ONE decision (Alg-2 Step A2.1).

    Role: a tool-augmented assistant. Task: produce the structured-thinking
    scaffold (``intent`` / ``tool_plan`` / ``action``, the paper's
    "specialized and structured thinking process specifically designed for
    function calls") and then exactly ONE of the 4 actions in the action
    space.

    [INFERRED from §2.2.1, line 72 -- "The assistant agent addresses the "
    "user's queries equipped with the given APIs"]

    [INFERRED from §2.2.1, line 72 -- "A specialized and structured thinking "
    "process specifically designed for function calls is also applied to "
    "enhance the assistant's tool-calling decisions"]

    The action space is exactly the four the paper names (Sec. 2.2.1 line
    72): ``call_api`` (emit one or more ``ToolCall`` objects), ``ask_info``
    (request further information), ``summarize`` (summarize the latest tool
    feedback), ``no_tool_answer`` (provide a non-tool-use answer). The
    structured-thinking scaffold is emitted in the JSON object before the
    chosen action so the model reasons about its goal and tool plan before
    committing to an action (plan Alg-2 Method hyperparameters on the
    scaffold structure).

    ``mid_chain`` is set when this decision is a RE-decision inside a
    multi-step dependent tool segment (Algorithm 6 lines 9-10): the assistant
    has just received a tool result and must choose between chaining another
    dependent call (``call_api``) or closing the segment (``summarize``). It
    is what realizes the dependent type as a real sequential chain rather
    than a single batched turn.
    """
    api_block = _format_api_list(apis) if apis else "(no tools available for this dialog)"
    transcript = _format_dialog(dialog)
    guidance_block = _render_guidance(complexity_guidance)
    # Honor the dialog type: a ``non_tool_use`` dialog must contain NO tool
    # call, so constrain the assistant to ``no_tool_answer`` / ``ask_info``
    # (the paper's non-tool-use action, Sec. 2.2.1 line 72). Without this the
    # assistant freely picks ``call_api`` and Alg-6's consistency expert flags
    # the type/action clash.
    if dialog_type == "non_tool_use":
        type_block = (
            "Dialog type: ``non_tool_use``. Answer the user WITHOUT calling "
            "any API -- you MUST choose action ``no_tool_answer`` (use "
            "``ask_info`` only if you genuinely need clarification). Do NOT "
            "emit ``call_api``.\n\n"
        )
    else:
        type_block = f"Dialog type: ``{dialog_type}``.\n\n"
    # Mid-chain re-decision note (Algorithm 6 lines 9-10): the assistant has
    # just received tool results and decides whether to chain another
    # dependent call or close the segment with ``summarize``.
    mid_chain_block = (
        "You are MID-CHAIN: the tool executor just returned result(s) for "
        "your earlier call(s) in this segment (visible in the transcript). "
        "Decide whether to (a) call ANOTHER API that DEPENDS on a result now "
        "in the transcript -- emit ``call_api`` with bindings that reference "
        "that result, or (b) close the segment by emitting ``summarize`` to "
        "present the accumulated results to the user. Do not emit "
        "``ask_info`` / ``no_tool_answer`` mid-chain.\n\n"
        if mid_chain
        else ""
    )
    return (
        "You are a tool-augmented ASSISTANT. Address the user's latest "
        "request using the available APIs when appropriate. Before you act, "
        "produce the structured-thinking scaffold, then commit to exactly ONE "
        "action.\n\n"
        f"{mid_chain_block}"
        "Structured-thinking scaffold (REQUIRED -- this is the paper's "
        "\"specialized and structured thinking process specifically designed "
        "for function calls\"):\n"
        "- ``intent``: restate the user's goal in one sentence.\n"
        "- ``tool_plan``: name the API(s) you would call and the parameter "
        "bindings, OR state \"none\" if no tool is needed.\n"
        "- ``action``: exactly one of the four actions below.\n\n"
        "Action space (Sec. 2.2.1 line 72):\n"
        "- ``call_api`` -- call API(s). Provide a non-empty ``tool_calls`` "
        "list; each entry is ``{\"api_name\": <name in the tool list>, "
        "\"arguments\": <object matching that API's parameters schema>}``. "
        "Two calling modes: PARALLEL = multiple INDEPENDENT ``tool_calls`` "
        "in ONE turn (for the ``parallel`` type); DEPENDENT = ONE call per "
        "turn, where a later call's ``arguments`` may reference an EARLIER "
        "tool result now visible in the transcript (for the ``dependent`` "
        "type -- emit the first call now; you will be re-prompted after its "
        "result to chain the next).\n"
        "- ``ask_info`` -- request further information from the user. "
        "Provide ``question``.\n"
        "- ``summarize`` -- summarize the tool feedback for the user "
        "(closes a tool segment; only valid when tool results are pending). "
        "Provide ``summary``.\n"
        "- ``no_tool_answer`` -- answer directly with no tool call. Provide "
        "``answer``.\n\n"
        f"{guidance_block}"
        f"{type_block}"
        f"Available APIs:\n{api_block}\n\n"
        "Conversation so far:\n"
        "----------------\n"
        f"{transcript}\n"
        "----------------\n\n"
        "Respond with ONLY a single JSON object on one line, no prose, no "
        "markdown fences, in exactly this shape:\n"
        '{"intent": "<one sentence>", "tool_plan": "<api names + bindings or '
        '"none">", "action": {"type": "call_api", "tool_calls": [{"api_name": '
        '"...", "arguments": {...}}]}}\n'
        "where ``action.type`` is one of ``call_api`` / ``ask_info`` / "
        "``summarize`` / ``no_tool_answer``, and the accompanying field "
        "(``tool_calls`` / ``question`` / ``summary`` / ``answer``) matches "
        "the chosen type.\n"
    )


# ---------------------------------------------------------------------------
# Step A2.4.1 -- tool-execution prompt
# ---------------------------------------------------------------------------


def build_tool_exec_prompt(apis: list[ApiDef], tool_calls: list) -> str:
    """Build the tool agent prompt for one set of assistant tool calls.

    Role: a simulated API executor. Task: emit a plausible JSON execution
    result for each ``ToolCall``, conforming to the matched API's ``returns``
    schema. No real network call is made -- the tool agent "outputs the
    potential execution results" the paper describes.

    [INFERRED from §2.2.1, line 72 -- "The tool agent acts as the API "
    "executor, processing tool descriptions and input parameters provided by "
    "the assistant, and outputs the potential execution results"]
    """
    api_block = _format_api_list(apis)
    calls_block = json.dumps(
        [{"api_name": tc.api_name, "arguments": tc.arguments} for tc in tool_calls],
        ensure_ascii=False,
        indent=2,
    )
    return (
        "You are a SIMULATED TOOL EXECUTOR. For each tool call below, return "
        "ONE plausible JSON execution result that conforms to the matched "
        "API's ``returns`` schema. Do not call any real service; you are "
        "producing the *potential* execution results the assistant will then "
        "summarize for the user. If a call's arguments are invalid against "
        "the API schema, return a structured error object of the shape "
        "``{\"error\": \"<message>\"}``.\n\n"
        f"Available APIs (match each ``api_name`` against this list):\n"
        f"{api_block}\n\n"
        f"Tool calls to execute:\n{calls_block}\n\n"
        "Respond with ONLY a single JSON object on one line, no prose, no "
        "markdown fences, in exactly this shape:\n"
        '{"results": [{"api_name": "<matched name>", "result": '
        '{<value conforming to that API\'s returns schema>}}, ...]}\n'
        "The ``results`` list MUST have exactly one entry per input tool "
        "call, in the same order.\n"
    )


# ---------------------------------------------------------------------------
# Step A2.4.4 -- summarize prompt (the unconditional summary after a tool turn)
# ---------------------------------------------------------------------------


def build_summarize_prompt(dialog: list[Turn]) -> str:
    """Build the segment-closing summarization prompt (Alg-2 Step A2.4.4).

    After a tool segment ends -- a single call, or a multi-step dependent
    chain whose last re-decision chose ``summarize`` (Algorithm 6 lines
    9-15) -- the assistant "summarize[s] the results and present[s] the
    user" (Sec. 2.2.1 line 74). This turn is a dedicated generation (it does
    not re-enter the 4-action consistency vote): the segment's closure is
    mandatory, so the only question is how to phrase the summary, not
    whether to emit one. Role: the same assistant; task: produce a
    natural-language summary of the segment's accumulated tool result(s).

    [INFERRED from §2.2.1, line 74 -- "the tool agent will provide simulated "
    "results, and the assistant agent will summarize the results and present "
    "the user"]
    """
    transcript = _format_dialog(dialog)
    return (
        "You are the ASSISTANT. The tool executor just returned the simulated "
        "execution result(s) for this segment -- one or more consecutive "
        "``[tool]`` turns below (a dependent chain may have produced several). "
        "Summarize the accumulated results for the user in natural language: "
        "state what you did across the call(s), what came back, and what it "
        "means for the user's request. Do not call any further tool in this "
        "turn -- this is the summary turn that closes the tool segment.\n\n"
        "Conversation so far:\n"
        "----------------\n"
        f"{transcript}\n"
        "----------------\n\n"
        "Respond with ONLY your summary message to the user, no role label, "
        "no JSON, no tool calls.\n"
    )


# ---------------------------------------------------------------------------
# JSON-object extraction helper (shared by the agents' decoders)
# ---------------------------------------------------------------------------


def _extract_json_object(text: str) -> str | None:
    """Return the substring of ``text`` spanning the outermost ``{...}`` block.

    Handles the common LLM wrappings the agents emit in practice: a leading
    ```` ```json ```` fence, stray prose before/after the object, and nested
    braces. Returns ``None`` when no balanced ``{...}`` block is present, so
    the assistant / tool decoders can treat the generation as an uncounted
    vote / empty result rather than crashing.

    Mirrors the helper of the same name in ``toolace.tss.prompts`` so both
    agent families parse their JSON the same way (Sec. 2.2.1 line 72 --
    structured outputs from the user / assistant / tool agents).
    """
    if not text:
        return None
    fenced = text
    if "```" in fenced:
        lines = fenced.splitlines()
        kept: list[str] = []
        in_fence = False
        for line in lines:
            stripped = line.strip()
            if stripped.startswith("```"):
                if in_fence:
                    in_fence = False
                    continue
                in_fence = True
                continue
            kept.append(line)
        fenced = "\n".join(kept)
    start = fenced.find("{")
    if start == -1:
        return None
    depth = 0
    in_string = False
    escape = False
    for i in range(start, len(fenced)):
        ch = fenced[i]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return fenced[start : i + 1]
    return None
