"""ToolFlow 3-agent dialogue protocol (Tables 16-18) — Alg-9 Normal arm.

Realizes the multi-agent dialogue pipeline ACEBench §3.1.1 (paper.md line 62)
cites, reproducing ToolFlow (Wang et al., 2024d) §3.3's three agents — **user**,
**assistant**, **tool** — driven by the VERBATIM prompts Tables 16 / 17 / 18
(transcribed in :mod:`src.prompts.normal_dialogue`).

Internal wire format (faithful to Tables 16-17): turns are XML-tagged
(``<user>``, ``<assistant>``, ``<tool>``) and tool calls are **pipe-format**
``name|{json}`` (NOT OpenAI ``tool_calls``). OpenAI Function Calling (Fig 2) is
the OUTPUT normalisation only — :func:`synthesize_dialogue` converts the final
dialogue to ``user`` / ``assistant`` / ``tool`` roles with native ``tool_calls``
before returning.

This module replaces the old minimal ``multi_agent_dialogue`` round-robin stub
in :mod:`src.data.construction` (which now delegates here).
"""

from __future__ import annotations

import json
import re
from typing import Any

from toolsynth.methods.acebench.data.api_synthesis import _api_def_to_tool_def
from toolsynth.methods.acebench.data.dialogue_plan import PlanReq, render_plan_text
from toolsynth.evaluation import Call, parse_function_calls
from toolsynth.methods.acebench.llm_compat import DEFAULT_MODEL, chat_complete
from toolsynth.methods.acebench.prompts.normal_dialogue import (
    render_assistant_prompt,
    render_tool_agent_prompt,
    render_user_agent_prompt,
)

# ToolFlow dialogues average ~6-10 turns; the paper does not state a cap.
DEFAULT_TURN_LIMIT: int = 12

#: How many times a single Tool Call Request step may be re-attempted when the
#: assistant replies without emitting a call. ToolFlow §3.3 has the user agent
#: hold on an unsatisfied requirement, but an unbounded hold lets one step
#: consume ``turn_limit`` and truncate every later step; after this many
#: clarification exchanges the loop moves on and records the dialogue as
#: ``truncated`` rather than spinning.
DEFAULT_STEP_RETRIES: int = 2

# Extracts the ``<user>...</user>`` continuation from the user agent's response
# (Table 16 emits a preamble stating the current plan step, then the turn).
_USER_TAG_RE = re.compile(r"<user>\s*(.*?)\s*</user>", re.DOTALL)


def _tool_definitions_text(tool_subset: list) -> str:
    """Serialize the candidate tools to JSON for the prompts' tool-def slots."""
    tool_defs = [_api_def_to_tool_def(api) for api in tool_subset]
    return json.dumps(tool_defs, ensure_ascii=False, indent=2)


def _history_blob(turns: list[dict[str, Any]]) -> str:
    """Render the accumulated turns as the ToolFlow XML-tagged history blob."""
    parts: list[str] = []
    for turn in turns:
        tag = turn["role"]  # user | assistant | tool
        parts.append(f"<{tag}>{turn['content']}</{tag}>")
    return "\n".join(parts)


def _extract_user_turn(raw: str) -> str:
    """Pull the ``<user>`` continuation out of the user agent's response."""
    match = _USER_TAG_RE.search(raw)
    return (match.group(1).strip() if match else raw.strip())


def _extract_tool_results(raw: str, name: str) -> str:
    """Extract the ``results`` value for ``name`` from the tool agent's JSON list.

    The tool agent (Table 18) returns ``[{"name": ..., "results": ...}, ...]``.
    Returns the matching ``results`` (or the first item's) serialised as JSON for
    the ``<tool>`` turn; ``"{}"`` on a parse failure (conservative).
    """
    try:
        data = json.loads(raw)
    except (ValueError, SyntaxError):
        return "{}"
    items = data if isinstance(data, list) else [data] if isinstance(data, dict) else []
    for item in items:
        if isinstance(item, dict) and item.get("name") == name:
            return json.dumps(item.get("results", {}), ensure_ascii=False)
    if items and isinstance(items[0], dict):
        return json.dumps(items[0].get("results", {}), ensure_ascii=False)
    return "{}"


# ----------------------------------------------------------------------------
# The three agents (one DeepSeek call per step)
# ----------------------------------------------------------------------------
class UserAgent:
    """The user agent (Table 16): emits one ``<user>`` turn per plan step."""

    def __init__(self, client: Any, *, model: str = DEFAULT_MODEL,
                 temperature: float = 0.7) -> None:
        self.client = client
        self.model = model
        self.temperature = temperature

    async def step(
        self, plan: list[PlanReq], history: list[dict[str, Any]], pointer: int,
        style: str, tool_definition: str, profile: dict | None = None,
    ) -> str:
        plan_text = render_plan_text(plan)
        history_text = _history_blob(history)
        prompt = render_user_agent_prompt(
            style, tool_definition, plan_text, history_text, profile=profile)
        completion = await chat_complete(
            self.client, [{"role": "user", "content": prompt}],
            model=self.model, temperature=self.temperature)
        return _extract_user_turn(completion.choices[0].message.content or "")


class AssistantAgent:
    """The assistant agent (Table 17): replies, emitting pipe-format calls.

    The Table 17 system prompt (with the tool definitions appended) plus the
    XML-tagged history drives a free-form completion; any ``name|{json}`` pipe
    calls in the reply are parsed via :func:`parse_function_calls`. Returns the
    raw reply text (kept verbatim in the history, pipe calls inline — matching
    Table 16's ``<assistant>prose name|{...}</assistant>``) and the parsed calls.
    """

    def __init__(self, client: Any, tool_definition: str, *,
                 model: str = DEFAULT_MODEL, temperature: float = 0.7) -> None:
        self.client = client
        self.tool_definition = tool_definition
        self.model = model
        self.temperature = temperature

    async def step(
        self, history: list[dict[str, Any]],
    ) -> tuple[str, list[Call]]:
        system = render_assistant_prompt() + (
            "\n\nTool definitions:\n" + self.tool_definition)
        completion = await chat_complete(
            self.client,
            [
                {"role": "system", "content": system},
                {"role": "user", "content": _history_blob(history)},
            ],
            model=self.model, temperature=self.temperature)
        text = (completion.choices[0].message.content or "").strip()
        calls = parse_function_calls(text) or []
        return text, calls


class ToolAgent:
    """The tool agent (Table 18): simulates a schema-consistent return.

    Given one call and its tool definition, emits ``[{"name", "results"}]`` JSON
    (parsed by :func:`_extract_tool_results`). No JSON mode — the paper's return
    shape is a JSON LIST, which DeepSeek's ``json_object`` mode rejects; the
    prompt instructs plain JSON and we parse it.
    """

    def __init__(self, client: Any, *, model: str = DEFAULT_MODEL,
                 temperature: float = 0.0) -> None:
        self.client = client
        self.model = model
        self.temperature = temperature

    async def step(self, call: Call, tool_def_by_name: dict[str, str]) -> str:
        name = call["name"]
        arguments = call.get("arguments") or {}
        tool_def_text = tool_def_by_name.get(name, "{}")
        call_statement = f"{name}|{json.dumps(arguments, ensure_ascii=False)}"
        prompt = render_tool_agent_prompt(tool_def_text, call_statement)
        completion = await chat_complete(
            self.client, [{"role": "user", "content": prompt}],
            model=self.model, temperature=self.temperature)
        return _extract_tool_results(
            completion.choices[0].message.content or "", name)


# ----------------------------------------------------------------------------
# Output normalisation — XML/pipe wire -> OpenAI roles + native tool_calls
# ----------------------------------------------------------------------------
def _normalize_turns(turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert the internal wire turns to OpenAI ``user``/``assistant``/``tool``.

    Assistant turns carrying parsed calls get a native ``tool_calls`` list
    (``{"id", "type":"function", "function":{"name", "arguments": <json str>}}``);
    the raw reply (prose + inline pipe call) is kept as ``content``. User/tool
    turns pass through as ``{role, content}``.
    """
    normalized: list[dict[str, Any]] = []
    for index, turn in enumerate(turns):
        role = turn["role"]
        calls = turn.get("calls") or []
        if role == "assistant" and calls:
            tool_calls = []
            for call in calls:
                tool_calls.append({
                    "id": f"call_{index}_{call['name']}",
                    "type": "function",
                    "function": {
                        "name": call["name"],
                        "arguments": json.dumps(
                            call.get("arguments") or {}, ensure_ascii=False),
                    },
                })
            normalized.append({
                "role": "assistant", "content": turn["content"],
                "tool_calls": tool_calls,
            })
        else:
            normalized.append({"role": role, "content": turn["content"]})
    return normalized


# ----------------------------------------------------------------------------
# The turn loop (ToolFlow §3.3, steps A->E)
# ----------------------------------------------------------------------------
async def synthesize_dialogue(
    tool_subset: list, plan: list[PlanReq], client: Any, *,
    turn_limit: int = DEFAULT_TURN_LIMIT, style: str = "English",
    model: str = DEFAULT_MODEL, temperature: float = 0.7,
    profile: dict | None = None, max_step_retries: int = DEFAULT_STEP_RETRIES,
) -> dict[str, Any]:
    """Run the ToolFlow 3-agent protocol over one plan (steps A->E).

    Per plan step: **(A)** :class:`UserAgent` emits a ``<user>`` turn; **(B)**
    :class:`AssistantAgent` replies (with a pipe-format call when a tool is
    needed); **(C)** if it called a tool, :class:`ToolAgent` simulates the
    return; **(D)** the assistant emits a follow-up reply; **(E)** stop on
    plan-exhaustion or :data:`DEFAULT_TURN_LIMIT`.

    Pointer advancement follows the step's Table 14 ``kind``: a **Chitchat**
    step is satisfied by a no-call reply and advances immediately; a **Tool Call
    Request** holds the pointer for up to ``max_step_retries`` clarification
    exchanges (ToolFlow §3.3's "check whether the current request in the plan
    has been completed") and then advances anyway, so no single step can eat the
    turn budget.

    Returns ``{"dialogue": <normalized OpenAI turns>, "calls": [Call, ...],
    "plan": plan, "tool_subset": [...], "steps_completed": int,
    "truncated": bool}``. The internal XML/pipe wire format is normalised to
    OpenAI roles + native ``tool_calls`` on output only.

    ``profile`` (ACEBench §A.1 line 298, Preference) — when supplied, the
    supplementary user-profile block is threaded into every user-agent prompt so
    argument values derived from the profile are omitted from the user turn
    (forcing the assistant to mine them). ``None`` is backward compatible.
    """
    tool_definition = _tool_definitions_text(tool_subset)
    tool_def_by_name: dict[str, str] = {}
    for api in tool_subset:
        tool_def = _api_def_to_tool_def(api)
        tool_def_by_name[tool_def["function"]["name"]] = json.dumps(
            tool_def, ensure_ascii=False)

    user_agent = UserAgent(client, model=model, temperature=temperature)
    assistant_agent = AssistantAgent(
        client, tool_definition, model=model, temperature=temperature)
    tool_agent = ToolAgent(client, model=model)

    turns: list[dict[str, Any]] = []
    realised_calls: list[Call] = []
    pointer = 0
    retries = 0
    while pointer < len(plan) and len(turns) < turn_limit:
        requirement = plan[pointer]
        # (A) user turn
        user_utteration = await user_agent.step(
            plan, turns, pointer, style, tool_definition, profile=profile)
        turns.append({"role": "user", "content": user_utteration})
        # (B) assistant turn (may emit a pipe-format call)
        reply, calls = await assistant_agent.step(turns)
        turns.append({"role": "assistant", "content": reply, "calls": calls})
        if not calls:
            # ToolFlow §3.3 — the user agent "first checks whether the current
            # request in the plan has been completed" before advancing. What
            # counts as complete depends on the requirement's KIND (Table 14):
            # ``.get`` so a hand-built plan missing ``kind`` degrades to the
            # conservative Tool-Call-Request branch rather than raising.
            if requirement.get("kind") == "chitchat":
                # A Chitchat step asks for exactly this — a conversational turn
                # with no tool call. It is SATISFIED, so advance. Holding here
                # (the previous behaviour) deadlocked the pointer: a plan
                # [tool, chitchat, tool] burned the rest of ``turn_limit`` on
                # step 2 and never reached step 3, silently truncating the
                # dialogue with no error signal.
                pointer += 1
                retries = 0
                continue
            # A Tool Call Request is NOT satisfied by a clarification reply:
            # hold the pointer and let the user agent expand on the same step.
            # Bounded by ``max_step_retries`` so one step the assistant refuses
            # to serve cannot consume the whole turn budget and truncate every
            # later step.
            retries += 1
            if retries > max_step_retries:
                pointer += 1
                retries = 0
            continue
        retries = 0
        realised_calls.extend(calls)
        # requirement judged complete (a tool call was emitted) -> advance.
        pointer += 1
        # (C) tool turn(s) — simulate each call
        for call in calls:
            result = await tool_agent.step(call, tool_def_by_name)
            turns.append({
                "role": "tool", "content": result, "name": call["name"]})
        # (D) assistant follow-up reply
        followup, followup_calls = await assistant_agent.step(turns)
        turns.append({
            "role": "assistant", "content": followup, "calls": followup_calls})
        if followup_calls:
            realised_calls.extend(followup_calls)

    return {
        "dialogue": _normalize_turns(turns),
        "calls": realised_calls,
        "plan": list(plan),
        "tool_subset": list(tool_subset),
        # How much of the plan was actually realised. ``truncated`` marks a run
        # that hit ``turn_limit`` with plan steps left, so a sweep can count and
        # filter the short dialogues instead of silently scoring them.
        "steps_completed": pointer,
        "truncated": pointer < len(plan),
    }


def filter_dialogue(dialogue_result: dict[str, Any]) -> bool:
    """Rule-based accept/reject of a synthesized dialogue (ToolFlow §3.3 stand-in).

    Structural checks on the normalized ``dialogue``:

      - at least one turn and at least one realised tool call (the dialogue must
        resolve a request through a tool);
      - every assistant turn carrying ``tool_calls`` is followed by a ``tool``
        turn (no dangling call without a simulated return);
      - the first turn is a user turn (the dialogue opens with a request).

    [UNRESOLVED — ToolFlow §3.3] — ToolFlow does NOT enumerate its filter rules;
    it delegates them to APIGen / ToolACE (Liu et al., 2024a,b). This reuses the
    :mod:`src.data.quality` rule shape as a reasonable stand-in.
    """
    dialogue = dialogue_result.get("dialogue") or []
    if len(dialogue) < 2:
        return False
    if dialogue[0].get("role") != "user":
        return False
    if not any(turn.get("tool_calls") for turn in dialogue
               if turn.get("role") == "assistant"):
        return False
    for index, turn in enumerate(dialogue):
        if turn.get("role") == "assistant" and turn.get("tool_calls"):
            if (index + 1 >= len(dialogue)
                    or dialogue[index + 1].get("role") != "tool"):
                return False
    return True
