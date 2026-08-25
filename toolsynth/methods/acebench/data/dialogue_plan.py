"""ToolFlow dialogue-plan generation (Table 14, verbatim) — Alg-9 Normal arm.

The first stage of ToolFlow's dialogue synthesis (§3.2): given the candidate
tools and a target turn count, one DeepSeek call with the VERBATIM Table 14
prompt (:func:`src.prompts.normal_dialogue.render_plan_prompt`) produces a
numbered conversation-flow plan. Each line is
``<n>. Tool Call Request | Chitchat : <user-intent prose>`` (NOT a JSON object).

:func:`generate_plan` parses that numbered list into an internal
``list[PlanReq]`` (``{index, kind, intent}``) that drives the 3-agent loop in
:mod:`src.data.normal_dialogue`. :func:`render_plan_text` rebuilds the numbered
list to fill the user-agent prompt's ``[conversation_plan]`` slot.
"""

from __future__ import annotations

import json
import re
from typing import TypedDict

from toolsynth.methods.acebench.data.api_synthesis import _api_def_to_tool_def
from toolsynth.methods.acebench.llm_compat import DEFAULT_MODEL, chat_complete
from toolsynth.methods.acebench.prompts.normal_dialogue import render_plan_prompt


class PlanReq(TypedDict):
    """One line of a ToolFlow conversation plan.

      - ``index`` — the 1-based line number.
      - ``kind`` — ``"tool"`` (a Tool Call Request) or ``"chitchat"``.
      - ``intent`` — the user-intent prose after the label.
    """

    index: int
    kind: str
    intent: str


# Matches a plan line: ``<n>. Tool Call Request | Chitchat : <intent>``. The
# label is matched case-insensitively and tolerates extra inner spaces
# (``Tool Call Request`` / ``Tool call request``); the separator may be ``:`` or
# the full-width ``：``. MULTILINE so ``^`` / ``$`` bind per line.
_PLAN_LINE_RE = re.compile(
    r"^\s*(\d+)\s*[.)]\s*(tool\s*call\s*(?:request|requirement)|chitchat)\b"
    r"\s*[:：]?\s*(.*)$",
    re.IGNORECASE | re.MULTILINE,
)


def _parse_plan(text: str) -> list[PlanReq]:
    """Parse the Table 14 numbered list into ``list[PlanReq]``.

    Returns ``[]`` when no plan line is found (caller treats as a generation
    failure and may supply a fallback one-line plan).
    """
    plan: list[PlanReq] = []
    for match in _PLAN_LINE_RE.finditer(text):
        raw_kind = match.group(2).lower()
        kind = "chitchat" if "chitchat" in raw_kind else "tool"
        plan.append({
            "index": int(match.group(1)),
            "kind": kind,
            "intent": (match.group(3) or "").strip(),
        })
    return plan


def render_plan_text(plan: list[PlanReq]) -> str:
    """Rebuild the Table 14 numbered list (for the ``[conversation_plan]`` slot).

    ``kind`` is mapped back to the paper's labels (``Tool Call Request`` /
    ``Chitchat``). This is the inverse of :func:`_parse_plan` for the lines we
    kept, so the user agent sees the plan in the paper's format.
    """
    lines: list[str] = []
    for req in plan:
        label = "Chitchat" if req["kind"] == "chitchat" else "Tool Call Request"
        lines.append(f"{req['index']}. {label}: {req['intent']}")
    return "\n".join(lines)


def _tool_defs_text(tool_subset: list) -> str:
    """Serialize the candidate tools to JSON text for the ``[tool_defs]`` slot."""
    tool_defs = [_api_def_to_tool_def(api) for api in tool_subset]
    return json.dumps(tool_defs, ensure_ascii=False, indent=2)


# Steering paragraphs for the ACEBench §A.1 line 294 multi-turn sub-types. These
# are APPENDED to the already-rendered verbatim Table 14 prompt (the template
# itself is never mutated); they constrain the plan's requirement pattern so the
# two multi-turn sub-types are actually produced.
_MULTI_TURN_MODE_STEERING: dict[str, str] = {
    "switch": (
        "\n\nAdditional constraint for this dialogue (ACEBench §A.1 line 294, "
        "multi-turn \"switch\"): design the requests so the conversation "
        "PROGRESSES BY CHANGING TOPICS — consecutive requirements should address "
        "distinct subjects (different tools / different intents) rather than "
        "refine the same one."
    ),
    "adjust": (
        "\n\nAdditional constraint for this dialogue (ACEBench §A.1 line 294, "
        "multi-turn \"adjust\"): design the requests so the conversation EVOLVES "
        "BY REFINING OR MODIFYING THE ORIGINAL REQUEST — consecutive requirements "
        "should build on, narrow down, or adjust the same initial intent rather "
        "than switch to a new subject."
    ),
}


async def generate_plan(
    tool_subset: list, client, *, tgt_turn_num: int | None = None,
    model: str = DEFAULT_MODEL, temperature: float = 0.7,
    multi_turn_mode: str | None = None,
) -> list[PlanReq]:
    """Generate the conversation plan via the VERBATIM Table 14 prompt.

    One DeepSeek call; the response is the numbered ``Tool Call Request |
    Chitchat`` list, parsed by :func:`_parse_plan`. ``tgt_turn_num`` defaults to
    ``max(3, len(tool_subset))`` (ToolFlow samples 3-6 tools; the target turn
    count is the paper's prompt slot). Returns ``[]`` on a generation that yields
    no plan line (caller supplies a fallback).

    ``multi_turn_mode`` ("switch" / "adjust", §A.1 line 294) appends a steering
    paragraph to the rendered prompt so the plan's requirements exhibit the
    chosen multi-turn sub-type. The verbatim Table 14 template is untouched;
    only a labelled constraint is appended. ``None`` (default) is unconstrained.
    """
    if tgt_turn_num is None:
        tgt_turn_num = max(3, len(tool_subset))
    prompt = render_plan_prompt(_tool_defs_text(tool_subset), tgt_turn_num)
    if multi_turn_mode:
        steering = _MULTI_TURN_MODE_STEERING.get(multi_turn_mode)
        if steering is not None:
            prompt += steering
    completion = await chat_complete(
        client,
        [{"role": "user", "content": prompt}],
        model=model,
        temperature=temperature,
    )
    return _parse_plan(completion.choices[0].message.content or "")
