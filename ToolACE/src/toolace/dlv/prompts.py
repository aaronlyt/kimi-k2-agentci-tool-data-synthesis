"""Alg-6 expert prompt builders -- Hallucination / Consistency / Tool Response
+ the auxiliary repetition / meaningless-token prompt.

This module reconstructs the four model-verification prompts of ``§2 / Alg-6``
(paper.md Sec. 2.3 lines 118-124). The paper's Appendix F (line 390) contains
NO agent prompts (only benchmark examples), so per addendum D2 these templates
are reconstructed faithfully from the paper's own prose and each is annotated
``[INFERRED from §2.3, line 118/120/122/124 -- "<paper quote>"]``. They are
real, runnable templates -- NOT stubs.

The four builders map onto the four Alg-6 sub-queries:

* :func:`build_hallucination_prompt` -- Step M2 (Hallucination Detection,
  Sec. 2.3 line 118).
* :func:`build_consistency_prompt` -- Step M3 (Consistency Validation,
  Sec. 2.3 line 120).
* :func:`build_tool_response_prompt` -- Step M4 (Tool Response Check,
  Sec. 2.3 line 122).
* :func:`build_auxiliary_prompt` -- Step M5 (auxiliary repetition /
  meaningless-token check, Sec. 2.3 line 124).

The :func:`_extract_json_object` helper mirrors the same-named helpers in
``toolace.tss.prompts`` and ``toolace.sdg.prompts`` so all three agent
families parse their JSON identically (the experts emit JSON verdicts).

Ties to: ``§2 / Alg-6`` (the four expert prompts).
"""

from __future__ import annotations

import json
from typing import Any

from ..schemas import DialogSample

# ---------------------------------------------------------------------------
# JSON-object extraction helper (mirrors toolace.tss/sdg.prompts._extract_json_object)
# ---------------------------------------------------------------------------


def extract_json_object(text: str) -> str | None:
    """Return the substring of ``text`` spanning the outermost ``{...}`` block.

    Handles the common LLM wrappings the experts emit in practice: a leading
    ```` ```json ```` fence, stray prose before/after the object, and nested
    braces. Returns ``None`` when no balanced ``{...}`` block is present, so
    the expert decoders can treat the generation as an un-parseable output
    (retried up to ``VERIFIER_MAX_RETRIES``).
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
                in_fence = not in_fence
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
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return fenced[start : i + 1]
    return None


# ---------------------------------------------------------------------------
# Serialization helpers -- render a DialogSample into the prompt text
# ---------------------------------------------------------------------------


def _serialize_api_pool(apis: list) -> str:
    """Render the dialog's tool list as JSON for the expert prompt."""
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


def _serialize_dialog(sample: DialogSample) -> str:
    """Render the multi-turn dialog as a readable transcript for the experts."""
    lines: list[str] = []
    for idx, turn in enumerate(sample.dialog):
        if turn.role == "assistant" and turn.tool_calls:
            calls = [
                {"api_name": tc.api_name, "arguments": tc.arguments}
                for tc in turn.tool_calls
            ]
            payload = json.dumps(calls, ensure_ascii=False)
            lines.append(f"[turn {idx}] assistant: {turn.content}\n  tool_calls: {payload}")
        elif turn.role == "tool" and turn.tool_responses:
            payload = json.dumps(turn.tool_responses, ensure_ascii=False)
            lines.append(f"[turn {idx}] tool: {turn.content}\n  tool_responses: {payload}")
        else:
            lines.append(f"[turn {idx}] {turn.role}: {turn.content}")
    return "\n".join(lines)


def _collect_tool_calls(sample: DialogSample) -> list[dict]:
    """Flatten every (api_name, arguments) pair from the dialog (M2 input)."""
    out: list[dict] = []
    for turn in sample.dialog:
        if turn.role == "assistant" and turn.tool_calls:
            for tc in turn.tool_calls:
                out.append({"api_name": tc.api_name, "arguments": tc.arguments})
    return out


def _collect_tool_responses(sample: DialogSample) -> list[dict]:
    """Flatten every (api_name, result) pair from the dialog (M4 input).

    The tool agent labels its results with ``api_name`` when available; when
    it does not, the matched API is inferred from the call order at the
    expert layer (the prompt presents both the call list and the response
    list in order so the expert can pair them).
    """
    out: list[dict] = []
    for turn in sample.dialog:
        if turn.role == "tool" and turn.tool_responses:
            for resp in turn.tool_responses:
                if isinstance(resp, dict):
                    out.append(resp)
    return out


def _all_user_queries(sample: DialogSample) -> str:
    """Every user turn's content, numbered (M2/M3 grounding context).

    The hallucination auditor must judge EACH tool call's argument values
    against what the user actually said. In a multi-turn dialog a call may be
    grounded in a LATER user turn than the opening one, so the auditor needs
    ALL user turns -- not just the first. (The first-only view previously
    caused tool calls whose arguments appeared in a follow-up user turn to be
    falsely flagged as fabricated.)
    """
    contents = [t.content for t in sample.dialog if t.role == "user" and t.content]
    if not contents:
        return ""
    return "\n".join(f"[user turn {i + 1}] {c}" for i, c in enumerate(contents))


# ---------------------------------------------------------------------------
# M2 -- Hallucination Detection (Sec. 2.3 line 118)
# ---------------------------------------------------------------------------


def build_hallucination_prompt(sample: DialogSample) -> str:
    """Build the Hallucination Detection expert prompt (Alg-6 Step M2).

    [INFERRED from §2.3, line 118 -- "Identifies whether the values of input
    parameters in function calls are fabricated--not mentioned in either the
    user query or the system prompt"]

    Role: a hallucination auditor. Task: for each tool call's argument value,
    decide whether the value is GROUNDED in (mentioned in or directly
    inferable from) the user query or the system prompt, vs. FABRICATED by
    the assistant. Emits one JSON verdict per tool call.
    """
    tool_calls = _collect_tool_calls(sample)
    user_query = _all_user_queries(sample)
    system_prompt = sample.system_prompt or ""
    return (
        "You are a strict hallucination auditor for function-calling data. "
        "Your job is to decide, for EACH tool call's argument value, whether "
        "the value is GROUNDED in the user query or the system prompt, or "
        "FABRICATED.\n"
        "[INFERRED from §2.3, line 118 -- \"Identifies whether the values of "
        "input parameters in function calls are fabricated--not mentioned in "
        "either the user query or the system prompt\"]\n\n"
        "A value is GROUNDED if it is mentioned verbatim in the user query, "
        "mentioned in the system prompt, OR is a structurally-forced value "
        "(e.g. a default, a page-size constant the assistant must pick). A "
        "value is FABRICATED if the assistant invented a specific entity "
        "(name, id, date, coordinate, ...) that the user never supplied and "
        "the system prompt does not fix.\n\n"
        f"System prompt:\n{system_prompt}\n\n"
        f"User queries (every user turn, in order):\n{user_query}\n\n"
        f"Tool calls to audit:\n{json.dumps(tool_calls, ensure_ascii=False, indent=2)}\n\n"
        "Respond with EXACTLY ONE JSON object of the form:\n"
        "{\"calls\": [{\"api_name\": \"<name>\", \"fabricated\": <true|false>, "
        "\"reason\": \"<one short sentence>\"}, ...]}\n"
        "List one entry per tool call. Do not output anything else."
    )


# ---------------------------------------------------------------------------
# M3 -- Consistency Validation (Sec. 2.3 line 120)
# ---------------------------------------------------------------------------


def build_consistency_prompt(sample: DialogSample) -> str:
    """Build the Consistency Validation expert prompt (Alg-6 Step M3).

    [INFERRED from §2.3, line 120 -- "Verifies that the responses can
    effectively complete the user's task and ensures the dialogue content
    adheres to the constraints and instructions in the user query and system
    prompt"]

    Role: a task-completion auditor. Task: decide whether the assistant's
    responses (a) actually accomplish the user's stated task and (b) obey
    every constraint / instruction the user query and system prompt declare.
    """
    user_query = _all_user_queries(sample)
    system_prompt = sample.system_prompt or ""
    transcript = _serialize_dialog(sample)
    return (
        "You are a strict task-completion auditor for function-calling data. "
        "Your job is to decide whether the assistant's responses COMPLETE the "
        "user's task and OBEY every constraint in the user query and system "
        "prompt.\n"
        "[INFERRED from §2.3, line 120 -- \"Verifies that the responses can "
        "effectively complete the user's task and ensures the dialogue "
        "content adheres to the constraints and instructions in the user "
        "query and system prompt\"]\n\n"
        "Fail the dialog if: the assistant leaves the user's actual goal "
        "unaddressed; the assistant violates an explicit instruction (e.g. "
        "the system prompt's tool list, response language, or call format); "
        "the assistant fabricates a result instead of calling the right API; "
        "or the dialog contradicts itself across turns. Pass otherwise.\n\n"
        f"System prompt:\n{system_prompt}\n\n"
        f"User queries (every user turn, in order):\n{user_query}\n\n"
        f"Dialog transcript:\n{transcript}\n\n"
        "Respond with EXACTLY ONE JSON object of the form:\n"
        "{\"consistent\": <true|false>, \"reason\": \"<one short sentence>\"}\n"
        "Do not output anything else."
    )


# ---------------------------------------------------------------------------
# M4 -- Tool Response Check (Sec. 2.3 line 122)
# ---------------------------------------------------------------------------


def build_tool_response_prompt(sample: DialogSample) -> str:
    """Build the Tool Response Check expert prompt (Alg-6 Step M4).

    [INFERRED from §2.3, line 122 -- "Ensures that the simulated tool
    responses align with the API definition"]

    Role: a tool-response auditor. Task: for each tool call, decide whether
    the simulated tool response aligns with the matched API's definition
    (``returns`` schema, value plausibility, correct field names).
    """
    api_block = _serialize_api_pool(sample.api_pool_subset)
    tool_calls = _collect_tool_calls(sample)
    tool_responses = _collect_tool_responses(sample)
    return (
        "You are a strict tool-response auditor for function-calling data. "
        "Your job is to decide, for EACH tool call, whether the simulated "
        "tool response ALIGNS with the matched API's definition.\n"
        "[INFERRED from §2.3, line 122 -- \"Ensures that the simulated tool "
        "responses align with the API definition\"]\n\n"
        "A response ALIGNS when it carries the fields the API's ``returns`` "
        "schema declares, with plausible values of the declared types (e.g. "
        "a ``get_weather`` call returns a temperature, not a list of stock "
        "prices). A response MIS-ALIGNS when it returns the wrong shape, the "
        "wrong fields, an implausible value, or an error that masks a "
        "non-call.\n\n"
        f"Available API definitions:\n{api_block}\n\n"
        f"Tool calls (in order):\n{json.dumps(tool_calls, ensure_ascii=False, indent=2)}\n\n"
        f"Simulated tool responses (in order):\n"
        f"{json.dumps(tool_responses, ensure_ascii=False, indent=2)}\n\n"
        "Respond with EXACTLY ONE JSON object of the form:\n"
        "{\"calls\": [{\"api_name\": \"<name>\", \"aligned\": <true|false>, "
        "\"reason\": \"<one short sentence>\"}, ...]}\n"
        "List one entry per tool call, paired with its response by order. Do "
        "not output anything else."
    )


# ---------------------------------------------------------------------------
# M5 -- Auxiliary repetition / meaningless-token prompt (Sec. 2.3 line 124)
# ---------------------------------------------------------------------------


def build_auxiliary_prompt(sample: DialogSample) -> str:
    """Build the auxiliary repetition / meaningless-token adjudication prompt
    (Alg-6 Step M5).

    [INFERRED from §2.3, line 124 -- "We also incorporate other verification
    prompts to eliminate repetitive responses and meaningless tokens in the
    data"]

    The rule-based pre-pass in :mod:`toolace.dlv.model_verifier` already flags
    obvious repetition (REP_NGRAM) and meaningless-token runs (MEANINGLESS_RUN)
    deterministically; this prompt is the LLM adjudicator the layer calls ONLY
    when the rule is borderline. Role: a noise auditor. Task: read the flagged
    response(s) and return a final meaningless-vs-not verdict.
    """
    transcript = _serialize_dialog(sample)
    return (
        "You are a noise auditor for function-calling data. A response in the "
        "dialog below has been flagged as borderline-repetitive or borderline-"
        "meaningless by a character-level pre-check. Your job is to read it "
        "in context and return a final verdict.\n"
        "[INFERRED from §2.3, line 124 -- \"We also incorporate other "
        "verification prompts to eliminate repetitive responses and "
        "meaningless tokens in the data\"]\n\n"
        "A response is REPETITIVE if a long phrase repeats to the point of "
        "carrying no new information, and MEANINGLESS if it is dominated by "
        "punctuation/symbol noise or garbage tokens. A response that merely "
        "restates a tool result for the user is NOT repetitive.\n\n"
        f"Dialog transcript:\n{transcript}\n\n"
        "Respond with EXACTLY ONE JSON object of the form:\n"
        "{\"problematic\": <true|false>, \"reason\": \"<one short sentence>\"}\n"
        "Do not output anything else."
    )


# ---------------------------------------------------------------------------
# Parsers -- map an expert's JSON response to a typed verdict field
# ---------------------------------------------------------------------------


def parse_hallucination_verdict(text: str) -> tuple[bool, str] | None:
    """Parse M2's ``{"calls": [...]}`` into ``(all_grounded, reason)``.

    Returns ``None`` when the response is un-parseable (the caller retries up
    to ``VERIFIER_MAX_RETRIES`` then treats the aspect as fail). ``all_grounded``
    is ``True`` iff NO call is flagged fabricated.
    """
    candidate = extract_json_object(text)
    if candidate is None:
        return None
    try:
        data: Any = json.loads(candidate)
    except (ValueError, TypeError):
        return None
    if not isinstance(data, dict):
        return None
    calls = data.get("calls")
    if not isinstance(calls, list) or not calls:
        return None
    fabricated = [c for c in calls if isinstance(c, dict) and c.get("fabricated")]
    if not fabricated:
        return True, "no fabricated argument values detected"
    reasons = "; ".join(
        f"{c.get('api_name', '?')}: {c.get('reason', '')}" for c in fabricated
    )
    return False, f"fabricated argument values -- {reasons}"


def parse_consistency_verdict(text: str) -> tuple[bool, str] | None:
    """Parse M3's ``{"consistent": bool, "reason": str}``."""
    candidate = extract_json_object(text)
    if candidate is None:
        return None
    try:
        data: Any = json.loads(candidate)
    except (ValueError, TypeError):
        return None
    if not isinstance(data, dict):
        return None
    flag = data.get("consistent")
    if not isinstance(flag, bool):
        return None
    reason = data.get("reason") if isinstance(data.get("reason"), str) else ""
    return flag, reason


def parse_tool_response_verdict(text: str) -> tuple[bool, str] | None:
    """Parse M4's ``{"calls": [...]}`` into ``(all_aligned, reason)``."""
    candidate = extract_json_object(text)
    if candidate is None:
        return None
    try:
        data: Any = json.loads(candidate)
    except (ValueError, TypeError):
        return None
    if not isinstance(data, dict):
        return None
    calls = data.get("calls")
    if not isinstance(calls, list) or not calls:
        return None
    misaligned = [c for c in calls if isinstance(c, dict) and not c.get("aligned")]
    if not misaligned:
        return True, "all tool responses align with their API definitions"
    reasons = "; ".join(
        f"{c.get('api_name', '?')}: {c.get('reason', '')}" for c in misaligned
    )
    return False, f"mis-aligned tool responses -- {reasons}"


def parse_auxiliary_verdict(text: str) -> tuple[bool, str] | None:
    """Parse M5's ``{"problematic": bool, "reason": str}``.

    Returns ``(ok, reason)`` where ``ok`` is ``True`` when the response is NOT
    problematic (i.e. it is acceptable). Inverted from the expert's
    ``problematic`` flag so the caller can treat the return uniformly with the
    other experts' ``(ok, reason)`` convention.
    """
    candidate = extract_json_object(text)
    if candidate is None:
        return None
    try:
        data: Any = json.loads(candidate)
    except (ValueError, TypeError):
        return None
    if not isinstance(data, dict):
        return None
    flag = data.get("problematic")
    if not isinstance(flag, bool):
        return None
    reason = data.get("reason") if isinstance(data.get("reason"), str) else ""
    return (not flag), reason
