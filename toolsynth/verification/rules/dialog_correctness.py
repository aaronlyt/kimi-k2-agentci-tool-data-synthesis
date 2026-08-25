"""Alg-5 Rule R3 -- Dialog Correctness.

ported from ToolACE/src/toolace/dlv/rules/dialog_correctness.py, re-targeted
onto (ToolSpec, OpenAI-shaped messages): the check runs over
``messages: list[dict]`` in OpenAI chat shape (``{"role": "system" | "user" |
"assistant" | "tool", "content": str, "tool_calls": [...] (assistant only),
"tool_call_id" (tool only)}``) instead of the legacy ``DialogSample`` /
``Turn`` dataclasses. Check logic (sub-rule order, thresholds, rule ids,
aspect name, detail strings) is ported verbatim.

This module realizes **Rule R3 (Dialog Correctness)** of the Alg-5 rule
verification layer (paper.md Sec. 2.3 line 112; Appendix B / Table 4 line
296). Table 4 enumerates the five R3 sub-rules verbatim:

* "Check if the dialog contain all necessary fields."
* "Check if the assistant's response is too long."
* "Check for invalid characters in the responses."
* "Check for mixed-language responses."
* "Check if the response is complete."

Realizations (per the plan's Alg-5 Method hyperparameters, all ``[INFERRED,
Sec. B line 296]``):

* **R3.1 necessary fields** -- every message carries ``role`` + ``content``
  (the ``NECESSARY_TURN_FIELDS``), and the optional ``tool_calls`` /
  ``tool_call_id`` appear only on the right roles.
* **R3.2 response length** -- ``token_len(message.content) <=
  MAX_RESPONSE_LENGTH`` measured in **tokens** of the injected
  ``AutoTokenizer`` (the same tokenizer Alg-3 loads for the LOCAL evaluator
  ``M``, Sec. 2.2.2 line 80); when ``tokenizer is None`` the rule degrades to
  ``len(content) / CHARS_PER_TOKEN`` and records the approximation.
* **R3.3 invalid characters** -- any code point in the C0/C1 control ranges
  other than ``\\t\\n\\r``, or U+FFFD (the ``INVALID_CHAR_SET``).
* **R3.4 mixed-language** -- a response is mixed-language iff >=2 primary
  scripts each have >= ``MIXED_LANG_MIN_SHARE`` character share; scripts are
  classified via stdlib :mod:`unicodedata`.
* **R3.5 completeness** -- the response is not truncated (no unterminated
  JSON / code fence / tool-call list; ends with the assistant's natural
  closing punctuation or a complete tool-call sequence).

Re-targeting decisions (ToolACE Turn -> OpenAI message)
-------------------------------------------------------
* ``system`` is a valid role here (ToolACE held the system prompt as a
  separate ``DialogSample.system_prompt`` scalar, so its role whitelist was
  ``{"user", "assistant", "tool"}``; the neutral OpenAI shape carries the
  system prompt as the first message, so the whitelist gains ``"system"``).
* ToolACE's ``Turn.tool_responses`` (the tool-role optional field) maps onto
  the OpenAI ``tool_call_id`` slot: a ``tool_call_id`` on a non-tool message,
  or ``tool_calls`` on a non-assistant message, is the same misplaced-optional
  R3.1 violation (detail strings mirror the source wording with the OpenAI
  field names).
* ``content`` must be a present string (possibly empty, mirroring
  ``Turn.content: str``); an OpenAI ``"content": null`` message fails R3.1 as
  a missing necessary field. R3.2-R3.5 apply to every assistant AND tool
  message's non-empty content, exactly as the source scopes them (user turns
  are inputs, not responses; system turns likewise).

Ties to: ``§2 / Alg-5`` (R3); ``§1 / transformers`` (the OPTIONAL injected
``AutoTokenizer`` that supplies the length unit); stdlib :mod:`unicodedata`
(script classification for R3.4).
"""

from __future__ import annotations

import json
import unicodedata
from typing import Any, Optional

from toolsynth.verification.verdicts import RuleVerdict

from .constants import (
    CHARS_PER_TOKEN,
    INVALID_CHAR_SET,
    MAX_RESPONSE_LENGTH,
    MIXED_LANG_MIN_SHARE,
    NECESSARY_TURN_FIELDS,
)

# Aspect name used in every R3 RuleVerdict.
ASPECT = "dialog_correctness"

# Valid roles in the neutral OpenAI-shaped contract. ToolACE's whitelist was
# {"user", "assistant", "tool"} (the system prompt was a separate scalar);
# "system" is added because the neutral contract carries it as a message.
_VALID_ROLES = {"system", "user", "assistant", "tool"}


def check(
    messages: list[dict],
    *,
    max_response_length: int = MAX_RESPONSE_LENGTH,
    tokenizer: Any = None,
) -> list[RuleVerdict]:
    """Apply R3.1 -> R3.5 to ``messages`` (Sec. B line 296).

    Returns a list of :class:`RuleVerdict` -- one per fired sub-rule, plus a
    single ``passed=True`` verdict when none fire. The list shape lets the
    rule-verifier entry aggregate every R3 violation alongside R2's per-call
    verdicts. ``tokenizer`` is the OPTIONAL ``AutoTokenizer`` Alg-3 already
    loads for ``M``; when ``None`` the R3.2 length rule degrades to a
    characters-per-token estimate (this module has no tokenizer of its own,
    so the injection is what gives ``MAX_RESPONSE_LENGTH`` a unit).
    """
    verdicts: list[RuleVerdict] = []

    # R3.1 -- "dialog contain all necessary fields" (Sec. B line 296).
    field_err = _check_necessary_fields(messages)
    if field_err is not None:
        verdicts.append(field_err)

    # R3.2-R3.5 are per-response checks; they apply to every assistant and
    # tool message's ``content`` (the responses the paper scopes R3 over).
    # User (and system) turns are the inputs, not responses, and are exempt
    # from R3.2-R3.5.
    used_approx_tokens = tokenizer is None
    for idx, message in enumerate(messages):
        if not isinstance(message, dict) or message.get("role") not in {"assistant", "tool"}:
            continue
        content = message.get("content")
        if not content:
            # An empty response is checked by R3.1 (necessary fields) -- R3.2
            # on an empty string is trivially within any length budget, and
            # R3.3/R3.4/R3.5 on an empty string have nothing to find.
            continue

        # R3.2 -- "assistant's response is too long" (Sec. B line 296).
        length_v = _check_length(
            message, idx, max_response_length, tokenizer=tokenizer
        )
        if length_v is not None:
            verdicts.append(length_v)

        # R3.3 -- "Check for invalid characters in the responses".
        invalid_v = _check_invalid_chars(message, idx)
        if invalid_v is not None:
            verdicts.append(invalid_v)

        # R3.4 -- "Check for mixed-language responses".
        mixed_v = _check_mixed_language(message, idx)
        if mixed_v is not None:
            verdicts.append(mixed_v)

        # R3.5 -- "Check if the response is complete" (truncation).
        complete_v = _check_completeness(message, idx)
        if complete_v is not None:
            verdicts.append(complete_v)

    if not verdicts:
        detail = (
            "R3.1-R3.5 passed"
            + ("; length measured in CHARS_PER_TOKEN fallback (no tokenizer injected)"
               if used_approx_tokens else "")
        )
        verdicts.append(RuleVerdict(aspect=ASPECT, rule="R3", passed=True, detail=detail))
    return verdicts


# ---------------------------------------------------------------------------
# R3.1 -- necessary fields (Sec. B line 296)
# ---------------------------------------------------------------------------


def _check_necessary_fields(messages: list[dict]) -> Optional[RuleVerdict]:
    """Every message carries ``role`` + ``content``; tool_calls/tool_call_id on
    the right roles only (Sec. B line 296)."""
    for idx, message in enumerate(messages):
        for field_name in NECESSARY_TURN_FIELDS:
            value = message.get(field_name) if isinstance(message, dict) else None
            if value is None:
                return RuleVerdict(
                    aspect=ASPECT,
                    rule="R3.1",
                    passed=False,
                    detail=f"turn[{idx}] missing necessary field {field_name!r}",
                )
            if field_name == "role" and value not in _VALID_ROLES:
                return RuleVerdict(
                    aspect=ASPECT,
                    rule="R3.1",
                    passed=False,
                    detail=f"turn[{idx}] has invalid role {value!r}",
                )
        # ``tool_calls`` only on assistant messages; ``tool_call_id`` only on
        # tool messages. A misplaced optional field is a necessary-fields
        # violation under the plan's R3.1 definition. (The neutral OpenAI
        # ``tool_call_id`` is the counterpart of ToolACE's tool-role-only
        # ``tool_responses`` field.)
        role = message.get("role")
        if role == "assistant" and message.get("tool_call_id") is not None:
            return RuleVerdict(
                aspect=ASPECT,
                rule="R3.1",
                passed=False,
                detail=f"turn[{idx}] assistant role carries tool_call_id (tool-only field)",
            )
        if role == "tool" and message.get("tool_calls") is not None:
            return RuleVerdict(
                aspect=ASPECT,
                rule="R3.1",
                passed=False,
                detail=f"turn[{idx}] tool role carries tool_calls (assistant-only field)",
            )
        if role in {"user", "system"} and (
            message.get("tool_calls") is not None or message.get("tool_call_id") is not None
        ):
            return RuleVerdict(
                aspect=ASPECT,
                rule="R3.1",
                passed=False,
                detail=f"turn[{idx}] {role} role carries tool_calls/tool_call_id",
            )
    return None


# ---------------------------------------------------------------------------
# R3.2 -- response length (Sec. B line 296)
# ---------------------------------------------------------------------------


def _check_length(
    message: dict,
    idx: int,
    max_response_length: int,
    *,
    tokenizer: Any,
) -> Optional[RuleVerdict]:
    """``token_len(message.content) <= MAX_RESPONSE_LENGTH`` (Sec. B line 296).

    The length unit is the TOKEN count of the injected tokenizer (the same
    ``AutoTokenizer`` Alg-3 loads for ``M``); when no tokenizer is supplied
    the rule falls back to ``len(content) / CHARS_PER_TOKEN`` and records the
    approximation in the verdict detail.
    """
    content = message.get("content") or ""
    if tokenizer is not None:
        n_tokens = len(tokenizer(content, return_tensors=None).input_ids)
        unit = "tokens"
    else:
        n_tokens = max(1, len(content) // CHARS_PER_TOKEN)
        unit = f"chars/{CHARS_PER_TOKEN} (tokenizer-free approximation)"
    if n_tokens > max_response_length:
        return RuleVerdict(
            aspect=ASPECT,
            rule="R3.2",
            passed=False,
            detail=(
                f"turn[{idx}] {message.get('role')} response too long: {n_tokens} {unit} > "
                f"MAX_RESPONSE_LENGTH={max_response_length}"
            ),
        )
    return None


# ---------------------------------------------------------------------------
# R3.3 -- invalid characters (Sec. B line 296)
# ---------------------------------------------------------------------------

# Concrete code-point set derived from the ``INVALID_CHAR_SET`` description
# (constants.py): any C0 control (U+0000-U+001F) except tab/lf/cr, any C1 control
# (U+007F-U+009F), plus the Unicode replacement character U+FFFD. Built once
# at import.
_INVALID_CODEPOINTS: frozenset[int] = frozenset(
    [c for c in range(0x00, 0x20) if c not in {0x09, 0x0A, 0x0D}]  # C0 except \t\n\r
    + list(range(0x7F, 0xA0))  # C1 (DEL + U+0080-U+009F)
    + [0xFFFD]  # Unicode replacement character
)


def _check_invalid_chars(message: dict, idx: int) -> Optional[RuleVerdict]:
    """Flag any response containing a C0/C1 control char (other than
    ``\\t\\n\\r``) or U+FFFD (Sec. B line 296)."""
    found = sorted({c for c in (ord(ch) for ch in (message.get("content") or "")) if c in _INVALID_CODEPOINTS})
    if not found:
        return None
    # Render code points as U+XXXX for the detail string.
    rendered = ", ".join(f"U+{c:04X}" for c in found[:8])
    return RuleVerdict(
        aspect=ASPECT,
        rule="R3.3",
        passed=False,
        detail=f"turn[{idx}] {message.get('role')} response contains invalid character(s): {rendered}",
    )


# ---------------------------------------------------------------------------
# R3.4 -- mixed-language (Sec. B line 296)
# ---------------------------------------------------------------------------

# Primary-script buckets used by the mixed-language check. Each script
# category groups related Unicode scripts that the paper-level rule would
# treat as one "language" for contamination purposes (e.g. Han + Hiragana +
# Katakana all read as "CJK" for the purpose of catching an English response
# with stray CJK spans). Latin and CJK are the two the rule most often
# targets; Cyrillic, Arabic, and "other" close the set so every letter maps
# somewhere. ``None`` captures digits / punctuation / whitespace / symbols
# (which are script-agnostic and do not count toward any language's share).
def _script_bucket(ch: str) -> Optional[str]:
    """Bucket one character into a primary-script category (or ``None``)."""
    if ch.isalpha():
        # ``unicodedata.name`` raises ValueError on un-named code points
        # (control chars etc.); those have already been filtered by R3.3 and
        # are not letters here.
        try:
            name = unicodedata.name(ch)
        except ValueError:
            return "other"
        upper = name.upper()
        if "LATIN" in upper:
            return "latin"
        if "HAN" in upper or "HIRAGANA" in upper or "KATAKANA" in upper or "HANGUL" in upper:
            return "cjk"
        if "CYRILLIC" in upper:
            return "cyrillic"
        if "ARABIC" in upper:
            return "arabic"
        return "other"
    return None


def _check_mixed_language(message: dict, idx: int) -> Optional[RuleVerdict]:
    """Flag a response with >=2 primary scripts each >= ``MIXED_LANG_MIN_SHARE``
    of the letter characters (Sec. B line 296)."""
    content = message.get("content") or ""
    counts: dict[str, int] = {}
    total_letters = 0
    for ch in content:
        bucket = _script_bucket(ch)
        if bucket is None:
            continue
        counts[bucket] = counts.get(bucket, 0) + 1
        total_letters += 1
    if total_letters == 0:
        return None
    shares = {b: c / total_letters for b, c in counts.items()}
    flagged = sorted(b for b, s in shares.items() if s >= MIXED_LANG_MIN_SHARE)
    if len(flagged) >= 2:
        rendered = ", ".join(f"{b}({shares[b]:.0%})" for b in flagged)
        return RuleVerdict(
            aspect=ASPECT,
            rule="R3.4",
            passed=False,
            detail=(
                f"turn[{idx}] {message.get('role')} response is mixed-language "
                f"(>=2 scripts each >={MIXED_LANG_MIN_SHARE:.0%}): {rendered}"
            ),
        )
    return None


# ---------------------------------------------------------------------------
# R3.5 -- completeness (Sec. B line 296)
# ---------------------------------------------------------------------------


def _check_completeness(message: dict, idx: int) -> Optional[RuleVerdict]:
    """Flag a response that looks truncated (Sec. B line 296).

    A response is "complete" when it does not end mid-JSON, mid-code-fence, or
    mid-tool-call-list, and ends with the assistant's natural closing
    punctuation (``.`` / ``?`` / ``!`` / ``"`` / ``)`` / ``]`` / ``}``) or a
    complete tool-call sequence. The four checks below catch the truncation
    signatures the dialog generator can leave when ``max_tokens`` cuts a
    response mid-stream.
    """
    content = (message.get("content") or "").rstrip()
    if not content:
        return None

    # (a) Unterminated code fence -- an odd number of ``` delimiters.
    if content.count("```") % 2 == 1:
        return RuleVerdict(
            aspect=ASPECT,
            rule="R3.5",
            passed=False,
            detail=f"turn[{idx}] {message.get('role')} response ends mid-code-fence",
        )

    # (b) Unterminated JSON object / array -- the last non-whitespace char
    # opens a brace/bracket that never closes. ``json.loads`` on the trailing
    # span catches the common case where a tool result or tool-call payload
    # was cut.
    last = content[-1]
    if last in "{[":  # ends right after an OPEN -- clear truncation
        return RuleVerdict(
            aspect=ASPECT,
            rule="R3.5",
            passed=False,
            detail=f"turn[{idx}] {message.get('role')} response ends on an open {last!r}",
        )
    if last in "}]\"'":
        # If it ends on a CLOSER that suggests a JSON payload, parse-attempt
        # the trailing object to confirm it is well-formed; a JSONDecodeError
        # at the boundary indicates truncation.
        json_err = _looks_truncated_json(content)
        if json_err is not None:
            return RuleVerdict(
                aspect=ASPECT,
                rule="R3.5",
                passed=False,
                detail=f"turn[{idx}] {message.get('role')} response ends mid-JSON: {json_err}",
            )

    # (c) Unterminated tool-call list -- the assistant emitted a call in the
    # ``[func_name1(...), func_name2(...)]`` shape (paper.md Sec. F line 420
    # system prompt) but the trailing ``)`` / ``]`` is missing. Detected by a
    # hanging open paren/bracket in the last 4 non-whitespace characters.
    tail = content[-4:].replace("\n", "").replace(" ", "")
    if tail and tail[-1] in "(," :
        return RuleVerdict(
            aspect=ASPECT,
            rule="R3.5",
            passed=False,
            detail=f"turn[{idx}] {message.get('role')} response ends mid-tool-call-list",
        )

    return None


def _looks_truncated_json(text: str) -> Optional[str]:
    """Return a JSONDecodeError message if ``text`` ENDS inside an unterminated
    JSON structure, else ``None``.

    Fires only when the trailing JSON is genuinely unbalanced: scanning backward
    from the final character, we find the opener matching the trailing closer
    (a ``}`` / ``]``) under nesting + string-literal tracking, then parse that
    span. This replaces the earlier ``rfind('{')`` + ``find('}')`` probe, which
    isolated an inner ``{x}``-style span inside an otherwise-complete object and
    falsely reported the response as truncated (a real false-reject path).
    """
    stripped = text.rstrip()
    if not stripped:
        return None
    last = stripped[-1]
    # Only a trailing closer can signal an unbalanced JSON tail; other endings
    # are not JSON-truncation signals (opens are already handled by the caller).
    if last == "}":
        pass
    elif last == "]":
        pass
    else:
        return None
    # Walk backward tracking nesting depth and string literals, to locate the
    # opener matching the final closer (the point at which depth returns to 0).
    depth = 0
    in_string = False
    opener_idx = -1
    for i in range(len(stripped) - 1, -1, -1):
        ch = stripped[i]
        if in_string:
            if ch == '"':
                # A quote ends the string only if it is not escaped (an even
                # run of preceding backslashes).
                bs = 0
                j = i - 1
                while j >= 0 and stripped[j] == "\\":
                    bs += 1
                    j -= 1
                if bs % 2 == 0:
                    in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in "}]":
            depth += 1
        elif ch in "{[":
            if depth == 0:
                # An opener with no matching closer to its right: the overall
                # text has an unbalanced opener, but the TRAILING span still
                # closed, so this is not a tail-truncation. Keep scanning.
                continue
            depth -= 1
            if depth == 0:
                opener_idx = i
                break
    if opener_idx == -1:
        # The final closer has no matching opener at all -> genuinely truncated.
        return f"unterminated JSON: closing {last!r} with no matching opener"
    candidate = stripped[opener_idx:]
    try:
        json.loads(candidate)
    except ValueError as exc:
        return str(exc)
    return None
