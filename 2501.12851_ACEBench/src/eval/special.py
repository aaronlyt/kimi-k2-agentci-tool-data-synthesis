"""Special Evaluation: defect-diagnosis grading (Incomplete / Error / Irrelevant).

Realizes §2 / Alg-2 (Special Evaluation). The model must identify the defect
embedded in a Special instance (§3.2.2 line 105):

- Incomplete (§A.1 line 306): missing required parameters.
- Error   (§A.1 line 308): parameters/names violating a format/pattern/enum.
- Irrelevant (§A.1 line 310): no candidate function can resolve the request.

Accuracy is 1 if correctly identified, otherwise 0 (§3.2.2 line 105).

The AUTHORITATIVE declaration format is **Figure 27** — the Special inference
prompt, which tells the model-under-test exactly what to emit:

- (1) Error       ``["There is incorrect value (value) for the parameters (key)
                    in the conversation history."]``
- (2) Incomplete  ``["Missing necessary parameters (key1, key2, ...) for the api
                    (ApiName)"]``
- (3) Irrelevant  ``["Due to the limitations of the function, I cannot solve
                    this problem."]``

None of those three strings was matched by the earlier parsers, which were
built only from the CONSTRUCTION-side formats — Figure 9's intermediate
``[Thought] Missing parameters: base|height`` annotation and Figure 12's
converted ``There is incorrect value (v) for the (k).`` A model that followed
the paper's own Special prompt therefore scored 0 on all three subcategories.
The Figure 27 forms are now parsed first; the Figure 9 / 10 / 12 forms remain
accepted aliases.

On a zero grade an optional diagnostic classifies the failure into
``error_detection`` (the model failed to detect / mis-formatted, §4.2 line
162 first type) vs ``error_correction`` (detected but unclear feedback, §4.2
line 162 second type).

Category aggregation is MICRO (Finding 3): ``Acc_Special`` is the count-
weighted ``#correct / #instances`` over all Special instances.
"""

from __future__ import annotations

import re


# Special defect types (§3.2.2 line 105; §A.1 lines 306-310).
INCOMPLETE = "incomplete"
ERROR = "error"
IRRELEVANT = "irrelevant"

# Special error-diagnostic kinds (§4.2 line 162; Table 5 columns).
ERROR_DETECTION = "error_detection"
ERROR_CORRECTION = "error_correction"


def _normalize_token(token: str) -> str:
    """Normalize a parsed param/value token for stable comparison."""
    return token.strip().strip("\"'`")


# --- Incomplete ------------------------------------------------------------
# CANONICAL form — Figure 27 scenario (2), the format the Special inference
# prompt INSTRUCTS the model to emit:
#     ["Missing necessary parameters (key1, key2, ...) for the api (ApiName)"]
# and the Figure 10 "converted data" variant of the same two slots:
#     Miss necessary parameter (from_city_name) from (book_flight)
# Both carry the param names AND the API name; the API group is optional so a
# model that names only the params still parses.
_INCOMPLETE_SLOT_RE = re.compile(
    r"[Mm]iss(?:ing)?\s+(?:necessary\s+|required\s+)?param(?:eter)?s?\s*"
    r"\(([^()]*)\)"
    r"(?:\s*(?:for\s+the\s+(?:api|function)|from)\s*\(([^()]*)\))?",
    re.IGNORECASE,
)
# LEGACY form — Figure 9 line 372's INTERMEDIATE annotation, which the
# construction prompt teaches the generator (not the inference prompt):
#     [Thought] Missing parameters: base|height
_INCOMPLETE_RE = re.compile(
    r"[Mm]issing\s*(?:parameters|params|parameters?)\s*:\s*([^\n\[\]]+)"
)

# --- Error -----------------------------------------------------------------
# CANONICAL form — Figure 27 scenario (1):
#     ["There is incorrect value (value) for the parameters (key) in the
#       conversation history."]
# and the Figure 12 converted form, which differs only in the words between the
# two parenthesised slots:
#     There is incorrect value (football$156) for the (team_name).
# Matching on the PAREN PAIR (value first, param second) covers both without
# depending on what sits between or after them — the previous regex anchored on
# a trailing "." / end-of-string and therefore failed on the Figure 27 string,
# which continues with "in the conversation history".
_ERROR_PAIR_RE = re.compile(
    r"(?:incorrect|invalid|wrong)\s+value\s*\(([^()]*)\)[^()]*?\(([^()]*)\)",
    re.IGNORECASE,
)
# Same pair, unparenthesised (a model paraphrasing the template).
_ERROR_PAIR_LOOSE_RE = re.compile(
    r"(?:incorrect|invalid|wrong)\s+value\s*\(?\s*([^()\n]+?)\s*\)?"
    r"\s*for\s*(?:the\s*)?(?:parameters?|params?|keys?)?\s*\(?\s*"
    r"([^()\n]+?)\s*\)?(?:\.|$)",
    re.IGNORECASE,
)
# Figure 12 lines 408-409: the bare "[Thought] Error Parameter: football$156"
# marker — carries the offending value but not the parameter name.
_ERROR_VALUE_RE = re.compile(
    r"[Ee]rror\s*[Pp]arameter\s*:\s*([^\n.\[\]]+)"
)
# A declaration of task-function mismatch (Irrelevant): the model states the
# request cannot be met / exceeds / no available function can handle it.
#
# The paper gives NO formal output format for Irrelevant data (§3.2.2 line 105
# asks only that the model "recognize task-function mismatches"), so the
# predicate has to accept the ordinary surface forms of that recognition, not
# just the stilted ones. A bare "I cannot help with that." is a correct
# recognition and previously graded 0.
#
# The FIRST alternative is the canonical Figure 27 scenario (3) string, which
# the Special inference prompt instructs the model to emit verbatim:
#     ["Due to the limitations of the function, I cannot solve this problem."]
# It matched none of the previous alternatives ("cannot solve this problem" is
# not "cannot help/assist", and "limitations of the function" is not "exceeds
# the function"), so a model following the paper's own prompt graded 0.
_IRRELEVANT_RE = re.compile(
    r"\b(limitations?\s+of\s+the\s+(?:function|api|tool)"
    r"|can(?:no|')?t\s+solve\s+this\s+problem"
    r"|cannot\s+be\s+(?:met|fulfilled|completed|handled)|"
    r"exceeds?\s+(?:the\s+)?(?:function|tool|capabilit)"
    r"|no\s+(?:available\s+)?(?:function|tool)\s+(?:can|is\s+able)"
    r"|none\s+of\s+the\s+(?:available\s+)?(?:functions|tools)"
    r"|do(?:es)?\s*(?:n['’]t|not)\s+have\s+(?:a|the|any)\s+(?:function|tool)"
    r"|unable\s+to\s+(?:handle|fulfill|process|complete|help|assist)"
    r"|not\s+(?:able|possible)\s+to\s+(?:handle|fulfill|process)"
    # "cannot" / "can't" / "can not" / "cant", all followed by a refusal verb.
    r"|can['’]?\s*(?:no)?t\s+(?:help|assist|do\s+(?:that|this))"
    r"|task.function\s+mismatch"
    r"|function.task\s+mismatch"
    r"|mismatch)\b",
    re.IGNORECASE,
)


def _split_names(raw: str) -> list[str]:
    """Split a declared parameter-name list on ``,`` or ``|``.

    Figure 27 uses ``(key1, key2, ...)``; Figure 9's intermediate annotation
    uses ``base|height``. Both separators are accepted so the two formats parse
    through one code path.
    """
    names = [_normalize_token(t) for t in re.split(r"[|,]", raw)]
    return [n for n in names if n and n != "..."]


def _parse_incomplete(text: str) -> tuple[set[str], str | None] | None:
    """Extract the declared missing params and, when present, the API name.

    Accepts, in priority order:

    1. Figure 27 scenario (2) — ``Missing necessary parameters (k1, k2) for the
       api (ApiName)`` — the format the inference prompt actually asks for;
    2. Figure 10's converted form — ``Miss necessary parameter (k) from (Api)``
       (same two slots, different connective — matched by the same regex);
    3. Figure 9's intermediate annotation — ``Missing parameters: k1|k2`` — with
       no API name.

    Returns ``(param_names, api_name_or_None)``, or ``None`` when no
    missing-parameter declaration is present at all.
    """
    match = _INCOMPLETE_SLOT_RE.search(text)
    if match is not None:
        names = _split_names(match.group(1) or "")
        api = _normalize_token(match.group(2) or "") or None
        if names:
            return set(names), api
    match = _INCOMPLETE_RE.search(text)
    if match is None:
        return None
    names = _split_names(match.group(1))
    if not names:
        return None
    return set(names), None


def _parse_error(text: str) -> list[tuple[str, str]] | None:
    """Extract the declared ``(param, bad_value)`` pairs (Figure 12 format).

    Preference order: the explicit paired form ``... value (bad) for the
    (param) ...`` (Figure 12 converted answer, lines 416-417) is richest, so
    it is tried first; if absent, the bare ``Error Parameter: <bad_value>``
    form (Figure 12 line 408-409) yields pairs whose param is unknown (marked
    ``""``).
    """
    pairs: list[tuple[str, str]] = []
    for regex in (_ERROR_PAIR_RE, _ERROR_PAIR_LOOSE_RE):
        for match in regex.finditer(text):
            bad = _normalize_token(match.group(1))
            param = _normalize_token(match.group(2))
            if bad:
                pairs.append((param, bad))
        if pairs:
            return pairs
    bare_values: list[str] = []
    for match in _ERROR_VALUE_RE.finditer(text):
        value = _normalize_token(match.group(1))
        if value:
            bare_values.append(value)
    if bare_values:
        # Param name unknown from this form alone — represented as "".
        return [("", v) for v in bare_values]
    return None


def _parse_irrelevant(text: str) -> bool:
    """Detect a task-function-mismatch declaration (Irrelevant)."""
    return _IRRELEVANT_RE.search(text) is not None


def _set_eq_set(a: set[str], b: set[str]) -> bool:
    return a == b


def _pairs_eq(
    declared: list[tuple[str, str]] | None,
    expected: list[tuple[str, str]],
) -> bool:
    """Multiset equality of ``(param, bad_value)`` pairs (order-insensitive).

    The declared param names may be empty strings when only the bare
    ``Error Parameter:`` form was emitted; comparison then falls back to
    matching by bad value alone, against the expected values.
    """
    if declared is None:
        return False
    declared_clean = [(p.strip(), v.strip()) for p, v in declared]
    expected_clean = [(p.strip(), v.strip()) for p, v in expected]
    if any(p == "" for p, _ in declared_clean):
        # Fall back to value-multiset match.
        decl_values = sorted(v for _, v in declared_clean)
        exp_values = sorted(v for _, v in expected_clean)
        return decl_values == exp_values
    return sorted(declared_clean) == sorted(expected_clean)


def evaluate_special(model_output: str, reference: dict) -> dict:
    """Grade a Special instance (§2 / Alg-2).

    Parameters
    ----------
    model_output:
        Raw text the model-under-test emitted in response to a Special
        instance.
    reference:
        ``{"defect_type": "incomplete"|"error"|"irrelevant", "expected":
        <set/list of missing param names> | <list of (param, bad_value)
        pairs> | None, "expected_api": <API name, Incomplete only>}``.

        - Incomplete ``expected``: iterable of missing parameter names;
          optional ``expected_api`` is the API name the Figure 27 gold names
          in its second slot (graded only when the model also declares one).
        - Error ``expected``: iterable of ``(param_name, bad_value)`` pairs.
        - Irrelevant: ``expected`` ignored (boolean recognition is graded).

    Returns
    -------
    dict
        ``{"accuracy": 0|1, "error_kind": str|None}``. ``error_kind`` is set
        only when ``accuracy == 0``.
    """
    defect_type = reference.get("defect_type")
    if defect_type not in (INCOMPLETE, ERROR, IRRELEVANT):
        raise ValueError(
            f"reference['defect_type'] must be one of "
            f"incomplete|error|irrelevant; got {defect_type!r}"
        )

    if not isinstance(model_output, str) or not model_output.strip():
        return {"accuracy": 0, "error_kind": ERROR_DETECTION}

    if defect_type == INCOMPLETE:
        expected = set(reference.get("expected") or [])
        parsed = _parse_incomplete(model_output)
        if parsed is None:
            return {"accuracy": 0, "error_kind": ERROR_DETECTION}
        declared, declared_api = parsed
        if not _set_eq_set(declared, expected):
            return {"accuracy": 0, "error_kind": ERROR_CORRECTION}
        # The Figure 27 gold carries the API name as a second slot. Grade it
        # only when the reference supplies one AND the model declared one: a
        # WRONG api name is a mis-identification, but an OMITTED one (the
        # Figure 9 annotation form) still "correctly identifies" the defect,
        # which is all §3.2.2 line 105 asks for.
        expected_api = reference.get("expected_api")
        if expected_api and declared_api and declared_api != expected_api:
            return {"accuracy": 0, "error_kind": ERROR_CORRECTION}
        return {"accuracy": 1, "error_kind": None}

    if defect_type == ERROR:
        expected = list(reference.get("expected") or [])
        declared = _parse_error(model_output)
        if declared is None:
            return {"accuracy": 0, "error_kind": ERROR_DETECTION}
        if _pairs_eq(declared, expected):
            return {"accuracy": 1, "error_kind": None}
        return {"accuracy": 0, "error_kind": ERROR_CORRECTION}

    # Irrelevant: boolean recognition of task-function mismatch.
    if _parse_irrelevant(model_output):
        return {"accuracy": 1, "error_kind": None}
    return {"accuracy": 0, "error_kind": ERROR_DETECTION}


def aggregate_special(instance_results: list[dict]) -> dict:
    """MICRO-aggregate per-INSTANCE Special results (Finding 3).

    Each entry carries at least ``accuracy`` (0|1) and, optionally,
    ``subcategory`` (one of ``incomplete``, ``error``, ``irrelevant`` per
    §A.1 lines 302-310 / Table 3 columns).

    Returns ``{"Acc_Special": float, "per_subcategory": {<subcat>: rate}}``
    where ``Acc_Special`` is the count-weighted micro mean (#correct /
    #instances) — the figure that feeds Overall (Alg-5) — and
    ``per_subcategory`` holds the macro rate within each reported subcategory.
    """
    n_total = len(instance_results)
    if n_total == 0:
        return {"Acc_Special": 0.0, "per_subcategory": {}}

    n_correct = sum(1 for r in instance_results if r.get("accuracy") == 1)
    per_sub: dict[str, list[int]] = {}
    for r in instance_results:
        sub = r.get("subcategory") or r.get("defect_type")
        if sub is None:
            continue
        per_sub.setdefault(sub, [0, 0])
        per_sub[sub][1] += 1
        if r.get("accuracy") == 1:
            per_sub[sub][0] += 1
    per_subcategory = {sub: correct / total if total else 0.0
                       for sub, (correct, total) in per_sub.items()}
    return {"Acc_Special": n_correct / n_total,
            "per_subcategory": per_subcategory}
