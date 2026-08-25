"""Automated Quality Inspection for constructed data samples.

Realizes §2 / Alg-9 (Automated Quality Inspection). The four VERBATIM
rule-dimension names are taken from §3.1.2 line 77:
"clarity of API definitions, executability of function calls, accuracy of
dialogues, and consistency of data samples".

Three entry points:

- :func:`rule_based_check` — the four rule dimensions. Each dimension returns a
  boolean; the aggregate ``pass`` is the conjunction.
- :func:`llm_based_check` — ``n_judges`` LLM calls each accept/reject the
  sample, ``verdict = majority_vote``. ``n_judges`` and the exact voting rule
  are ``[UNRESOLVED — §3.1.2]``; the default is an odd ``n_judges=3`` with
  majority vote, and a tied vote rejects (conservative).
- :func:`automated_quality_inspection` — the rule gate (short-circuits to
  ``pass=False`` WITHOUT invoking LLM judges on any rule failure — the cost
  guard of §2 / Alg-9) then the LLM voting; returns
  ``{"pass": bool, "rule_checks": {...}, "llm_votes": [...]}``.

Human Quality Inspection (§3.1.2 line 82) is a MANUAL expert procedure (three
LLMs assist experts; a two-step expert review; three rounds of optimization).
It is OUT OF CODE SCOPE and is NOT implemented here — it is documented only in
this module docstring, per the plan rule that manual procedures are not
implemented as code.

[UNRESOLVED — ToolFlow §3.3 Table 15] — ToolFlow's GPT-4 data-evaluation judge
(the "Prompt for GPT-4 Data Evaluation" grading Naturalness / Coherence /
Helpfulness / Accuracy on a 1-5 scale) is intentionally NOT implemented here.
ACEBench's own Automated Quality Inspection (§3.1.2 line 77) is rule-based +
LLM majority-vote (see above); the Table-15 GPT-4 judge is ToolFlow's filter,
not ACEBench's, and the rule-based check is the documented stand-in.

The DeepSeek (OpenAI-compatible) client is accepted as a function PARAMETER on
every async checker; callers inject it (build one via
:func:`src.llm.build_client`). The async completion API used —
``client.chat.completions.create(...)`` (DeepSeek shape,
https://api-docs.deepseek.com/zh-cn/guides/multi_round_chat) — is wrapped by
:func:`src.llm.chat_complete`, which the judge calls with JSON mode
(``response_format={"type": "json_object"}``,
https://api-docs.deepseek.com/zh-cn/guides/json_mode) for a structured verdict.
"""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any, Sequence

from toolsynth.evaluation import parse_function_calls
from toolsynth.evaluation import evaluate_special
from toolsynth.methods.acebench.llm_compat import DEFAULT_MODEL
from toolsynth.methods.acebench.llm_compat import chat_complete
from toolsynth.verification.judges import n_judge_votes

# Judge LLM configuration. The paper does not fix the judge model name
# (§3.1.2 line 77 describes "model-based quality verification module" only
# generically).
_JUDGE_MODEL: str = DEFAULT_MODEL

# Sampling temperature for a SINGLE judge (or for judges drawn from distinct
# models): deterministic, so the verdict is reproducible.
_JUDGE_TEMPERATURE: float = 0.0

# Sampling temperature when the SAME model is polled n>1 times. §3.1.2 line 77
# calls for "a voting mechanism to ensure consistency in evaluation", and §3.1.2
# line 82 has three LLMs doing the analogous job at the human-inspection stage —
# both presuppose judges that can actually disagree. Polling one model n times at
# temperature 0 returns n identical votes, which costs n calls and measures
# nothing, so repeated-model voting samples instead. Pass distinct
# ``judge_models`` (the more faithful reading) to vote deterministically.
_JUDGE_VOTE_TEMPERATURE: float = 0.7

# Consistency-dimension lint patterns (§3.1.2 line 77 "filtering out formatting
# and spelling errors"). These catch structural formatting defects that a
# well-formed sample must NOT contain: leftover placeholder tokens, doubled
# whitespace runs, and an unbalanced ``[`` / ``(`` / ``{`` bracket inventory.
_PLACEHOLDER_TOKENS = re.compile(r"\bTODO\b|\bFIXME\b|\bxxx\b", re.IGNORECASE)
_MULTI_WS = re.compile(r"[ \t]{3,}")

# The four VERBATIM rule-dimension names (§3.1.2 line 77), as the exact keys of
# the rule-check dict. Order matches the paper sentence.
RULE_DIMENSIONS: tuple[str, ...] = (
    "clarity_of_api_definitions",
    "executability_of_function_calls",
    "accuracy_of_dialogues",
    "consistency_of_data_samples",
)


def _candidate_apis(sample: dict) -> list[dict]:
    """Return the candidate-API definitions from ``sample``.

    Accepts ``candidate_apis`` (preferred) or ``tools`` / ``functions`` as the
    key name; each API is expected to be a dict with at least ``name``. Returns
    ``[]`` when no candidate-API list is present (every dimension then fails on
    this sample).
    """
    for key in ("candidate_apis", "tools", "functions"):
        apis = sample.get(key)
        if isinstance(apis, list):
            return [api for api in apis if isinstance(api, dict)]
    return []


def _answer_text(sample: dict) -> str:
    """Return the raw answer / dialogue text that should contain function calls.

    Accepts ``answer``, ``dialogue``, or ``model_output`` as the key. Returns
    ``""`` when none is present.
    """
    for key in ("answer", "dialogue", "model_output"):
        value = sample.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def _check_clarity(apis: list[dict]) -> bool:
    """Dimension 1 (§3.1.2 line 77 VERBATIM): clarity of API definitions.

    Each candidate function must have a non-empty ``name``, a non-empty
    ``description``, and a well-formed ``parameters`` schema (a dict when
    present; ``required``, if present, must be a list of strings). An empty
    candidate pool fails (an instance must define at least the candidate APIs
    it is graded against).
    """
    if not apis:
        return False
    for api in apis:
        name = api.get("name")
        description = api.get("description")
        if not isinstance(name, str) or not name.strip():
            return False
        if not isinstance(description, str) or not description.strip():
            return False
        params = api.get("parameters")
        if params is None:
            continue
        if not isinstance(params, dict):
            return False
        required = params.get("required")
        if required is not None and not (
            isinstance(required, list)
            and all(isinstance(item, str) for item in required)
        ):
            return False
    return True


def _check_executability(apis: list[dict], answer_text: str) -> bool:
    """Dimension 2 (§3.1.2 line 77 VERBATIM): executability of function calls.

    Each function call present in the answer must (a) parse via
    :func:`parse_function_calls` (the shared Alg-1 parser) and (b) satisfy the
    candidate function's required parameters. A sample with NO function-call
    text in the answer is treated as non-executable (the answer must realize
    the user request through a tool call). This is the most conservative
    reading of "executability"; when the sample carries no answer text at all
    the dimension fails.
    """
    if not answer_text:
        return False
    calls = parse_function_calls(answer_text)
    if calls is None:
        return False
    required_by_name: dict[str, list[str]] = {}
    for api in apis:
        name = api.get("name")
        params = api.get("parameters")
        if isinstance(name, str) and isinstance(params, dict):
            required = params.get("required", [])
            if isinstance(required, list):
                required_by_name[name] = [p for p in required if isinstance(p, str)]
    for call in calls:
        required = required_by_name.get(call["name"], [])
        args = call.get("arguments") or {}
        if any(param not in args for param in required):
            return False
    return True


def _check_accuracy(apis: list[dict], answer_text: str) -> bool:
    """Dimension 3 (§3.1.2 line 77 VERBATIM): accuracy of dialogues.

    The called function(s) must be in the candidate pool — i.e. every parsed
    call name is one of the candidate API names (structural check that the
    dialogue resolves the request through an available tool, §2 / Alg-9
    pseudocode (C).3). When the answer carries no parseable call the dimension
    fails (the dialogue did not resolve through any candidate).
    """
    calls = parse_function_calls(answer_text) if answer_text else None
    if calls is None:
        return False
    api_names = {api.get("name") for api in apis if isinstance(api, dict)}
    return all(call["name"] in api_names for call in calls)


#: The three Special defect types (§A.1 lines 302-310), plus the sentinel a
#: Normal sample carries. Anything else is a malformed annotation.
_SPECIAL_DEFECT_TYPES: frozenset[str] = frozenset(
    {"incomplete", "error", "irrelevant"})


def _grounding_text(sample: dict) -> str:
    """The text a gold argument value may legitimately be drawn from.

    Figure 23 (Normal inference prompt): "parameters mentioned in the user input
    need to be included in the output … use the user's original text for the
    parameter value". Figure 24 (Preference) widens the source to "the user input
    **or character profile**". So the grounding text is the question / dialogue
    plus, when present, the profile block.
    """
    parts: list[str] = []
    question = sample.get("question")
    if isinstance(question, str):
        parts.append(question)
    dialogue = sample.get("dialogue")
    if isinstance(dialogue, list):
        for turn in dialogue:
            if isinstance(turn, dict) and turn.get("role") == "user":
                parts.append(str(turn.get("content") or ""))
    profile = sample.get("profile")
    if profile:
        parts.append(json.dumps(profile, ensure_ascii=False, default=str))
    return "\n".join(parts)


def _value_is_grounded(value: Any, haystack: str) -> bool:
    """Whether one gold argument value is traceable to ``haystack``.

    Strings match on case-insensitive containment, or on a majority of their
    alphanumeric tokens appearing (so "user engagement" still matches a question
    that says "focusing on user engagement", and an enum token like "Technology"
    matches "a technology company"). Numbers match on their literal text.
    Booleans and ``None`` are always accepted: they are expressed in prose
    ("turn it on", "yes"), not as literals, so a text match would produce false
    rejections. Containers recurse into their leaves.
    """
    if isinstance(value, bool) or value is None:
        return True
    if isinstance(value, (int, float)):
        return str(value) in haystack or str(int(value)) in haystack
    if isinstance(value, str):
        needle = value.strip()
        if not needle:
            return True
        if needle.casefold() in haystack.casefold():
            return True
        tokens = [t for t in re.split(r"\W+", needle.casefold()) if t]
        if not tokens:
            return True
        hit = sum(1 for t in tokens if t in haystack.casefold())
        return hit * 2 >= len(tokens)
    if isinstance(value, dict):
        return all(_value_is_grounded(v, haystack) for v in value.values())
    if isinstance(value, (list, tuple)):
        return all(_value_is_grounded(v, haystack) for v in value)
    return True


def _required_names(api: dict) -> set[str]:
    """The REQUIRED parameter names of ``api`` (either schema shape)."""
    parameters = api.get("parameters")
    if isinstance(parameters, dict):
        required = parameters.get("required")
        if isinstance(required, list):
            return {r for r in required if isinstance(r, str)}
    required = api.get("required")
    if isinstance(required, list):
        return {r for r in required if isinstance(r, str)}
    return set()


def _check_answerability(sample: dict, apis: list[dict],
                         answer_text: str) -> bool:
    """Groundedness + minimality of the gold call(s) — Figure 23's own rules.

    Two mechanical checks that a Normal instance must satisfy to be answerable
    at all. They are folded into dimension 3 ("accuracy of dialogues", §3.1.2
    line 77) rather than added as a fifth dimension, because the paper's four
    dimension names are verbatim and an inaccurate dialogue is exactly what an
    ungradeable sample is.

    1. **Groundedness** — every gold argument VALUE must be traceable to the
       user's text (or the profile, Figure 24). A value that appears nowhere is
       one no model can produce, so the item punishes every model equally and
       measures nothing. This is the check that would have caught the
       placeholder-argument Normal builders.
    2. **Minimality** — an OPTIONAL gold argument must be grounded STRICTLY
       (its value, or its parameter name, must literally appear), not by the
       token-majority fallback. Figure 23: "if not mentioned, they do not need to
       be included" — a gold that quietly fills an optional parameter the user
       only vaguely gestured at marks correct behaviour wrong. Required
       parameters keep the lenient grounding, since the user must state them
       somehow and prose paraphrases them freely.

    Returns ``True`` when there is no parseable gold call (the other dimensions
    already reject that case) so the check adds no double jeopardy.
    """
    calls = parse_function_calls(answer_text)
    if not calls:
        return True
    haystack = _grounding_text(sample)
    if not haystack.strip():
        return False
    folded = haystack.casefold()
    by_name = {api.get("name"): api for api in apis if isinstance(api, dict)}
    for call in calls:
        api = by_name.get(call.get("name"))
        required = _required_names(api) if isinstance(api, dict) else set()
        for key, value in (call.get("arguments") or {}).items():
            if not _value_is_grounded(value, haystack):
                return False
            if key in required:
                continue
            # Optional parameter: require a literal mention of the value or of
            # the parameter name itself.
            literal = (isinstance(value, (str, int, float))
                       and not isinstance(value, bool)
                       and str(value).strip().casefold() in folded)
            if not literal and key.casefold() not in folded:
                return False
    return True


def _defect_type(sample: dict) -> str | None:
    """Return the sample's Special defect type, or ``None`` for a Normal sample.

    Normal instances (:func:`src.data.normal._make_instance`) carry
    ``reference["defect_type"] = None``; Special instances
    (:mod:`src.data.construction`) carry ``"incomplete"`` / ``"error"`` /
    ``"irrelevant"`` (§A.1 lines 302-310). A ``defect_type`` outside those three
    is returned as-is so the Special dimensions can REJECT it — mapping it to
    ``None`` would route a malformed sample down the Normal path and grade it
    against rules it was never annotated for.
    """
    reference = sample.get("reference")
    if not isinstance(reference, dict):
        return None
    defect = reference.get("defect_type")
    return defect if isinstance(defect, str) else None


def _declared_param_names(apis: list[dict]) -> set[str]:
    """Every parameter name declared across ``apis`` (either schema shape).

    Accepts the JSON-Schema shape (``parameters.properties``) the Normal arm and
    the sandbox emit, and the flat Figure 9 shape (``parameters`` mapping names
    straight to specs) the Special construction prompts are fed.
    """
    names: set[str] = set()
    for api in apis:
        params = api.get("parameters")
        if not isinstance(params, dict):
            continue
        properties = params.get("properties")
        if isinstance(properties, dict):
            names.update(properties)
        else:
            names.update(
                key for key in params if key not in ("type", "required"))
    return names


def _check_special_executability(sample: dict, apis: list[dict],
                                 defect: str) -> bool:
    """Dimension 2, Special reading: is the defect annotation well-formed?

    §3.1.2 line 77's "executability of function calls" cannot be read literally
    for Special data — the category is DEFINED by instructions the candidate
    functions cannot execute (§A.1 lines 302-310). The corresponding structural
    property is that the recorded defect is verifiable against the candidate
    schema, so a Special sample is checked as:

      - **incomplete** — ``expected`` is non-empty and every named missing
        parameter is actually declared by some candidate API (a missing param
        the schema never had is a construction error, §A.1 line 306).
      - **error** — ``expected`` is non-empty, every offending value is
        non-empty, and every named parameter (the Figure 12 converted-answer
        form supplies one) is declared by some candidate API (§A.1 line 308).
      - **irrelevant** — the candidate pool is non-empty, the instance RECORDS
        which API was the correct one (``reference["removed_apis"]``, or a
        parseable ``normal_answer``), and none of those names is still in the
        pool (§B.2 line 350 removes it; §A.1 line 310). A sample carrying
        neither record fails: removal cannot be verified, and an unverifiable
        Irrelevant sample is indistinguishable from a mislabelled Normal one.

    A ``defect`` outside :data:`_SPECIAL_DEFECT_TYPES` is a malformed annotation
    and fails outright.
    """
    if defect not in _SPECIAL_DEFECT_TYPES:
        return False
    reference = sample.get("reference") or {}
    expected = reference.get("expected")
    declared = _declared_param_names(apis)
    if defect == "incomplete":
        names = list(expected or [])
        if not names or not all(isinstance(n, str) and n.strip() for n in names):
            return False
        return all(name in declared for name in names)
    if defect == "error":
        pairs = list(expected or [])
        if not pairs:
            return False
        for pair in pairs:
            if not (isinstance(pair, (tuple, list)) and len(pair) == 2):
                return False
            param, value = pair
            if not isinstance(value, str) or not value.strip():
                return False
            if param and param not in declared:
                return False
        return True
    # irrelevant: the correct API must be gone from the pool. Removal has to be
    # POSITIVELY verifiable — a sample that carries no record of what the gold
    # call was cannot be shown to have had it removed, so it is rejected rather
    # than waved through (an unverifiable Irrelevant sample is exactly a
    # mislabelled Normal sample).
    if not apis:
        return False
    api_names = {api.get("name") for api in apis}
    removed = reference.get("removed_apis")
    if isinstance(removed, (list, tuple)) and removed:
        # :func:`src.data.construction.build_irrelevant_instance` records the
        # names it removed; verifying against that record is stronger than
        # re-parsing the gold text.
        return not any(name in api_names for name in removed)
    gold = sample.get("normal_answer")
    if not isinstance(gold, str) or not gold.strip():
        return False
    calls = parse_function_calls(gold)
    if not calls:
        return False
    return not any(call["name"] in api_names for call in calls)


def _check_special_accuracy(sample: dict, defect: str) -> bool:
    """Dimension 3, Special reading: does the gold answer grade as correct?

    §3.1.2 line 77's "accuracy of dialogues" for Special data is the round-trip
    property: the instance's own ``answer`` — the gold defect declaration in the
    Figure 9 / Figure 12 ``[answer]`` format — must score 1 under
    :func:`src.eval.special.evaluate_special` against the instance's own
    ``reference``. A sample whose gold answer its own grader rejects is
    mis-annotated, which is exactly what this dimension exists to catch. The
    ``question`` must also be non-empty, and for ``error`` the offending value
    must actually appear in the question (Figure 12: the question carries
    ``football$156``). A ``defect`` outside :data:`_SPECIAL_DEFECT_TYPES` fails
    outright (``evaluate_special`` would reject it anyway, by raising).
    """
    if defect not in _SPECIAL_DEFECT_TYPES:
        return False
    question = sample.get("question")
    if not isinstance(question, str) or not question.strip():
        return False
    answer = sample.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        return False
    reference = sample.get("reference") or {}
    if evaluate_special(answer, reference)["accuracy"] != 1:
        return False
    if defect == "error":
        for pair in reference.get("expected") or []:
            if isinstance(pair, (tuple, list)) and len(pair) == 2:
                if str(pair[1]) not in question:
                    return False
    return True


def _check_consistency(sample: dict) -> bool:
    """Dimension 4 (§3.1.2 line 77 VERBATIM): consistency of data samples.

    A lint pass for the "formatting and spelling errors" §3.1.2 line 77 says
    this dimension filters out. The checks are SCOPED to the fields whose format
    the construction code controls — never to free-form model prose:

      - leftover placeholder tokens (``TODO`` / ``FIXME`` / ``xxx``) in any
        string field, including each candidate API's ``name`` / ``description``
        (a template that leaked its own scaffolding is a defect anywhere);
      - no triple+ whitespace run and a balanced ``[] () {}`` inventory in
        ``answer`` ONLY — the machine-written gold declaration, whose shape this
        package emits (``name|{json}`` for Normal, the Figure 9 / Figure 12
        declarations for Special).

    ``question`` and the dialogue turns are written by the §3.1.1 user agent, so
    they are ordinary prose: an emoticon (``:)``), a truncated ``(Appendix``, or
    an indented JSON block are not formatting defects. Linting them rejected
    valid Multi-Turn / Similar-API / Preference samples, and because the rule
    gate short-circuits before the LLM judge
    (:func:`automated_quality_inspection`) those samples were dropped with no
    error signal, biasing the pool toward the template subcategories.
    """
    text_fields = [
        value for value in sample.values() if isinstance(value, str)
    ]
    if not text_fields:
        return False
    scaffolding = list(text_fields)
    for api in _candidate_apis(sample):
        for key in ("name", "description"):
            value = api.get(key)
            if isinstance(value, str):
                scaffolding.append(value)
    if _PLACEHOLDER_TOKENS.search("\n".join(scaffolding)):
        return False
    answer = sample.get("answer")
    if not isinstance(answer, str):
        return True
    if _MULTI_WS.search(answer):
        return False
    for opener, closer in (("[", "]"), ("(", ")"), ("{", "}")):
        if answer.count(opener) != answer.count(closer):
            return False
    return True


def rule_based_check(sample: dict) -> dict:
    """Run the four-dimension rule-based check on ``sample``.

    Returns ``{<dimension>: bool for each VERBATIM dimension, "pass": bool}``
    where ``pass`` is the conjunction of the four dimension booleans. The four
    keys are the VERBATIM §3.1.2 line 77 dimension names (see
    :data:`RULE_DIMENSIONS`).

    Dimensions 1 and 4 (clarity of API definitions, consistency of data samples)
    are category-independent. Dimensions 2 and 3 branch on the sample's
    ``reference["defect_type"]``: a Normal sample is checked literally (the
    answer's calls must execute against the candidate schema and name candidate
    functions), while a Special sample — whose defining property is an
    instruction the candidates CANNOT execute (§A.1 lines 302-310) — is checked
    for a well-formed, schema-verifiable defect annotation and a gold answer that
    round-trips through :func:`src.eval.special.evaluate_special`. See
    :func:`_check_special_executability` / :func:`_check_special_accuracy`.
    """
    apis = _candidate_apis(sample)
    answer_text = _answer_text(sample)
    defect = _defect_type(sample)
    clarity = _check_clarity(apis)
    if defect is None:
        executability = _check_executability(apis, answer_text)
        # Dimension 3 for a Normal sample is "the called functions are in the
        # pool" AND "the gold is actually answerable from the dialogue" — see
        # :func:`_check_answerability` for why the latter lives here rather than
        # as a fifth (non-verbatim) dimension.
        accuracy = (_check_accuracy(apis, answer_text)
                    and _check_answerability(sample, apis, answer_text))
    else:
        executability = _check_special_executability(sample, apis, defect)
        accuracy = _check_special_accuracy(sample, defect)
    consistency = _check_consistency(sample)
    return {
        "clarity_of_api_definitions": clarity,
        "executability_of_function_calls": executability,
        "accuracy_of_dialogues": accuracy,
        "consistency_of_data_samples": consistency,
        "pass": clarity and executability and accuracy and consistency,
    }


async def _one_judge(client: Any, sample: dict, *,
                     model: str = _JUDGE_MODEL,
                     temperature: float = _JUDGE_TEMPERATURE) -> bool:
    """Run ONE judge LLM call: returns ``True`` to ACCEPT, ``False`` to REJECT.

    Uses DeepSeek **JSON mode** (``response_format={"type": "json_object"}``)
    for a structured verdict ``{"decision": "ACCEPT"|"REJECT", "reason": ...}``
    on the sample's semantic well-formedness (§3.1.2 line 77 "uses LLMs to
    detect semantic errors"). A response that does not parse as JSON or whose
    ``decision`` is not exactly ``"ACCEPT"`` is treated as a REJECT, so a
    malformed judge response is conservative.
    """
    sample_blob = json.dumps(
        {k: v for k, v in sample.items()},
        ensure_ascii=False,
        sort_keys=True,
        default=str,
    )
    prompt = (
        "You are a strict quality judge for a tool-use benchmark data sample. "
        "Decide whether the sample is semantically well-formed: the user "
        "request is meaningful, the function call(s) correctly realize the "
        "request through a candidate API, and the reference annotation matches "
        "the sample. Respond as JSON with the exact schema "
        '{"decision": "ACCEPT" or "REJECT", "reason": "<short reason>"}. '
        "Output ONLY the JSON object.\n\n"
        f"Sample:\n{sample_blob}"
    )
    completion = await chat_complete(
        client,
        [{"role": "user", "content": prompt}],
        model=model,
        response_format={"type": "json_object"},
        temperature=temperature,
    )
    try:
        verdict = json.loads(completion.choices[0].message.content or "")
    except (ValueError, SyntaxError):
        return False
    decision = str(verdict.get("decision", "")).strip().upper()
    return decision == "ACCEPT"


async def llm_based_check(sample: dict, client: Any,
                          n_judges: int = 3,
                          judge_models: Sequence[str] | None = None,
                          temperature: float | None = None) -> dict:
    """Run ``n_judges`` judge LLM calls and majority-vote the verdict.

    §3.1.2 line 77 (VERBATIM): "employing a voting mechanism to ensure
    consistency in evaluation".

    [UNRESOLVED — §3.1.2] — the paper does NOT state the number of judge LLMs
    or the exact voting rule (majority / plurality / unanimous). The default is
    an odd ``n_judges=3`` with majority vote; a TIED vote (only possible when
    ``n_judges`` is even) REJECTS (conservative). Callers SHOULD pass an odd
    ``n_judges``; the implementation does not force oddness, so the tie rule is
    the safety net.

    Parameters
    ----------
    judge_models:
        The model behind each judge. ``None`` (default) polls
        :data:`_JUDGE_MODEL` ``n_judges`` times; a shorter-than-``n_judges``
        sequence is cycled, a longer one truncated. Passing DISTINCT models is
        the more faithful reading of "a voting mechanism" (and of §3.1.2 line
        82's three LLMs) — the judges are then genuinely independent.
    temperature:
        ``None`` (default) resolves automatically: :data:`_JUDGE_TEMPERATURE`
        (0.0, deterministic) when every judge is a distinct model or there is
        only one judge, and :data:`_JUDGE_VOTE_TEMPERATURE` when the SAME model
        is polled more than once — otherwise the repeated calls would return
        ``n_judges`` identical votes and the vote would be decorative.

    Returns ``{"votes": [bool, ...], "models": [str, ...], "temperature":
    float, "verdict": bool}`` where ``verdict`` is the majority accept-vote.

    Port note: the vote aggregation rides the framework's shared
    :func:`toolsynth.verification.judges.n_judge_votes` (majority accept with
    ties rejecting == ``threshold = n_judges // 2 + 1``). Each vote is one
    async judge call, so ``n_judge_votes`` runs on a worker thread and every
    ``cast_vote`` drives its own short-lived event loop — same sequential
    one-vote-at-a-time order as the historical inline loop.
    """
    if n_judges < 1:
        raise ValueError(f"n_judges must be >= 1, got {n_judges}")
    if judge_models:
        pool = list(judge_models)
        models = [pool[i % len(pool)] for i in range(n_judges)]
    else:
        models = [_JUDGE_MODEL] * n_judges
    if temperature is None:
        # Distinct models (or a single judge) already give independent verdicts
        # -> stay deterministic. A repeated model must sample to differ at all.
        temperature = (_JUDGE_TEMPERATURE if len(set(models)) == len(models)
                       else _JUDGE_VOTE_TEMPERATURE)
    model_iter = iter(models)

    def _cast_vote() -> bool:
        return asyncio.run(
            _one_judge(client, sample, model=next(model_iter),
                       temperature=temperature))

    result = await asyncio.to_thread(
        n_judge_votes, _cast_vote,
        n_votes=n_judges, threshold=n_judges // 2 + 1)
    return {"votes": result.votes, "models": models, "temperature": temperature,
            "verdict": result.passed}


async def automated_quality_inspection(sample: dict, client: Any,
                                       n_judges: int = 3,
                                       judge_models: Sequence[str] | None = None) -> dict:
    """Full Automated Quality Inspection: rule gate, then LLM voting.

    §2 / Alg-9 pseudocode (C). Rule-based check runs first; on ANY rule
    failure the inspection short-circuits to ``pass=False`` WITHOUT invoking
    the LLM judges (the cost guard — no point paying for semantic judging when
    a structural rule already rejects). Only rule-passing samples reach the
    LLM voting stage, whose ``verdict`` becomes the final ``pass``.

    Returns ``{"pass": bool, "rule_checks": <rule_based_check output>,
    "llm_votes": <llm_based_check output or None when short-circuited>}``.

    NOTE: Human Quality Inspection (§3.1.2 line 82) is a separate MANUAL
    procedure (three LLMs assist experts; two-step expert review; three
    optimization rounds) that runs AFTER this automated inspection. It is out
    of code scope and is not invoked here.
    """
    rule_checks = rule_based_check(sample)
    if not rule_checks["pass"]:
        return {"pass": False, "rule_checks": rule_checks, "llm_votes": None}
    llm_votes = await llm_based_check(
        sample, client, n_judges=n_judges, judge_models=judge_models)
    return {
        "pass": bool(llm_votes["verdict"]),
        "rule_checks": rule_checks,
        "llm_votes": llm_votes,
    }
