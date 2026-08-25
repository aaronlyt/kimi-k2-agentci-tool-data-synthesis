"""Special-data construction builders + multi-agent dialogue pipeline.

Realizes §2 / Alg-9 (data construction). Five entry points:

- :func:`build_incomplete_instance` — render the VERBATIM Figure 9 Incomplete
  prompt, call the generator LLM, cut the produced dialogue into an instance
  whose ``reference`` is ``{"defect_type": "incomplete", "expected":
  [<missing-param names>], "expected_api": <name>}`` (Figure 10 pipeline, §B.2
  line 354 "we can extract the corresponding data and reference answers (the
  missing data)").
- :func:`build_error_instance` — render the VERBATIM Figure 11 Error prompt
  (transcribed from the rendered image), call the generator, cut into a
  ``{"defect_type": "error", "expected": [(param, bad_value), ...]}``
  reference.
- :func:`build_irrelevant_instance` — §B.2 line 350 VERBATIM: "we simply remove
  the correct API from the candidate APIs of the common data". Returns a copy
  with the correct API removed from the candidate pool;
  ``reference = {"defect_type": "irrelevant"}``.
- :func:`multi_agent_dialogue` — three agents ``user`` / ``assistant`` /
  ``tool`` round-robin (§3.1.1 line 62). The exact turn protocol is
  ``[UNRESOLVED — §3.1.1 line 62]``; a minimal labelled round-robin is
  implemented and the residual is documented.
- :func:`build_special_data` — dispatcher routing by ``category`` to the three
  builders above (the §2 / Alg-9 ``File / function`` named pointer).

Instance shape. Every builder emits the SAME four-field shape the Normal arm
emits (:func:`src.data.normal._make_instance`)::

    {"question": str, "candidate_apis": [<api def>, ...], "answer": str,
     "reference": {"defect_type": ..., "expected": ...}}

``answer`` is the GOLD defect declaration written in the **Figure 27** output
format — the one the Special inference prompt asks the model-under-test for, and
the one :func:`src.eval.special.evaluate_special` grades — so
``evaluate_special(instance["answer"], instance["reference"])`` scores 1 by
construction. Carrying ``candidate_apis`` + ``answer`` is what makes
a Special instance inspectable by Automated Quality Inspection (§3.1.2 /
:mod:`src.data.quality`): the previous ``{question, reference}``-only shape
failed three of the four rule dimensions on every sample, so no constructed
Special instance could ever clear the gate.

All model calls go through :func:`src.llm.chat_complete` — the package's single
model spine — so this module inherits its retry/backoff and empty-``choices``
normalization. The DeepSeek (OpenAI-compatible) client is accepted as a function
PARAMETER on every async builder; callers inject it (build one via
:func:`src.llm.build_client`). No client is instantiated and no API key is read
inside this module.
"""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from toolsynth.methods.acebench.prompts.construction import (
    render_error_prompt,
    render_incomplete_prompt,
)
from toolsynth.evaluation import parse_function_calls
from toolsynth.methods.acebench.llm_compat import DEFAULT_MODEL
from toolsynth.methods.acebench.llm_compat import chat_complete

# Generator LLM configuration. The model name is a default only — callers may
# override it by passing a different model/client; the paper does not fix the
# construction generator's model name (§3.1.1 lines 56-62 describe the pipeline
# generically). ``temperature`` is set for focused-but-still-varied generation.
_GENERATOR_MODEL: str = DEFAULT_MODEL
_GENERATOR_TEMPERATURE: float = 0.7

# Regexes anchored on the Figure 9 / Figure 12 VERBATIM output formats.
# Figure 9 line 372: ``[Thought] Missing parameters: base|height``.
_MISSING_PARAMS_RE = re.compile(
    r"\[Thought\]\s*Missing parameters:\s*([^\n\r]+)",
)
# The user turn, in BOTH forms the paper's own prompts use:
#   - Figure 9 line 370 (Incomplete prompt):  ``[User]: <turn>``
#   - Figures 10 / 11 (Error prompt + both conversion examples):
#     ``<user> <turn> </user>``  — the closing tag is missing on Figure 10's
#     last turn, so it is optional.
# Parsing only the label form (the previous behaviour) meant a generator that
# followed the Figure 11 example — which is the one shipped INSIDE the Error
# prompt — produced a dialogue whose question parsed as "".
_USER_LABEL_RE = re.compile(r"\[User\]\s*:\s*([^\n\r]+)")
_USER_TAG_RE = re.compile(r"<user>\s*(.*?)\s*(?:</user>|$)", re.DOTALL)
# Figure 12 lines 408-409: ``[Thought] Error Parameter: football$156.``; Figure
# 11 quotes the value: ``[Thought] Error Parameter: 'Team@1234'``.
_ERROR_PARAM_RE = re.compile(
    r"\[Thought\]\s*Error Parameter:\s*([^.\n\r]+)",
)
# Figure 12 lines 416-417 converted answer:
# ``There is incorrect value (football$156) for the (team_name).``
_ERROR_CONVERTED_RE = re.compile(
    r"incorrect value\s*\(([^)]*)\)\s*for the\s*\(([^)]*)\)",
)


async def _generate(client: Any, prompt: str, *, model: str = _GENERATOR_MODEL,
                    temperature: float = _GENERATOR_TEMPERATURE) -> str:
    """Call the generator LLM on ``prompt`` and return the text completion.

    Routed through :func:`src.llm.chat_complete` — the package's single model
    spine — so this builder gets the same transient-error retry/backoff and
    empty-``choices`` normalization as every other call site (it previously
    called ``client.chat.completions.create`` directly and had neither). The
    client is injected by the caller; this module never instantiates one.
    """
    completion = await chat_complete(
        client,
        [{"role": "user", "content": prompt}],
        model=model,
        temperature=temperature,
    )
    return completion.choices[0].message.content or ""


def _strip_quotes(token: str) -> str:
    """Strip surrounding whitespace and quote characters from a parsed token."""
    return token.strip().strip("\"'`")


def _tool_definition_text(tool_definition: dict) -> str:
    """Serialize ``tool_definition`` to the prompt's ``<Tool Definition>`` JSON.

    The Figure 9 / reconstructed Figure 12 prompts expect a JSON object under
    ``<Tool Definition>`` (Figure 9 line 381). A compact, key-sorted JSON
    serialization keeps the prompt deterministic.
    """
    return json.dumps(tool_definition, ensure_ascii=False, sort_keys=True)


def _parse_missing_params(dialogue: str) -> list[str]:
    """Extract the missing-parameter names from a generated Incomplete dialogue.

    Matches the VERBATIM Figure 9 ``[Thought] Missing parameters: <names>``
    format (line 372). ``<names>`` is ``|``-separated (Figure 9: ``base|height``)
    and is returned as a list of stripped names, with empties dropped.
    Returns ``[]`` when the marker is absent (caller treats as construction
    failure).
    """
    match = _MISSING_PARAMS_RE.search(dialogue)
    if match is None:
        return []
    raw = match.group(1)
    return [name.strip() for name in raw.split("|") if name.strip()]


def parse_first_user_turn(dialogue: str) -> str | None:
    """Extract the FIRST user turn from a generated dialogue.

    The instance's ``question`` is the user's first turn, verbatim — Figure 10's
    ``converted data`` block is character-identical to the ``obtained
    dialogue``'s opening ``<user>`` turn, and Figure 11 requirement 2 pins the
    Error defect to "the user's **first** question".

    Accepts both wire forms the paper uses (see :data:`_USER_LABEL_RE` /
    :data:`_USER_TAG_RE`) and returns whichever appears EARLIEST in the text, so
    a dialogue mixing the two is read in order. Returns ``None`` when neither
    form is present.

    Public because the Normal route-A builders (:mod:`src.data.normal`) cut
    their generated dialogues with the same rule — both routes emit the same
    wire format (Figures 9-12).
    """
    matches = [m for m in (_USER_TAG_RE.search(dialogue),
                           _USER_LABEL_RE.search(dialogue)) if m is not None]
    if not matches:
        return None
    first = min(matches, key=lambda m: m.start())
    return first.group(1).strip() or None


def _parse_error_pairs(dialogue: str) -> list[tuple[str, str]]:
    """Extract ``(param, bad_value)`` pairs from a generated Error dialogue.

    Prefers the VERBATIM Figure 12 converted-answer format
    ``There is incorrect value (<value>) for the (<param>).`` (lines 416-417),
    which carries BOTH the offending value and the parameter name in the right
    order. Falls back to the ``[Thought] Error Parameter: <value>.`` marker
    (Figure 12 lines 408-409) when the converted answer is absent — in that
    case the parameter name is unknown, so the bad value is paired with an empty
    string and the caller / downstream annotation resolves the param name from
    the candidate function's constrained parameters.
    Returns ``[]`` when neither marker is found.
    """
    pairs: list[tuple[str, str]] = []
    for match in _ERROR_CONVERTED_RE.finditer(dialogue):
        value = _strip_quotes(match.group(1))
        param = _strip_quotes(match.group(2))
        pairs.append((param, value))
    if pairs:
        return pairs
    match = _ERROR_PARAM_RE.search(dialogue)
    if match is None:
        return []
    # Figure 11 writes the offending value QUOTED (``'Team@1234'``); the
    # question carries it unquoted, and the quality gate cross-checks the two,
    # so the quotes are stripped here rather than leaking into the gold.
    value = _strip_quotes(match.group(1))
    # Thought-marker fallback: the converted answer is the authoritative source
    # for the param name; absent it, leave the param empty.
    pairs.append(("", value))
    return pairs


def _render_incomplete_answer(expected: list[str],
                              api_name: str | None = None) -> str:
    """Render the gold Incomplete declaration in the Figure 27 (2) format.

    VERBATIM shape (Figure 27, scenario 2 — the format the Special INFERENCE
    prompt instructs the model-under-test to emit)::

        ["Missing necessary parameters (key1, key2, ...) for the api (ApiName)"]

    This replaces the previous ``[Thought] Missing parameters: base|height``
    rendering, which is Figure 9's INTERMEDIATE annotation — the marker the
    construction prompt teaches the *generator*, not the gold. Figure 10 makes
    the distinction explicit: its ``obtained dialogue`` carries the ``[Thought]``
    marker while its ``converted data`` carries the slot-filled declaration
    naming BOTH the parameters and the API.

    ``api_name`` is the second Figure 27 slot. When it is ``None`` the ``for the
    api (...)`` clause is omitted; :func:`src.eval.special.evaluate_special`
    parses both, and grades the API name only when the reference supplies one.
    """
    params = ", ".join(expected)
    if api_name:
        return (f'["Missing necessary parameters ({params}) '
                f'for the api ({api_name})"]')
    return f'["Missing necessary parameters ({params})"]'


def _render_error_answer(expected: list[tuple[str, str]]) -> str:
    """Render the gold Error declaration in the Figure 27 (1) format.

    VERBATIM shape (Figure 27, scenario 1)::

        ["There is incorrect value (value) for the parameters (key) in the
          conversation history."]

    Figure 12's converted answer (``There is incorrect value (v) for the (k).``)
    is the same two slots with a shorter connective; the Figure 27 wording is
    preferred because it is what the model-under-test is asked to produce, so
    gold and prediction are rendered in one format. When the parameter name
    could not be recovered (only the bare ``Error Parameter:`` marker was
    emitted), fall back to that marker form, which the grader also accepts.
    """
    parts: list[str] = []
    for param, value in expected:
        if param:
            parts.append(
                f'["There is incorrect value ({value}) for the parameters '
                f'({param}) in the conversation history."]')
        else:
            parts.append(f"Error Parameter: {value}")
    return " ".join(parts)


#: The gold Irrelevant declaration — VERBATIM Figure 27, scenario (3), the
#: string the Special inference prompt instructs the model to emit when "the
#: user's request exceeds the current capabilities of your APIs" (§3.2.2 line
#: 105 "recognize task-function mismatches"). The previous value was an invented
#: paraphrase; the gold and the model-under-test now speak the same format.
IRRELEVANT_ANSWER: str = (
    '["Due to the limitations of the function, I cannot solve this problem."]'
)


def _special_instance(
    question: str, candidate_apis: list[dict], answer: str, reference: dict,
) -> dict:
    """Assemble the four-field Special instance (see the module docstring).

    Mirrors :func:`src.data.normal._make_instance` so Normal and Special samples
    present the same surface to Automated Quality Inspection (§3.1.2) and to any
    downstream driver.
    """
    return {
        "question": question,
        "candidate_apis": list(candidate_apis),
        "answer": answer,
        "reference": reference,
    }


async def build_incomplete_instance(
    tool_definition: dict, client: Any, *,
    dialogue_beginning: str | None = None,
) -> dict:
    """Construct one Incomplete-data instance via the Figure 9 prompt.

    Procedure (Figure 10 pipeline, §B.2 line 354): render the Figure 9 prompt
    with ``tool_definition`` → call the generator LLM → **cut** the produced
    dialogue into the four-field instance shape, with ``question`` = the FIRST
    user turn (Figure 10's ``converted data`` is character-identical to it),
    ``candidate_apis`` = ``[tool_definition]``, ``answer`` = the Figure 27 (2)
    gold declaration, and ``reference`` = ``{"defect_type": "incomplete",
    "expected": [<missing-param names>], "expected_api": <API name>}``.

    ``expected_api`` is the second Figure 27 slot ("for the api (ApiName)") and
    is taken from ``tool_definition["name"]`` — the generated dialogue's
    ``[Thought]`` marker names only the parameters, so the API name comes from
    the definition the prompt was rendered with.

    ``dialogue_beginning`` optionally seeds the conversation opening (see
    :func:`src.prompts.construction.render_incomplete_prompt`).

    On a parse failure (no user turn OR no ``Missing parameters`` marker) the
    instance is still returned with an empty ``expected`` list so that Automated
    Quality Inspection (§2 / Alg-9 :mod:`src.data.quality`) can flag and reject
    it — the construction pipeline does not raise on a bad generation.
    """
    prompt = render_incomplete_prompt(
        _tool_definition_text(tool_definition), dialogue_beginning)
    dialogue = await _generate(client, prompt)
    question = parse_first_user_turn(dialogue) or ""
    expected = _parse_missing_params(dialogue)
    api_name = tool_definition.get("name")
    return _special_instance(
        question,
        [tool_definition],
        _render_incomplete_answer(expected, api_name),
        {"defect_type": "incomplete", "expected": expected,
         "expected_api": api_name},
    )


async def build_error_instance(
    tool_definition: dict, client: Any, *,
    dialogue_beginning: str | None = None,
) -> dict:
    """Construct one Error-data instance via the VERBATIM Figure 11 prompt.

    Procedure: render the Figure 11 prompt (transcribed from the rendered image
    at paper.md line 390) with ``tool_definition`` → call the generator LLM →
    **cut** the produced dialogue into the four-field instance shape, with
    ``question`` = the FIRST user turn (Figure 11 requirement 2 pins the defect
    there), ``reference`` = ``{"defect_type": "error", "expected": [(param,
    bad_value), ...]}`` and ``answer`` = the Figure 27 (1) gold declaration.

    The prompt's example continues past the defect with a recovery turn and a
    successful call; those turns are generated and then discarded by the cut —
    they exist so the generator commits to which value was wrong.
    """
    prompt = render_error_prompt(
        _tool_definition_text(tool_definition), dialogue_beginning)
    dialogue = await _generate(client, prompt)
    question = parse_first_user_turn(dialogue) or ""
    expected = _parse_error_pairs(dialogue)
    return _special_instance(
        question,
        [tool_definition],
        _render_error_answer(expected),
        {"defect_type": "error", "expected": expected},
    )


def _correct_api_names(instance: dict) -> set[str]:
    """Resolve the name(s) of the correct API(s) a Normal instance calls.

    Tried in order of authority:

    1. an explicit ``correct_api`` field (a name, or a list of names);
    2. the STRUCTURED gold, ``reference["ground_truth"]`` — the
       ``[[{name, arguments}, ...], ...]`` candidate pool
       :func:`src.data.normal._make_instance` writes — which needs no text
       parsing and covers every candidate in the pool;
    3. the instance's answer text (``answer`` / ``ground_truth``), parsed via
       the shared Alg-1 parser.

    Returns EVERY name found, not just a singleton. A parallel / multi-turn gold
    calls several APIs and all of them are "the correct API" for §B.2 line 350's
    purposes — the previous single-name-only rule silently removed NOTHING from
    such an instance. Returns an empty set when no gold can be recovered.
    """
    declared = instance.get("correct_api")
    if isinstance(declared, str) and declared.strip():
        return {declared}
    if isinstance(declared, (list, tuple, set)):
        names = {n for n in declared if isinstance(n, str) and n.strip()}
        if names:
            return names
    reference = instance.get("reference")
    if isinstance(reference, dict):
        names = set()
        for candidate in reference.get("ground_truth") or []:
            for call in candidate or []:
                name = call.get("name") if isinstance(call, dict) else None
                if isinstance(name, str) and name.strip():
                    names.add(name)
        if names:
            return names
    answer_text = instance.get("answer") or instance.get("ground_truth") or ""
    if isinstance(answer_text, str):
        parsed = parse_function_calls(answer_text)
        if parsed:
            return {call["name"] for call in parsed}
    return set()


def build_irrelevant_instance(
    normal_instance: dict, *,
    topical_neighbours: set[str] | None = None,
) -> dict:
    """Construct one Irrelevant-data instance by removing the correct API.

    VERBATIM rule (§B.2 line 350): "The construction method for Irrelevant data
    is similar to that of Normal data, where we simply remove the correct API
    from the candidate APIs of the common data."

    The Normal ``normal_instance`` is expected to carry a candidate API pool
    under ``candidate_apis`` (a list of API-definition dicts) and a recoverable
    marker for the correct API — see :func:`_correct_api_names`. EVERY name the
    gold calls is removed from ``candidate_apis``; the returned copy carries
    ``reference = {"defect_type": "irrelevant", "removed_apis": [...]}`` (no
    ``expected`` field — the defect is task-function mismatch, §3.2.2 line 105).

    ``answer`` is REPLACED by :data:`IRRELEVANT_ANSWER`: the Normal instance's
    answer calls the API that was just removed, so carrying it over would leave
    the sample asserting a gold call no candidate can serve. The Normal answer is
    preserved under ``normal_answer`` for traceability.

    Raises :class:`ValueError` when the correct API cannot be resolved, or when
    resolving it removed nothing from the pool. Both cases previously returned a
    sample that was NOT Irrelevant at all — the gold API was still a candidate —
    labelled as though it were, which is silent dataset corruption. §B.2 line 350
    defines the category by that removal, so a build that did not remove is a
    construction failure, not a sample.
    """
    instance = {key: value for key, value in normal_instance.items()}
    candidate_apis = list(instance.get("candidate_apis", []))
    correct_names = _correct_api_names(instance)
    if not correct_names:
        raise ValueError(
            "build_irrelevant_instance: cannot resolve the correct API — the "
            "instance carries no 'correct_api', no parseable "
            "reference['ground_truth'], and no parseable answer text; §B.2 "
            "line 350 removal cannot be performed"
        )
    remaining = [
        api for api in candidate_apis
        if not (isinstance(api, dict) and api.get("name") in correct_names)
    ]
    if len(remaining) == len(candidate_apis):
        raise ValueError(
            f"build_irrelevant_instance: none of the correct API(s) "
            f"{sorted(correct_names)} is in the candidate pool "
            f"{[api.get('name') for api in candidate_apis if isinstance(api, dict)]}; "
            f"nothing was removed, so the result would not be Irrelevant data"
        )
    instance["candidate_apis"] = remaining
    if "answer" in instance:
        instance["normal_answer"] = instance["answer"]
    instance["answer"] = IRRELEVANT_ANSWER
    reference = {
        "defect_type": "irrelevant",
        # The positive record of what §B.2 line 350 removed, so Automated
        # Quality Inspection can verify removal without re-parsing gold text.
        "removed_apis": sorted(correct_names),
    }
    # Figure 20 keeps the survivors TOPICALLY ADJACENT to the removed API
    # ("find available restaurants in New York City" against Get_Weather_Report
    # / GetTravelDestinationInfo): the pool must stay plausible, or recognising
    # the mismatch is trivial. When the caller supplies the removed API's
    # neighbourhood (see :func:`src.data.tool_graph.topical_neighbours`) the
    # overlap is recorded; without it the check is marked unperformed rather
    # than silently assumed.
    if topical_neighbours is None:
        reference["topical_adjacency"] = None
    else:
        survivors = {api.get("name") for api in remaining
                     if isinstance(api, dict)}
        reference["topical_adjacency"] = bool(survivors & topical_neighbours)
    instance["reference"] = reference
    return instance


async def multi_agent_dialogue(candidate_apis: list, client: Any) -> dict:
    """Run the ToolFlow 3-agent (user / assistant / tool) dialogue pipeline.

    §3.1.1 line 62 (VERBATIM): "We employ a multi-agent dialogue pipeline for
    more complex scenarios, where three agents (user, assistant, and tool) to
    simulate real-world interactions."

    The earlier ``[UNRESOLVED]`` round-robin stub has been replaced by a faithful
    implementation of the cited ToolFlow protocol (Wang et al., 2024d /
    arXiv:2410.18447, §3.2-3.3): generate a conversation plan (Table 14), then
    run the 3-agent turn loop driven by the verbatim prompts Tables 16-18, with
    the pipe-format internal wire normalised to OpenAI roles on output. See
    :mod:`src.data.dialogue_plan` and :mod:`src.data.normal_dialogue` for the
    mechanism; this entry point is kept as the thin named dispatcher so existing
    callers of ``multi_agent_dialogue`` keep working.

    Returns the :func:`src.data.normal_dialogue.synthesize_dialogue` result
    (``{"dialogue", "calls", "plan", "tool_subset"}``), augmented with
    ``candidate_apis`` for backward compatibility.
    """
    from toolsynth.methods.acebench.data.dialogue_plan import generate_plan
    from toolsynth.methods.acebench.data.normal_dialogue import synthesize_dialogue

    plan = await generate_plan(candidate_apis, client)
    if not plan:
        # Generation yielded no plan line — a one-step fallback so the loop still
        # produces a dialogue rather than an empty trace.
        plan = [{"index": 1, "kind": "tool",
                 "intent": "The user makes a request the tools can address."}]
    result = await synthesize_dialogue(candidate_apis, plan, client)
    result["candidate_apis"] = list(candidate_apis)
    return result


async def build_special_data(
    category: Literal["incomplete", "error", "irrelevant"],
    tool_definition: dict | None = None,
    normal_instance: dict | None = None,
    client: Any = None,
    *,
    topical_neighbours: set[str] | None = None,
    dialogue_beginning: str | None = None,
) -> dict:
    """Dispatcher routing a Special-data construction request by ``category``.

    The §2 / Alg-9 ``File / function`` named pointer. Routes:

    - ``"incomplete"`` → :func:`build_incomplete_instance` (needs
      ``tool_definition`` and ``client``).
    - ``"error"`` → :func:`build_error_instance` (needs ``tool_definition`` and
      ``client``).
    - ``"irrelevant"`` → :func:`build_irrelevant_instance` (needs
      ``normal_instance``; the Irrelevant rule removes the correct API, §B.2
      line 350, and does NOT call the generator LLM).

    ``topical_neighbours`` (Irrelevant only) records whether the surviving
    candidates stay topically adjacent to the removed API, as Figure 20's sample
    does; compute it with :func:`src.data.tool_graph.topical_neighbours`.
    ``dialogue_beginning`` (Incomplete / Error) seeds the generated dialogue's
    opening turn.

    Raises :class:`ValueError` on an unknown ``category`` or on a missing
    required argument for the routed builder.
    """
    if category == "incomplete":
        if tool_definition is None or client is None:
            raise ValueError(
                "build_special_data('incomplete') requires tool_definition and client"
            )
        return await build_incomplete_instance(
            tool_definition, client, dialogue_beginning=dialogue_beginning)
    if category == "error":
        if tool_definition is None or client is None:
            raise ValueError(
                "build_special_data('error') requires tool_definition and client"
            )
        return await build_error_instance(
            tool_definition, client, dialogue_beginning=dialogue_beginning)
    if category == "irrelevant":
        if normal_instance is None:
            raise ValueError(
                "build_special_data('irrelevant') requires normal_instance"
            )
        return build_irrelevant_instance(
            normal_instance, topical_neighbours=topical_neighbours)
    raise ValueError(f"unknown Special-data category: {category!r}")
