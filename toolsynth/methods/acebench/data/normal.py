"""Normal-data subcategory builders + dispatcher (Alg-9, Normal half).

Realizes ACEBench §3.1.1 (paper.md lines 58-62) Normal-data construction: pick
3-6 candidate APIs per instance, generate a dialogue, then CUT the dialogue into
an instance. Figure 1(a) names the two generation routes:

- **Route A — "Advanced Model Generation"** (:func:`_run_route_a`): one call to
  a strong model on a per-subcategory *dialogue-format* prompt
  (:mod:`src.prompts.normal_format`). Serves Single-Turn (single + parallel),
  Atom, and Similar APIs. The model writes the user's prose, the argument
  values and the call together, so every gold argument is by construction
  something the question states.
- **Route B — "Multi-Agent Interactive Generation"** (:func:`_run_3agent`): the
  ToolFlow user/assistant/tool loop. Serves Multi-Turn and Preference.

Candidate selection: random for most cases; ToolFlow graph-based sampling for
multi-turn; A/B twin synthesis for Similar APIs (Figure 16); an Atom-type filter
for ``atom_*``.

The cut (Figures 10 / 14 / 23): ``question`` is the first user turn for the
single-turn-shaped subcategories, and the whole conversation for Multi-Turn —
whose gold is the FINAL step's calls only ("step t+1 given history 1..t").

Every instance is shaped for Alg-1 grading
(:func:`src.eval.normal.evaluate_normal`):

    {"question": str, "candidate_apis": [ApiDef], "answer": <call text>,
     "reference": {"subcategory", "multi_turn", "ground_truth": [[Call]], ...},
     "dialogue": [<normalized OpenAI turns>]}

Bilingual (ACEBench §3.1): :func:`build_normal_data` emits one instance per
language in ``languages`` (default CN + EN), giving the equal per-subcategory
distribution the paper requires.

[UNRESOLVED — ACEBench §3.1.1] — the paper releases neither the Normal members
of the route-A prompt family nor its "carefully hand-crafted examples". The
requirement lines are written in the register of the two VERBATIM members the
paper does release (Figures 9 and 11); the worked examples are authored but
grounded in the released samples (Figures 13 / 16 / 17). See
``normal_special_dialogue_pipeline.md`` §2.3.
"""

from __future__ import annotations

import json
import random
import re
from typing import Any

from toolsynth.methods.acebench.data.api_synthesis import ApiDef, _api_def_to_tool_def
from toolsynth.methods.acebench.data.construction import parse_first_user_turn
from toolsynth.methods.acebench.data.dialogue_plan import generate_plan
from toolsynth.methods.acebench.data.normal_dialogue import filter_dialogue, synthesize_dialogue
from toolsynth.methods.acebench.data.quality import automated_quality_inspection
from toolsynth.methods.acebench.data.tool_graph import (
    ToolGraph,
    build_tool_graph,
    classify_subset,
    graph_sample,
)
from toolsynth.evaluation import Call, parse_function_calls
from toolsynth.methods.acebench.llm_compat import DEFAULT_MODEL, chat_complete
from toolsynth.methods.acebench.prompts.normal_format import (
    ROUTE_A_SUBCATEGORIES,
    render_normal_format_prompt,
    render_similar_api_prompt,
)

# snake_case subcategory key -> the display name aggregate_normal reports
# (§A.1 lines 288-300).
_DISPLAY_NAMES: dict[str, str] = {
    "single_turn": "Single-Turn",
    "single_turn_parallel": "Single-Turn",
    "multi_turn": "Multi-Turn",
    "multi_turn_switch": "Multi-Turn",
    "multi_turn_adjust": "Multi-Turn",
    "similar_apis": "Similar API",
    "preference": "Preference",
    "atom_number": "Atom",
    "atom_enum": "Atom",
    "atom_list": "Atom",
    "atom_bool": "Atom",
    "atom_object": "Atom",
}

# atom subcategory key -> the Atom type (§A.1 line 300).
_ATOM_TYPES: dict[str, str] = {
    "atom_number": "number", "atom_enum": "enum", "atom_list": "list",
    "atom_bool": "bool", "atom_object": "object",
}

# Atom type -> the set of ToolACE/JSON-Schema param ``type`` names that satisfy
# it (ACEBench §A.1 line 300: Atom APIs "contain only specific parameter types"
# — number / enum / list / bool / object). Used by :func:`_atom_suitable_apis`
# to restrict the candidate pool to APIs whose REQUIRED params are ALL of the
# target type (the category's defining property).
_ATOM_TYPE_SETS: dict[str, frozenset[str]] = {
    "number": frozenset({"integer", "number", "float"}),
    "bool": frozenset({"boolean", "bool"}),
    "list": frozenset({"array"}),
    "object": frozenset({"dict", "object"}),
    # ``enum`` has no single type name — a param of ANY type carrying an
    # ``enum`` field qualifies (handled separately in :func:`_atom_suitable_apis`).
    "enum": frozenset(),  # sentinel; see _atom_suitable_apis
}


def _param_type_ok_for_atom(param: dict[str, Any], atom_type: str) -> bool:
    """Whether one param's ``type`` satisfies the Atom ``atom_type`` restriction."""
    type_name = (param or {}).get("type")
    if atom_type == "enum":
        # enum qualifier: any type, but the param must declare a closed value set.
        return bool((param or {}).get("enum"))
    allowed = _ATOM_TYPE_SETS.get(atom_type, frozenset())
    return isinstance(type_name, str) and type_name in allowed


def _atom_suitable_apis(pool: list[ApiDef], atom_type: str) -> list[ApiDef]:
    """Filter ``pool`` to APIs whose REQUIRED params are ALL of ``atom_type``.

    ACEBench §A.1 line 300 — Atom APIs "contain only specific parameter types".
    For ``number``/``bool``/``list``/``object``: every REQUIRED param of the API
    must have a ``type`` in the Atom type's allowed set. For ``enum``: at least
    one REQUIRED param must carry an ``enum`` field (the enum is the defining
    challenge — a closed value set the model must pick from). APIs with no
    required params are excluded (no param to exercise the type on).
    """
    suitable: list[ApiDef] = []
    for api in pool:
        params = (api.get("parameters") or {}).get("properties") or {}
        required = (api.get("parameters") or {}).get("required") or []
        if not required:
            continue
        if atom_type == "enum":
            if any(isinstance(params.get(name), dict)
                   and params[name].get("enum") for name in required):
                suitable.append(api)
        else:
            if all(isinstance(params.get(name), dict)
                   and _param_type_ok_for_atom(params[name], atom_type)
                   for name in required):
                suitable.append(api)
    return suitable

def _is_graph_subcategory(subcategory: str) -> bool:
    """Whether ``subcategory`` needs ToolFlow graph-based candidate sampling.

    Per ACEBench §3.1.1 (paper.md line 62): graph-based sampling is used for
    "similar APIs or multi-turn scenarios". Covers every ``multi_turn*`` key
    (the ``switch`` / ``adjust`` sub-modes, §A.1 line 294) plus ``similar_apis``.
    """
    return subcategory == "similar_apis" or subcategory.startswith("multi_turn")


# ----------------------------------------------------------------------------
# Instance-shape helpers
# ----------------------------------------------------------------------------
def _serialize_calls(calls: list[Call]) -> str:
    """Serialise gold calls as parseable text (one ``name|{json}`` per line)."""
    return "\n".join(
        f"{call['name']}|{json.dumps(call.get('arguments') or {}, ensure_ascii=False)}"
        for call in calls
    )


def _single_turn_dialogue(
    question: str, calls: list[Call],
) -> list[dict[str, Any]]:
    """The normalized ``[user, assistant(tool_calls)]`` pair for a cut dialogue."""
    tool_calls = [
        {
            "id": f"call_{index}_{call['name']}",
            "type": "function",
            "function": {
                "name": call["name"],
                "arguments": json.dumps(
                    call.get("arguments") or {}, ensure_ascii=False),
            },
        }
        for index, call in enumerate(calls)
    ]
    return [
        {"role": "user", "content": question},
        {"role": "assistant", "content": "", "tool_calls": tool_calls},
    ]


def _make_instance(
    question: str, candidate_apis: list[ApiDef], calls: list[Call],
    subcategory: str, *, multi_turn: bool, language: str = "en",
    dialogue: list[dict[str, Any]] | None = None,
    ground_truth_pool: list[list[Call]] | None = None,
    reference_extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the Alg-1-gradeable Normal instance shape.

    ``ground_truth_pool`` (ACEBench §3.2.1 line 101 — "candidate answer pool")
    is the multi-candidate hook: when supplied, it becomes ``reference[
    "ground_truth"]`` verbatim and ``answer`` serialises its FIRST (primary
    gold) candidate. ``None`` (the default) keeps today's single-candidate pool
    ``[list(calls)]`` — full backward compatibility.

    [UNRESOLVED — ACEBench §3.2.1] — the paper specifies the candidate-pool
    *evaluation* rule ("matching any candidate constitutes correctness") but
    NOT a *construction* method for producing instances with >1 valid call-set.
    No "equally valid" answers are auto-fabricated here; the pool is a
    caller-supplied hook for genuine multi-valid-answer cases.

    ``reference_extra`` is merged into ``reference`` (e.g. ``multi_turn_mode``
    for the switch/adjust sub-types) so builders can tag instances without this
    helper growing a per-field parameter for every tag.
    """
    ground_truth = ground_truth_pool if ground_truth_pool is not None else [list(calls)]
    reference: dict[str, Any] = {
        "subcategory": _DISPLAY_NAMES.get(subcategory, subcategory),
        "multi_turn": multi_turn,
        "ground_truth": ground_truth,
        "defect_type": None,
        "language": language,
    }
    if reference_extra:
        reference.update(reference_extra)
    return {
        "question": question,
        "candidate_apis": list(candidate_apis),
        "answer": _serialize_calls(ground_truth[0]),
        "reference": reference,
        "dialogue": dialogue or [],
    }


def _first_user_turn(dialogue: list[dict[str, Any]]) -> str:
    for turn in dialogue:
        if turn.get("role") == "user":
            return turn.get("content", "")
    return ""


# ----------------------------------------------------------------------------
# Route A — "Advanced Model Generation" (ACEBench Fig 1(a); §3.1.1 line 62)
# ----------------------------------------------------------------------------
def _tool_definitions_text(tool_subset: list[ApiDef]) -> str:
    """Serialize the candidate tools for the format prompt's ``<Tool Definition>``."""
    return "\n".join(
        json.dumps(_api_def_to_tool_def(api)["function"], ensure_ascii=False)
        for api in tool_subset)


def _keep_known_calls(
    calls: list[Call], tool_subset: list[ApiDef],
) -> tuple[list[Call], list[str]]:
    """Split parsed calls into those naming a candidate and those that do not.

    A generated dialogue that invents a tool name is a construction failure, not
    a sample: the gold would name a function the model-under-test is never shown.
    The unknown names are returned so the caller can record them.
    """
    known = {api.get("name") for api in tool_subset}
    kept = [c for c in calls if c.get("name") in known]
    unknown = sorted({str(c.get("name")) for c in calls
                      if c.get("name") not in known})
    return kept, unknown


async def _run_route_a(
    tool_subset: list[ApiDef], client: Any, subcategory: str, *,
    language: str, model: str = DEFAULT_MODEL, temperature: float = 0.7,
    dialogue_beginning: str | None = None,
) -> dict[str, Any]:
    """Generate one dialogue with the format-spec prompt, then cut it.

    ACEBench Figure 1(a) names this route **"Advanced Model Generation"** and
    draws its inputs as ``APIs ⊕ Dialogue Formats``; §3.1.1 line 62 describes it
    as "template-based generation, where a single generator produces dialogues
    to ensure consistency". The "template" is the PROMPT
    (:mod:`src.prompts.normal_format`) — the model writes the user's prose, the
    argument values and the call together, exactly as the two verbatim members
    of the same prompt family do for Special data (Figures 9 and 11).

    The cut (S4) follows Figure 10's ``obtained dialogue`` →
    ``converted data``: ``question`` is the FIRST user turn verbatim, gold is
    the ``<tool_usage>`` call(s) the same generation emitted. Because both come
    out of one pass, every gold argument value is by construction something the
    question states — which is what Figure 23's grading rule ("parameters
    mentioned in the user input need to be included in the output") requires and
    what the previous placeholder-args implementation could not provide.

    A generation that yields no user turn or no recognised call still returns an
    instance (with whatever was parsed) tagged ``generation_ok=False``, so
    Automated Quality Inspection rejects it — the same do-not-raise posture the
    Special builders use.
    """
    prompt = render_normal_format_prompt(
        subcategory, _tool_definitions_text(tool_subset), language=language,
        dialogue_beginning=dialogue_beginning)
    completion = await chat_complete(
        client, [{"role": "user", "content": prompt}],
        model=model, temperature=temperature)
    text = completion.choices[0].message.content or ""
    question = parse_first_user_turn(text) or ""
    calls, unknown = _keep_known_calls(parse_function_calls(text) or [],
                                       tool_subset)
    reference_extra: dict[str, Any] = {
        "route": "advanced_model_generation",
        "generation_ok": bool(question and calls) and not unknown,
    }
    if unknown:
        reference_extra["unknown_calls"] = unknown
    return _make_instance(
        question, tool_subset, calls, subcategory, multi_turn=False,
        language=language, dialogue=_single_turn_dialogue(question, calls),
        reference_extra=reference_extra)


# ----------------------------------------------------------------------------
# Candidate-API selection (ACEBench §3.1.1)
# ----------------------------------------------------------------------------
def _sample_until_classified(
    graph: ToolGraph, n: int, target_label: str, *,
    rng: random.Random, max_tries: int = 50,
) -> tuple[list[int], bool]:
    """``graph_sample`` until :func:`classify_subset` matches ``target_label``.

    Enforces the construction's own similar-vs-multi-turn discriminator
    (ACEBench §3.1.1 splits the two; ToolFlow does not): a ``similar_apis`` draw
    should be a P-P-only cluster, a ``multi_turn`` draw should carry a P-R edge.

    Returns ``(sampled, matched)``. Best-effort — on a pool that cannot produce
    the target structure within ``max_tries`` it returns the last draw with
    ``matched=False`` rather than crashing (a ``multi_turn`` build over a pool
    with no P-R edge is a data-pool problem, not a runtime error). The flag is
    what makes the fallback VISIBLE: without it a ``similar_apis``-shaped draw
    was returned tagged ``multi_turn`` and graded as an ordered sequence with no
    indication that classification had failed.
    """
    sampled: list[int] = []
    for _ in range(max_tries):
        sampled = graph_sample(graph, n, rng=rng)
        if classify_subset(graph, sampled) == target_label:
            return sampled, True
    return sampled, False


def select_candidates(
    pool: list[ApiDef], subcategory: str, *, graph: ToolGraph | None = None,
    n_range: tuple[int, int] = (3, 6), rng: random.Random | None = None,
    report: dict[str, Any] | None = None,
) -> list[ApiDef]:
    """Pick 3-6 candidate APIs (ACEBench §3.1.1 "three to six").

    Random for most cases; ToolFlow :func:`graph_sample` for similar-API /
    multi-turn (when a ``graph`` built from ``pool`` is supplied). For the
    graph subcategories the draw is re-sampled until :func:`classify_subset`
    matches the subcategory's target structure (P-P cluster for similar-APIs,
    P-R edge for multi-turn), so the discriminator is enforced rather than
    decorative. ``n`` is clamped to the pool size.

    ``report``, when a dict is supplied, is filled with
    ``{"target_label": str, "classification_fell_back": bool}`` for the graph
    subcategories — ``classification_fell_back=True`` means the pool could not
    produce the target structure and the returned subset does NOT have it. The
    caller records the flag on the instance (see :func:`build_subcategory_instance`)
    so a sweep can filter or count the degraded samples.
    """
    rng = rng or random.Random()
    if not pool:
        return []
    target = min(rng.randint(*n_range), len(pool))
    if target <= 0:
        return []
    if _is_graph_subcategory(subcategory) and graph is not None:
        target_label = ("multi_turn" if subcategory.startswith("multi_turn")
                        else "similar_apis")
        sampled, matched = _sample_until_classified(
            graph, target, target_label, rng=rng)
        if report is not None:
            report["target_label"] = target_label
            report["classification_fell_back"] = not matched
        return [graph.tools[index] for index in sampled]
    return rng.sample(pool, target)


# ----------------------------------------------------------------------------
# Route-A builders (the "predefined functionality" subcategories)
# ----------------------------------------------------------------------------
async def build_single_turn(
    tool_subset: list[ApiDef], client: Any, *, sub_mode: str = "single",
    language: str = "en",
) -> dict[str, Any]:
    """Single-Turn instance (§A.1 line 292): single-function or parallel calls.

    Both sub-modes are dialogue formats Figure 1(a) names explicitly ("Single
    Turn Single Function" / "Single Turn Parallel Function"), so both are
    generated through :func:`_run_route_a` with the matching format prompt.
    ``sub_mode="parallel"`` asks for two independent calls (graded as a
    multiset); ``"single"`` asks for one.
    """
    subcategory = ("single_turn_parallel" if sub_mode == "parallel"
                   else "single_turn")
    return await _run_route_a(
        tool_subset, client, subcategory, language=language)


async def build_atom(
    tool_subset: list[ApiDef], client: Any, *, atom_type: str,
    language: str = "en",
) -> dict[str, Any]:
    """Atom instance (§A.1 line 300): params restricted to a single Atom type.

    ``tool_subset`` is expected to come from :func:`_atom_suitable_apis` (i.e.
    every candidate's REQUIRED params are ALL of ``atom_type`` — the category's
    defining property). The format prompt's requirement 3 pins the value shape
    the user's prose must carry (Figure 17's sample: "It's for a technology
    company" → the exact enum token ``"Technology"``), which is the type
    sensitivity this category probes.
    """
    return await _run_route_a(
        tool_subset, client, f"atom_{atom_type}", language=language)


# ----------------------------------------------------------------------------
# 3-agent builders (complex subcategories)
# ----------------------------------------------------------------------------
#: A pipe-format call (``name|{...}``) or a ``<tool_usage>`` block embedded in
#: assistant prose — stripped when rendering Figure 14's ``system:`` lines.
_INLINE_CALL_RE = re.compile(
    r"<tool_usage>.*?</tool_usage>|[A-Za-z_][\w.]*\s*\|\s*\{[^{}]*\}",
    re.DOTALL)


def _render_conversation(turns: list[dict[str, Any]]) -> str:
    """Render normalized turns as Figure 14's ``(conversation)`` block.

    Figure 14 stores a Multi-Turn instance as a transcript with three role
    labels — ``User:`` / ``system:`` / ``tool:`` — where the ``tool:`` turn holds
    the ALREADY-EXECUTED call in the ``[ApiName(key='value')]`` form, e.g.::

        User:   I want to analyze the pest and disease risks ...
        system: Please provide the current temperature and humidity conditions.
        User:   The temperature is 28°C, and the humidity is 80%.
        tool:   [PestInfestationRiskAnalyzer(crop_information={...}, ...)]
        system: Based on the analysis, your rice is facing a moderate risk ...
        User:   I also want to know the maintenance requirements ...

    (The figure labels the assistant ``system`` even though Figure 27's role
    glossary calls it ``assistant``; the figure's labels are used here because
    they are what a released instance looks like.)
    """
    lines: list[str] = []
    for turn in turns:
        role = turn.get("role")
        content = (turn.get("content") or "").strip()
        if role == "assistant" and turn.get("tool_calls"):
            rendered = ", ".join(
                _render_call_literal(tc) for tc in turn["tool_calls"])
            lines.append(f"tool: [{rendered}]")
            # The assistant's raw reply carries the call inline in ToolFlow's
            # pipe wire format; Figure 14 shows the call on the ``tool:`` line
            # and only prose on the ``system:`` line, so the inline copy is
            # stripped rather than duplicated into the model's input.
            content = _INLINE_CALL_RE.sub("", content).strip()
            if content:
                lines.append(f"system: {content}")
        elif role == "assistant":
            lines.append(f"system: {content}")
        elif role == "tool":
            # The simulated return; kept so the next user turn has context.
            lines.append(f"tool: {content}")
        else:
            lines.append(f"User: {content}")
    return "\n".join(lines)


def _render_call_literal(tool_call: dict[str, Any]) -> str:
    """Render one OpenAI ``tool_call`` as Figure 14's ``ApiName(key='value')``."""
    function = tool_call.get("function") or {}
    name = function.get("name", "")
    try:
        arguments = json.loads(function.get("arguments") or "{}")
    except (ValueError, TypeError):
        arguments = {}
    parts = [f"{key}={value!r}" for key, value in arguments.items()]
    return f"{name}({', '.join(parts)})"


def _cut_at_last_call(
    dialogue: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[Call]] | None:
    """Cut a synthesized dialogue at its FINAL tool-calling assistant turn.

    ACEBench grades a Multi-Turn instance as **step t+1 given history 1..t**
    (Figure 23, verbatim: "Based on the provided API specifications and
    conversation history from steps 1 to t, generate the API requests that the
    assistant should call in step t+1"), and Figure 14's stored conversation
    ends on a ``User:`` turn. So the instance is everything BEFORE the last
    tool-calling assistant turn, and the gold is that turn's calls.

    Returns ``(history_turns, gold_calls)``, or ``None`` when the dialogue has
    no tool-calling assistant turn at all.
    """
    last = None
    for index, turn in enumerate(dialogue):
        if turn.get("role") == "assistant" and turn.get("tool_calls"):
            last = index
    if last is None:
        return None
    history = dialogue[:last]
    gold: list[Call] = []
    for tool_call in dialogue[last]["tool_calls"]:
        function = tool_call.get("function") or {}
        try:
            arguments = json.loads(function.get("arguments") or "{}")
        except (ValueError, TypeError):
            arguments = {}
        gold.append({"name": function.get("name", ""), "arguments": arguments})
    return history, gold


async def _run_3agent(
    tool_subset: list[ApiDef], client: Any, subcategory: str, *,
    language: str, multi_turn: bool, profile: dict | None = None,
    multi_turn_mode: str | None = None,
) -> dict[str, Any]:
    """Shared route-B path: plan -> synthesize -> CUT -> instance shape.

    The cut is the step-t+1 rule (see :func:`_cut_at_last_call`): a Multi-Turn
    instance stores the conversation history (Figure 14) and is graded on the
    final step's calls, not on every call the synthesis happened to make. The
    previous behaviour — ``question`` = the first user turn, gold = every call in
    the dialogue — both hid the history from the model and asked it to re-emit
    calls the transcript already shows as executed.


    ``multi_turn_mode`` ("switch" / "adjust", §A.1 line 294) steers plan
    generation (see :func:`src.data.dialogue_plan.generate_plan`) and is tagged
    on the instance ``reference`` so the two multi-turn sub-types are
    distinguishable downstream.

    The synthesized dialogue is run through :func:`filter_dialogue` (ToolFlow's
    post-generation filter stage, §3.3) and the verdict is recorded on the
    instance ``reference`` as ``dialogue_filter_passed``. It is recorded rather
    than raised on: the sample still goes to Automated Quality Inspection, which
    is where a construction reject belongs, and a caller sweeping a batch can
    drop on this flag without losing the failed sample for inspection. (The
    filter was previously implemented but never invoked from the pipeline.)
    """
    plan = await generate_plan(tool_subset, client, multi_turn_mode=multi_turn_mode)
    if not plan:
        plan = [{"index": 1, "kind": "tool",
                 "intent": "The user makes a request the tools can address."}]
    result = await synthesize_dialogue(
        tool_subset, plan, client, style=language, profile=profile)
    # The step-t+1 cut (Figure 23 / Figure 14). ``multi_turn`` instances store
    # the history as their ``question`` and are graded on the FINAL step's calls
    # only; single-turn-shaped subcategories keep the first user turn and the
    # whole (one-step) call set.
    cut = _cut_at_last_call(result["dialogue"])
    if multi_turn and cut is not None:
        history, calls = cut
        question = _render_conversation(history)
        history_calls = [c for c in result["calls"] if c not in calls]
    else:
        calls = result["calls"]
        question = _first_user_turn(result["dialogue"])
        history_calls = []
    reference_extra: dict[str, Any] = {
        "dialogue_filter_passed": filter_dialogue(result),
        # Calls the conversation already shows as executed (Figure 14 keeps them
        # inline as ``tool:`` turns). They are NOT part of the gold — the model
        # is asked for step t+1 — but a driver may want them.
        "history_calls": history_calls,
        "generation_ok": bool(question and calls),
        # Recorded (not raised on) for the same reason as the filter verdict: a
        # dialogue that ran out of turns with plan steps left is still worth
        # inspecting, and a sweep can drop on this flag.
        "dialogue_truncated": bool(result.get("truncated")),
    }
    if multi_turn_mode:
        reference_extra["multi_turn_mode"] = multi_turn_mode
    return _make_instance(
        question, tool_subset, calls, subcategory, multi_turn=multi_turn,
        language=language, dialogue=result["dialogue"],
        reference_extra=reference_extra)


async def build_multi_turn(
    tool_subset: list[ApiDef], client: Any, *, language: str = "en",
    multi_turn_mode: str | None = None,
) -> dict[str, Any]:
    """Multi-Turn instance (§A.1 line 294), graded as an ORDERED call sequence.

    ``multi_turn_mode`` selects the §A.1 line 294 sub-type: ``"switch"`` (the
    conversation progresses by changing topics) or ``"adjust"`` (the conversation
    evolves by refining or modifying the original request). ``None`` leaves the
    plan unconstrained (the legacy behaviour). Both sub-types aggregate under
    "Multi-Turn" (the multi-turn flag, not the mode, selects ordered-sequence
    grading in :func:`src.eval.normal.evaluate_normal`).
    """
    return await _run_3agent(
        tool_subset, client, "multi_turn", language=language, multi_turn=True,
        multi_turn_mode=multi_turn_mode)


async def synthesize_similar_apis(
    seed: ApiDef, client: Any, *, k: int = 2, model: str = DEFAULT_MODEL,
    temperature: float = 0.7,
) -> list[ApiDef]:
    """Generate ``k`` A/B twins of ``seed`` (§A.1 line 296; Figure 16).

    Figure 16's candidates are ``baby_health_check_A`` / ``baby_health_check_B``
    — one API emitted as suffixed twins whose descriptions differ only in scope.
    That is what "the candidate APIs exhibit significant similarity, particularly
    focusing on the same topic" means concretely, and it is not the same thing as
    drawing a dense cosine cluster out of the pool (the previous behaviour): a
    cluster gives topic-adjacent but genuinely different tools, whereas the
    category is about telling near-duplicates apart.

    Returns the parsed variants, or ``[]`` when the generation could not be
    parsed (caller falls back to the un-twinned subset and records it).
    """
    prompt = render_similar_api_prompt(
        json.dumps(_api_def_to_tool_def(seed)["function"], ensure_ascii=False), k)
    completion = await chat_complete(
        client, [{"role": "user", "content": prompt}],
        model=model, temperature=temperature)
    text = (completion.choices[0].message.content or "").strip()
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end <= start:
        return []
    try:
        parsed = json.loads(text[start:end + 1])
    except (ValueError, TypeError):
        return []
    if not isinstance(parsed, list):
        return []
    twins: list[ApiDef] = []
    for item in parsed:
        if (isinstance(item, dict) and isinstance(item.get("name"), str)
                and item.get("name") and isinstance(item.get("description"), str)):
            twins.append(item)  # type: ignore[arg-type]
    return twins if len(twins) >= 2 else []


async def build_similar_apis(
    tool_subset: list[ApiDef], client: Any, *, language: str = "en",
    k_twins: int = 2,
) -> dict[str, Any]:
    """Similar-APIs instance (§A.1 line 296): disambiguate near-identical APIs.

    Two stages, matching Figure 16:

    1. **Twin synthesis** — the first candidate seeds ``k_twins`` A/B variants
       (:func:`synthesize_similar_apis`). The rest of ``tool_subset`` (which the
       caller drew from the seed's P-P graph neighbourhood) pads the pool out to
       the 3-6 candidates §3.1.1 asks for.
    2. **Route-A generation** — the ``similar_apis`` format prompt, whose
       requirement 2 is that EXACTLY ONE candidate can serve the request.

    Graded as a multiset (single-turn semantics). When twin synthesis fails the
    builder proceeds on the un-twinned subset and tags
    ``reference["twins_synthesized"] = False`` so the degraded sample is visible.
    """
    twins = await synthesize_similar_apis(tool_subset[0], client, k=k_twins)
    if twins:
        candidates = twins + list(tool_subset[1:])
    else:
        candidates = list(tool_subset)
    instance = await _run_route_a(
        candidates, client, "similar_apis", language=language)
    instance["reference"]["twins_synthesized"] = bool(twins)
    return instance


#: The Preference ``(profile)`` block — schema and values VERBATIM from Figure
#: 15 (§A.1 line 298; the Figure 24 inference prompt renders it into the
#: ``Character Profile: {profile}`` slot). The two ``......`` elisions in the
#: figure mean the field lists are open, not that these are the only fields.
DEFAULT_PROFILE: dict[str, Any] = {
    "basic_features": {
        "UserName": "Michael Smith",
        "UserEmail": "mike.smith@example.com",
        "UserHomeLocation": "Los Angeles, CA",
        "UserBirthday": "1978-04-23",
        "UserLanguage": "Spanish",
        "UserTimeZone": "PST",
    },
    "user_history": {
        "shopping": [
            "Searched for 'Nike running shoes' on app",
            "Added Nike Air Max to cart",
            "Checked coupon availability for Nike products",
            "Filtered search by 'Outdoor Equipment' category",
            "Selected 'High spending' filter for items over $500",
        ],
        "takeout": [
            "Ordered Chicken Fajitas on the takeout app for lunch",
            "Opted to receive promotional deals via phone calls",
            "Chose Debit Card ending in 5678 for payment on the takeout app",
        ],
    },
}


async def build_preference(
    tool_subset: list[ApiDef], client: Any, *, language: str = "en",
    profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Preference instance (§A.1 line 298): a user-profile block guides the call.

    ACEBench §A.1 line 298 (VERBATIM): "the assistant is provided with
    supplementary user profile data … [and] mine[s] user-specific factors … to
    generate argument values." The profile is threaded into the user-agent
    prompt (via :func:`synthesize_dialogue`'s ``profile`` kwarg) with an explicit
    omission instruction, so profile-derived argument values are NOT stated in
    the user turn — the assistant must mine them from the profile.

    The profile SCHEMA is Figure 15's, verbatim (see :data:`DEFAULT_PROFILE`):
    ``basic_features`` (UserName / UserEmail / UserHomeLocation / UserBirthday /
    UserLanguage / UserTimeZone) plus ``user_history`` (``shopping`` and
    ``takeout`` event strings). Figure 15's question — "update my preferred
    notification method and also check if my current email address and home
    location are properly updated" — names NO values: every gold argument is
    mined from the profile. That is the category's defining property, and it is
    why the user agent is instructed to name the attribute and withhold the
    value.

    ``profile`` may be injected by the caller (e.g. a per-instance persona);
    ``None`` uses :data:`DEFAULT_PROFILE`.
    """
    profile = dict(profile or DEFAULT_PROFILE)
    instance = await _run_3agent(
        tool_subset, client, "preference", language=language, multi_turn=False,
        profile=profile)
    instance["profile"] = profile
    return instance


# ----------------------------------------------------------------------------
# Router + dispatcher
# ----------------------------------------------------------------------------
async def generate_dialogue(
    tool_subset: list[ApiDef], subcategory: str, client: Any, *,
    graph: ToolGraph | None = None, language: str = "en",
    rng: random.Random | None = None,
) -> dict[str, Any]:
    """Route to the subcategory builder (template vs 3-agent)."""
    if subcategory == "single_turn":
        return await build_single_turn(tool_subset, client, language=language)
    if subcategory == "single_turn_parallel":
        return await build_single_turn(
            tool_subset, client, sub_mode="parallel", language=language)
    if subcategory == "multi_turn":
        return await build_multi_turn(tool_subset, client, language=language)
    if subcategory == "multi_turn_switch":
        return await build_multi_turn(
            tool_subset, client, language=language, multi_turn_mode="switch")
    if subcategory == "multi_turn_adjust":
        return await build_multi_turn(
            tool_subset, client, language=language, multi_turn_mode="adjust")
    if subcategory == "similar_apis":
        return await build_similar_apis(tool_subset, client, language=language)
    if subcategory == "preference":
        return await build_preference(tool_subset, client, language=language)
    if subcategory in _ATOM_TYPES:
        return await build_atom(
            tool_subset, client, atom_type=_ATOM_TYPES[subcategory],
            language=language)
    raise ValueError(f"unknown Normal subcategory: {subcategory!r}")


async def build_normal_data(
    subcategory: str, *, pool: list[ApiDef], client: Any,
    graph: ToolGraph | None = None, languages: tuple[str, ...] = ("en", "zh"),
    n_range: tuple[int, int] = (3, 6), rng: random.Random | None = None,
    inspect: bool = True, n_judges: int = 3,
) -> dict[str, Any]:
    """Build one bilingual Normal instance for ``subcategory`` (Alg-9 dispatcher).

    select_candidates → generate_dialogue (per language) → Automated Quality
    Inspection. Returns ``{"subcategory", "instances": {lang: instance},
    "quality": {lang: verdict}, "candidate_apis": [...]}``.

    Bilingual (ACEBench §3.1): one instance per language gives the equal
    per-subcategory distribution. All languages share the same candidate APIs.
    Gold calls are shared only for the TEMPLATE subcategories (Single-Turn,
    Atom), whose calls come from the deterministic :func:`_example_args`; the
    3-agent subcategories (Multi-Turn, Similar APIs, Preference) run the full
    ToolFlow pipeline independently per language, so their gold calls — and
    hence argument VALUES — differ across the pair. Tool names and argument keys
    still come from the shared pool in both paths.

    [UNRESOLVED — ACEBench §3.1] — the paper states the bilingual *requirement*
    but not the *method* (parallel-gen vs translate). Independent per-language
    generation (with a shared candidate pool) is our construction; a translate-
    the-question method would be what yields genuinely parallel gold calls for
    the 3-agent subcategories.
    """
    rng = rng or random.Random()
    # ACEBench §3.1.1 (paper.md line 62): similar-APIs and multi-turn instances
    # require graph-based sampling. Build the ToolFlow tool graph on demand when
    # the caller did not inject one, so these subcategories never silently fall
    # back to plain ``rng.sample`` (the prior bug — A1 fidelity violation).
    if _is_graph_subcategory(subcategory) and graph is None:
        graph = build_tool_graph(pool)
    # ACEBench §A.1 line 300: Atom APIs "contain only specific parameter types".
    # Restrict the candidate pool to APIs whose REQUIRED params are ALL of the
    # target Atom type BEFORE selecting (A2 coverage fix). Raise on an empty
    # filtered pool rather than silently emitting a generic single-turn instance.
    selection: dict[str, Any] = {}
    if subcategory in _ATOM_TYPES:
        atom_pool = _atom_suitable_apis(pool, _ATOM_TYPES[subcategory])
        if not atom_pool:
            raise ValueError(
                f"pool has no APIs suitable for {subcategory}; synthesize a "
                f"richer pool with required params of type "
                f"{_ATOM_TYPES[subcategory]!r}")
        tool_subset = select_candidates(
            atom_pool, subcategory, graph=graph, n_range=n_range, rng=rng,
            report=selection)
    else:
        tool_subset = select_candidates(
            pool, subcategory, graph=graph, n_range=n_range, rng=rng,
            report=selection)
    if not tool_subset:
        raise ValueError("candidate pool empty after select_candidates")
    # True when the pool could not produce the subcategory's target edge
    # structure, so the candidate subset does NOT have it (e.g. a "multi_turn"
    # subset with no P-R edge is structurally a similar-APIs subset but is still
    # graded as an ordered sequence). Surfaced on both the instance reference and
    # this build record so a sweep can count or filter the degraded samples.
    fell_back = bool(selection.get("classification_fell_back"))
    instances: dict[str, dict[str, Any]] = {}
    quality: dict[str, Any] = {}
    for language in languages:
        instance = await generate_dialogue(
            tool_subset, subcategory, client, graph=graph, language=language,
            rng=rng)
        if fell_back:
            instance["reference"]["classification_fell_back"] = True
        if inspect:
            quality[language] = await automated_quality_inspection(
                instance, client, n_judges=n_judges)
        instances[language] = instance
    return {
        "subcategory": subcategory,
        "instances": instances,
        "quality": quality,
        "candidate_apis": tool_subset,
        "classification_fell_back": fell_back,
    }
