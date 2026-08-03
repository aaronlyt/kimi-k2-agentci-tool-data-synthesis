"""Prompt builders for the TSS (Alg-1) speciation and evolution agents.

Per addendum D2, the paper's Appendix F ("Prompting Templates", paper.md
Sec. F line 390) contains **no** agent prompts -- only benchmark examples --
and the user directive forbids fetching any external "official repo". The
three templates below are therefore **reconstructed faithfully from the
paper's own prose** (Sec. 2.1 lines 54 / 58) so they realize exactly the
behaviour the paper describes. Each template is annotated with the exact
paper sentence it is anchored on.

These are REAL, RUNNABLE templates -- they run end-to-end against the
OpenAI-compatible generation client (``LLMClient.generate``, default model
``deepseek-v4-flash`` per addendum D1 line 26). Only their exact wording is
reconstructed; the role / task / output contract each template asserts is
mandated by Sec. 2.1.

Ties to: ``§2 / Alg-1`` (Speciation agent + Evolution agent + diversity-
indicator rewrite); ``§1 / openai`` (the chat-completions client that runs
these prompts).
"""

from __future__ import annotations

import json
from typing import Any

from ..schemas import ApiDef


# ---------------------------------------------------------------------------
# Step S1 -- Speciation prompt
# ---------------------------------------------------------------------------


def build_speciation_prompt(doc: str) -> str:
    """Build the speciation agent prompt for one raw document.

    Role: an API-domain extractor. Task: read ``doc`` and return JSON
    ``{"domain": <str>, "functionalities": [<str>, ...]}`` covering all
    possible API functionalities / use cases the document mentions.

    [INFERRED from §2.1, line 54 -- "we prompt an agent powered by a frontier
    LLM to extract an API domain along with all possible API functionalities
    or use cases from each document"]

    The document genres the paper names (Sec. 2.1 line 54 -- "technical
    manuals, API documentation, product specifications, user guides, and
    tutorials") are all admissible inputs; this builder is agnostic to genre.
    """
    return (
        "You are an API domain extractor. Read the source document and identify "
        "the single API domain it concerns, then enumerate every distinct API "
        "functionality or use case the document mentions or implies.\n\n"
        "Definitions:\n"
        "- A \"domain\" is one short noun phrase naming a broad application or "
        "industry area (e.g. \"Entertainment\", \"Finance\", \"Weather\", "
        "\"Email\", \"E-commerce\"). Choose exactly one domain that best fits "
        "the document.\n"
        "- A \"functionality\" is one short imperative or verb-phrase naming a "
        "concrete capability an API in that domain could expose (e.g. \"get "
        "the weather forecast\", \"get the stock price\", \"send an email\", "
        "\"search movies by genre\"). Be exhaustive: list every distinct "
        "functionality you can infer from the document, not just the most "
        "obvious ones.\n\n"
        "Source document:\n"
        "----------------\n"
        f"{doc}\n"
        "----------------\n\n"
        "Respond with ONLY a single JSON object on one line, no prose, no "
        "markdown fences, in exactly this shape:\n"
        '{"domain": "<domain noun phrase>", "functionalities": '
        "[\"<functionality 1>\", \"<functionality 2>\", ...]}\n"
    )


def build_speciation_expansion_prompt(domain_name: str, parent_path: list[str]) -> str:
    """Build the recursive speciation expansion prompt for one tree node.

    Used by Step S1.1.3 to generate child functionalities of an existing node
    ("Children nodes of the context tree are recursively generated at each
    step", Sec. 2.1 line 54). ``parent_path`` is the chain of node names from
    the domain down to the node being expanded; ``domain_name`` is the domain
    at the top of that chain.

    [INFERRED from §2.1, line 54 -- "Children nodes of the context tree are "
    "recursively generated at each step, with each node denoting a possible "
    "API functionality"]

    Returns ``{"functionalities": [<str>, ...]}`` -- the newly-proposed child
    functionalities of the node (the speciation driver adds the ones that are
    not already present and stops when no new distinct functionality appears).
    """
    chain = " > ".join([domain_name, *parent_path])
    return (
        "You are expanding a node of a hierarchical API context tree. Given the "
        "node's path, propose concrete SUB-functionalities of it -- more "
        "specific capabilities that fall under this node. Each sub-functionality "
        "is one short verb-phrase (e.g. \"get the weather forecast\", \"get the "
        "stock price\", \"send an email\").\n\n"
        "Rules:\n"
        "- Each proposed sub-functionality must be MORE specific than the node "
        "being expanded (a strict refinement, not a synonym).\n"
        "- Do not repeat the node's own name as a sub-functionality.\n"
        "- If the node already represents a single concrete operation with no "
        "meaningful sub-steps, return an empty list.\n"
        "- Propose at most 8 distinct sub-functionalities.\n\n"
        f"Tree path (domain > ... > node): {chain}\n\n"
        "Respond with ONLY a single JSON object on one line, no prose, no "
        "markdown fences, in exactly this shape:\n"
        '{"functionalities": ["<sub-functionality 1>", '
        '"<sub-functionality 2>", ...]}\n'
    )


# ---------------------------------------------------------------------------
# Step S3 -- Evolution prompt
# ---------------------------------------------------------------------------


def build_evolution_prompt(
    functionalities: list[str],
    diversity_level: int,
    example: ApiDef,
) -> str:
    """Build the evolution agent prompt for one new API.

    Role: an API-definition synthesizer. Task: emit a JSON ``ApiDef``
    (``name`` / ``description`` / ``parameters`` as a JSON Schema / ``required``
    / ``returns``) that realizes the given functionalities at the requested
    ``diversity_level``, is clear and thorough, and is adapted to the given
    ``example``'s style. The parameter schema MUST permit nested types (arrays
    of arrays / arrays of objects), per Sec. 2.1 line 60.

    [INFERRED from §2.1, line 58 -- "An LLM is instructed to synthesize new "
    "APIs according to a sampled subtree of the API context tree and an API "
    "example. The generated definitions of new APIs are required to be clear "
    "and thorough"]

    ``diversity_level`` is the number of context-tree nodes this API covers
    (Sec. 2.1 line 56): ``1`` -> a single focused operation with a minimal
    parameter set; ``>1`` -> an API whose description and parameters span all
    ``diversity_level`` functionalities.
    """
    funcs_block = (
        "\n".join(f"- {f}" for f in functionalities)
        if functionalities
        else "- (no specific functionality extracted; invent one focused "
        "operation consistent with the sampled domain)"
    )
    example_json = json.dumps(
        {
            "name": example.name,
            "description": example.description,
            "parameters": example.parameters,
            "required": example.required,
            "returns": example.returns,
        },
        ensure_ascii=False,
        indent=2,
    )
    breadth_note = (
        f"This API must span all {diversity_level} functionalities above "
        "(broad, multi-purpose API)."
        if diversity_level > 1
        else "This API should target the single functionality above (focused, "
        "single-purpose API)."
    )
    return (
        "You are an API-definition synthesizer. Synthesize ONE new, "
        "self-consistent API definition that realizes the functionalities "
        "listed below at the requested diversity level. The definition must be "
        "clear and thorough enough that a tool-augmented LLM could call it "
        "correctly from the description alone.\n\n"
        f"Sampled functionalities (diversity_level = {diversity_level}):\n"
        f"{funcs_block}\n\n"
        f"{breadth_note}\n\n"
        "Hard requirements on the parameter schema:\n"
        "- ``parameters`` MUST be a valid JSON Schema (Draft-7) of type "
        "\"object\" with a \"properties\" map.\n"
        "- Where appropriate, include at least one parameter whose type is an "
        "\"array\" whose \"items\" are themselves an \"array\" or an "
        "\"object\", so the pool exercises the nested types "
        "(lists of lists / lists of dictionaries) the paper targets.\n"
        "- Every name in ``required`` MUST appear in ``properties``.\n"
        "- ``returns`` MUST be a valid JSON Schema describing the return "
        "value (use \"object\" or \"array\" with an \"items\" schema when the "
        "return is structured).\n"
        "- Field names use snake_case; the ``name`` is a short snake_case "
        "identifier unique to this API.\n\n"
        "Adapt the STYLE (level of detail, description phrasing, schema "
        "discipline) of this reference API example, but do NOT copy its "
        "domain or functionality:\n"
        f"{example_json}\n\n"
        "Respond with ONLY a single JSON object on one line, no prose, no "
        "markdown fences, in exactly this shape:\n"
        '{"name": "<api_name>", "description": "<one or two sentences>", '
        '"parameters": {<JSON Schema>}, "required": ["<param>", ...], '
        '"returns": {<JSON Schema>}}\n'
    )


# ---------------------------------------------------------------------------
# Step S1.5 -- Bootstrap prompt (first seed API, no prior example)
# ---------------------------------------------------------------------------


def build_bootstrap_prompt(
    functionalities: list[str],
    diversity_level: int,
) -> str:
    """Build the FIRST-API bootstrap prompt (no prior example).

    Role: an API-definition synthesizer. Used ONLY to seed the Evolution
    example buffer when no ``real_apis`` / ``seed_examples`` were supplied, so
    TSS can self-bootstrap from ``raw_docs`` alone (Sec. 2.1 line 27:
    "Instead of relying on public APIs ... Starting with pretraining data").
    The paper describes Evolution as sampling an example from an
    ALREADY-populated buffer (Sec. 2.1 line 58) but is silent on the buffer's
    first entry; a from-scratch synthesis from the speciation subtree is the
    faithful resolution of that gap (plan Alg-1 ``[UNRESOLVED]`` note).

    Identical contract to :func:`build_evolution_prompt` MINUS the "adapt to a
    reference example" block -- there is no reference example at bootstrap
    time. The diversity-indicator pass is also skipped for the seed (it begins
    in the Evolution loop, Sec. 2.1 line 58); the seed only needs to be a
    valid example to prime the buffer.

    [INFERRED from §2.1, lines 27 + 58 -- resolves the paper-silent first-
    example gap by synthesizing the seed API from the context tree alone]
    """
    funcs_block = (
        "\n".join(f"- {f}" for f in functionalities)
        if functionalities
        else "- (no specific functionality extracted; invent one focused "
        "operation consistent with the sampled domain)"
    )
    breadth_note = (
        f"This API must span all {diversity_level} functionalities above "
        "(broad, multi-purpose API)."
        if diversity_level > 1
        else "This API should target the single functionality above (focused, "
        "single-purpose API)."
    )
    return (
        "You are an API-definition synthesizer. Synthesize ONE new, "
        "self-consistent API definition that realizes the functionalities "
        "listed below at the requested diversity level. The definition must be "
        "clear and thorough enough that a tool-augmented LLM could call it "
        "correctly from the description alone.\n\n"
        f"Sampled functionalities (diversity_level = {diversity_level}):\n"
        f"{funcs_block}\n\n"
        f"{breadth_note}\n\n"
        "Hard requirements on the parameter schema:\n"
        "- ``parameters`` MUST be a valid JSON Schema (Draft-7) of type "
        "\"object\" with a \"properties\" map.\n"
        "- Where appropriate, include at least one parameter whose type is an "
        "\"array\" whose \"items\" are themselves an \"array\" or an "
        "\"object\", so the pool exercises the nested types "
        "(lists of lists / lists of dictionaries) the paper targets.\n"
        "- Every name in ``required`` MUST appear in ``properties``.\n"
        "- ``returns`` MUST be a valid JSON Schema describing the return "
        "value (use \"object\" or \"array\" with an \"items\" schema when the "
        "return is structured).\n"
        "- Field names use snake_case; the ``name`` is a short snake_case "
        "identifier unique to this API.\n\n"
        "Respond with ONLY a single JSON object on one line, no prose, no "
        "markdown fences, in exactly this shape:\n"
        '{"name": "<api_name>", "description": "<one or two sentences>", '
        '"parameters": {<JSON Schema>}, "required": ["<param>", ...], '
        '"returns": {<JSON Schema>}}\n'
    )


# ---------------------------------------------------------------------------
# Step S3.3 -- Diversity-indicator rewrite prompt
# ---------------------------------------------------------------------------


def build_indicator_prompt(api: ApiDef, indicators: list[str]) -> str:
    """Build the diversity-indicator rewrite prompt for one candidate API.

    Role: an API-definition rewriter. Task: apply the named diversity
    indicators coherently across ``description`` / ``parameters`` / ``required``
    / ``returns`` and return the rewritten JSON ``ApiDef``. Indicators are the
    five named in Sec. 2.1 line 58 -- adding functionalities / parameters,
    including additional constraints, mutating parameter type, and updating
    returned results.

    [INFERRED from §2.1, line 58 -- "We then apply a set of diversity "
    "indicators, e.g., adding new functionalities or parameters, including "
    "additional constraints, mutating parameter type, and updating returned "
    "results, to diversify the generated APIs"]

    Three of the five indicators ("adding new functionalities", "including
    additional constraints", "updating returned results") are semantic
    operations that cannot be realized by a programmatic JSON-dict mutation, so
    the LLM rewrite is the faithful default (plan Alg-1 Method hyperparameters,
    ``INDICATOR_APPLICATION = "llm"``).
    """
    api_json = json.dumps(
        {
            "name": api.name,
            "description": api.description,
            "parameters": api.parameters,
            "required": api.required,
            "returns": api.returns,
        },
        ensure_ascii=False,
        indent=2,
    )
    indicator_block = "\n".join(f"- {i}" for i in indicators)
    return (
        "You are an API-definition rewriter. Apply each of the diversity "
        "indicators listed below to the API definition, producing ONE coherent "
        "rewritten API definition in which every indicator is realized and the "
        "fields stay mutually consistent.\n\n"
        "Indicator set (the five the paper names -- apply each requested one):\n"
        "- add new functionality: broaden the API so its description and a new "
        "parameter / return field express one additional capability.\n"
        "- add new parameter: introduce a new parameter (in ``properties`` and, "
        "if load-bearing, ``required``) with a clear description and schema.\n"
        "- add new constraint: tighten an existing parameter schema with a new "
        "JSON-Schema constraint (``pattern``, ``minimum``, ``maxLength``, "
        "``enum``, ...).\n"
        "- mutate parameter type: change the JSON-Schema ``type`` of an "
        "existing parameter to a different admissible type and update its "
        "description accordingly (e.g. ``string`` -> ``enum``, "
        "``integer`` -> ``number``).\n"
        "- update returned result: revise the ``returns`` schema so the "
        "documented return shape or fields change.\n\n"
        f"Indicators to apply now:\n{indicator_block}\n\n"
        "Hard requirements on the rewritten definition:\n"
        "- Every requested indicator MUST be visibly realized in the output.\n"
        "- ``parameters`` and ``returns`` MUST remain valid JSON Schema "
        "(Draft-7); ``required`` MUST list only keys present in "
        "``properties``.\n"
        "- Keep the API's original domain and identifier style; only the "
        "indicators should drive the changes. You MAY rename the API if the "
        "indicator set makes the original name inaccurate.\n\n"
        f"Input API definition:\n{api_json}\n\n"
        "Respond with ONLY a single JSON object on one line, no prose, no "
        "markdown fences, in exactly this shape:\n"
        '{"name": "<api_name>", "description": "...", "parameters": '
        "{<JSON Schema>}, \"required\": [\"<param>\", ...], \"returns\": "
        "{<JSON Schema>}}\n"
    )


def parse_api_def_json(text: str) -> ApiDef | None:
    """Parse an ``ApiDef``-shaped JSON object out of an LLM response.

    The speciation / evolution / indicator agents are instructed to respond
    with a single JSON object on one line and no markdown fences; in practice
    models occasionally wrap the JSON in ```` ```json ... ``` ```` fences or
    surround it with prose. This helper strips a single fenced block if
    present, finds the outermost JSON object braces, and parses it. Returns
    ``None`` when no parsable object is found, so callers can treat the
    generation as a failed attempt and retry.
    """
    candidate = _extract_json_object(text)
    if candidate is None:
        return None
    try:
        data: Any = json.loads(candidate)
    except (ValueError, TypeError):
        return None
    if not isinstance(data, dict):
        return None
    if not {"name", "description", "parameters", "required", "returns"} <= set(data):
        return None
    return ApiDef(
        name=str(data["name"]),
        description=str(data["description"]),
        parameters=dict(data.get("parameters") or {}),
        required=list(data.get("required") or []),
        returns=dict(data.get("returns") or {}),
    )


def parse_domain_functionalities(text: str) -> tuple[str | None, list[str]]:
    """Parse a ``{"domain", "functionalities"}`` JSON object out of a response.

    Returns ``(None, [])`` when no parsable object is found. Used by Step S1's
    speciation agent and the recursive expansion agent (the expansion agent
    returns only ``functionalities`` -- the ``domain`` key is absent and
    ``domain`` comes back as ``None``).
    """
    candidate = _extract_json_object(text)
    if candidate is None:
        return None, []
    try:
        data: Any = json.loads(candidate)
    except (ValueError, TypeError):
        return None, []
    if not isinstance(data, dict):
        return None, []
    domain = data.get("domain")
    funcs_raw = data.get("functionalities") or []
    funcs = [str(f) for f in funcs_raw] if isinstance(funcs_raw, list) else []
    domain_str = str(domain) if isinstance(domain, str) and domain else None
    return domain_str, funcs


def _extract_json_object(text: str) -> str | None:
    """Return the substring of ``text`` spanning the outermost ``{...}`` block.

    Handles the common LLM wrappings: a leading ```` ```json ```` fence, stray
    prose before/after the object, and nested braces. Returns ``None`` when no
    balanced ``{...}`` block is present.
    """
    if not text:
        return None
    # Strip a single markdown code fence if present.
    fenced = text
    if "```" in fenced:
        lines = fenced.splitlines()
        kept: list[str] = []
        in_fence = False
        for line in lines:
            stripped = line.strip()
            if stripped.startswith("```"):
                if in_fence:
                    # closing fence -> drop it and exit
                    in_fence = False
                    continue
                # opening fence -> drop it (and any language tag) and enter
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
