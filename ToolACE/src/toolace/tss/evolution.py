"""TSS Step S3 -- Evolution: synthesize one new API from a subtree + an example.

Realizes the **Evolution** step of Alg-1 (paper.md Sec. 2.1 line 58):
"An LLM is instructed to synthesize new APIs according to a sampled subtree of
the API context tree and an API example. The generated definitions of new APIs
are required to be clear and thorough. We then apply a set of diversity
indicators, e.g., adding new functionalities or parameters, including
additional constraints, mutating parameter type, and updating returned
results, to diversify the generated APIs. We maintain an API example buffer
containing various API examples. Iteratively, we sample an example from the
buffer, adapt it to the current subtree of functionalities, and generate the
next generation of the APIs".

Pipeline of one :func:`evolve_one_api` call (plan Alg-1 Step S3):

1. Sample one ``example`` uniformly from ``example_buffer`` (Sec. 2.1 line 58).
2. Build the evolution prompt and ask the agent (the OpenAI-compatible client,
   default model ``deepseek-v4-flash`` per addendum D1 line 26) for a
   candidate ``ApiDef``.
3. Programmatically SELECT >= 1 diversity indicator (uniform random choice
   over the five named in Sec. 2.1 line 58 -- see ``DIVERSITY_INDICATORS``).
4. APPLY the selected indicators via a SECOND LLM rewrite pass
   (:func:`apply_diversity_indicators`, ``INDICATOR_APPLICATION = "llm"``) so
   the semantic indicators (add functionality / add constraint / update
   returns) are realized coherently.
5. Validate the result with ``jsonschema.Draft7Validator.check_schema`` (paper
   Sec. B line 296, "the API definition complies with JSON Schema
   specifications") and confirm ``NECESSARY_API_FIELDS`` are present; retry up
   to ``EVOLUTION_MAX_RETRIES`` times, else return ``None`` (Step S3.4: "If
   all retries fail, discard the candidate and continue the S2 loop").

Ties to: ``§2 / Alg-1`` (Evolution step + diversity-indicator rewrite);
``§1 / openai`` (the generation client that runs the evolution and indicator
agents); ``§1 / jsonschema`` (``Draft7Validator.check_schema`` /
``SchemaError`` per the context7-confirmed API).
"""

from __future__ import annotations

import random
from collections import deque

from jsonschema import Draft7Validator
from jsonschema.exceptions import SchemaError

from ..config import (
    DIVERSITY_INDICATORS,
    EVOLUTION_MAX_RETRIES,
    INDICATOR_APPLICATION,
    NECESSARY_API_FIELDS,
    TSS_TEMPERATURE,
)
from ..llm_client import LLMClient
from ..schemas import ApiDef
from .api_context_tree import Subtree
from .prompts import (
    build_bootstrap_prompt,
    build_evolution_prompt,
    build_indicator_prompt,
    parse_api_def_json,
)

# Sampling budgets for the evolution / indicator agents. Evolution emits a
# full ApiDef including a JSON-Schema ``parameters`` block, which can be long
# when nested types are requested (Sec. 2.1 line 60); the indicator rewrite
# produces a definition of similar size. Both budgets admit a thorough
# response.
# [INFERRED -- ApiDef generation budget, Sec. 2.1 line 58]
_EVOLUTION_MAX_TOKENS = 2048
_INDICATOR_MAX_TOKENS = 2048


def evolve_one_api(
    subtree: Subtree,
    example_buffer: deque[ApiDef],
    llm: LLMClient,
    temperature: float = TSS_TEMPERATURE,
    rng: random.Random | None = None,
) -> ApiDef | None:
    """Synthesize one new API for ``subtree`` (TSS Step S3).

    Returns a validated ``ApiDef`` whose ``diversity_level`` is recorded from
    the subtree (Sec. 2.1 line 56), or ``None`` when every retry fails the
    JSON-Schema / necessary-fields validation (Step S3.4 -- discard).
    """
    if rng is None:
        rng = random.Random()
    if not example_buffer:
        # No seed example -> cannot run the "adapt it to the current subtree
        # of functionalities" loop (Sec. 2.1 line 58). The caller seeds the
        # buffer before entering the loop; reaching here is a caller bug, not
        # a retry-able failure.
        return None

    functionalities = subtree.functionality_nodes()
    func_names = [n.name for n in functionalities]
    diversity_level = subtree.diversity_level
    example = rng.choice(list(example_buffer))
    evolution_prompt = build_evolution_prompt(func_names, diversity_level, example)

    for _attempt in range(EVOLUTION_MAX_RETRIES):
        results = llm.generate(
            evolution_prompt,
            temperature=temperature,
            max_tokens=_EVOLUTION_MAX_TOKENS,
            n=1,
        )
        text = results[0].text if results else ""
        candidate = parse_api_def_json(text)
        if candidate is None:
            continue
        # Step S3.3: programmatically SELECT >= 1 indicator and APPLY it.
        indicators = _select_indicators(rng)
        candidate = apply_diversity_indicators(
            candidate, indicators, llm, rng=rng, temperature=temperature
        )
        # Step S3.4: validate the (rewritten) candidate.
        candidate.diversity_level = diversity_level
        if _is_valid_api_def(candidate):
            return candidate
    return None


def bootstrap_one_api(
    subtree: Subtree,
    llm: LLMClient,
    temperature: float = TSS_TEMPERATURE,
    rng: random.Random | None = None,
) -> ApiDef | None:
    """Synthesize the FIRST seed API for ``subtree`` with no prior example.

    Used by Step S1.5 to self-bootstrap the Evolution example buffer so TSS can
    run from ``raw_docs`` alone, without ``real_apis`` / ``seed_examples``
    (Sec. 2.1 line 27: "Instead of relying on public APIs ... Starting with
    pretraining data"). The paper describes Evolution as sampling an example
    from an ALREADY-populated buffer (Sec. 2.1 line 58) but is silent on the
    buffer's first entry; this from-scratch synthesis -- same validation as
    :func:`evolve_one_api`, no diversity-indicator pass -- is the faithful
    resolution of that gap (plan Alg-1 ``[UNRESOLVED]`` note).

    Returns a validated ``ApiDef`` whose ``diversity_level`` is recorded from
    the subtree, or ``None`` when every retry fails validation (Step S3.4 --
    discard). Unlike :func:`evolve_one_api` this does NOT require a non-empty
    ``example_buffer``; it is the producer that makes that buffer non-empty.
    """
    if rng is None:
        rng = random.Random()
    functionalities = subtree.functionality_nodes()
    func_names = [n.name for n in functionalities]
    diversity_level = subtree.diversity_level
    bootstrap_prompt = build_bootstrap_prompt(func_names, diversity_level)

    for _attempt in range(EVOLUTION_MAX_RETRIES):
        results = llm.generate(
            bootstrap_prompt,
            temperature=temperature,
            max_tokens=_EVOLUTION_MAX_TOKENS,
            n=1,
        )
        text = results[0].text if results else ""
        candidate = parse_api_def_json(text)
        if candidate is None:
            continue
        # No diversity-indicator pass at bootstrap: the seed only needs to be a
        # valid example to prime the buffer; diversification begins in the
        # Evolution loop (Sec. 2.1 line 58).
        candidate.diversity_level = diversity_level
        if _is_valid_api_def(candidate):
            return candidate
    return None


def apply_diversity_indicators(
    api: ApiDef,
    indicators: list[str],
    llm: LLMClient,
    *,
    rng: random.Random | None = None,
    temperature: float = TSS_TEMPERATURE,
) -> ApiDef:
    """Apply ``indicators`` to ``api`` and return the rewritten ``ApiDef``.

    Default mode (``INDICATOR_APPLICATION = "llm"``): a SECOND LLM rewrite pass
    via :func:`build_indicator_prompt`, needed because three of the five
    indicators (add functionality / add constraint / update returns) are
    semantic operations that cannot be realized by mutating a JSON dict
    (plan Alg-1 Method hyperparameters, ``[INFERRED, §2.1 line 58]``). The
    ``"programmatic"`` mode is retained as a configurable fallback that
    realizes the two purely-structural indicators (add parameter / mutate
    parameter type) deterministically.
    """
    if rng is None:
        rng = random.Random()
    if not indicators:
        return api
    if INDICATOR_APPLICATION == "programmatic":
        return _apply_indicators_programmatic(api, indicators, rng)
    return _apply_indicators_llm(api, indicators, llm, temperature)


# ---------------------------------------------------------------------------
# Indicator selection (Sec. 2.1 line 58)
# ---------------------------------------------------------------------------


def _select_indicators(rng: random.Random) -> list[str]:
    """Uniformly sample a non-empty subset of the diversity-indicator set.

    The paper names the indicator set as the diversification mechanism ("e.g.,
    adding new functionalities or parameters, including additional constraints,
    mutating parameter type, and updating returned results", Sec. 2.1 line 58)
    but not the selector; uniform random choice of >= 1 indicator per evolved
    API is the faithful default (plan Alg-1 Method hyperparameters,
    ``[INFERRED, §2.1 line 58]``). At least one indicator is always selected
    so every evolved API is diversified.
    """
    pool = list(DIVERSITY_INDICATORS)
    k = rng.randint(1, len(pool))
    return rng.sample(pool, k)


# ---------------------------------------------------------------------------
# Indicator application -- LLM rewrite (default) and programmatic (fallback)
# ---------------------------------------------------------------------------


def _apply_indicators_llm(
    api: ApiDef,
    indicators: list[str],
    llm: LLMClient,
    temperature: float,
) -> ApiDef:
    """Run the indicator-rewrite agent and fall back to ``api`` on parse failure.

    The LLM is the faithful default for the three semantic indicators; if the
    agent's response does not parse to a complete ``ApiDef``, the original
    candidate is retained so the downstream JSON-Schema validation step still
    runs (Step S3.4) rather than silently dropping the attempt.
    """
    prompt = build_indicator_prompt(api, indicators)
    results = llm.generate(
        prompt,
        temperature=temperature,
        max_tokens=_INDICATOR_MAX_TOKENS,
        n=1,
    )
    text = results[0].text if results else ""
    rewritten = parse_api_def_json(text)
    if rewritten is None:
        return api
    return rewritten


def _apply_indicators_programmatic(
    api: ApiDef,
    indicators: list[str],
    rng: random.Random,
) -> ApiDef:
    """Deterministically apply the two purely-structural indicators.

    Realizes the ``"programmatic"`` fallback for the two indicators that ARE
    expressible as JSON-dict edits -- ``add new parameter`` and ``mutate
    parameter type`` (plan Alg-1 Method hyperparameters, ``INDICATOR_APPLICATION``
    note). The three semantic indicators (add functionality / add constraint /
    update returns) are no-ops in this mode -- their faithful realization
    requires the LLM rewrite, so a programmatic-mode user accepts that only the
    structural indicators fire.
    """
    params = dict(api.parameters)
    properties = dict(params.get("properties") or {})
    required = list(api.required)

    if "add new parameter" in indicators and properties:
        new_name = f"extra_param_{rng.randint(1000, 9999)}"
        properties[new_name] = {
            "type": "string",
            "description": "Additional parameter introduced by the "
            "diversity-indicator pass.",
        }
        # Leave the new parameter OPTIONAL (not in ``required``) so the schema
        # stays permissive; the indicator's effect is the new field itself.

    if "mutate parameter type" in indicators and properties:
        # Pick the first parameter whose type can be widened without breaking
        # the schema (string -> enum, integer -> number).
        target_name = next(
            (
                name
                for name, schema in properties.items()
                if isinstance(schema, dict) and schema.get("type") in {"string", "integer"}
            ),
            None,
        )
        if target_name is not None:
            schema = dict(properties[target_name])
            if schema.get("type") == "string":
                schema["type"] = "string"
                schema["enum"] = ["option_a", "option_b", "option_c"]
            elif schema.get("type") == "integer":
                schema["type"] = "number"
            properties[target_name] = schema

    params["properties"] = properties
    return ApiDef(
        name=api.name,
        description=api.description,
        parameters=params,
        required=required,
        returns=api.returns,
        diversity_level=api.diversity_level,
    )


# ---------------------------------------------------------------------------
# Validation -- Step S3.4 (Sec. B line 296)
# ---------------------------------------------------------------------------


def _is_valid_api_def(api: ApiDef) -> bool:
    """Whether ``api`` passes the Step S3.4 admission checks.

    Two checks (paper Sec. B line 296):
    1. The API definition "contains all necessary fields" -- the
       ``NECESSARY_API_FIELDS`` set must be present (the ``ApiDef`` dataclass
       guarantees ``name`` / ``description`` / ``parameters`` / ``required`` /
       ``returns`` are non-``None``; this check additionally rejects empty
       ``name`` / ``description``).
    2. The API definition "complies with JSON Schema specifications" --
       :meth:`Draft7Validator.check_schema` over ``parameters`` and
       ``returns`` raises :class:`SchemaError` on a non-conforming schema
       (context7-confirmed jsonschema API).
    """
    if not api.name or not api.description:
        return False
    # ``NECESSARY_API_FIELDS`` membership: every required field key must be a
    # non-empty attribute on the ApiDef. The dataclass shape makes this a
    # tautology at the type level, but asserting it here keeps the rule
    # auditable against Sec. B line 296 ("contains all necessary fields").
    for field_name in NECESSARY_API_FIELDS:
        value = getattr(api, field_name, None)
        if value is None:
            return False
        if field_name in {"parameters", "returns"} and not isinstance(value, dict):
            return False
        if field_name == "required" and not isinstance(value, list):
            return False
    if not isinstance(api.parameters, dict) or not isinstance(api.returns, dict):
        return False
    try:
        Draft7Validator.check_schema(api.parameters)
        Draft7Validator.check_schema(api.returns)
    except SchemaError:
        return False
    # ``required`` entries must be declared in ``parameters.properties``.
    properties = api.parameters.get("properties")
    if isinstance(properties, dict):
        declared = set(properties.keys())
        if any(req not in declared for req in api.required):
            return False
    elif api.required:
        # ``required`` is non-empty but ``properties`` is missing/invalid.
        return False
    return True
