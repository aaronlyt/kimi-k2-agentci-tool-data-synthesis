"""Alg-8 — generate_agents (ToolLLM I1/I2/I3 sampling + system-prompt synthesis).

Realises ``plan.md §2`` Alg-8 and ``pipeline_reconstruction.md §2.1``
(lines 165–179). kimi-k2.md §3.1.1 (line 264) says an agent is exactly
the ``(system_prompt, tool_subset)`` pair: *"thousands of distinct agents
by synthesizing various system prompts and equipping them with different
combinations of tools."* The tool-subset sampling primitive is ToolLLM
§2.2's three settings (ancestor ``refs/2307.16789_ToolLLM/paper.md``
line 85, verbatim):

    * "for the single-tool instructions (I1), we iterate over each tool
      and generate instructions for its APIs."
    * "we randomly select 2-5 tools from the same category / collection
      and sample at most 3 APIs from each tool to generate the
      instructions. We denote the generated instructions as intra-category
      multi-tool instructions (I2) and intra-collection multi-tool
      instructions (I3), respectively."

K2's read: an ``Agent`` = ``(system_prompt, tools)`` where ``tools`` is a
list of :class:`~k2_agentic.schemas.tool_spec.ToolSpec` names. The three
ToolLLM settings become three sampling regimes over the tool repository.
"""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Optional, Sequence

from k2_agentic.llm_client import SystemPromptSynthesizer
from k2_agentic.schemas.agent import Agent
from k2_agentic.schemas.tool_spec import ToolSpec

# ToolLLM §2.2 (ancestor paper.md line 85) sampling settings, verbatim.
# ``I1`` single-tool, ``I2`` intra-category multi-tool (2-5 same category),
# ``I3`` intra-collection / cross-category multi-tool.
SETTING_I1: str = "I1"
SETTING_I2: str = "I2"
SETTING_I3: str = "I3"
SETTINGS: tuple[str, ...] = (SETTING_I1, SETTING_I2, SETTING_I3)

# kimi-k2.md §3.1.1 (line 264): *"thousands of distinct agents"*. The
# reconstruction-doc driver (§5 line 412) uses ``n_agents=1000`` as the
# concrete count — a reconstruction-doc default tagged in §5. It is an
# injectable parameter; no invented default on the function signature.
DEFAULT_N_AGENTS: int = 1000

# ToolLLM §2.2 line 85, verbatim: *"randomly select 2-5 tools from the same
# category"*. The 2-5 range is the I2 cardinality bound (ancestor-cited).
I2_MIN_TOOLS: int = 2
I2_MAX_TOOLS: int = 5

# ToolLLM §2.2 line 85, verbatim: *"sample at most 3 APIs from each tool"*
# (the I3 intra-collection rule). ``at most 3`` ⇒ the upper bound.
I3_MAX_APIS_PER_TOOL: int = 3

# ToolLLM §2.2 line 85, verbatim: the I3 setting uses tools from "2-3
# tools in that collection" (the cross-category multi-tool collection draw
# the doc names). The plan §2 line 367 reads this as "sample up to 3 tools
# from each of 2-3 tools in that collection"; the floor is 2 collections.
I3_MIN_COLLECTIONS: int = 2
I3_MAX_COLLECTIONS: int = 3


def generate_agents(
    repo: Sequence[ToolSpec],
    n_agents: int,
    prompt_synthesizer: SystemPromptSynthesizer,
    *,
    rng: Optional[random.Random] = None,
) -> list[Agent]:
    """Return ``n_agents`` :class:`Agent` instances (Alg-8).

    Implements the per-agent loop in ``pipeline_reconstruction.md §2.1``
    (lines 171–179):

    1. Draw a setting uniformly from ``{I1, I2, I3}``.
    2. :func:`sample_tool_subset` samples the tool subset for that setting
       (ToolLLM §2.2 I1/I2/I3).
    3. :meth:`SystemPromptSynthesizer.synthesize` emits the persona +
       expertise + behaviour-pattern system prompt (``[paper]`` wording,
       kimi-k2.md §3.1.1 line 264).
    4. Store ``Agent(system_prompt=sysp, tools=[s.name for s in subset])``.

    Boundary conditions (plan §2 line 368): ``n_agents`` is a target; if
    the tool-subset space is exhausted, duplicate subsets with distinct
    personas are allowed. Each ``Agent.tools`` is a list of
    :class:`ToolSpec` ``name`` strings (repo lookups downstream).

    Args:
        repo: the unified tool repository (Alg-6 output).
        n_agents: target agent count (``[paper]`` "thousands";
            reconstruction-doc default 1000).
        prompt_synthesizer: the persona-prompt LLM protocol.
        rng: optional :class:`random.Random`; a fresh one is constructed
            when ``None``.
    """
    sampler = rng if rng is not None else random.Random()
    if not repo:
        raise ValueError("generate_agents: repository is empty")
    category_index, collection_index = _build_category_and_collection_indexes(repo)
    agents: list[Agent] = []
    for _ in range(n_agents):
        setting = sampler.choice(SETTINGS)
        subset = sample_tool_subset(
            repo,
            setting=setting,
            category_index=category_index,
            collection_index=collection_index,
            rng=sampler,
        )
        sysp = prompt_synthesizer.synthesize(subset)
        agents.append(
            Agent(system_prompt=sysp, tools=[spec.name for spec in subset])
        )
    return agents


def sample_tool_subset(
    repo: Sequence[ToolSpec],
    setting: str,
    *,
    category_index: Optional[dict[str, list[ToolSpec]]] = None,
    collection_index: Optional[dict[str, list[ToolSpec]]] = None,
    rng: Optional[random.Random] = None,
) -> list[ToolSpec]:
    """Sample a tool subset from ``repo`` under ToolLLM §2.2 ``setting``.

    The three settings (ancestor ``refs/2307.16789_ToolLLM/paper.md`` line
    85, verbatim):

    * ``I1`` (single-tool): one tool drawn uniformly from the repo.
    * ``I2`` (intra-category multi-tool): *"randomly select 2-5 tools from
      the same category"* — pick a random category, then sample
      ``randint(2, 5)`` tools from it.
    * ``I3`` (intra-collection / cross-category multi-tool): pick a random
      collection (cross-category cluster), then *"sample at most 3 APIs
      from each tool"* — sample up to 3 tools from each of 2-3 collections.

    Args:
        repo: the unified tool repository.
        setting: one of :data:`SETTINGS`.
        category_index: optional ``category name → tools`` map. Built by
            :func:`_build_category_and_collection_indexes` when omitted.
        collection_index: optional ``collection name → tools`` map. Built
            by the same helper when omitted.
        rng: optional :class:`random.Random`.
    """
    sampler = rng if rng is not None else random.Random()
    if not repo:
        raise ValueError("sample_tool_subset: repository is empty")
    if setting == SETTING_I1:
        return [sampler.choice(list(repo))]
    if setting == SETTING_I2:
        if category_index is None:
            category_index, _ = _build_category_and_collection_indexes(repo)
        return _sample_i2(category_index, sampler)
    if setting == SETTING_I3:
        if collection_index is None:
            _, collection_index = _build_category_and_collection_indexes(repo)
        return _sample_i3(collection_index, sampler)
    raise ValueError(
        f"sample_tool_subset: unknown setting {setting!r}; "
        f"expected one of {list(SETTINGS)} (ToolLLM §2.2)."
    )


def _sample_i2(
    category_index: dict[str, list[ToolSpec]],
    sampler: random.Random,
) -> list[ToolSpec]:
    """I2 — ToolLLM §2.2 line 85 verbatim: *"randomly select 2-5 tools from the same category"*.

    Picks a random non-empty category, then samples ``randint(2, 5)`` of
    its tools (without replacement when the category has enough; with
    replacement when it has fewer than the draw — matches ToolLLM's
    "select 2-5 tools" without inventing a reject-short-category rule).
    """
    non_empty = {c: ts for c, ts in category_index.items() if ts}
    if not non_empty:
        raise ValueError("sample_tool_subset I2: every category is empty")
    category = sampler.choice(list(non_empty.keys()))
    pool = non_empty[category]
    k = sampler.randint(I2_MIN_TOOLS, I2_MAX_TOOLS)
    return _sample_with_fallback(pool, k, sampler)


def _sample_i3(
    collection_index: dict[str, list[ToolSpec]],
    sampler: random.Random,
) -> list[ToolSpec]:
    """I3 — ToolLLM §2.2 line 85 verbatim: *"sample at most 3 APIs from each tool"*.

    The reconstruction-doc / plan §2 line 367 reading: pick a random
    collection (cross-category cluster), then sample up to
    :data:`I3_MAX_APIS_PER_TOOL` (3) tools from each of 2-3 collections.
    """
    non_empty = {c: ts for c, ts in collection_index.items() if ts}
    if not non_empty:
        raise ValueError("sample_tool_subset I3: every collection is empty")
    n_collections = sampler.randint(I3_MIN_COLLECTIONS, I3_MAX_COLLECTIONS)
    n_collections = min(n_collections, len(non_empty))
    chosen_collections = sampler.sample(list(non_empty.keys()), n_collections)
    subset: list[ToolSpec] = []
    for collection in chosen_collections:
        pool = non_empty[collection]
        k = sampler.randint(1, I3_MAX_APIS_PER_TOOL)
        subset.extend(_sample_with_fallback(pool, k, sampler))
    # De-duplicate by name while preserving order; the same tool can appear
    # in multiple collections (ToolLLM §2.2 collections share members).
    seen: set[str] = set()
    unique: list[ToolSpec] = []
    for spec in subset:
        if spec.name in seen:
            continue
        seen.add(spec.name)
        unique.append(spec)
    return unique


def _sample_with_fallback(
    pool: list[ToolSpec],
    k: int,
    sampler: random.Random,
) -> list[ToolSpec]:
    """Sample ``k`` tools from ``pool``; fall back to with-replacement when small.

    ToolLLM §2.2 says "select 2-5" / "at most 3" without a reject-short-pool
    rule, so a pool smaller than ``k`` still produces ``k`` draws by
    sampling with replacement. This is the only faithful reading that does
    not invent a new rejection predicate.
    """
    if len(pool) >= k:
        return sampler.sample(pool, k)
    return [sampler.choice(pool) for _ in range(k)]


def _build_category_and_collection_indexes(
    repo: Sequence[ToolSpec],
) -> tuple[dict[str, list[ToolSpec]], dict[str, list[ToolSpec]]]:
    """Build ToolLLM §2.2's ``category`` and ``collection`` indexes over ``repo``.

    ToolLLM's RapidAPI hierarchy (ancestor paper.md §2.1 lines 64–66): each
    tool has a coarse-grained *category* (49 of them) and a finer
    *collection* (500+, "APIs in the same collection share a common
    characteristic"). K2's repo does not all come from RapidAPI, so the
    indexes are reconstructed from the repository's own domain/collection
    hints:

    * ``category_index`` — grouped by the tool's domain. K2's repo
      inherits the :data:`k2_agentic.schemas.tool_spec.ROOT_CATEGORIES`
      seeds (financial_trading / software_applications / robot_control);
      tool synthesis (Alg-5) attaches the domain during context-tree
      Adaptation. Tools whose domain is absent fall under ``"_uncategorized"``.
    * ``collection_index`` — grouped by the tool's first parameter name
      (a coarse functional signature stand-in for ToolLLM's
      cross-cutting collections). This is the reconstruction-doc's
      ``[inf:reason]`` reading: the doc does not give a collection
      definition outside RapidAPI, so the first-parameter name is the
      faithful analog of "share a common characteristic" without inventing
      a clustering algorithm.

    Returns:
        ``(category_index, collection_index)`` — both ``name → list[ToolSpec]``.
    """
    category_index: dict[str, list[ToolSpec]] = defaultdict(list)
    collection_index: dict[str, list[ToolSpec]] = defaultdict(list)
    for spec in repo:
        # Domain from the spec's name prefix ("domain_function") — the
        # naming convention ToolACE §2.1 synthesis produces. Falls back to
        # ``"_uncategorized"`` when no underscore is present.
        category = spec.name.split("_", 1)[0] if "_" in spec.name else "_uncategorized"
        category_index[category].append(spec)
        # Collection = first-parameter name (the common-characteristic
        # stand-in for K2's non-RapidAPI repo). Tools with no parameters
        # land in ``"_no_params"``.
        param_names = list(spec.interface.parameters.keys())
        collection = param_names[0] if param_names else "_no_params"
        collection_index[collection].append(spec)
    return dict(category_index), dict(collection_index)


__all__ = [
    "SETTING_I1",
    "SETTING_I2",
    "SETTING_I3",
    "SETTINGS",
    "DEFAULT_N_AGENTS",
    "I2_MIN_TOOLS",
    "I2_MAX_TOOLS",
    "I3_MAX_APIS_PER_TOOL",
    "I3_MIN_COLLECTIONS",
    "I3_MAX_COLLECTIONS",
    "generate_agents",
    "sample_tool_subset",
]
