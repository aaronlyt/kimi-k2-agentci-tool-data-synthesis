"""ToolACE API synthesis — the Normal-half API pool (§2 / Alg-9; ToolACE §2.1).

Realizes ACEBench §3.1.1 (paper.md lines 58-62) API-synthesis arm of Normal-data
construction, reproducing ToolACE (Liu et al., 2024b / arXiv:2409.00920, ICLR 2025)
§2.1's **TSS** pipeline — **T**ree-based evolutionary **S**ynthesis of **S**ynthetic
data, in three stages:

  - **Speciation** — :func:`build_context_tree` grows a hierarchical API context
    tree (root = API domain) in the TWO passes §2.1 describes:
    :func:`extract_domain_node` pulls a domain + all its functionalities out of
    each raw seed document, then recursive LLM expansion grows children beneath
    them (ToolACE Fig 9).
  - **Adaptation** — :func:`sample_subtree` draws a leaf-anchored
    :class:`SubtreeSample` (an ancestry path + a SET of functionalities), whose
    size is the per-API diversity knob (few nodes ⇒ simple API, many ⇒ rich); a
    coverage counter keeps different APIs on distinct functionalities.
  - **Evolution** — :func:`synthesize_api` produces one :class:`ApiDef` grounded
    in that sample + an exemplar; :func:`apply_diversity_indicators` then
    applies ToolACE's 4 mutation operators; :class:`ApiExampleBuffer` seeds the
    next iteration ("both real and synthesized APIs", ToolACE §2.1) while
    anchoring a fraction of draws to never-evicted real APIs.

The module has two layers:

  - The :class:`ApiDef` / :class:`ApiParam` JSON schema (based on ToolACE Figs
    13, 15, 16, with documented extensions — see the schema block below) and the
    :func:`_api_def_to_tool_def` type-bridge that turns a synthesized API into a
    DeepSeek tool-call definition (reusing the JSON-Schema shape
    ``src/sandbox/base.py`` emits, generalised for ToolACE's nested
    ``dict``/``array`` types and its ``results`` return-spec).
  - The TSS pipeline below the schema: :func:`extract_domain_node`,
    :func:`build_context_tree`, :func:`sample_subtree`, :func:`synthesize_api`,
    :func:`apply_diversity_indicators`, :class:`ApiExampleBuffer`,
    :func:`rule_check_api`, :func:`is_duplicate_api`, and
    :func:`synthesize_api_pool`.

The DeepSeek (OpenAI-compatible) client is injected on every async call; this
module never instantiates one (callers use :func:`src.llm.build_client`). All model
calls go through :func:`src.llm.chat_complete` — the package's single model spine.

``[UNRESOLVED]`` markers flag the parts ToolACE does not release (seed corpus,
recursion prompt, depth/branching bounds, synthesis temperatures, buffer size,
dedup), the same convention used throughout the repo.
"""

# NOTE: duplicate of ToolACE TSS; unification deferred — core ContextTree / the
# `toolsynth/methods/toolace` method provide the canonical implementation. This
# copy is ACEBench's own re-implementation of ToolACE §2.1, kept VERBATIM from
# ``2501.12851_ACEBench/src/data/api_synthesis.py`` (import lines only remapped
# to the framework's retired-``src.llm`` compatibility shim) so the ACEBench
# Normal arm keeps its historical behavior; cross-method rewiring happens later.

from __future__ import annotations

import asyncio
import json
import random
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterator, Sequence, TypedDict

from toolsynth.methods.acebench.llm_compat import DEFAULT_MODEL, chat_complete
from toolsynth.methods.acebench.prompts.api_synthesis import (
    DIVERSITY_OPERATOR_TEMPLATES,
    render_api_synthesis_prompt,
    render_diversity_prompt,
    render_doc_extraction_prompt,
    render_tree_expansion_prompt,
)

# ----------------------------------------------------------------------------
# ToolACE ApiDef schema — based on Figs 13, 15, 16, with documented extensions
# (``bool`` and ``enum`` are not in ToolACE's five-type vocabulary; ``results``
#  is sourced from ToolFlow Fig 2, not ToolACE — see :class:`ApiDef`).
# (Fig 14 is the API-Bank benchmark example and uses a DIFFERENT schema —
#  ``input_parameters`` / ``type:"str"`` / no ``dict`` wrapper — so it is excluded)
# ----------------------------------------------------------------------------
class ApiParam(TypedDict, total=False):
    """One parameter of a ToolACE API (Figs 13, 15, 16).

    ToolACE's type vocabulary is ``integer`` / ``float`` / ``string`` / ``array``
    / ``dict`` (NOT JSON-Schema's ``number`` / ``object`` / ``boolean``); the
    bridge :func:`_api_def_to_tool_def` maps them. ``bool`` is added here as a
    small extension so the ACEBench Atom-bool subcategory (§A.1 line 300) can be
    represented faithfully (ToolACE's five-type vocabulary has no boolean).

      - ``type`` — one of ``integer`` / ``float`` / ``string`` / ``array`` /
        ``dict`` / ``bool``.
      - ``description`` — the param's purpose; ToolACE embeds defaults and
        constraints inline in this text (Fig 15), so there is no separate
        ``default`` field.
      - ``items`` — present only when ``type == "array"``; an :class:`ApiParam`
        describing each element, e.g. ``{"type": "float"}``.
      - ``properties`` / ``required`` — present only when ``type == "dict"``;
        ``properties`` maps each nested field name to an :class:`ApiParam`, and
        ``required`` lists the mandatory nested field names.
      - ``pattern`` — optional regex constraint on a ``string`` (drives the
        Special-Error ``pattern`` taxonomy, Figures 11/19).
      - ``enum`` — optional closed value set. [UNRESOLVED — not present in
        ToolACE Figs 13/15/16] — ``enum`` is an extension (alongside ``bool``)
        introduced to support the ACEBench Atom-enum subcategory (§A.1 line
        300); it carries through to JSON-Schema verbatim via
        :func:`_convert_param`.
    """

    type: str
    description: str
    items: dict[str, Any]
    properties: dict[str, dict[str, Any]]
    required: list[str]
    pattern: str
    enum: list[Any]


class _ApiDefRequired(TypedDict):
    """Required fields of :class:`ApiDef` (the optional ``results`` lives on the
    subclass so the TypedDict can express "name/description/parameters required,
    results optional")."""

    name: str
    description: str
    parameters: dict[str, Any]


class ApiDef(_ApiDefRequired, total=False):
    """A ToolACE API definition (Figs 13, 15, 16).

      - ``name`` — dotted namespace allowed, e.g. ``"music.streaming.play"``.
      - ``description`` — the API's purpose; defaults/constraints inline.
      - ``parameters`` — ``{"type": "dict", "properties": {<param>: ApiParam},
        "required": [<param>, ...]}``. The outer ``"type": "dict"`` is ToolACE's
        convention (standard JSON-Schema would say ``"object"``); the bridge
        unwraps it.
      - ``results`` — OPTIONAL output schema. [UNRESOLVED — sourced from
        ToolFlow Fig 2, not ToolACE] — ToolACE Figs 13/15/16 define ONLY
        ``name``/``description``/``parameters`` and have NO top-level
        ``results`` field ("returned results" appears in ToolACE solely as the
        NAME of diversity operator #4, §2.1, not as a schema field). The
        ``results`` block is sourced from ToolFlow (Wang et al., 2024d) Fig 2,
        whose tool JSON declares both ``parameters`` and a ``results``
        return-spec; the ToolAgent (Table 18) reads it to simulate
        schema-consistent returns. It is therefore genuinely NEEDED for the
        Normal dialogue pipeline, just mis-attributed if credited to ToolACE.
        Stored in Fig-2 JSON-Schema form (``{"type": "object", "properties":
        {...}}``).
    """

    results: dict[str, Any]


# ----------------------------------------------------------------------------
# Type bridge — ToolACE ApiDef  ->  DeepSeek tool-call definition
# ----------------------------------------------------------------------------
#: ToolACE type-name -> JSON-Schema type-name. ``dict``→``object`` and
#: ``float``→``number`` are the two non-identity mappings; ``integer`` /
#: ``string`` / ``array`` / ``boolean`` pass through. ``bool`` is our Atom-bool
#: extension (see :class:`ApiParam`).
_TOOLACE_TO_JSON_TYPE: dict[str, str] = {
    "integer": "integer",
    "float": "number",
    "string": "string",
    "array": "array",
    "dict": "object",
    "bool": "boolean",
    "boolean": "boolean",
    "object": "object",
    "number": "number",
}


def _convert_param(param: dict[str, Any]) -> dict[str, Any]:
    """Recursively convert one ToolACE :class:`ApiParam` to a JSON-Schema fragment.

    Handles the two structural cases the flat
    :func:`src.sandbox.base._schema_to_json_schema` does NOT (it never recurses):
      - ``type == "dict"`` → JSON-Schema ``object`` with recursively-converted
        ``properties`` + ``required``;
      - ``type == "array"`` → JSON-Schema ``array`` with recursively-converted
        ``items``.
    and the type renames (``dict``→``object``, ``float``→``number``). Scalar
    constraints (``description`` / ``pattern`` / ``enum``) pass through verbatim.
    """
    spec: dict[str, Any] = param or {}
    out: dict[str, Any] = {}
    type_name = spec.get("type")
    if type_name == "dict":
        out["type"] = "object"
        nested_props = spec.get("properties") or {}
        if nested_props:
            out["properties"] = {
                name: _convert_param(nested) for name, nested in nested_props.items()
            }
        if spec.get("required"):
            out["required"] = list(spec["required"])
    elif type_name == "array":
        out["type"] = "array"
        items = spec.get("items")
        if isinstance(items, dict) and items:
            # ``items`` is itself an ApiParam (e.g. {"type": "float"}); recurse so
            # arrays of dicts / arrays of arrays convert too.
            out["items"] = _convert_param(items)
    elif type_name is not None:
        mapped = _TOOLACE_TO_JSON_TYPE.get(type_name, type_name)
        out["type"] = mapped
    # Scalar constraints carry through regardless of type.
    if spec.get("description"):
        out["description"] = spec["description"]
    if spec.get("pattern"):
        out["pattern"] = spec["pattern"]
    if spec.get("enum"):
        out["enum"] = list(spec["enum"])
    return out


def _api_def_to_tool_def(api: ApiDef) -> dict[str, Any]:
    """Turn a synthesized :class:`ApiDef` into a DeepSeek tool-call definition.

    Emits the ``{"type": "function", "function": {"name", "description",
    "parameters": {...}}}`` shape DeepSeek's ``tools`` parameter expects
    (https://api-docs.deepseek.com/zh-cn/guides/tool_calls), identical in spirit to
    :meth:`src.sandbox.base.Sandbox.tool_definitions` but built from the ToolACE
    schema (nested ``dict``/``array`` unwrapped, ``float``→``number``,
    ``dict``→``object``). When the API carries a ``results`` return-spec it is
    attached to the ``function`` block, matching ToolFlow's Fig 2 tool JSON (which
    declares both ``parameters`` and ``results``) so the ToolAgent can simulate
    schema-consistent returns.
    """
    params = api.get("parameters") or {}
    properties = params.get("properties") or {}
    json_properties: dict[str, Any] = {
        name: _convert_param(spec) for name, spec in properties.items()
    }
    parameters_schema: dict[str, Any] = {
        "type": "object",
        "properties": json_properties,
    }
    required = params.get("required")
    if required:
        parameters_schema["required"] = list(required)
    function: dict[str, Any] = {
        "name": api["name"],
        "description": api.get("description", "") or api["name"],
        "parameters": parameters_schema,
    }
    if api.get("results"):
        function["results"] = api["results"]
    return {"type": "function", "function": function}


# ============================================================================
# TSS pipeline — Speciation -> Adaptation -> Evolution (ToolACE §2.1)
# ============================================================================
# ACEBench's OWN top-level API taxonomy, VERBATIM from §3.1.3 line 88: "a
# comprehensive coverage of 8 major domains and 68 sub-domains ... including
# technology, finance, entertainment, society, health, culture, environment, and
# others". Seeding the context tree with these eight makes the synthesized pool
# reproduce the paper's Figure 2 domain distribution at the top level; the 68
# sub-domains are what the tree's recursive expansion (Speciation) grows beneath
# them, rather than being hard-coded here.
#
# [UNRESOLVED — ToolACE §2.1 / Fig 9] — ToolACE's own 390-domain seed corpus is
# unreleased. Using ACEBench's eight domains as the seed is the closer stand-in
# (it is the target taxonomy), and they are inserted as LITERAL level-1 nodes so
# the top-level taxonomy is actually the paper's rather than whatever the LLM
# free-associates. This is the corpus-FREE fallback: tree breadth is then bounded
# by the generator's own prior, so pass ``seed_docs`` (raw documents) to
# :func:`build_context_tree` for the grounded pass-1 path §2.1 describes.
DEFAULT_SEED_DOMAINS: tuple[str, ...] = (
    "technology", "finance", "entertainment", "society",
    "health", "culture", "environment", "others",
)

#: The pre-§3.1.3 seed list — finer-grained, application-shaped domains. Kept as
#: an injectable alternative (``seed_docs=FINE_GRAINED_SEED_DOMAINS``) because a
#: shallow tree over concrete app domains yields more directly callable APIs than
#: one over the eight abstract categories.
FINE_GRAINED_SEED_DOMAINS: tuple[str, ...] = (
    "travel and booking", "food and restaurant", "finance and banking",
    "weather and environment", "email and communication", "calendar and scheduling",
    "e-commerce and shopping", "media and streaming", "maps and navigation",
    "productivity and notes", "health and fitness", "smart home and IoT",
    "education and reference", "social and messaging", "files and cloud storage",
)

_VALID_PARAM_TYPES: frozenset[str] = frozenset({
    "integer", "float", "string", "array", "dict", "bool",
    "boolean", "object", "number",
})

# Lint for leftover placeholder tokens in an API description (mirrors the
# consistency dimension of src.data.quality).
_API_PLACEHOLDER_RE = re.compile(r"\bTODO\b|\bFIXME\b|\bxxx\b", re.IGNORECASE)


@dataclass(eq=False)
class TreeNode:
    """One node of the hierarchical API context tree (ToolACE Fig 9).

    ``kind`` descends ``domain`` -> ``subdomain`` -> ``functionality`` with depth.

    ``eq=False`` gives IDENTITY semantics. The generated structural ``__eq__``
    was a hazard: two same-label siblings (the LLM proposes those routinely)
    compared equal, so ``list.remove(node)`` could delete a *different* node and
    leave the intended one in place.
    """

    label: str
    kind: str
    gloss: str = ""
    children: list["TreeNode"] = field(default_factory=list)


def _normalize_label(label: str) -> str:
    """Fold a node/API label to a dedup key (case, punctuation, filler words)."""
    text = re.sub(r"[^a-z0-9]+", " ", str(label).lower()).strip()
    tokens = [t for t in text.split() if t not in _STOPWORDS]
    return " ".join(tokens or text.split())


#: Filler tokens dropped when folding labels/descriptions to dedup keys.
_STOPWORDS: frozenset[str] = frozenset({
    "a", "an", "the", "of", "for", "to", "and", "or", "api", "apis",
    "service", "services", "get", "retrieve", "fetch",
})


def _normalize_seed_domains(seed_domains: Any) -> list[str]:
    """Accept a domain-label list or a newline-delimited string of LABELS.

    This is the no-corpus fallback path only. Raw documents go to
    :func:`extract_domain_node` (Speciation pass 1) — do NOT route them here;
    splitting a document on newlines turns each *line* into a "domain".
    """
    if isinstance(seed_domains, str):
        return [line.strip() for line in seed_domains.splitlines() if line.strip()]
    return [str(item).strip() for item in seed_domains if str(item).strip()]


async def _gather_bounded(coros: Sequence[Any], limit: int) -> list[Any]:
    """``asyncio.gather`` under a concurrency cap (tree building fans out wide)."""
    semaphore = asyncio.Semaphore(max(1, limit))

    async def _run(coro: Any) -> Any:
        async with semaphore:
            return await coro

    return list(await asyncio.gather(*(_run(c) for c in coros)))


async def _llm_json(
    client: Any, prompt: str, *, model: str = DEFAULT_MODEL,
    temperature: float = 0.7,
) -> Any:
    """One DeepSeek call in JSON mode; return the parsed object or ``None``.

    Uses :func:`src.llm.chat_complete` with ``response_format=json_object`` (each
    prompt embeds the JSON schema, satisfying JSON-mode's "prompt must mention
    json" rule). A non-JSON / unparseable reply yields ``None`` so callers skip
    the bad generation without crashing.
    """
    completion = await chat_complete(
        client,
        [{"role": "user", "content": prompt}],
        model=model,
        response_format={"type": "json_object"},
        temperature=temperature,
    )
    try:
        return json.loads(completion.choices[0].message.content or "")
    except (ValueError, SyntaxError):
        return None


# --- Speciation -------------------------------------------------------------
#: Label of the context-tree root. It is a container, never a synthesis context:
#: :func:`sample_subtree` will not hand it to the generator on its own.
ROOT_LABEL: str = "API Domain"


async def extract_domain_node(
    document: str, client: Any, *, model: str = DEFAULT_MODEL,
    temperature: float = 0.7,
) -> TreeNode | None:
    """Speciation **pass 1**: one raw document -> a domain node with functionalities.

    Realises ToolACE §2.1 VERBATIM: "we prompt an agent powered by a frontier LLM
    to extract an API domain along with all possible API functionalities or use
    cases from **each document**". Returns ``None`` when the reply is unusable or
    the document is not API-related (the prompt's escape hatch).

    This pass is what grounds the tree in an external corpus. §2.1's whole
    argument for 390-domain coverage is that "the pretraining data for LLMs
    encompasses one of the most diverse sources of human corpus" — without it the
    tree's breadth is bounded by the generator LLM's own prior.
    """
    data = await _llm_json(
        client, render_doc_extraction_prompt(document), model=model,
        temperature=temperature)
    if not isinstance(data, dict):
        return None
    domain = data.get("domain")
    if not isinstance(domain, str) or not domain.strip():
        return None
    node = TreeNode(label=domain.strip(), kind="domain")
    seen: set[str] = set()
    for func in data.get("functionalities") or []:
        if not isinstance(func, dict):
            continue
        label = func.get("label")
        if not isinstance(label, str) or not label.strip():
            continue
        key = _normalize_label(label)
        if not key or key in seen:  # dedup WITHIN one document, not just across
            continue
        seen.add(key)
        node.children.append(TreeNode(
            label=label.strip(), kind="functionality",
            gloss=str(func.get("gloss", "")).strip(),
        ))
    return node


def _merge_domain_nodes(nodes: Sequence[TreeNode]) -> list[TreeNode]:
    """Merge per-document domain nodes by normalized label (dedup, §2.1).

    A 1,000-document corpus yields the same domain many times over; this merge is
    where a bounded domain count (ToolACE reports 390) actually comes from.
    Functionality children are deduped by normalized label too.
    """
    merged: dict[str, TreeNode] = {}
    for node in nodes:
        key = _normalize_label(node.label)
        if not key:
            continue
        target = merged.get(key)
        if target is None:
            merged[key] = node
            continue
        seen = {_normalize_label(c.label) for c in target.children}
        for child in node.children:
            child_key = _normalize_label(child.label)
            if child_key and child_key not in seen:
                seen.add(child_key)
                target.children.append(child)
    return list(merged.values())


async def build_context_tree(
    client: Any, *, seed_docs: Sequence[str] | None = None,
    seed_domains: Any = None, max_depth: int = 4, max_children: int = 8,
    model: str = DEFAULT_MODEL, concurrency: int = 8,
) -> TreeNode:
    """Grow the hierarchical API context tree (ToolACE §2.1, Speciation; Fig 9).

    TWO passes, matching §2.1:

      1. **Extraction** — one :func:`extract_domain_node` call per raw document in
         ``seed_docs``, merged by normalized label. This is the corpus-grounded
         path and the one the paper describes.
      2. **Recursive expansion** — :func:`render_tree_expansion_prompt` proposes
         children of each node, conditioned on THAT NODE'S ancestry and its
         existing siblings. A node whose LLM proposes no children terminates that
         branch; ``max_children`` is enforced in code, not merely requested.

    When ``seed_docs`` is omitted the tree falls back to ``seed_domains`` labels
    (default :data:`DEFAULT_SEED_DOMAINS`) inserted as literal level-1 nodes — a
    corpus-free stand-in whose breadth is bounded by the generator's prior, so
    prefer passing a real corpus.

    [UNRESOLVED — ToolACE §2.1 / Fig 9] — the seed corpus, both prompts, the
    depth/branching bounds, and the termination criterion are all unreleased. The
    defaults (``max_depth=4``, ``max_children=8``, terminate on empty proposal)
    are our substitutions.
    """
    root = TreeNode(
        label=ROOT_LABEL, kind="root",
        gloss="Root of the hierarchical API context tree (ToolACE Fig 9).",
    )

    docs = [d for d in (seed_docs or []) if str(d).strip()]
    if docs:  # pass 1 — corpus-grounded
        extracted = await _gather_bounded(
            [extract_domain_node(str(d), client, model=model) for d in docs],
            concurrency)
        root.children = _merge_domain_nodes([n for n in extracted if n is not None])
    else:  # fallback — labels become literal level-1 domain nodes
        labels = _normalize_seed_domains(
            seed_domains if seed_domains is not None else DEFAULT_SEED_DOMAINS)
        root.children = [TreeNode(label=lab, kind="domain") for lab in labels]

    # pass 2 — recursive expansion, breadth-first so siblings expand concurrently
    async def _expand(node: TreeNode, ancestry: list[TreeNode], depth: int) -> None:
        if depth >= max_depth:
            return
        # Anything refining a functionality is itself a functionality — kind must
        # not be a pure function of depth, since pass 1 already seeds
        # functionality nodes directly under a domain.
        child_kind = (
            "functionality"
            if depth + 1 >= max_depth or node.kind == "functionality"
            else "subdomain"
        )
        existing = {_normalize_label(c.label) for c in node.children}
        prompt = render_tree_expansion_prompt(
            _render_ancestry(ancestry + [node]), node.label, node.gloss,
            max_children,
            existing=", ".join(c.label for c in node.children) or "(none)",
        )
        data = await _llm_json(client, prompt, model=model)
        if isinstance(data, dict):
            added = 0
            for child in data.get("children") or []:
                if added >= max_children:  # enforce the bound, don't just ask
                    break
                if not isinstance(child, dict):
                    continue
                label = child.get("label")
                if not isinstance(label, str) or not label.strip():
                    continue
                key = _normalize_label(label)
                if not key or key in existing:  # dedup against siblings
                    continue
                existing.add(key)
                added += 1
                node.children.append(TreeNode(
                    label=label.strip(), kind=child_kind,
                    gloss=str(child.get("gloss", "")).strip(),
                ))
        await _gather_bounded(
            [_expand(c, ancestry + [node], depth + 1) for c in node.children],
            concurrency)

    await _gather_bounded(
        [_expand(child, [root], 1) for child in root.children], concurrency)
    return root


def _render_ancestry(nodes: Sequence[TreeNode]) -> str:
    """Render a root-to-node path for a prompt (root label included as context)."""
    return " > ".join(n.label for n in nodes) or ROOT_LABEL


def _iter_nodes_with_ancestry(
    root: TreeNode,
) -> Iterator[tuple[TreeNode, list[TreeNode]]]:
    """Yield ``(node, ancestry)`` for every node below ``root`` (ancestry excludes
    the node itself and starts at ``root``)."""
    stack: list[tuple[TreeNode, list[TreeNode]]] = [
        (child, [root]) for child in root.children]
    while stack:
        node, ancestry = stack.pop()
        yield node, ancestry
        for child in node.children:
            stack.append((child, ancestry + [node]))


# --- Adaptation -------------------------------------------------------------
@dataclass(eq=False)
class SubtreeSample:
    """One Adaptation draw: an ancestry PATH plus a SET of functionalities.

    Kept as two fields because they are different relations and the generator
    must not confuse them — ``ancestry`` is genuine containment (root -> ... ->
    parent), ``functionalities`` are siblings under that parent. Flattening both
    into one ``a > b > c`` string tells the model siblings are ancestors.
    """

    ancestry: list[TreeNode]
    functionalities: list[TreeNode]

    @property
    def nodes(self) -> list[TreeNode]:
        """Ancestry + functionalities, for callers that just want every node."""
        return [*self.ancestry, *self.functionalities]

    def ancestry_path(self) -> str:
        return _render_ancestry(self.ancestry)

    def functionality_lines(self) -> str:
        return "\n".join(
            f"- {n.label}" + (f" ({n.gloss})" if n.gloss else "")
            for n in self.functionalities
        ) or "- (none — infer a plausible capability from the path above)"


def sample_subtree(
    tree: TreeNode, rng: random.Random | None = None, *,
    min_nodes: int = 1, max_nodes: int = 4,
    coverage: Counter | None = None,
) -> SubtreeSample:
    """Draw a leaf-anchored subtree (ToolACE §2.1, Adaptation).

    ``min_nodes``/``max_nodes`` bound the number of FUNCTIONALITY nodes the API
    covers — the paper's explicit diversity knob: "some APIs may cover more nodes,
    thereby acquiring more domain-specific and detailed capabilities. Whereas some
    APIs may only include a single node from the context tree, focusing on an
    easy, straightforward purpose."

    Sampling is anchored at a LEAF and walks *up* for context, because in ToolACE
    the nodes ARE the functionalities ("get the weather forecast, get the stock
    price, send an email"). The prior root-outward BFS put the root in every draw,
    made 16% of draws root-only (a synthesis prompt of just "API Domain"), and
    reached a functionality node in only 21% of draws.

    ``coverage`` (a ``Counter`` of normalized labels, updated in place) biases
    selection toward under-used functionalities, which is how §2.1's "obtain
    unique functionalities ... so that different APIs possess distinct
    functionalities" is actually enforced rather than merely asserted.
    """
    rng = rng or random.Random()
    leaves = [(n, anc) for n, anc in _iter_nodes_with_ancestry(tree) if not n.children]
    if not leaves:  # tree never expanded — fall back to any non-root node
        leaves = list(_iter_nodes_with_ancestry(tree))
    if not leaves:
        raise ValueError(
            "context tree is empty — Speciation produced no nodes, so there is "
            "nothing to ground synthesis in (check seed_docs / the LLM client)")

    def _weight(node: TreeNode) -> float:
        return 1.0 / (1.0 + (coverage[_normalize_label(node.label)] if coverage else 0))

    anchor, ancestry = rng.choices(leaves, weights=[_weight(n) for n, _ in leaves])[0]
    target = rng.randint(max(1, min_nodes), max(1, max_nodes))
    picked = [anchor]

    if target > 1:
        # Prefer the anchor's own siblings, then nearer-cousin leaves: shared
        # ancestry depth descending.
        def _shared(anc: list[TreeNode]) -> int:
            depth = 0
            for a, b in zip(anc, ancestry):
                if a is not b:
                    break
                depth += 1
            return depth

        pool = sorted(
            ((n, anc) for n, anc in leaves if n is not anchor),
            key=lambda item: -_shared(item[1]),
        )[: max(target * 4, 8)]
        while pool and len(picked) < target:
            choice = rng.choices(pool, weights=[_weight(n) for n, _ in pool])[0]
            pool.remove(choice)
            picked.append(choice[0])

    if coverage is not None:
        coverage.update(_normalize_label(n.label) for n in picked)
    return SubtreeSample(ancestry=ancestry, functionalities=picked)


# --- Evolution --------------------------------------------------------------
def _coerce_api_def(api: Any) -> ApiDef | None:
    """Validate/normalise an LLM-produced API into an :class:`ApiDef`.

    Returns ``None`` when ``name`` is missing (the one hard requirement);
    back-fills ``description`` and an empty ``parameters`` block when absent so
    downstream rule-checks see a well-shaped dict rather than raise. Constructing
    the TypedDict via a dict literal follows the repo convention used in
    :func:`src.eval.ast_utils._call_from_ast`.
    """
    if not isinstance(api, dict):
        return None
    name = api.get("name")
    if not isinstance(name, str) or not name.strip():
        return None
    description = api.get("description")
    if not isinstance(description, str) or not description.strip():
        description = name.strip()
    params = api.get("parameters")
    if not (isinstance(params, dict) and isinstance(params.get("properties"), dict)):
        params = {"type": "dict", "properties": {}}
    coerced: ApiDef = {
        "name": name.strip(),
        "description": description,
        "parameters": params,
    }
    if isinstance(api.get("results"), dict):
        coerced["results"] = api["results"]
    return coerced


async def synthesize_api(
    subtree: SubtreeSample | list[TreeNode], exemplar: dict | None, client: Any, *,
    model: str = DEFAULT_MODEL, temperature: float = 0.7,
) -> ApiDef | None:
    """Produce one :class:`ApiDef` grounded in ``subtree`` + ``exemplar`` (Evolution).

    One DeepSeek call (:func:`render_api_synthesis_prompt`) in JSON mode. Returns
    ``None`` on a non-JSON / nameless reply so the pool loop can skip it. A bare
    node list is still accepted (treated as functionalities under an unknown
    path) so older callers keep working.
    """
    if not isinstance(subtree, SubtreeSample):
        subtree = SubtreeSample(ancestry=[], functionalities=list(subtree or []))
    exemplar_blob = (
        json.dumps(exemplar, ensure_ascii=False, sort_keys=True, default=str)
        if exemplar else "{}"
    )
    prompt = render_api_synthesis_prompt(
        subtree.ancestry_path(), subtree.functionality_lines(), exemplar_blob)
    return _coerce_api_def(await _llm_json(
        client, prompt, model=model, temperature=temperature))


#: The four VERBATIM ToolACE §2.1 diversity operators, by name.
ALL_FOUR_DIVERSITY_OPS: tuple[str, ...] = tuple(
    name for name, _ in DIVERSITY_OPERATOR_TEMPLATES)


async def apply_diversity_indicators(
    api: ApiDef, client: Any, *, operators: tuple[str, ...] = ALL_FOUR_DIVERSITY_OPS,
    model: str = DEFAULT_MODEL, temperature: float = 0.7,
) -> ApiDef:
    """Apply ToolACE's four diversity operators in sequence (§2.1, verbatim names).

    Each operator is one DeepSeek rewrite (see
    :data:`src.prompts.api_synthesis.DIVERSITY_OPERATOR_TEMPLATES`). A failed
    rewrite (non-JSON / nameless) is skipped, leaving the current API unchanged
    rather than discarding it — diversity is best-effort, never lossy.
    """
    template_by_name = dict(DIVERSITY_OPERATOR_TEMPLATES)
    current = api
    for op_name in operators:
        template = template_by_name.get(op_name)
        if template is None:
            continue
        api_blob = json.dumps(current, ensure_ascii=False, sort_keys=True,
                              default=str)
        prompt = render_diversity_prompt(template, api_blob)
        mutated = _coerce_api_def(await _llm_json(
            client, prompt, model=model, temperature=temperature))
        if mutated is not None:
            current = mutated
    return current


class ApiExampleBuffer:
    """Exemplar buffer of ``{subtree, api}`` pairs (ToolACE §2.1).

    Seeded with real APIs ("both real and synthesized APIs", §2.1); each accepted
    synthesis is added so later iterations mirror prior successes.

    Two properties the naive version got wrong, both of which caused the buffer
    to go 100% synthetic and drift:

      - **Real exemplars are never evicted.** They live in their own list, so a
        single FIFO ``pop(0)`` can no longer delete the real seeds (with
        ``max_size=200`` the previous version was *guaranteed* to have dropped
        every real API by the 200th accepted synthesis).
      - **``p_real`` anchoring.** Each draw returns a real exemplar with
        probability ``p_real``, so the pool keeps a tether to human-written API
        shape instead of only ever conditioning on its own output.

    ``[UNRESOLVED — ToolACE §2.1]`` — the paper says only "we sample an example
    from the buffer"; ``p_real``, the buffer size, and the eviction policy are
    unspecified. Higher ``p_real`` favours realistic names/params; lower lets
    nested-type complexity ratchet (which §2.1's "lists of lists or lists of
    dictionaries" claim implies they allowed).
    """

    def __init__(self, seed_apis: list[ApiDef] | None = None, *,
                 max_size: int = 200, p_real: float = 0.3) -> None:
        self._real: list[dict[str, Any]] = [
            {"subtree": None, "api": api, "kind": "real"}
            for api in (seed_apis or [])
        ]
        self._synth: list[dict[str, Any]] = []
        self._max_size = max_size
        self._p_real = p_real

    def add(self, subtree: Any, api: ApiDef) -> None:
        self._synth.append({"subtree": subtree, "api": api, "kind": "synth"})
        if len(self._synth) > self._max_size:
            self._synth.pop(0)  # evicts synthetic only; real seeds are untouched

    def sample(self, rng: random.Random | None = None) -> dict[str, Any] | None:
        rng = rng or random.Random()
        if self._real and (not self._synth or rng.random() < self._p_real):
            return rng.choice(self._real)
        if self._synth:
            return rng.choice(self._synth)
        return rng.choice(self._real) if self._real else None

    def __len__(self) -> int:
        return len(self._real) + len(self._synth)

    @property
    def n_real(self) -> int:
        return len(self._real)

    @property
    def n_synth(self) -> int:
        return len(self._synth)


# --- Dedup (ToolACE §2.1 Adaptation: "unique functionalities ... distinct") ---
def _api_tokens(api: ApiDef) -> set[str]:
    """Bag of dedup-relevant tokens: name, description, and parameter names."""
    params = api.get("parameters") or {}
    properties = params.get("properties") if isinstance(params, dict) else {}
    parts = [str(api.get("name", "")), str(api.get("description", ""))]
    if isinstance(properties, dict):
        parts.extend(str(k) for k in properties)
    return set(_normalize_label(" ".join(parts)).split())


def is_duplicate_api(
    api: ApiDef, pool: Sequence[ApiDef], *, threshold: float = 0.85,
) -> bool:
    """True when ``api`` restates something already in ``pool``.

    Two gates: exact normalized-name collision, then Jaccard overlap of the
    name/description/param-name token bag. Lexical rather than embedding-based so
    the module keeps its stdlib-only dependency profile; swap in embeddings if you
    are synthesizing at ToolACE's full 26,507 scale.

    ``[UNRESOLVED — ToolACE §2.1]`` — the paper asserts APIs "possess distinct
    functionalities" but never states a dedup mechanism; ``threshold`` is ours.
    """
    name_key = _normalize_label(api.get("name", ""))
    tokens = _api_tokens(api)
    for other in pool:
        if name_key and name_key == _normalize_label(other.get("name", "")):
            return True
        other_tokens = _api_tokens(other)
        union = tokens | other_tokens
        if union and len(tokens & other_tokens) / len(union) >= threshold:
            return True
    return False


def seed_real_apis() -> list[ApiDef]:
    """A few hand-crafted real APIs seeding the exemplar buffer (ToolACE §2.1).

    [UNRESOLVED — ToolACE §2.1] — the true real-API seed set is not released;
    these minimal examples stand in. Inject your own via ``ApiExampleBuffer``.
    """
    return [
        {
            "name": "weather.get_forecast",
            "description": "Get the weather forecast for a city on a given date.",
            "parameters": {
                "type": "dict",
                "properties": {
                    "city": {"type": "string", "description": "city name"},
                    "date": {"type": "string", "pattern": r"^\d{4}-\d{2}-\d{2}$"},
                },
                "required": ["city"],
            },
            "results": {"type": "object", "properties": {
                "temperature": {"type": "number"},
                "condition": {"type": "string"}}},
        },
        {
            "name": "email.send",
            "description": "Send an email to one or more recipients.",
            "parameters": {
                "type": "dict",
                "properties": {
                    "to": {"type": "array", "items": {"type": "string"},
                           "description": "recipient addresses"},
                    "subject": {"type": "string"},
                    "body": {"type": "string"},
                },
                "required": ["to", "subject", "body"],
            },
            "results": {"type": "object", "properties": {
                "message_id": {"type": "string"}}},
        },
    ]


# --- Rule check (mirrors src.data.quality's 4-dim shape) --------------------
def _param_type_ok(param: Any) -> bool:
    """Recursively check one ApiParam's ``type`` (and nested items/properties)."""
    if not isinstance(param, dict):
        return False
    type_name = param.get("type")
    if not isinstance(type_name, str) or type_name not in _VALID_PARAM_TYPES:
        return False
    if type_name == "array":
        items = param.get("items")
        if isinstance(items, dict) and items and not _param_type_ok(items):
            return False
    if type_name in ("dict", "object"):
        nested = param.get("properties")
        if isinstance(nested, dict) and nested:
            return all(_param_type_ok(v) for v in nested.values())
    return True


def rule_check_api(api: ApiDef) -> dict[str, bool]:
    """Structural quality gate for one synthesized API (ToolACE Table 4 stand-in).

    Reuses the FOUR VERBATIM §3.1.2 line 77 dimension names that
    :func:`src.data.quality.rule_based_check` uses, so an API and a finished
    sample share one dimension vocabulary — but with API-appropriate checks:

      - ``clarity_of_api_definitions`` — non-empty ``name`` + ``description``.
      - ``executability_of_function_calls`` — ``parameters`` has a non-empty
        ``properties`` map (the schema is realisable).
      - ``accuracy_of_dialogues`` — every ``required`` name is a declared
        property (the API is self-consistent).
      - ``consistency_of_data_samples`` — every param type is valid (recursively)
        and the description has no leftover placeholder tokens.

    Returns ``{<dimension>: bool, "pass": bool}`` (``pass`` = conjunction).
    """
    name = api.get("name")
    description = api.get("description")
    clarity = (isinstance(name, str) and bool(name.strip())
               and isinstance(description, str) and bool(description.strip()))
    params = api.get("parameters") if isinstance(api.get("parameters"), dict) else {}
    properties = params.get("properties") if isinstance(params, dict) else None
    executability = isinstance(properties, dict) and len(properties) > 0
    required = params.get("required") if isinstance(params, dict) else None
    if isinstance(required, list) and isinstance(properties, dict):
        accuracy = all(isinstance(r, str) and r in properties for r in required)
    else:
        accuracy = not required  # no required list -> trivially consistent
    types_ok = isinstance(properties, dict) and all(
        _param_type_ok(p) for p in properties.values())
    consistency = bool(types_ok) and isinstance(description, str) and (
        not _API_PLACEHOLDER_RE.search(description))
    return {
        "clarity_of_api_definitions": bool(clarity),
        "executability_of_function_calls": bool(executability),
        "accuracy_of_dialogues": bool(accuracy),
        "consistency_of_data_samples": bool(consistency),
        "pass": bool(clarity and executability and accuracy and consistency),
    }


# --- The pool loop ----------------------------------------------------------
async def synthesize_api_pool(
    client: Any, *, seed_docs: Sequence[str] | None = None,
    seed_domains: Any = None, target_size: int = 20,
    max_iters: int | None = None, rng: random.Random | None = None,
    model: str = DEFAULT_MODEL, temperature: float = 0.7,
    buffer: ApiExampleBuffer | None = None, tree: TreeNode | None = None,
    dedup: bool = True,
) -> list[ApiDef]:
    """Synthesize a pool of ``target_size`` schema-valid APIs (the Alg-9 API arm).

    ToolACE §2.1 loop: build the context tree once, then repeatedly
    sample-subtree -> synthesize -> apply diversity indicators -> rule-check ->
    dedup -> add accepted APIs (and seed the exemplar buffer). Stops at
    ``target_size`` or ``max_iters`` (default ``10 * target_size``), the safety
    cap against a misbehaving generator.

    ``seed_docs`` are RAW DOCUMENTS (Speciation pass 1). ``seed_domains`` is the
    corpus-free fallback of plain domain labels. Pass ``tree`` to reuse an
    already-built context tree across calls — building it costs one LLM call per
    node, so rebuilding per pool is the wrong default when synthesizing in
    batches.

    [UNRESOLVED — ToolACE §2.1] — iteration count, buffer size, dedup logic, and
    synthesis temperatures are unspecified; defaults chosen + injectable.
    """
    rng = rng or random.Random()
    if buffer is None:
        buffer = ApiExampleBuffer(seed_real_apis())
    if tree is None:
        tree = await build_context_tree(
            client, seed_docs=seed_docs, seed_domains=seed_domains, model=model)
    pool: list[ApiDef] = []
    coverage: Counter = Counter()
    cap = max_iters if max_iters is not None else max(target_size * 10, 100)
    iters = 0
    while len(pool) < target_size and iters < cap:
        iters += 1
        subtree = sample_subtree(tree, rng, coverage=coverage)
        exemplar_item = buffer.sample(rng)
        exemplar = exemplar_item["api"] if exemplar_item else None
        api = await synthesize_api(subtree, exemplar, client, model=model,
                                   temperature=temperature)
        if api is None:
            continue
        api = await apply_diversity_indicators(api, client, model=model,
                                               temperature=temperature)
        if not rule_check_api(api)["pass"]:
            continue
        if dedup and is_duplicate_api(api, pool):
            continue
        buffer.add(subtree, api)
        pool.append(api)
    return pool
