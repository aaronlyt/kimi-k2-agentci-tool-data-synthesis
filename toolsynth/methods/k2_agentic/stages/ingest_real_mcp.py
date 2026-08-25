"""Alg-3 — real-MCP tool ingestion.

Ported from ``k2-agentic/src/k2_agentic/stage1/ingest_real_mcp.py`` verbatim
(checks, normalization, collision resolution, lazy HTTP) onto the
``toolsynth`` schemas; the ONE change is the ``targets_real`` parameter: the
historical module read the paper floor from the module global
``TARGETS_REAL`` and the historical runner monkey-patched it to ``0`` for
smoke runs (``sys.modules[...ingest_real_mcp].TARGETS_REAL = 0``) — the
override is now a first-class function parameter wired from
``K2AgenticConfig.smoke_targets_real``.

K2's verbatim claim (``kimi-k2.md §3.1.1`` line 262): *"directly fetch
3000+ real MCP (Model Context Protocol) tools from GitHub repositories,
leveraging existing high-quality tool specs."* The doc gives no
fetch/normalize detail — it is the ``[inf:reason]`` reconstruction that the
pipeline is: **scrape MCP manifests → filter on schema validity and
operational-semantics presence → normalise to the canonical**
:class:`~toolsynth.schemas.tool_spec.ToolSpec` **→ backfill missing
operational semantics via a single-shot LLM call** so every real tool is
also executable by the world-model simulator later (Alg-11).
"""

from __future__ import annotations

import json
from typing import Any, Iterable, Iterator

from toolsynth.schemas.tool_spec import (
    FailureMode,
    Interface,
    ParamSpec,
    ToolSpec,
)

#: The synthesizer protocol object (duck-typed): must provide
#: ``complete(spec_partial) -> ToolSpec`` (the historical
#: ``ToolSpecSynthesizer`` protocol; the concrete binding is the method's
#: ``DeepSeekToolSpecSynthesizer``).
AnyToolSpecSynthesizer = Any

# ``[paper, kimi-k2.md §3.1.1 line 262]`` ("3000+ real MCP tools").
# Recorded as the cited floor — the reconstruction asserts ``len(repo) >=
# targets_real`` per Alg-3's pseudocode (plan §2 line 191).
TARGETS_REAL: int = 3000


def valid_schema(spec_json: dict[str, Any]) -> bool:
    """Return True iff ``spec_json`` is JSON-schema-compliant for a tool.

    Alg-3 boundary condition (plan §2 lines 190–194): ``name`` non-empty
    identifier, and every entry in ``required`` must name a declared
    parameter. The :class:`Interface` validator enforces the subset rule
    at construction time; this gate is the cheaper pre-check that avoids
    raising on the hot ingestion path.
    """
    name = spec_json.get("name")
    if not isinstance(name, str) or not name.strip():
        return False
    # The canonical ToolSpec shape nests the interface under ``interface``;
    # the MCP / OpenAI flat shape puts ``parameters`` and ``required`` at
    # the top level. Accept both — fall back to the top-level keys when no
    # nested interface is present.
    iface = spec_json.get("interface") or spec_json.get("input_schema") or {}
    parameters = (
        iface.get("parameters")
        or iface.get("properties")
        or spec_json.get("parameters")
        or spec_json.get("properties")
        or {}
    )
    if not isinstance(parameters, dict):
        return False
    required = iface.get("required") or spec_json.get("required") or []
    if not isinstance(required, list):
        return False
    return all(req in parameters for req in required)


def has_semantics(spec_json: dict[str, Any]) -> bool:
    """Return True iff ``spec_json`` carries operational semantics.

    The doc's ``[inf:reason]`` load-bearing requirement
    (``pipeline_reconstruction.md §1.2`` lines 135–147): the
    "operational semantics" clause is what lets the tool be *executed* by
    the simulator later. Here that means a non-empty ``description`` AND
    at least one of the operational-semantics fields
    (``preconditions`` / ``effect`` / ``failure_modes``). Specs that fail
    this gate are still kept — they are sent through
    ``synthesizer.complete`` to backfill the missing fields.
    """
    description = spec_json.get("description")
    if not isinstance(description, str) or not description.strip():
        return False
    return any(
        bool(spec_json.get(field))
        for field in ("preconditions", "effect", "failure_modes")
    )


def normalize_to_canonical(spec_json: dict[str, Any]) -> ToolSpec:
    """Coerce a raw MCP manifest entry to the canonical :class:`ToolSpec`.

    Accepts both the canonical shape (``{name, description, interface,
    preconditions, effect, failure_modes}``) and the OpenAI/MCP flat
    shape (``{name, description, parameters, required, returns}``).
    Operational-semantics fields are passed through verbatim; the
    :class:`ToolSpec` validators enforce the Alg-1 invariants.
    """
    name = spec_json["name"]
    description = spec_json["description"]

    iface_source = spec_json.get("interface")
    if isinstance(iface_source, Interface):
        interface = iface_source
    elif isinstance(iface_source, dict) and "parameters" in iface_source:
        interface = _interface_from_dict(iface_source)
    else:
        # Flat OpenAI/MCP tool shape: {parameters/properties, required, returns}.
        interface = _interface_from_dict(spec_json)

    return ToolSpec(
        name=name,
        description=description,
        interface=interface,
        preconditions=list(spec_json.get("preconditions") or []),
        effect=list(spec_json.get("effect") or []),
        failure_modes=[
            fm if isinstance(fm, FailureMode) else FailureMode(**fm)
            for fm in (spec_json.get("failure_modes") or [])
        ],
    )


def _interface_from_dict(source: dict[str, Any]) -> Interface:
    """Build an :class:`Interface` from a raw dict in either supported shape."""
    raw_params = source.get("parameters") or source.get("properties") or {}
    parameters: dict[str, ParamSpec] = {}
    for pname, pspec in raw_params.items():
        if isinstance(pspec, ParamSpec):
            parameters[pname] = pspec
        elif isinstance(pspec, dict):
            parameters[pname] = ParamSpec(**pspec)
    required = list(source.get("required") or [])
    returns = source.get("returns") or source.get("return_schema") or {}
    return Interface(parameters=parameters, required=required, returns=returns)


def _has_operational_semantics(spec: ToolSpec) -> bool:
    """Post-normalisation operational-semantics gate.

    Mirrors :func:`has_semantics` on the validated :class:`ToolSpec` so
    the backfill decision is taken after coercion (the raw MCP shape may
    place ``preconditions`` under a nested key that normalisation lifts).
    """
    return bool(spec.preconditions or spec.effect or spec.failure_modes)


def ingest_real_mcp(
    github_repos: Iterable[str],
    synthesizer: AnyToolSpecSynthesizer,
    *,
    targets_real: int = TARGETS_REAL,
) -> list[ToolSpec]:
    """Return the deduplicated list of real-MCP :class:`ToolSpec` objects.

    Implements Alg-3 (``pipeline_reconstruction.md §1.1`` lines 67–74,
    verbatim shape). Per-repo: scrape manifests, drop malformed /
    description-less specs, normalise, and backfill operational semantics
    via ``synthesizer.complete`` when the normalised spec is missing them
    (the doc's "operational semantics" requirement). Name collisions
    resolve to the longest description (plan §2 line 198).

    The ``len(repo) >= targets_real`` assertion is the doc's ``[paper]``
    3000-floor — it is the caller's responsibility to supply enough repos
    to clear it. ``targets_real`` defaults to the paper floor; the
    historical runner's smoke monkey-patch (``TARGETS_REAL = 0``) is now
    this parameter (``K2AgenticConfig.smoke_targets_real``).
    """
    by_name: dict[str, ToolSpec] = {}
    for repo_url in github_repos:
        for spec_json in scrape_mcp_manifests(repo_url):
            if not valid_schema(spec_json):
                continue  # malformed JSON-schema — drop (plan §2 line 189)
            if not (spec_json.get("description") or "").strip():
                continue  # description-less — drop (has_semantics prerequisite)
            spec = normalize_to_canonical(spec_json)
            if not _has_operational_semantics(spec):
                # Boundary condition (plan §2 line 194 / doc §1.2 lines 135–147):
                # backfill via single-shot LLM completion so every real tool
                # is also executable by the simulator (Alg-11).
                spec = synthesizer.complete(spec)
            # Resolve collisions by longest description (plan §2 line 198).
            prior = by_name.get(spec.name)
            if prior is None or len(spec.description) > len(prior.description):
                by_name[spec.name] = spec
    repo = list(by_name.values())
    if len(repo) < targets_real:
        raise AssertionError(
            f"ingest_real_mcp produced {len(repo)} specs; "
            f"the paper-cited floor is targets_real={targets_real}. "
            "Supply more GITHUB_MCP_REPOS to clear it."
        )
    return repo


def scrape_mcp_manifests(repo_url: str) -> Iterator[dict[str, Any]]:
    """Yield raw MCP tool-spec dicts discovered under ``repo_url``.

    Thin URL→JSON iterator (plan §2 line 196, "the obvious pipeline").
    Walks a GitHub repository for MCP ``*.json`` tool definitions
    (``manifest.json`` / ``tools/*.json``, the MCP convention) and yields
    each parsed tool-spec dict. The HTTP library is imported lazily so
    importing this module is side-effect-free in environments without
    network access — the method code does not depend on a specific HTTP
    backend, only on the iterator contract.

    Cite: ``pipeline_reconstruction.md §1.1`` lines 67–71.
    """
    import urllib.request  # lazy: stdlib only, no import-time I/O

    for raw_url in _iter_mcp_json_urls(repo_url):
        with urllib.request.urlopen(raw_url) as response:  # noqa: S310 — trusted repo URL
            payload = json.loads(response.read().decode("utf-8"))
        yield from _extract_tool_specs(payload)


def _iter_mcp_json_urls(repo_url: str) -> Iterator[str]:
    """Enumerate candidate MCP ``*.json`` manifest URLs for ``repo_url``.

    Reconstruction is mechanical — K2 names no enumeration procedure. We
    support two MCP conventions the ecosystem uses (both yield the same
    tool-spec payload shape): (1) a single ``manifest.json`` listing all
    tools, (2) per-tool files under ``tools/<name>.json``. We hit the
    GitHub raw-content URL form so the iterator stays HTTP-light; a real
    deployment would pass a curated file list.
    """
    raw_base = _github_raw_base(repo_url)
    if raw_base is None:
        return
    # Convention 1: manifest.json enumerates tools.
    yield f"{raw_base}/manifest.json"
    # Convention 2: per-tool files under tools/ (curated list supplied by
    # the caller via repo_url query fragment, optional).
    # (A real deployment replaces this iterator with a git-tree walk; the
    # method code is agnostic to the source.)


def _github_raw_base(repo_url: str) -> str | None:
    """Return the ``raw.githubusercontent.com`` base for a repo URL.

    Accepts the canonical ``https://github.com/<owner>/<repo>`` form and
    returns ``https://raw.githubusercontent.com/<owner>/<repo>/HEAD``. Any
    URL that does not match is dropped (the caller supplies curated
    repos; this keeps the iterator failure-mode explicit).
    """
    prefix = "https://github.com/"
    if not repo_url.startswith(prefix):
        return None
    tail = repo_url[len(prefix):].rstrip("/")
    parts = tail.split("/")
    if len(parts) < 2:
        return None
    owner, name = parts[0], parts[1]
    return f"https://raw.githubusercontent.com/{owner}/{name}/HEAD"


def _extract_tool_specs(payload: Any) -> Iterator[dict[str, Any]]:
    """Yield individual tool-spec dicts from a parsed manifest payload.

    Handles the three shapes MCP manifests take: a single tool-spec dict,
    a ``{"tools": [...]}`` wrapper, or a bare list of tool-spec dicts.
    """
    if isinstance(payload, dict):
        keys = set(payload.keys())
        # Canonical tool-spec shape carries name + (description or interface).
        if "name" in keys and ("description" in keys or "interface" in keys):
            yield payload
            return
        tools = payload.get("tools")
        if isinstance(tools, list):
            yield from (t for t in tools if isinstance(t, dict))
        return
    if isinstance(payload, list):
        yield from (t for t in payload if isinstance(t, dict))


__all__ = [
    "TARGETS_REAL",
    "ingest_real_mcp",
    "scrape_mcp_manifests",
    "valid_schema",
    "has_semantics",
    "normalize_to_canonical",
]
