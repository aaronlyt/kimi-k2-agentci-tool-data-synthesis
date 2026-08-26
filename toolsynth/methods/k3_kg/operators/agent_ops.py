"""The ``agent_*`` operator catalog (Alg-2).

Realizes plan §2 / Alg-2: twelve prompt-wrappers over the :class:`Ops` bundle.
Each operator assembles a purpose-specific prompt, calls ``ops.llm.chat(
response_format=<Pydantic model>)`` (plain chat for free-form text), returns a
typed result, and propagates structured-output refusals as descriptive errors
(never a silent fallback) — the underlying :meth:`LLMClient.chat` raises
:class:`~operators.llm_client.StructuredOutputRefusal` on ``message.refusal``.

Calling convention (uniform, no exceptions): EVERY operator takes the
:class:`Ops` bundle as its LAST positional argument — never a bare
``llm``/``searcher`` — so call sites in Alg-4 … Alg-14 match these signatures
verbatim (plan §2 / Alg-2 【推断 wiring】).

The shared helper models ``Candidate`` / ``Fact`` / ``CodingSpec`` / ``Test``
live in their single plan-intended home ``src/tasks.py`` (Phase 2) and are
re-imported here; this module defines only its own Alg-2 structured-output
wrappers (``QueryList`` / ``KeywordList`` / ``CandidateList`` / ...).

Cross-phase typing: ``ConceptNode`` / ``ConceptGraph`` (Phase 2 ``graph/``) are
imported only under ``TYPE_CHECKING`` and used as string annotations, so this
module has no runtime dependency on Phase 2 (the operators duck-type the node
attributes they read: ``id`` / ``name`` / ``domain`` / ``depth`` / ``summary``
/ ``keywords``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, Sequence

from pydantic import BaseModel, Field

from .interfaces import (
    FetchedDoc,
    Material,
    Ops,
    SearchHit,
)
from ..tasks import Candidate, CodingSpec, Fact, Test

if TYPE_CHECKING:  # forward refs only — no runtime dependency on Phase 2
    from ..graph.concept_graph import ConceptGraph, ConceptNode


# --- Constants (cited) ----------------------------------------------------- #

#: Per-query web-search budget — reconstruction §6 line 221 【借鉴】 (``topk=10``)
#: and plan §2 / Alg-1 ``web_search_topk = 10``.
WEB_SEARCH_TOPK = 10

#: The ancestor-path join separator — reconstruction §5 line 203 【原文】
#: (formatting constant, e.g. ``"CS/AI > Deep Learning > Positional Encoding"``).
ANCESTOR_JOIN = " > "

#: The 5-label semantic-relation set — reconstruction §3 line 156 【原文 constraint
#: ③ + 推断】 (used by ``agent_judge_relation`` / Alg-5).
RELATION_LABELS = ("EQUIVALENT", "PARENT", "CHILD", "RELATED", "NONE")

RelationLabel = Literal["EQUIVALENT", "PARENT", "CHILD", "RELATED", "NONE"]


# --- Pydantic result models (structured-output schemas) -------------------- #


class QueryList(BaseModel):
    """Disambiguated search-query list for :func:`agent_web_search`."""

    queries: list[str] = Field(default_factory=list)


class KeywordList(BaseModel):
    """Retrieval-keyword list for :func:`agent_extract_keywords`."""

    keywords: list[str] = Field(default_factory=list)


class AtomicityJudge(BaseModel):
    """Atomicity verdict for :func:`agent_is_atomic` (§3 line 129)."""

    is_atomic: bool


class CandidateList(BaseModel):
    """Candidate children for :func:`agent_propose_finer_concepts`."""

    candidates: list[Candidate] = Field(default_factory=list)


class RelationJudge(BaseModel):
    """Semantic relation verdict for :func:`agent_judge_relation` (Alg-5)."""

    relation: RelationLabel


class CrossQuery(BaseModel):
    """Single joint-coverage query for :func:`agent_compose_cross_query`."""

    query: str


class FactList(BaseModel):
    """Extracted fact triples for :func:`agent_extract_facts`."""

    facts: list[Fact] = Field(default_factory=list)


class QAPair(BaseModel):
    """A (question, answer) pair for :func:`agent_write_qa` (§7.1 line 263)."""

    question: str
    answer: str


class TestList(BaseModel):
    """Verifiable tests for :func:`agent_generate_verifiable_tests`."""

    tests: list[Test] = Field(default_factory=list)


class VisualQuestion(BaseModel):
    """A multi-step visual-reasoning question for :func:`agent_write_visual_q`."""

    question: str


# --- Shared prompt helpers ------------------------------------------------- #


def _evidence_text(evidence: "Sequence[SearchHit] | str") -> str:
    """Render ``evidence`` (search hits or a string) into prompt text."""
    if isinstance(evidence, str):
        return evidence
    lines: list[str] = []
    for hit in evidence:
        lines.append(f"- [{hit.title}]({hit.url})\n  {hit.snippet}".rstrip())
    return "\n".join(lines)


def _node_brief(node: "ConceptNode") -> str:
    """Render a concept node's identity for prompts (duck-typed attributes)."""
    name = getattr(node, "name", "")
    domain = getattr(node, "domain", "")
    depth = getattr(node, "depth", "")
    summary = getattr(node, "summary", "")
    keywords = getattr(node, "keywords", []) or []
    parts = [f"name: {name}"]
    if domain:
        parts.append(f"domain: {domain}")
    if depth != "":
        parts.append(f"depth: {depth}")
    if keywords:
        parts.append(f"keywords: {', '.join(keywords)}")
    if summary:
        parts.append(f"summary: {summary}")
    return "\n".join(parts)


def _nodes_text(node_set: "Sequence[ConceptNode]") -> str:
    """Render a node set (one block per node) for prompts."""
    return "\n---\n".join(_node_brief(n) for n in node_set)


def _materials_text(materials: "Sequence[Material] | Sequence[FetchedDoc]") -> str:
    """Render retrieved materials (url + summary/markdown) for prompts."""
    lines: list[str] = []
    for mat in materials:
        url = getattr(mat, "url", "")
        body = getattr(mat, "summary", None) or getattr(mat, "markdown", "") or ""
        lines.append(f"- url: {url}\n  content: {body}".rstrip())
    return "\n".join(lines)


def _ancestor_path(G: "ConceptGraph", node: "ConceptNode") -> str:
    """Build the ``" > "``-joined ancestor-name path for ``node`` (§5 line 203).

    Returns ``""`` for a seed node (no ancestors).
    """
    ancestors = G.ancestors(getattr(node, "id"))
    return ANCESTOR_JOIN.join(getattr(a, "name", "") for a in ancestors)


def _facts_text(fact_graph: Any) -> str:
    """Render a local fact graph (or a list of :class:`Fact`) for prompts."""
    if hasattr(fact_graph, "facts"):
        facts = list(getattr(fact_graph, "facts"))
    elif isinstance(fact_graph, list):
        facts = list(fact_graph)
    else:
        facts = []
    return "\n".join(f"({f.s}) --{f.p}--> ({f.o})" for f in facts)


def _image_urls(images: Sequence[Any]) -> list[str]:
    """Extract URLs from image-like items (str URLs or objects with ``.url``)."""
    urls: list[str] = []
    for img in images:
        url = getattr(img, "url", img)
        if isinstance(url, str) and url.strip():
            urls.append(url.strip())
    return urls


# --- The 12 agent operators (Alg-2) --------------------------------------- #


def agent_web_search(
    name: str,
    ancestors_ctx: "Sequence[str]",
    ops: Ops,
) -> list[SearchHit]:
    """Generate disambiguated queries and run multiple web searches (§3 line 124).

    Per the reconstruction §3 line 123 【原文】 the node's agent does "multiple
    web searches"; the query count is emergent — an LLM proposes a list of
    disambiguating queries (concept + ancestor path), then one
    ``ops.searcher.search`` call is issued per query at the Alg-1 budget
    (``WEB_SEARCH_TOPK = 10``). Hits are unioned.
    """
    anc = ANCESTOR_JOIN.join(ancestors_ctx)
    messages = [
        {
            "role": "system",
            "content": (
                "You generate web-search queries to research a concept for a "
                "knowledge graph. Produce a SHORT list of disambiguating search "
                "queries that combine the concept with its ancestor path so the "
                "results target the RIGHT sense of the concept. Return 2-5 "
                "queries; fewer is fine for an unambiguous concept."
            ),
        },
        {
            "role": "user",
            "content": f"Concept: {name}\nAncestor path: {anc}",
        },
    ]
    result = ops.llm.chat(messages, response_format=QueryList)
    if not isinstance(result, QueryList):
        raise TypeError(
            f"agent_web_search expected QueryList, got {type(result).__name__}"
        )

    hits: list[SearchHit] = []
    for query in result.queries:
        hits.extend(ops.searcher.search(query, topk=WEB_SEARCH_TOPK))
    return hits


def agent_summarize(
    evidence: "Sequence[SearchHit] | str",
    ops: Ops,
) -> str:
    """Distill evidence into a concept "features/summary" (§3 line 125).

    【借鉴 WebSailor】 search+visit -> features. Free-form summary text.
    """
    messages = [
        {
            "role": "system",
            "content": (
                "You are summarizing web evidence into a concept profile for a "
                "knowledge-graph node. Capture the defining features, scope, "
                "sub-areas, and distinguishing properties of the concept. Be "
                "factual and concise; do not invent. If the evidence is empty, "
                "return an empty string."
            ),
        },
        {
            "role": "user",
            "content": f"Evidence:\n{_evidence_text(evidence)}",
        },
    ]
    summary = ops.llm.chat(messages)
    if not isinstance(summary, str):
        raise TypeError(
            f"agent_summarize expected a plain-text summary, got "
            f"{type(summary).__name__}"
        )
    return summary


def agent_extract_keywords(
    evidence: "Sequence[SearchHit] | str",
    ops: Ops,
) -> list[str]:
    """Extract retrieval keywords from evidence (§3 line 126 【原文】).

    These keywords drive Phase C query formulation (Alg-7).
    """
    messages = [
        {
            "role": "system",
            "content": (
                "Extract retrieval keywords from the evidence that would help "
                "find further material about this concept. Prefer specific, "
                "disambiguating terms (including named entities, standard "
                "identifiers, and technical phrases). Return a de-duplicated "
                "list."
            ),
        },
        {
            "role": "user",
            "content": f"Evidence:\n{_evidence_text(evidence)}",
        },
    ]
    result = ops.llm.chat(messages, response_format=KeywordList)
    if not isinstance(result, KeywordList):
        raise TypeError(
            f"agent_extract_keywords expected KeywordList, got "
            f"{type(result).__name__}"
        )
    return list(result.keywords)


def agent_is_atomic(
    node: "ConceptNode",
    evidence: "Sequence[SearchHit] | str",
    ops: Ops,
) -> bool:
    """Decide whether ``node`` is "sufficiently atomic" to stop expansion
    (§3 line 129 【原文】). Returns ``True`` to halt this branch.
    """
    messages = [
        {
            "role": "system",
            "content": (
                "A concept is 'atomic' when it is specific enough that further "
                "subdivision would not yield meaningfully distinct, researchable "
                "sub-concepts. Decide whether the given concept is atomic given "
                "its node profile and evidence. Return is_atomic=true to STOP "
                "expansion of this branch."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Concept node:\n{_node_brief(node)}\n\n"
                f"Evidence:\n{_evidence_text(evidence)}"
            ),
        },
    ]
    result = ops.llm.chat(messages, response_format=AtomicityJudge)
    if not isinstance(result, AtomicityJudge):
        raise TypeError(
            f"agent_is_atomic expected AtomicityJudge, got {type(result).__name__}"
        )
    return bool(result.is_atomic)


def agent_propose_finer_concepts(
    node: "ConceptNode",
    evidence: "Sequence[SearchHit] | str",
    ops: Ops,
) -> list[Candidate]:
    """Propose finer (coarse -> fine) child concepts (§3 line 134 【原文】).

    【借鉴 WebSailor】 extract related/finer entities. Each candidate carries a
    short gloss for dedup recall + embedding.
    """
    messages = [
        {
            "role": "system",
            "content": (
                "Propose finer, more specific sub-concepts of the given concept "
                "that would be worth exploring as children in a hierarchical "
                "concept graph. Each sub-concept must be STRICTLY FINER (a true "
                "specialization) and distinct from the others. Provide a short "
                "gloss per candidate. Return an empty list if the concept is "
                "already atomic."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Concept node:\n{_node_brief(node)}\n\n"
                f"Evidence:\n{_evidence_text(evidence)}"
            ),
        },
    ]
    result = ops.llm.chat(messages, response_format=CandidateList)
    if not isinstance(result, CandidateList):
        raise TypeError(
            f"agent_propose_finer_concepts expected CandidateList, got "
            f"{type(result).__name__}"
        )
    return list(result.candidates)


def agent_judge_relation(
    cand: Candidate,
    existing: "ConceptNode",
    G: "ConceptGraph",
    ops: Ops,
) -> RelationLabel:
    """Judge the semantic relation of ``existing`` to ``cand`` (Alg-5 / §3 line 156).

    Returns one of ``{EQUIVALENT, PARENT, CHILD, RELATED, NONE}``. The prompt
    includes ``existing``'s ancestor path (via ``G.ancestors``) AND the
    candidate's name+gloss to disambiguate same-name concepts (§11 line 354:
    "判等 prompt 要给祖先路径消歧"). Precedence is enforced by the caller
    (Alg-5): EQUIVALENT > PARENT > CHILD > RELATED > NONE.
    """
    existing_path = _ancestor_path(G, existing)
    messages = [
        {
            "role": "system",
            "content": (
                "Judge the semantic relation between a CANDIDATE concept and an "
                "EXISTING concept already in the graph. Use the existing "
                "concept's ancestor path to disambiguate same-name concepts. "
                "Labels:\n"
                "- EQUIVALENT: same concept (reuse the existing node);\n"
                "- PARENT: the EXISTING concept is COARSER than the candidate "
                "(candidate could attach under it);\n"
                "- CHILD: the EXISTING concept is FINER than the candidate;\n"
                "- RELATED: genuinely related but neither coarser/finer/equivalent;\n"
                "- NONE: unrelated."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Candidate concept:\nname: {cand.name}\ngloss: {cand.gloss}\n\n"
                f"Existing concept:\n{_node_brief(existing)}\n"
                f"existing ancestor path: {existing_path}"
            ),
        },
    ]
    result = ops.llm.chat(messages, response_format=RelationJudge)
    if not isinstance(result, RelationJudge):
        raise TypeError(
            f"agent_judge_relation expected RelationJudge, got "
            f"{type(result).__name__}"
        )
    return result.relation


def agent_compose_cross_query(
    node_set: "Sequence[ConceptNode]",
    G: "ConceptGraph",
    ops: Ops,
) -> str:
    """Compose a single query whose material jointly covers all nodes (§5 line 209).

    【借鉴】 Used by Phase C (Alg-7) when the sampled node set has more than one
    node, so retrieval surfaces material connecting the concepts (forcing
    combinatorial/cross-type tasks).
    """
    blocks = []
    for n in node_set:
        blocks.append(
            f"- {_node_brief(n)}\n  ancestor path: {_ancestor_path(G, n)}"
        )
    messages = [
        {
            "role": "system",
            "content": (
                "Compose ONE web-search query whose results would jointly cover "
                "ALL of the given concepts (their intersection or a context that "
                "connects them). The query should surface material that relates "
                "the concepts to each other, not just any one of them in "
                "isolation. Return only the query string."
            ),
        },
        {"role": "user", "content": "Concepts:\n" + "\n".join(blocks)},
    ]
    result = ops.llm.chat(messages, response_format=CrossQuery)
    if not isinstance(result, CrossQuery):
        raise TypeError(
            f"agent_compose_cross_query expected CrossQuery, got "
            f"{type(result).__name__}"
        )
    return result.query


def agent_extract_facts(
    node_set: "Sequence[ConceptNode]",
    materials: "Sequence[Material]",
    ops: Ops,
) -> list[Fact]:
    """Extract (s, p, o) fact triples / relations from material (§7.1 line 260).

    【借鉴 WebSailor】 subgraph sampling — the concept graph is the entry; the
    fact graph is the actual QA substrate. Returns empty for empty materials.
    """
    messages = [
        {
            "role": "system",
            "content": (
                "Extract factual (subject, predicate, object) triples from the "
                "given material that are RELEVANT to the listed concepts. Each "
                "triple must be directly supported by the material (no "
                "fabrication). Capture entities, attributes, and relations that "
                "could support multi-hop questions. Return an empty list if no "
                "relevant facts are present."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Concepts:\n{_nodes_text(node_set)}\n\n"
                f"Material:\n{_materials_text(materials)}"
            ),
        },
    ]
    result = ops.llm.chat(messages, response_format=FactList)
    if not isinstance(result, FactList):
        raise TypeError(
            f"agent_extract_facts expected FactList, got {type(result).__name__}"
        )
    return list(result.facts)


def agent_write_qa(
    fact_graph: Any,
    ops: Ops,
) -> tuple[str, str]:
    """Author a multi-hop ``(question, answer)`` from the local fact graph
    (§7.1 line 263 【借鉴】).

    ``fact_graph`` is the FactGraph built by Phase E (Alg-10
    ``build_local_fact_graph``) or any object exposing ``.facts``
    (list[:class:`Fact``). Returns ``(question, answer)``.
    """
    messages = [
        {
            "role": "system",
            "content": (
                "Author a multi-hop question whose answer requires chaining "
                "facts from the given fact graph, plus the precise answer. The "
                "question should require COMBINING at least two facts (not a "
                "one-step lookup). The answer must be unambiguous and fully "
                "supported by the facts."
            ),
        },
        {
            "role": "user",
            "content": f"Fact graph:\n{_facts_text(fact_graph)}",
        },
    ]
    result = ops.llm.chat(messages, response_format=QAPair)
    if not isinstance(result, QAPair):
        raise TypeError(
            f"agent_write_qa expected QAPair, got {type(result).__name__}"
        )
    return result.question, result.answer


def agent_write_coding_problem(
    node_set: "Sequence[ConceptNode]",
    repo_ctx: "Sequence[Material]",
    ops: Ops,
) -> CodingSpec:
    """Write a coding-problem spec grounded in repo context (§7.2 line 278).

    【原文 "coding domain" + 推断】 — function / module / optimization objective.
    """
    messages = [
        {
            "role": "system",
            "content": (
                "Design a self-contained coding problem grounded in the given "
                "concepts and repository context. Specify a clear function / "
                "module / optimization objective, concrete inputs and expected "
                "outputs, and any constraints. The problem must be verifiable by "
                "executable tests. Do not plagiarize the repo verbatim; "
                "synthesize an original problem it motivates."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Concepts:\n{_nodes_text(node_set)}\n\n"
                f"Repository context:\n{_materials_text(repo_ctx)}"
            ),
        },
    ]
    result = ops.llm.chat(messages, response_format=CodingSpec)
    if not isinstance(result, CodingSpec):
        raise TypeError(
            f"agent_write_coding_problem expected CodingSpec, got "
            f"{type(result).__name__}"
        )
    return result


def agent_generate_verifiable_tests(
    spec: CodingSpec,
    repo_ctx: "Sequence[Material]",
    ops: Ops,
) -> list[Test]:
    """Generate executable tests / reference behaviour for a spec (§7.2 line 279).

    【呼应 §4.2.3/§4.2.4】 — these tests provide the verifiable reward signal.
    """
    messages = [
        {
            "role": "system",
            "content": (
                "Given a coding problem specification, generate a set of "
                "executable tests that a correct solution must pass. Each test "
                "has a name, self-contained executable ``test_code`` that calls "
                "the candidate solution, and the ``expected_output`` a correct "
                "solution produces. Cover normal cases, edge cases, and any "
                "stated optimization objective. Tests must run deterministically."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Coding specification:\ntitle: {spec.title}\n"
                f"problem: {spec.problem_statement}\n"
                f"function signature: {spec.function_signature}\n"
                f"optimization objective: {spec.optimization_objective}\n"
                f"example: {spec.example}\n\n"
                f"Repository context:\n{_materials_text(repo_ctx)}"
            ),
        },
    ]
    result = ops.llm.chat(messages, response_format=TestList)
    if not isinstance(result, TestList):
        raise TypeError(
            f"agent_generate_verifiable_tests expected TestList, got "
            f"{type(result).__name__}"
        )
    return list(result.tests)


def agent_write_visual_q(
    node_set: "Sequence[ConceptNode]",
    images: Sequence[Any],
    ops: Ops,
) -> str:
    """Author a multi-step verifiable visual-reasoning question (§7.3 line 291).

    【原文 lists Vision + 推断】 — over the extracted images/charts. ``images`` is
    a sequence of image URLs or objects exposing ``.url``.
    """
    image_urls = _image_urls(images)
    messages = [
        {
            "role": "system",
            "content": (
                "Author a multi-step, verifiable visual-reasoning question over "
                "the given images/charts. The question should require inspecting, "
                "comparing, or deriving quantities from the images, and have an "
                "objective answer checkable by a program (e.g. crop/scale/measure "
                "via code execution). Return only the question text."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Concepts:\n{_nodes_text(node_set)}\n\n"
                f"Images/charts:\n" + "\n".join(f"- {u}" for u in image_urls)
            ),
        },
    ]
    result = ops.llm.chat(messages, response_format=VisualQuestion)
    if not isinstance(result, VisualQuestion):
        raise TypeError(
            f"agent_write_visual_q expected VisualQuestion, got "
            f"{type(result).__name__}"
        )
    return result.question
