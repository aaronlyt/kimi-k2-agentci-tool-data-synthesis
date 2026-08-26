"""Phase E: Knowledge / information-retrieval QA synthesizer (Alg-10).

Realizes plan §2 / Alg-10 (reconstruction §7.1 lines 253–269). The half of the
pipeline most aligned with WebSailor ``SailorFog-QA`` (Appendix A.2): extract
fact triples from the retrieved material (the concept graph is the entry; the
fact graph is the QA substrate), author a multi-hop ``(question, answer)``, then
obfuscate the question per the WebSailor policy table to raise initial
uncertainty. The persistent concept graph replaces WebSailor's per-question
temporary random-walk graph, but the "extract entities/relations -> write QA ->
obfuscate" back-half is reused verbatim (§7.1 line 269).

Obfuscation policy table (§7.1 line 265 【借鉴 WebSailor】), applied by the
:func:`obfuscate` LLM rewrite:
  - date -> fuzzy time period (e.g. "early 2010s");
  - proper name -> initial / side-description (e.g. "an institution founded by
    someone whose surname starts with F");
  - quantity -> qualitative (e.g. "market share under 1%").

Boundary (plan §2 / Alg-10): no facts extracted OR empty ``materials`` ->
:class:`RejectedTask` ``reason="no_facts"`` (Phase F drops it on sight).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

from pydantic import BaseModel

from ..operators.agent_ops import agent_extract_facts, agent_write_qa
from ..operators.interfaces import Material, Ops
from ..tasks import Fact, FactGraph, QATask, RejectedTask

if TYPE_CHECKING:
    from ..graph.concept_graph import ConceptGraph, ConceptNode, GraphView


# --- Structured-output model for obfuscation (Alg-10) ---------------------- #


class ObfuscatedQuestion(BaseModel):
    """The obfuscated question (Alg-10 ``obfuscate`` structured output)."""

    question: str


#: The WebSailor SailorFog-QA obfuscation policy (§7.1 line 265 【借鉴】). Embedded
#: verbatim in the obfuscation prompt so the rewrite is faithful to the source.
_OBFUSCATION_POLICY = (
    "Apply information obfuscation to raise initial uncertainty WITHOUT making "
    "the question unanswerable. Preserve the answerability — the precise answer "
    "must still resolve the obfuscated question.\n"
    "Policy mappings:\n"
    "- DATES -> fuzzy time period (e.g. 'early 2010s', 'the late 19th century');\n"
    "- PROPER NAMES -> initial or side-description (e.g. 'an institution founded "
    "by someone whose surname starts with F', 'a company whose name starts with "
    "M and trades in tech');\n"
    "- QUANTITIES -> qualitative phrasing (e.g. 'market share under 1%', "
    "'a single-digit percentage', 'fewer than ten').\n"
    "Do NOT remove or alter the underlying factual reasoning needed; only fuzz "
    "the surface identifiers that would give the answer away at a glance."
)


# --------------------------------------------------------------------------- #
# build_local_fact_graph (Alg-10, deterministic)                              #
# --------------------------------------------------------------------------- #


def build_local_fact_graph(facts: Sequence[Fact]) -> FactGraph:
    """Build the local fact graph from extracted ``(s, p, o)`` triples (Alg-10).

    Deterministic: entities are the union of subjects and objects appearing in
    ``facts`` (document order, de-duplicated); the facts themselves are the edges
    (§7.1 line 261). Returns an empty :class:`FactGraph` for empty input.
    """
    entities: list[str] = []
    seen: set[str] = set()
    for f in facts:
        for ent in (f.s, f.o):
            if ent and ent not in seen:
                seen.add(ent)
                entities.append(ent)
    return FactGraph(entities=entities, facts=list(facts))


# --------------------------------------------------------------------------- #
# obfuscate (Alg-10)                                                          #
# --------------------------------------------------------------------------- #


def obfuscate(question: str, ops: Ops) -> str:
    """Obfuscate ``question`` per the WebSailor policy table (§7.1 line 265 【借鉴】).

    A prompted LLM rewrite (``response_format=ObfuscatedQuestion``). The rewrite
    MUST preserve answerability — :func:`agent_write_qa`'s answer still resolves
    the obfuscated question; Phase F re-checks groundedness and solvability.
    """
    messages = [
        {
            "role": "system",
            "content": (
                "You obfuscate a multi-hop question to raise its initial "
                "uncertainty. The obfuscated question MUST remain answerable by "
                "the SAME answer as the original.\n" + _OBFUSCATION_POLICY
            ),
        },
        {"role": "user", "content": f"Original question:\n{question}"},
    ]
    result = ops.llm.chat(messages, response_format=ObfuscatedQuestion)
    if not isinstance(result, ObfuscatedQuestion):
        raise TypeError(
            f"obfuscate expected ObfuscatedQuestion, got {type(result).__name__}"
        )
    return result.question


# --------------------------------------------------------------------------- #
# synth_knowledge_qa (Alg-10)                                                 #
# --------------------------------------------------------------------------- #


def synth_knowledge_qa(
    node_set: Sequence["ConceptNode"],
    materials: Sequence[Material],
    G: "ConceptGraph | GraphView",
    ops: Ops,
) -> QATask | RejectedTask:
    """Synthesize a Knowledge QA task from retrieved materials (Alg-10 / §7.1).

    Steps (§7.1 lines 258–266):
      (1) extract fact triples from material (== WebSailor subgraph sampling);
      (2) build the local fact graph (entities + fact edges);
      (3) author a multi-hop ``(question, answer)`` from the fact graph;
      (4) obfuscate the question per the WebSailor policy table;
      (5) return :class:`QATask(question, answer, evidence=materials)`.

    No facts extracted OR empty ``materials`` -> :class:`RejectedTask`
    ``reason="no_facts"`` (a defensive second line behind Alg-9 feasibility;
    Phase F drops it on sight).
    """
    if not materials:
        return RejectedTask(
            reason="no_facts", task_type="Knowledge", node_set=list(node_set)
        )

    facts = agent_extract_facts(node_set, materials, ops)
    if not facts:
        return RejectedTask(
            reason="no_facts", task_type="Knowledge", node_set=list(node_set)
        )

    subgraph = build_local_fact_graph(facts)
    question, answer = agent_write_qa(subgraph, ops)
    question = obfuscate(question, ops)
    return QATask(question=question, answer=answer, evidence=list(materials))
