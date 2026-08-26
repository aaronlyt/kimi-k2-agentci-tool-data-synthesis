"""Task-type output schemas for the Phase E synthesizers (Alg-9 / Alg-10 / Alg-11 / Alg-12).

Realizes plan §5 Phase 2 ``tasks.py``: the Pydantic data models returned by the
three task synthesizers and the Phase-F droppable marker, plus the shared
helper models used across synthesizers and the gate.

Provenance (per plan §2):
  - ``QATask``           — Alg-10 / reconstruction §7.1 line 266 (``QATask(
    question=q, answer=a, evidence=materials)``). The Knowledge QA synthesizer.
  - ``CodingTask``       — Alg-11 / reconstruction §7.2 line 280 (``CodingTask(
    spec=spec, tests=tests, sandbox=True)``); ``sandbox=True`` is the §7.2 line
    280 【推断】 verifiable-reward wiring.
  - ``VisualReasoningTask`` — Alg-12 / reconstruction §7.3 line 290.
  - ``RejectedTask``     — plan §2 / Alg-9 / Alg-10 / Alg-11 / Alg-12 【推断】
    marker: the value synthesizers return when materials pass the coarse
    feasibility check but turn out unusable (no extractable facts / spec /
    images). It is a member of the ``Task`` union so ``synthesize_task`` stays
    total and ``quality_gate`` (Alg-13) drops it on sight without
    special-casing ``None``.
  - Helper models ``Candidate`` / ``Fact`` / ``CodingSpec`` / ``Test`` / ``Image``
    + ``FactGraph`` — plan §5 names ``tasks.py`` as their single home; Alg-2
    (``agent_ops.py``) re-imports the four it needs for its structured-output
    wrappers.

This module depends on ``pydantic`` ONLY (plan §5). Cross-module payloads —
``Material`` lists (``QATask.evidence``), the code-exec verifier callable
(``VisualReasoningTask.verifier``), and the sampled node set
(``RejectedTask.node_set``) — are carried as ``Any`` so this module never
imports the operator stack or the graph; the Phase-3 synthesizers construct
these models with the concrete objects.
"""

from __future__ import annotations

from typing import Any, Optional, Union

from pydantic import BaseModel, Field


# --------------------------------------------------------------------------- #
# Shared helper models (plan §5: tasks.py is their single home)               #
# --------------------------------------------------------------------------- #


class Candidate(BaseModel):
    """A proposed finer child concept (reconstruction §3 line 134 【原文】).

    Attributes:
        name: The finer concept name.
        gloss: A short gloss/definition used for dedup recall + embedding
            (Alg-4 / Alg-5 embed ``name + " " + gloss``).
    """

    name: str
    gloss: str = ""


class Fact(BaseModel):
    """A (subject, predicate, object) fact triple (§7.1 line 260 【借鉴】).

    The local fact graph's edges; the Knowledge QA synthesizer builds
    multi-hop questions over them.
    """

    s: str
    p: str
    o: str


class CodingSpec(BaseModel):
    """A coding-problem specification (§7.2 line 278 【原文 "coding domain" + 推断】).

    Carries the problem statement plus optional function signature /
    optimization objective / example, grounded in the retrieved repo context.
    """

    title: str
    problem_statement: str
    function_signature: str = ""
    optimization_objective: str = ""
    example: str = ""


class Test(BaseModel):
    """An executable test for a :class:`CodingSpec` (§7.2 line 279 【呼应 §4.2.3/§4.2.4】).

    ``test_code`` is the executable test body; ``expected_output`` is what a
    correct solution should produce (the verifiable reward signal).
    """

    name: str
    test_code: str
    expected_output: str


class Image(BaseModel):
    """An image/chart extracted from retrieved material (§7.3 line 289 【原文 + 推断】).

    Minimal URL carrier: ``extract_images_charts`` (Alg-12) wraps each
    ``Material.image_urls`` entry (scanned in Alg-8) as an ``Image``. The
    visual-question operator (Alg-2 ``agent_write_visual_q``) reads ``.url``.
    The reconstruction names no image fields; only ``url`` is required by the
    operator contract, so none other is invented.
    """

    url: str


class FactGraph(BaseModel):
    """Local fact graph for Knowledge QA (Alg-10 ``build_local_fact_graph``).

    Per §7.1 line 261: nodes are the entities appearing in the facts; edges are
    the ``(s, p, o)`` triples themselves. Exposes ``.facts`` so the
    ``agent_write_qa`` operator (Alg-2) and ``build_local_fact_graph`` (Alg-10)
    read a uniform attribute.
    """

    entities: list[str] = Field(default_factory=list)
    facts: list[Fact] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# Task-type output schemas (Alg-9 / Alg-10 / Alg-11 / Alg-12)                 #
# --------------------------------------------------------------------------- #


class QATask(BaseModel):
    """Knowledge / information-retrieval QA task (Alg-10 / §7.1 line 266).

    Attributes:
        question: The obfuscated multi-hop question (Alg-10 ``obfuscate``).
        answer: The precise answer, traceable to ``evidence`` (Phase F
            ``is_grounded``).
        evidence: The list of ``Material`` the answer is grounded in. Typed
            ``Any`` to keep this module pydantic-pure; holds
            ``interfaces.Material`` instances at runtime.
    """

    question: str
    answer: str
    evidence: list[Any] = Field(default_factory=list)


class CodingTask(BaseModel):
    """Coding task with an executable verifier (Alg-11 / §7.2 line 280).

    Attributes:
        spec: The coding-problem specification.
        tests: The executable tests / reference behaviour (verifiable reward).
        sandbox: ``True`` — tests execute in a sandbox (§7.2 line 280 【推断】).
    """

    spec: CodingSpec
    tests: list[Test] = Field(default_factory=list)
    sandbox: bool = True


class VisualReasoningTask(BaseModel):
    """Multi-step verifiable visual-reasoning task (Alg-12 / §7.3 line 290).

    Attributes:
        images: The images/charts extracted from material (Alg-12).
        question: A multi-step verifiable visual-reasoning question.
        verifier: The code-exec verifier callable (crop/scale/transform + code
            execution, 【呼应 §4.2.3】). Typed ``Any`` and injected via
            ``Ops.code_exec_verifier`` (Alg-1); ``None`` fails the gate
            (Alg-13 ``verifier_valid``) rather than emitting an unverifiable
            task.
    """

    images: list[Image] = Field(default_factory=list)
    question: str
    verifier: Optional[Any] = None


class RejectedTask(BaseModel):
    """Droppable marker for unusable materials (Alg-9 / Alg-10 / Alg-11 / Alg-12 【推断】).

    Returned by a synthesizer when the materials pass the coarse
    ``feasible_types`` check (Alg-9) but turn out unusable at synthesis time
    — no extractable facts (Alg-10), no code-repo material (Alg-11), or no
    images (Alg-12). A member of the :data:`Task` union so ``synthesize_task``
    stays total and ``quality_gate`` (Alg-13) drops it on sight without
    special-casing ``None``.

    Attributes:
        reason: A short machine-readable reason code (e.g. ``"no_facts"``).
        task_type: The synthesizer that produced it (``"Knowledge"`` /
            ``"Coding"`` / ``"Vision"``).
        node_set: The sampled node set carried for diagnostics; typed ``Any``
            (holds ``ConceptNode`` or node ids) so this module does not depend
            on the graph.
    """

    reason: str
    task_type: str
    node_set: list[Any] = Field(default_factory=list)


#: The union of all task-type outputs. Every Phase-E synthesizer returns a
#: member of this union; Phase F consumes it (Alg-9 / Alg-13 / Alg-14).
Task = Union[QATask, CodingTask, VisualReasoningTask, RejectedTask]
