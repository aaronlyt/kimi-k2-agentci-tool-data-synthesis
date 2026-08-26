"""Phase F: quality / verifiability gate (Alg-13).

Realizes plan §2 / Alg-13 (reconstruction §8 lines 297–308). A conservative
four-predicate gate implementing the chapter-wide "robustly verifiable"
requirement (§4.2.3–§4.2.7):

  1. :func:`is_grounded`        — answer traceable in evidence / spec / images
    (anti-hallucination); LLM judge over the task + its carried material.
  2. :func:`is_solvable`        — a feasible solution trajectory exists; LLM judge.
  3. :func:`is_trivial_or_leaked` — rejects one-step-lookup answers and detected
    answer leakage in the question/evidence; LLM judge + a deterministic
    substring check of the answer against the obfuscated question.
  4. :func:`verifier_valid`     — DETERMINISTIC: the verifier (rule / LLM / code
    exec) can score the task.

``quality_gate`` drops a :class:`RejectedTask` first (synthesizer already
declined) and short-circuits to ``False`` on the first failed predicate.

Provenance: Phase F is entirely 【推断】 (reconstruction §8 line 297 "原文本节没
细写过滤"); it is the conservative reading of the verifiability requirement.

Boundary (plan §2 / Alg-13): each predicate is total — never raises on a
well-formed task; a predicate that cannot be evaluated returns ``False``
(conservative drop). This module depends on :class:`Ops` / :class:`LLMClient`
(Protocol) — NOT the concrete ``llm_client.py`` — so the client stays pluggable
per the locked architecture decision.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Sequence

from pydantic import BaseModel

from ..operators.interfaces import LLMClient, Material, Ops
from ..tasks import (
    CodingTask,
    QATask,
    RejectedTask,
    VisualReasoningTask,
)

_logger = logging.getLogger(__name__)


# --- LLM judge structured-output models (Alg-13) --------------------------- #


class GroundedJudge(BaseModel):
    is_grounded: bool


class SolvableJudge(BaseModel):
    is_solvable: bool


class TrivialLeakJudge(BaseModel):
    is_trivial_or_leaked: bool


# --- Prompt text helpers ---------------------------------------------------- #


def _evidence_text(evidence: Sequence[Material]) -> str:
    """Render a task's carried evidence (Material summaries) for the judges."""
    lines: list[str] = []
    for mat in evidence:
        body = getattr(mat, "summary", None) or getattr(mat, "markdown", "") or ""
        lines.append(f"- url: {getattr(mat, 'url', '')}\n  content: {body}".rstrip())
    return "\n".join(lines)


def _task_profile(task: Any) -> str:
    """Render a neutral, predicate-agnostic profile of ``task`` for the judges."""
    if isinstance(task, QATask):
        return (
            "Task type: Knowledge QA\n"
            f"Question:\n{task.question}\n\n"
            f"Answer:\n{task.answer}\n\n"
            f"Evidence:\n{_evidence_text(task.evidence)}"
        )
    if isinstance(task, CodingTask):
        spec = task.spec
        tests = "\n".join(
            f"- {t.name}: {t.test_code} (expected: {t.expected_output})"
            for t in task.tests
        )
        return (
            "Task type: Coding\n"
            f"Title: {spec.title}\n"
            f"Problem: {spec.problem_statement}\n"
            f"Function signature: {spec.function_signature}\n"
            f"Optimization objective: {spec.optimization_objective}\n"
            f"Example: {spec.example}\n\n"
            f"Tests:\n{tests}"
        )
    if isinstance(task, VisualReasoningTask):
        urls = "\n".join(f"- {img.url}" for img in task.images)
        return (
            "Task type: Visual Reasoning\n"
            f"Question:\n{task.question}\n\n"
            f"Images/charts:\n{urls}\n\n"
            f"Verifier attached: {task.verifier is not None}"
        )
    # RejectedTask or unknown — no usable profile.
    return f"Task type: unknown ({type(task).__name__})"


def _question_answer(task: Any) -> tuple[str, str]:
    """Return ``(question, answer)`` for the substring-leak check (Alg-13).

    Only :class:`QATask` carries an (obfuscated question, precise answer) pair;
    Coding has no question/answer and Vision has no answer field, so the
    deterministic leak check applies to Knowledge QA only (§8 line 305 — "对
    Knowledge 尤其").
    """
    if isinstance(task, QATask):
        return task.question, task.answer
    return "", ""


# --- LLM judge helper (total: exceptions -> False) ------------------------- #


def _llm_bool(
    ops: Ops,
    system_prompt: str,
    user_text: str,
    model_cls: type[BaseModel],
    attr: str,
) -> bool:
    """Run an LLM boolean judge; any failure (incl. refusal) -> ``False``.

    ``attr`` is the boolean field name on ``model_cls`` to read. Per Alg-13 each
    predicate must be total and conservatively drop on an unevaluable result. We
    log the failure at debug level (the pipeline degrades by dropping the task,
    not by crashing).
    """
    llm: LLMClient = ops.llm
    try:
        result = llm.chat(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_text},
            ],
            response_format=model_cls,
        )
    except Exception as exc:  # refusal / network / parse -> conservative drop.
        _logger.debug("LLM judge %s failed: %s", model_cls.__name__, exc)
        return False
    if not isinstance(result, model_cls):
        _logger.debug(
            "LLM judge %s returned %s", model_cls.__name__, type(result).__name__
        )
        return False
    return bool(getattr(result, attr))


# --------------------------------------------------------------------------- #
# The four predicates                                                         #
# --------------------------------------------------------------------------- #


def is_grounded(task: Any, ops: Ops) -> bool:
    """Is the task's answer/spec/question traceable to its carried evidence?

    LLM judge over the task + its carried material (Alg-13 / §8 line 303):
      - :class:`QATask`: the answer must be supported by ``task.evidence``;
      - :class:`CodingTask`: the spec + tests must be coherent and self-grounded
        (the task carries no repo reference at the gate, so we verify the tests
        actually exercise the stated spec);
      - :class:`VisualReasoningTask`: the question must reference the extracted
        images.
    """
    if isinstance(task, RejectedTask):
        return False
    if isinstance(task, QATask):
        if not task.evidence:
            return False
        prompt = (
            "Decide whether the given ANSWER is fully supported by the EVIDENCE. "
            "The answer must be traceable to the evidence (no hallucination, no "
            "unsupported claims). Return is_grounded=true only if every "
            "load-bearing fact in the answer is present in the evidence."
        )
    elif isinstance(task, CodingTask):
        prompt = (
            "Decide whether the given coding SPEC and its TESTS are coherent and "
            "mutually grounded: the tests must actually exercise the stated "
            "problem, function signature, and optimization objective, and the "
            "expected outputs must be consistent with a correct solution. Return "
            "is_grounded=true only if the spec/tests are internally consistent "
            "and self-supporting."
        )
    elif isinstance(task, VisualReasoningTask):
        if not task.images:
            return False
        prompt = (
            "Decide whether the given visual-reasoning QUESTION genuinely "
            "references the listed IMAGES/CHARTS (i.e. answering it requires "
            "inspecting them, not just world knowledge). Return is_grounded=true "
            "only if the question is grounded in the provided images."
        )
    else:
        return False
    return _llm_bool(ops, prompt, _task_profile(task), GroundedJudge, "is_grounded")


def is_solvable(task: Any, ops: Ops) -> bool:
    """Does a feasible solution trajectory exist for the task? (Alg-13 / §8 line 304).

    LLM judge: a competent agent could produce an answer / solution that the
    verifier would accept.
    """
    if isinstance(task, RejectedTask):
        return False
    if isinstance(task, QATask) and not task.answer:
        return False
    if isinstance(task, CodingTask) and not task.tests:
        return False
    if isinstance(task, VisualReasoningTask) and not task.images:
        return False
    prompt = (
        "Decide whether the given task has a FEASIBLE solution trajectory: a "
        "competent agent could plausibly produce a response the task's verifier "
        "would accept, using the evidence/images provided. Return is_solvable="
        "true only if a real solution path exists."
    )
    return _llm_bool(ops, prompt, _task_profile(task), SolvableJudge, "is_solvable")


def is_trivial_or_leaked(task: Any, ops: Ops) -> bool:
    """Is the task a one-step lookup OR does it leak the answer? (Alg-13 / §8 line 305).

    Returns ``True`` (drop the task) when EITHER:
      - the deterministic substring check finds the answer embedded in the
        obfuscated question (answer leakage — esp. for Knowledge QA), OR
      - the LLM judge flags the task as a one-step lookup or detects leakage.
    """
    if isinstance(task, RejectedTask):
        # RejectedTasks are dropped by quality_gate before any predicate; if this
        # is reached directly, treat as trivially droppable.
        return True

    # Deterministic leak check (case-insensitive) — QATask only. A bare
    # substring test (``a in q``) false-positives on short answers: a 2-char
    # answer like "no" / "go" would match inside question words ("know",
    # "going") and drop a valid task. A word-boundary regex matches the answer
    # only as a whole token (Alg-13 / §8 line 305).
    question, answer = _question_answer(task)
    if answer and question:
        a = answer.strip().lower()
        q = question.lower()
        if a and len(a) >= 2 and re.search(rf"\b{re.escape(a)}\b", q):
            return True

    prompt = (
        "Decide whether the given task is TRIVIAL or LEAKED. Return "
        "is_trivial_or_leaked=true if EITHER: (a) the task is a one-step lookup "
        "(the answer is obtainable by a single trivial search without multi-step "
        "reasoning), OR (b) the answer or its surface form is leaked in the "
        "question/evidence (e.g. the precise answer string appears verbatim, "
        "defeating the obfuscation). Otherwise return false."
    )
    return _llm_bool(
        ops, prompt, _task_profile(task), TrivialLeakJudge, "is_trivial_or_leaked"
    )


def verifier_valid(task: Any, ops: Ops) -> bool:
    """DETERMINISTIC: can the verifier score this task? (Alg-13 / §8 line 306).

      - :class:`CodingTask`: ``tests`` non-empty AND every test has executable-
        shaped ``test_code`` (non-empty stripped body) plus a non-empty
        ``expected_output``;
      - :class:`VisualReasoningTask`: ``task.verifier is not None`` (i.e.
        ``ops.code_exec_verifier`` was wired);
      - :class:`QATask`: ``answer`` non-empty (and single — the QA author prompt
        already demands an unambiguous answer).
    """
    if isinstance(task, RejectedTask):
        return False
    if isinstance(task, CodingTask):
        if not task.tests:
            return False
        for t in task.tests:
            if not (t.test_code and t.test_code.strip()):
                return False
            if not (t.expected_output and t.expected_output.strip()):
                return False
        return True
    if isinstance(task, VisualReasoningTask):
        return task.verifier is not None
    if isinstance(task, QATask):
        return bool(task.answer and task.answer.strip())
    return False


# --------------------------------------------------------------------------- #
# quality_gate (Alg-13)                                                       #
# --------------------------------------------------------------------------- #


def quality_gate(task: Any, ops: Ops) -> bool:
    """Run the four-predicate quality/verifiability gate (Alg-13 / §8 lines 302–307).

    Order (short-circuits to ``False`` on the first failure):
      0. :class:`RejectedTask` -> ``False`` (synthesizer already declined);
      1. :func:`verifier_valid` (cheap, total, deterministic — run first so a
         structurally unverifiable task never incurs an LLM round-trip; with
         ``code_exec_verifier=None`` every :class:`VisualReasoningTask` is
         doomed here without the three LLM judges below);
      2. :func:`is_grounded`;
      3. :func:`is_solvable`;
      4. :func:`is_trivial_or_leaked` (``True`` = drop).
    """
    if isinstance(task, RejectedTask):
        return False
    if not verifier_valid(task, ops):
        return False
    if not is_grounded(task, ops):
        return False
    if not is_solvable(task, ops):
        return False
    if is_trivial_or_leaked(task, ops):
        return False
    return True
