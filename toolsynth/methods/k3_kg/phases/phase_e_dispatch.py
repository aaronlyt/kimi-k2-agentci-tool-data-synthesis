"""Phase E: per-instance task-type choice + synthesis dispatch (Alg-9).

Realizes plan §2 / Alg-9 (reconstruction §7 lines 233–251). "Choose one task type
per instance" (§7 line 235 【原文】): the task type is drawn from the target
task-type distribution, constrained by what the retrieved materials can support.
:synth:`synthesize_task` then routes to the matching synthesizer (Alg-10 / Alg-11
/ Alg-12).

Feasibility is authoritative HERE, not in the synthesizers: ``feasible_types`` is
the single gate that decides whether a type may be chosen; the ``RejectedTask``
returns inside Alg-10/11/12 are a defensive second line for the case where the
materials pass the coarse type check but turn out unusable at synthesis time
(e.g. ``code_repo`` present but no extractable spec). Phase F drops any
``RejectedTask``.

Boundary (plan §2 / Alg-9): ``feasible_types`` always returns at least
``{Knowledge}`` (text-grounded); an unsupported type raises
:class:`UnsupportedTaskType`; a synthesizer's ``RejectedTask`` is passed through
unchanged to Phase F (never raised, never retried here).
"""

from __future__ import annotations

import random
from typing import TYPE_CHECKING, Sequence

from ..config import TargetDist
from ..operators.interfaces import Material, Ops
from .phase_e_coding import synth_coding_task
from .phase_e_knowledge import synth_knowledge_qa
from .phase_e_vision import synth_vision_task
from ..tasks import Task

if TYPE_CHECKING:
    from ..graph.concept_graph import ConceptGraph, ConceptNode, GraphView


class UnsupportedTaskType(ValueError):
    """Raised when :func:`synthesize_task` receives a task type with no synthesizer."""


def feasible_types(materials: Sequence[Material]) -> set[str]:
    """The set of task types the retrieved materials can support (Alg-9 【推断】).

    Mapping (§7 line 239; Fig.9 material types):
      - any ``code_repo`` material -> ``Coding`` feasible;
      - any ``academic`` / ``blog`` material -> ``Knowledge`` feasible;
      - any material with ``image_urls`` -> ``Vision`` feasible;
    Always returns at least ``{Knowledge}`` so a non-empty material set never
    produces an empty feasibility (the synthesizer's ``RejectedTask`` is the
    second line). An empty material set still returns ``{Knowledge}`` — its
    synthesizer returns ``RejectedTask(reason="no_facts")`` and Phase F drops it.
    """
    types = {getattr(m, "type", None) for m in materials}
    out: set[str] = set()
    if "code_repo" in types:
        out.add("Coding")
    if types & {"academic", "blog"}:
        out.add("Knowledge")
    if any(getattr(m, "image_urls", None) for m in materials):
        out.add("Vision")
    out.add("Knowledge")  # always at least Knowledge-feasible.
    return out


def choose_task_type(
    node_set: Sequence["ConceptNode"],
    materials: Sequence[Material],
    target_dist: "TargetDist | None",
    rng: random.Random,
) -> str:
    """Choose one task type per instance, feasibility-constrained (Alg-9 / §7).

    Draws from ``target_dist.task_types`` restricted to :func:`feasible_types`.
    When the distribution is missing / has no feasible overlap, picks uniformly
    among the feasible types (which always includes ``Knowledge``).
    """
    feas = feasible_types(materials)
    if target_dist and target_dist.task_types:
        candidates = {
            t: float(w)
            for t, w in target_dist.task_types.items()
            if t in feas and float(w) > 0
        }
        if candidates:
            keys = list(candidates.keys())
            weights = [candidates[t] for t in keys]
            return rng.choices(keys, weights=weights, k=1)[0]
    # No usable distribution -> uniform among feasible (Knowledge guaranteed in).
    return rng.choice(sorted(feas))


def synthesize_task(
    task_type: str,
    node_set: Sequence["ConceptNode"],
    materials: Sequence[Material],
    G: "ConceptGraph | GraphView",
    ops: Ops,
) -> Task:
    """Dispatch to the matching synthesizer (Alg-9 / §7 lines 243–250).

    Returns a member of :data:`Task`. ``RejectedTask`` from a synthesizer passes
    through unchanged (Phase F drops it). Unknown ``task_type`` raises
    :class:`UnsupportedTaskType`.
    """
    if task_type == "Knowledge":
        return synth_knowledge_qa(node_set, materials, G, ops)
    if task_type == "Coding":
        return synth_coding_task(node_set, materials, G, ops)
    if task_type == "Vision":
        return synth_vision_task(node_set, materials, G, ops)
    raise UnsupportedTaskType(
        f"synthesize_task: no synthesizer for task type {task_type!r}"
    )
