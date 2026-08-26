"""Phase E: Coding task synthesizer (Alg-11).

Realizes plan §2 / Alg-11 (reconstruction §7.2 lines 271–281). The coding-domain
synthesizer: select ``code_repo``-typed materials, author a coding-problem spec
(function / module / optimization objective) grounded in the repo context, then
generate executable tests / reference behaviour for a verifiable reward. Returns
:class:`CodingTask(spec, tests, sandbox=True)`.

Provenance: coding-domain coverage and code-repo material are 【原文】/Fig.9; the
verifier/sandbox wiring is 【推断】 motivated by §4.2.3/§4.2.4 verifiability
(referenced, not implemented here).

Boundary (plan §2 / Alg-11): no ``code_repo`` material -> :class:`RejectedTask`
``reason="no_code_material"`` (Alg-9 ``feasible_types`` should already have
excluded Coding; this is the defensive second line). Tests must be executable —
Phase F runs ``verifier_valid``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

from ..operators.agent_ops import (
    agent_generate_verifiable_tests,
    agent_write_coding_problem,
)
from ..operators.interfaces import Material, Ops
from ..tasks import CodingTask, RejectedTask

if TYPE_CHECKING:
    from ..graph.concept_graph import ConceptGraph, ConceptNode, GraphView


def pick_code_materials(materials: Sequence[Material]) -> list[Material]:
    """Deterministically filter to ``code_repo``-typed materials (Alg-11)."""
    return [m for m in materials if getattr(m, "type", None) == "code_repo"]


def synth_coding_task(
    node_set: Sequence["ConceptNode"],
    materials: Sequence[Material],
    G: "ConceptGraph | GraphView",
    ops: Ops,
) -> CodingTask | RejectedTask:
    """Synthesize a verifiable Coding task from code-repo material (Alg-11 / §7.2).

    Steps (§7.2 lines 276–280):
      (1) select ``code_repo`` materials;
      (2) author a coding-problem spec grounded in the repo context;
      (3) generate executable tests / reference behaviour (verifiable reward);
      (4) return :class:`CodingTask(spec, tests, sandbox=True)`.

    No ``code_repo`` material -> :class:`RejectedTask` ``reason="no_code_material"``
    (Phase F drops it).
    """
    repo_ctx = pick_code_materials(materials)
    if not repo_ctx:
        return RejectedTask(
            reason="no_code_material",
            task_type="Coding",
            node_set=list(node_set),
        )

    spec = agent_write_coding_problem(node_set, repo_ctx, ops)
    tests = agent_generate_verifiable_tests(spec, repo_ctx, ops)
    return CodingTask(spec=spec, tests=tests, sandbox=True)
