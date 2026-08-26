"""Phase E: Vision task synthesizer (Alg-12).

Realizes plan §2 / Alg-12 (reconstruction §7.3 lines 283–293). Extracts
images/charts from retrieved material (reading ``Material.image_urls`` scanned in
Phase D), authors a multi-step verifiable visual-reasoning question over them,
and attaches the code-exec verifier (crop/scale/transform + code execution,
aligned to §4.2.3's visual-reasoning environment) injected through
``Ops.code_exec_verifier``.

Provenance: Vision is a 【原文】 task type (§7.3 line 283); the verifier mechanics
are 【推断】 aligned to §4.2.3 (referenced, not implemented).

Boundary (plan §2 / Alg-12): no images/charts -> :class:`RejectedTask`
``reason="no_images"`` (Alg-9 ``feasible_types`` should have excluded Vision
first; this is the defensive second line). ``ops.code_exec_verifier`` is a
callable injected via :class:`Ops`; when it is ``None``, ``verifier_valid``
(Alg-13) fails the task with a descriptive reason instead of the pipeline
emitting an unverifiable Vision task.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

from ..operators.agent_ops import agent_write_visual_q
from ..operators.interfaces import Material, Ops
from ..tasks import Image, RejectedTask, VisualReasoningTask

if TYPE_CHECKING:
    from ..graph.concept_graph import ConceptGraph, ConceptNode, GraphView


def extract_images_charts(materials: Sequence[Material]) -> list[Image]:
    """Wrap each material image URL as an :class:`Image` (Alg-12, deterministic).

    Phase D (Alg-8 ``scan_image_urls``) already scanned the fetched markdown into
    :attr:`Material.image_urls`; this wraps those URLs as :class:`Image` records
    in document order, de-duplicated by URL (first occurrence wins). The
    ``agent_write_visual_q`` operator (Alg-2) reads ``.url``.
    """
    seen: set[str] = set()
    images: list[Image] = []
    for m in materials:
        for url in getattr(m, "image_urls", None) or []:
            if url and url not in seen:
                seen.add(url)
                images.append(Image(url=url))
    return images


def synth_vision_task(
    node_set: Sequence["ConceptNode"],
    materials: Sequence[Material],
    G: "ConceptGraph | GraphView",
    ops: Ops,
) -> VisualReasoningTask | RejectedTask:
    """Synthesize a multi-step verifiable Vision task (Alg-12 / §7.3).

    Steps (§7.3 lines 288–292):
      (1) extract images/charts from material;
      (2) author a multi-step verifiable visual-reasoning question;
      (3) attach the code-exec verifier (``ops.code_exec_verifier``, §4.2.3).

    No images -> :class:`RejectedTask` ``reason="no_images"`` (Phase F drops it).
    """
    imgs = extract_images_charts(materials)
    if not imgs:
        return RejectedTask(
            reason="no_images", task_type="Vision", node_set=list(node_set)
        )
    question = agent_write_visual_q(node_set, imgs, ops)
    return VisualReasoningTask(
        images=imgs,
        question=question,
        verifier=ops.code_exec_verifier,
    )
