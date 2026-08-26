"""Top-level orchestration: kg_guided_task_synthesis (Alg-14).

Realizes plan §2 / Alg-14 (reconstruction §2 lines 65–95; §0 line 14; §9 Mermaid
full flow; §11 lines 351–353). Phase A builds/evolves the persistent hierarchical
concept DAG; the B–F loop samples nodes per ``target_dist``, formulates queries,
retrieves real web materials, chooses one task type and synthesizes a task, then
filters it through the quality/verifiability gate. The two halves are decoupled
by graph snapshots (§2 line 95; §11 line 353).

Concurrency choice (plan §2 / Alg-14 【推断】):

  - **Concurrent** (default, ``concurrent=True``): Phase A runs in a background
    daemon :class:`threading.Thread` appending to the shared :class:`ConceptGraph`
    (all graph mutations and snapshots acquire its ``RLock``, so the B–F loop
    reads a consistent view). The loop re-snapshots each iteration. After the
    loop, a cooperative ``stop_event`` winds Phase A down at the next iteration
    boundary; the checkpoint stays on disk for the next run. This realizes the
    reconstruction's "self-evolving / continuously expand" decoupling (§2 line
    95; §11 line 353).
  - **Single-process** (``concurrent=False``): run Alg-4 to ``budget`` first,
    then the B–F loop over the finished graph — same code, sequential schedule.
    Use this when web/LLM rate limits make concurrent calls impractical, or for
    deterministic test harnesses.

Guards (both 【推断】, plan §2 / Alg-14):
  - ``min_nodes_before_sampling``: warm-up threshold before Phase B draws;
  - ``max_consecutive_drops``: Phase-F drop cap; exceeding it raises
    :class:`SynthesisStalled` (loud, not silent — the loop can never spin
    forever). Both default to ``None`` = disabled, recovering the source's
    unbounded behaviour (§3 line 116).

Boundary: empty ``node_set`` (graph still too small) -> skip and wait on Phase A
rather than counting a drop; empty ``materials`` -> ``feasible_types`` falls back
to ``Knowledge`` -> ``RejectedTask`` -> Phase F drops it -> the drop cap
eventually raises. Phase A exhausting ``budget`` while ``len(tasks) < N_tasks``
keeps sampling from the finished graph (the graph is reusable across batches).
"""

from __future__ import annotations

import logging
import sys
import threading
import time
from typing import Any, Callable, Optional, Sequence

from ..config import DEFAULT_P_JOINT, Budget, TargetDist
from ..graph.concept_graph import ConceptGraph
from ..operators.interfaces import Ops
from .phase_a_build import build_concept_graph
from .phase_b_sample import sample_nodes
from .phase_c_query import formulate_queries
from .phase_d_retrieve import retrieve_materials
from .phase_e_dispatch import choose_task_type, synthesize_task
from .phase_f_gate import quality_gate
from ..tasks import Task

_logger = logging.getLogger(__name__)

#: Optional progress observer (framework integration wiring, NOT part of
#: Alg-14): called from the B–F loop thread at phase / iteration boundaries
#: with an event name and a JSON-serializable payload. ``None`` (default)
#: keeps the migrated behaviour identical.
TraceHook = Callable[[str, dict[str, Any]], None]


class SynthesisStalled(RuntimeError):
    """Raised when the B–F loop drops ``max_consecutive_drops`` tasks in a row.

    Realizes the Alg-14 【推断】 drop cap — a loud failure so the loop never spins
    silently forever (e.g. all materials unusable, or the gate is too strict).
    """

    def __init__(self, drops: int, tasks_so_far: int, n_tasks: int) -> None:
        super().__init__(
            f"synthesis stalled: {drops} consecutive Phase-F drops after "
            f"{tasks_so_far}/{n_tasks} tasks accepted"
        )
        self.drops = drops
        self.tasks_so_far = tasks_so_far
        self.n_tasks = n_tasks


def kg_guided_task_synthesis(
    seed_concepts: Sequence[str],
    target_dist: Optional[TargetDist],
    N_tasks: int,
    ops: Ops,
    budget: Optional[Budget] = None,
    store: Optional[str] = None,
    *,
    min_nodes_before_sampling: Optional[int] = None,
    max_consecutive_drops: Optional[int] = None,
    p_joint: float = DEFAULT_P_JOINT,
    max_resample: Optional[int] = None,
    concurrent: bool = True,
    poll_interval: float = 0.5,
    on_event: Optional[TraceHook] = None,
) -> list[Task]:
    """Run the full KG-guided task-synthesis pipeline (Alg-14 / §2 lines 70–92).

    Args:
        seed_concepts: Coarse-grained seed set for Phase A (§3 line 112).
        target_dist: Target distribution (Phase B + Phase E marginals); ``None``
            -> uniform sampling.
        N_tasks: Target accepted-task count (loop termination, §2 line 75).
        ops: The :class:`Ops` bundle (Alg-1).
        budget: Optional Phase A expansion budget (Alg-4 【推断】); ``None`` =
            unbounded.
        store: Optional checkpoint directory. Phase A resumes from and
            checkpoints to it; on exit the graph is left on disk for reuse.
        min_nodes_before_sampling: Warm-up threshold in nodes (Alg-14 【推断】);
            ``None`` = no warm-up.
        max_consecutive_drops: Phase-F drop cap (Alg-14 【推断】); ``None`` = no
            cap (source's unbounded loop).
        p_joint: Joint-sampling probability forwarded to :func:`sample_nodes`
            (default ``DEFAULT_P_JOINT = 0.4``, §11 line 356).
        max_resample: Phase-B filter-miss redraws forwarded to
            :func:`sample_nodes`; ``None`` = no retries.
        concurrent: ``True`` (default) runs Phase A in a background thread;
            ``False`` runs Alg-4 to ``budget`` first, then the B–F loop.
        poll_interval: Sleep between warm-up / empty-node-set waits (seconds).
        on_event: Optional progress observer (integration wiring). Emitted
            events: ``phase-a-start`` / ``phase-a-done``; per B–F iteration
            ``iter-start`` / ``sample`` / ``query`` / ``retrieve`` /
            ``dispatch`` / ``synthesize`` / ``accepted`` / ``dropped``;
            ``stalled`` / ``complete``. Called only from the B–F loop thread
            (the background Phase A thread never emits).

    Returns:
        The list of accepted :class:`Task` objects (``len <= N_tasks``).

    Raises:
        SynthesisStalled: when ``max_consecutive_drops`` consecutive tasks are
            dropped at the Phase-F gate.
    """
    G = ConceptGraph.load(store)  # cold start (empty) when no checkpoint.

    def _emit(name: str, **payload: Any) -> None:
        if on_event is not None:
            on_event(name, payload)

    stop_event: Optional[threading.Event] = None
    phase_a_thread: Optional[threading.Thread] = None

    # Captured exc_info() from the background Phase A build, if it raised. A
    # daemon thread's uncaught exception is otherwise only dumped to stderr
    # (silent under-delivery); surfacing it via _logger after the join turns a
    # silent failure into a loud one. The run may still have produced partial
    # valid tasks, so the failure is logged, NOT re-raised.
    phase_a_error: list = []

    _emit("phase-a-start", concurrent=concurrent)
    if concurrent:
        # Phase A as a background, budget-bounded, checkpointing build appending
        # to the shared G (Alg-4; §2 line 95; §11 line 353).
        stop_event = threading.Event()

        def _phase_a_target() -> None:
            try:
                build_concept_graph(
                    seed_concepts, ops, budget, store, G, stop_event
                )
            except Exception:
                phase_a_error.append(sys.exc_info())

        phase_a_thread = threading.Thread(
            target=_phase_a_target,
            daemon=True,
            name="kg-guided-phase-a",
        )
        phase_a_thread.start()
    else:
        # Single-process alternative: run Alg-4 to budget first, then loop over
        # the finished graph (same code, sequential schedule).
        build_concept_graph(seed_concepts, ops, budget, store, G)

    def _phase_a_alive() -> bool:
        return phase_a_thread is not None and phase_a_thread.is_alive()

    # Warm-up: wait until the graph is large enough OR Phase A is done.
    if min_nodes_before_sampling is not None:
        while len(G.nodes) < min_nodes_before_sampling and _phase_a_alive():
            time.sleep(poll_interval)

    tasks: list[Task] = []
    drops = 0
    iteration = 0
    try:
        while len(tasks) < N_tasks:
            iteration += 1
            _emit("iter-start", iteration=iteration)
            snapshot = G.snapshot()  # consistent read view (Alg-3).
            node_set = sample_nodes(
                snapshot,
                target_dist,
                ops.rng,
                p_joint=p_joint,
                max_resample=max_resample,
            )
            if not node_set:
                # Graph still too small / unsamplable — wait on Phase A; do NOT
                # count a drop (Alg-14 boundary).
                if _phase_a_alive():
                    time.sleep(poll_interval)
                    continue
                # Phase A finished and the graph is empty: nothing to synthesize.
                if not snapshot.nodes:
                    break
                continue

            _emit(
                "sample", nodes=[getattr(node, "name", str(node)) for node in node_set]
            )
            queries = formulate_queries(snapshot, node_set, ops)
            _emit("query", n_queries=len(queries))
            materials = retrieve_materials(queries, ops)
            _emit("retrieve", n_materials=len(materials))
            task_type = choose_task_type(
                node_set, materials, target_dist, ops.rng
            )
            _emit("dispatch", task_type=str(task_type))
            task = synthesize_task(
                task_type, node_set, materials, snapshot, ops
            )
            _emit("synthesize", kind=type(task).__name__)

            if quality_gate(task, ops):
                tasks.append(task)
                drops = 0
                _emit("accepted", total=len(tasks))
            else:
                drops += 1
                _emit("dropped", drops=drops)
                if (
                    max_consecutive_drops is not None
                    and drops >= max_consecutive_drops
                ):
                    _emit("stalled", drops=drops, tasks_so_far=len(tasks))
                    raise SynthesisStalled(drops, len(tasks), N_tasks)
    finally:
        # On exit: stop Phase A (cooperative cancel) — the checkpoint on disk is
        # left intact for the next run (§11 line 353).
        if stop_event is not None:
            stop_event.set()
        if phase_a_thread is not None and phase_a_thread.is_alive():
            # Blocking join (no timeout) is safe: expand_node checks stop_event
            # between EACH external operator call, so a cancellation request is
            # serviced within roughly one external call (bounded by the per-call
            # httpx timeout) — the thread cannot hang mid-expansion.
            phase_a_thread.join()
        # Surface a background-thread failure loudly. Do NOT re-raise — the run
        # may have produced partial valid tasks before the failure.
        if phase_a_error:
            _logger.error(
                "Phase A background thread failed", exc_info=phase_a_error[0]
            )
        _emit("phase-a-done", error=bool(phase_a_error))

    _emit("complete", n_tasks=len(tasks))
    return tasks
