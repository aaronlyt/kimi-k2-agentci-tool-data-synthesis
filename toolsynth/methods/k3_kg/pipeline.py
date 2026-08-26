"""K3KGPipeline — the framework wiring for Kimi K3 §4.2.2 (registered ``k3-kg``).

Replaces the historical ``src/main.py``: ``build_ops`` becomes
:meth:`K3KGPipeline._build_ops` (the embedder now being the shared
``toolsynth.llm.OpenAICompatEmbedder``), and ``_serialize_task`` /
``_write_output`` become :meth:`K3KGPipeline.emit`. The algorithmic core
(:func:`~toolsynth.methods.k3_kg.phases.pipeline.kg_guided_task_synthesis`,
Alg-14) is untouched apart from its optional ``on_event`` trace hook.

The flow is non-linear (a background Phase-A thread + a B–F loop), so
``run()`` overrides the template: one coarse ``ctx.stage("kg-synthesis")``
wraps the orchestration while the ``on_event`` hook translates per-iteration
boundaries into the framework's uniform ``stages.jsonl`` records (same trace
shape as every other method). The five ``Ops`` operators are wrapped in
counting proxies so each run's ``summary.json`` carries llm / embed / search /
fetch / summarize call counts.

``SynthesisStalled`` (the Alg-14 drop-cap guard) is recorded (WARNING +
``stalled``/``tasks_accepted`` metrics) and RE-RAISED — the loud-failure
semantics of the historical CLI (which exited 2 with nothing serialized).
"""

from __future__ import annotations

import dataclasses
import json
import logging
import random
from collections import Counter
from pathlib import Path
from typing import Any, Optional

from toolsynth.core.context import RunContext, RunResult
from toolsynth.core.pipeline import BasePipeline
from toolsynth.core.registry import register_method
from toolsynth.llm.embedder import OpenAICompatEmbedder

from .config import K3KGConfig, _coerce_budget, _coerce_target_dist
from .operators.interfaces import Ops
from .operators.llm_client import OpenAILLMClient, build_openai_client
from .operators.summarizer import LLMMaterialSummarizer
from .operators.web_fetcher import JinaReaderWebFetcher
from .operators.web_searcher import DefaultWebSearcher
from .phases.pipeline import SynthesisStalled, kg_guided_task_synthesis
from .tasks import Task

_logger = logging.getLogger(__name__)

#: Trace-event → ``stages.jsonl`` provenance tag (Alg mapping from plan §2).
_EVENT_ALG = {
    "phase-a-start": "Alg-4..5",
    "phase-a-done": "Alg-4..5",
    "sample": "Alg-6",
    "query": "Alg-7",
    "retrieve": "Alg-8",
    "dispatch": "Alg-9",
    "synthesize": "Alg-10..12",
    "accepted": "Alg-14",
    "dropped": "Alg-13",
    "stalled": "Alg-14",
    "complete": "Alg-14",
}


class _CountingProxy:
    """Wrap one operator; every attribute-call increments ``counter[key]``.

    A transparent ``__getattr__`` delegate: the wrapped operator keeps its
    Protocol identity (structural typing), attribute reads pass through, and
    each call to a callable attribute counts once. Implemented at the pipeline
    layer so the migrated operator code stays untouched.
    """

    def __init__(self, inner: Any, counter: Counter, key: str) -> None:
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_counter", counter)
        object.__setattr__(self, "_key", key)

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._inner, name)
        if not callable(attr):
            return attr

        def counted(*args: Any, **kwargs: Any) -> Any:
            self._counter[self._key] += 1  # type: ignore[index]
            return attr(*args, **kwargs)

        return counted


@register_method
class K3KGPipeline(BasePipeline[list[Task]]):
    """Kimi K3 §4.2.2 KG-guided task synthesis as a ``toolsynth`` method."""

    name = "k3-kg"
    config_cls = K3KGConfig

    def __init__(
        self,
        config: K3KGConfig,
        *,
        ops: Optional[Ops] = None,
        code_exec_verifier: Optional[Any] = None,
    ) -> None:
        super().__init__(config)
        #: Injected ``Ops`` bundle (the test seam — a FakeOps drives the whole
        #: pipeline deterministically); ``None`` builds the real operator stack.
        self._injected_ops = ops
        self._code_exec_verifier = code_exec_verifier
        self._calls: Counter = Counter()

    # --- abstract-process bridge (non-linear flow: run() overrides) ----------

    def build_stages(self, ctx: RunContext):  # noqa: ARG002 - template unused
        """Unused: the B–F loop is not a stage list (see :meth:`run`)."""
        return []

    def _build_ops(self) -> Ops:
        """Assemble the :class:`Ops` bundle (historical ``build_ops``).

        The chat LLM client stays the migrated method-local
        :class:`OpenAILLMClient` (its ``.parse`` / ``response_format=Pydantic``
        semantics are richer than the framework ``chat_json`` path); the
        embedder is the shared :class:`OpenAICompatEmbedder`, reusing the chat
        client unless ``embed_base_url`` names a separate endpoint. The five
        operators are wrapped in :class:`_CountingProxy` for run metrics.
        """
        if self._injected_ops is not None:
            ops = self._injected_ops
        else:
            cfg = self.config.to_ops_config(
                code_exec_verifier=self._code_exec_verifier
            )
            shared = build_openai_client(cfg)
            llm = OpenAILLMClient(cfg, client=shared)
            if cfg.embed_base_url:
                embedder = OpenAICompatEmbedder(
                    cfg.embed_model,
                    api_key=cfg.embed_api_key or cfg.api_key,
                    base_url=cfg.embed_base_url,
                    timeout=cfg.fetch_timeout,
                )
            else:
                embedder = OpenAICompatEmbedder(cfg.embed_model, client=shared)
            ops = Ops(
                llm=llm,
                embedder=embedder,
                searcher=DefaultWebSearcher(cfg),
                fetcher=JinaReaderWebFetcher(cfg),
                summarizer=LLMMaterialSummarizer(llm),
                code_exec_verifier=cfg.code_exec_verifier,
                rng=random.Random(cfg.seed),
            )
        return dataclasses.replace(
            ops,
            llm=_CountingProxy(ops.llm, self._calls, "llm_calls"),
            embedder=_CountingProxy(ops.embedder, self._calls, "embed_calls"),
            searcher=_CountingProxy(ops.searcher, self._calls, "search_calls"),
            fetcher=_CountingProxy(ops.fetcher, self._calls, "fetch_calls"),
            summarizer=_CountingProxy(ops.summarizer, self._calls, "summarize_calls"),
        )

    def run(self, *, ctx: Optional[RunContext] = None) -> RunResult:
        """Run Phase A + the B–F loop (Alg-14) under the framework trace."""
        ctx = ctx if ctx is not None else RunContext(self.config)
        ops = self._build_ops()
        loop_state = {"iteration": 0}

        def on_event(name: str, payload: dict[str, Any]) -> None:
            if name == "iter-start":
                loop_state["iteration"] = payload.get("iteration", 0)
            prefix = f"iter-{loop_state['iteration']}-" if name not in (
                "phase-a-start", "phase-a-done", "iter-start", "complete"
            ) else ""
            with ctx.stage(f"{prefix}{name}", _EVENT_ALG.get(name)):
                if payload:
                    ctx.stage_note(**payload)

        cfg = self.config
        with ctx.stage("kg-synthesis", "Alg-4..14"):
            try:
                tasks = kg_guided_task_synthesis(
                    tuple(cfg.seed_concepts),
                    _coerce_target_dist(cfg.target_dist),
                    cfg.n_tasks,
                    ops,
                    budget=_coerce_budget(cfg.budget),
                    store=cfg.graph_store_dir,
                    min_nodes_before_sampling=cfg.min_nodes_before_sampling,
                    max_consecutive_drops=cfg.max_consecutive_drops,
                    p_joint=cfg.p_joint,
                    max_resample=cfg.max_resample,
                    concurrent=not cfg.sequential,
                    on_event=on_event,
                )
            except SynthesisStalled as err:
                # Loud failure (re-raised; the historical CLI exited non-zero
                # with nothing serialized) — but the stall metrics + summary
                # land on disk first so the run leaves an audit trail.
                _logger.warning("k3-kg synthesis stalled: %s", err)
                ctx.metric("stalled", True)
                ctx.metric("tasks_accepted", err.tasks_so_far)
                _record_call_metrics(ctx, self._calls)
                ctx.finalize([], payload=[])
                raise
        ctx.metric("tasks_accepted", len(tasks))
        for kind, count in Counter(type(t).__name__ for t in tasks).items():
            ctx.metric(f"tasks_{kind}", count)
        _record_call_metrics(ctx, self._calls)
        return ctx.finalize(self.emit(tasks, ctx), payload=tasks)

    # --- emit (historical _serialize_task / _write_output) --------------------

    def emit(self, state: list[Task], ctx: RunContext) -> list[Path]:
        """Serialize accepted tasks to JSONL with the ``task_kind`` discriminator."""
        out_path = self.config.resolved_out()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as handle:
            for task in state:
                handle.write(_serialize_task(task))
                handle.write("\n")
        return [ctx.artifact(out_path)]

    # --- CLI bridge -------------------------------------------------------------

    @classmethod
    def add_cli_args(cls, parser: Any) -> None:
        parser.add_argument(
            "--n-tasks", type=int, default=None,
            help="target accepted-task count (Alg-14 N_tasks; default 10)",
        )
        parser.add_argument(
            "--seed-concepts", default=None,
            help="comma-separated coarse-grained seed concepts (e.g. 'CS/AI,Math')",
        )
        parser.add_argument(
            "--seed", type=int, default=None,
            help="RNG seed for deterministic Phase-B / Phase-E sampling",
        )
        parser.add_argument(
            "--sequential", action="store_true",
            help="run Phase A to budget first, then the B–F loop (no background "
                 "thread); deterministic given a deterministic LLM",
        )
        parser.add_argument(
            "--store", default=None,
            help="graph checkpoint directory (overrides graph_store_dir); empty "
                 "string forces a cold start",
        )
        parser.add_argument(
            "--out", default=None,
            help="output JSONL path for synthesized tasks",
        )

    @classmethod
    def overrides_from_args(cls, args: Any) -> dict[str, Any]:
        overrides: dict[str, Any] = {}
        if args.n_tasks is not None:
            overrides["n_tasks"] = args.n_tasks
        if args.seed_concepts is not None:
            overrides["seed_concepts"] = [
                concept.strip()
                for concept in args.seed_concepts.split(",")
                if concept.strip()
            ]
        if args.seed is not None:
            overrides["seed"] = args.seed
        if args.sequential:
            overrides["sequential"] = True
        if args.store is not None:
            # Empty string = cold start (the historical --store "" semantics).
            overrides["graph_store_dir"] = args.store or None
        if args.out is not None:
            overrides["out"] = args.out
        return overrides


# --------------------------------------------------------------------------- #
# Serialization (historical main.py helpers, verbatim semantics)              #
# --------------------------------------------------------------------------- #


def _record_call_metrics(ctx: RunContext, calls: Counter) -> None:
    """Persist the counting-proxy totals as run metrics."""
    for key in ("llm_calls", "embed_calls", "search_calls", "fetch_calls",
                "summarize_calls"):
        ctx.metric(key, calls[key])


def _json_default(obj: Any) -> Any:
    """JSON fallback for cross-module payloads carried inside ``Task`` models.

    ``QATask.evidence`` holds :class:`~.operators.interfaces.Material`
    dataclasses; ``VisualReasoningTask.verifier`` holds a callable;
    ``RejectedTask.node_set`` may hold ``ConceptNode`` dataclasses. Pydantic's
    ``model_dump()`` (python mode) leaves ``Any``-typed cross-module objects
    as-is, so the JSON encoder needs explicit rules for them.
    """
    if dataclasses.is_dataclass(obj):
        return dataclasses.asdict(obj)
    if callable(obj):
        return getattr(obj, "__name__", "callable")
    raise TypeError(
        f"object of type {type(obj).__name__} is not JSON serializable"
    )


def _serialize_task(task: Task) -> str:
    """Serialize one ``Task`` to a JSON line with type discrimination."""
    payload = task.model_dump()
    payload["task_kind"] = type(task).__name__
    return json.dumps(payload, default=_json_default, ensure_ascii=False)


__all__ = ["K3KGPipeline"]
