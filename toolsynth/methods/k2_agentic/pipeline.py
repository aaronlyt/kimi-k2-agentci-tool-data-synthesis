"""K2AgenticPipeline — the FUSION end-to-end driver (Alg-14, Kimi K2 §3.1.1).

Ported from ``k2-agentic/src/k2_agentic/pipeline.py`` (the
``kimi_k2_agentic_synthesis`` 4-stage orchestration + ``PipelineDeps`` +
the hybrid env routing) onto the framework:

* :class:`PipelineDeps` keeps its historical shape — every external
  dependency (LLM role adapters, student scorer, emitter, K8s client,
  seed inputs) + the scalar hyperparameters in one injectable object —
  but the 10 historical ``typing.Protocol`` role interfaces RETIRE: the
  chat roles are the method's DeepSeek adapters over one
  :class:`~toolsynth.llm.BaseLLMClient`, the student is the core
  :class:`~toolsynth.llm.LocalCausalLMNLLScorer`, the response emitter
  is the core :class:`~toolsynth.environment.LLMOutcomeResponseEmitter`.
* the 4-stage orchestration becomes :class:`BasePipeline` stages traced
  through ``ctx.stage(name, "Alg-N")`` — ``stages.jsonl`` records
  ``stage1.ingest_real_mcp`` → … → ``stage4.rejection_sample`` (the
  historical runner's monkey-patch ``StageLog`` instrumentation, native).
* ``emit`` writes the accepted corpus in the HISTORICAL runner format —
  one JSONL record per accepted trajectory,
  ``{task, domain, difficulty, n_messages, final_state, messages}`` — to
  ``<run_dir>/corpus.jsonl``; every judged rollout (accepted + rejected)
  is appended to the ``debug/rollouts.jsonl`` stream via ``ctx.append``
  (the historical runner's ``_ROLLOUTS`` monkey-patch, native).
* the historical smoke monkey-patches become config switches:
  ``TARGETS_REAL = 0`` → ``smoke_targets_real=0``; the TF-IDF embedding
  patch → ``embed_backend="tfidf"``; the rollouts logging patch →
  ``ctx.append("rollouts", ...)``.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

from toolsynth.core.config import LLMSettings, MethodConfig
from toolsynth.core.context import RunContext
from toolsynth.core.io import write_jsonl
from toolsynth.core.registry import register_method
from toolsynth.environment.real_sandbox import K8sSandbox, K8sSandboxLike, RealSandbox
from toolsynth.environment.world_model import (
    LLMOutcomeResponseEmitter,
    WorldModelSimulator,
)
from toolsynth.llm.base import BaseLLMClient
from toolsynth.llm.local_nll import BaseNLLErrorScorer
from toolsynth.llm.openai_compat import OpenAICompatLLMClient
from toolsynth.core.pipeline import BasePipeline, BaseStage
from toolsynth.schemas.agent import Agent
from toolsynth.schemas.tool_spec import ToolSpec
from toolsynth.schemas.trajectory import SANDBOX_DOMAINS, Task, Trajectory

from .adapters.deepseek import build_deepseek_adapters
from .config import K2AgenticConfig
from .fixtures import FakeK8sSandbox, load_seed
from .stages import (
    assemble_repository,
    build_context_tree,
    generate_agents,
    generate_tasks,
    ingest_real_mcp,
    rejection_sample,
    rejection_sample_with_reason,
    synthesize_tools,
)
from .stages.rollout import Environment, generate_trajectory
from .stages.rule_bridge import rule_layer as _rule_layer

# Doc/ancestor-stated counts (plan §2 Alg-14 hyperparameters).
# ``[paper, kimi-k2.md §3.1.1 line 262]`` ("over 20,000 synthetic tools").
TARGETS_SYNTH: int = 20000
# Reconstruction-doc driver §5 line 412 default (the doc's "thousands"
# rendered concrete; a tagged reconstruction-doc default, NOT paper-stated
# as a count). Injectable via :class:`PipelineDeps`.
DEFAULT_N_AGENTS: int = 1000


# =====================================================================
# PipelineDeps — every dependency + external input, in one place
# =====================================================================


@dataclass
class PipelineDeps:
    """Bundle every dependency the end-to-end driver needs (Alg-14).

    The historical ``k2_agentic.pipeline.PipelineDeps`` with the retired
    protocol types replaced by their concrete rebased bindings. The
    driver is pure orchestration — every external touch (LLM calls, K8s
    client, external data sources, the student scorer) goes through this
    object, so tests inject a scripted client / fake sandbox / fake
    student and nothing else changes.

    * the two external data sources — ``github_repos`` (real MCP) and
      ``api_related_docs`` (ToolACE Speciation source);
    * the role adapters (the historical 8 chat protocols + the student
      scorer — see the module docstring for the rebase map);
    * the K8s sandbox client for the hybrid real-execution path;
    * the scalar hyperparameters the doc does NOT fix as constants
      (all ``[UNRESOLVED]``, required);
    * the smoke switches (the historical runner monkey-patches).
    """

    # --- external data sources (Stage 1) -----------------------------------
    # ``[paper]`` (kimi-k2.md §3.1.1 line 262): the curated MCP repo URL
    # list; the doc names no specific repos.
    github_repos: Iterable[str]
    # ``[ToolACE §2.1 Speciation]``: API-related raw docs from pretraining
    # data. ``[UNRESOLVED — pipeline_reconstruction.md §7 row
    # "context-tree source": the exact pretraining corpus slice is not
    # available]``; the caller supplies a curated stand-in.
    api_related_docs: Iterable[str]

    # --- Stage-1 role adapters ----------------------------------------------
    tool_spec_synthesizer: Any
    context_tree_extractor: Any

    # --- Stage-2 role adapters + student ------------------------------------
    prompt_synthesizer: Any
    student_model: BaseNLLErrorScorer
    task_generator: Any

    # --- Stage-3 role adapters ----------------------------------------------
    teacher_model: BaseLLMClient
    user_model: Any
    response_emitter: Any

    # --- Stage-4 role adapter -----------------------------------------------
    judge: Any

    # --- hybrid real-execution (Alg-12) ------------------------------------
    # ``[paper, kimi-k2.md §3.2.1]``: the K8s sandbox client (>10000
    # concurrent instances). Required even for non-coding runs because
    # the env-routing predicate routes coding/SWE tasks through it.
    k8s_sandbox: K8sSandboxLike

    # --- scalar hyperparameters the doc does NOT fix -----------------------
    # All ``[UNRESOLVED]`` per their owning algorithms' notes; required,
    # no invented defaults (the same fields the historical PipelineDeps
    # required).

    # Alg-9 — student-loss learnable band. ``[UNRESOLVED — ToolACE §2.2.2
    # calibrates these per-student]``.
    loss_lower: float
    loss_upper: float

    # Alg-6 — coverage balance ratio. ``[UNRESOLVED — §1.3 line 157]``.
    coverage_balance_ratio: float

    # Alg-13 — PA threshold τ. ``[UNRESOLVED — §4 line 399 / §7 row
    # "judge vote threshold & criteria"]``.
    tau_process_accuracy: float

    # Alg-14 — proposal draws per task K. ``[UNRESOLVED — §5 line 412]``.
    n_traj_per_task: int

    # Alg-12 — turn cap T. ``[UNRESOLVED — §3.4 line 349]``.
    max_turns: int

    # Alg-12 (multi-step) — per-turn tool-call cap (inner loop bound).
    # ``[UNRESOLVED — ToolACE §2.2.1 "target turn length"]``.
    max_tool_steps: int

    # Alg-9 — tasks per agent N. ``[UNRESOLVED — §7 row "n_tasks per
    # agent"]``.
    n_tasks_per_agent: int

    # Alg-7 / Alg-11 — ZeroSearch schedule length m (DATASET_SIZE).
    # ZeroSearch default ``200`` (ancestor paper.md §3.4 line 94),
    # retargeted to dataset size.
    m: int = 200

    # Alg-8 — agent count. Reconstruction-doc driver §5 line 412 default.
    n_agents: int = DEFAULT_N_AGENTS

    # Alg-5 — synthetic-tool target count. ``[paper, kimi-k2.md §3.1.1
    # line 262]`` ("over 20,000 synthetic tools").
    targets: int = TARGETS_SYNTH

    # Optional RNG seed for reproducible runs.
    seed: Optional[int] = None

    # --- smoke switches (the historical runner monkey-patches, native) -----
    # Historical patch #1: ``TARGETS_REAL = 0`` (the paper's 3000-real-tool
    # floor is unreachable at small scale).
    smoke_targets_real: int = 0
    # Historical patch #2: the TF-IDF embedding stand-in.
    embed_backend: str = "tfidf"

    # --- context-tree caps (core ContextTree constructor) -------------------
    context_tree_max_depth: int = 4
    context_tree_max_children: int = 16


# =====================================================================
# The stages (Alg-3 → Alg-13; flat, in execution order)
# =====================================================================


class _DepsStage(BaseStage[dict]):
    """Base for the driver stages: unpacks ``state["deps"]``."""

    deps_attr = "deps"

    def run(self, state: dict, ctx: RunContext) -> dict:
        raise NotImplementedError


class Stage1IngestRealMcp(_DepsStage):
    """Alg-3 — real-MCP tool ingestion (paper floor via ``smoke_targets_real``)."""

    name = "stage1.ingest_real_mcp"
    alg_id = "Alg-3"

    def run(self, state: dict, ctx: RunContext) -> dict:
        deps: PipelineDeps = state["deps"]
        real = ingest_real_mcp(
            deps.github_repos,
            deps.tool_spec_synthesizer,
            targets_real=deps.smoke_targets_real,
        )
        state["real_tools"] = real
        ctx.metric("n_real_tools", len(real))
        return state


class Stage1BuildContextTree(_DepsStage):
    """Alg-4 — ToolACE Speciation context tree (core ContextTree)."""

    name = "stage1.build_context_tree"
    alg_id = "Alg-4"

    def run(self, state: dict, ctx: RunContext) -> dict:
        deps: PipelineDeps = state["deps"]
        tree = build_context_tree(
            deps.api_related_docs,
            deps.context_tree_extractor,
            max_depth=deps.context_tree_max_depth,
            max_children_per_node=deps.context_tree_max_children,
        )
        state["context_tree"] = tree
        ctx.metric("n_tree_nodes", len(tree.all_nodes()))
        return state


class Stage1SynthesizeTools(_DepsStage):
    """Alg-5 — ToolACE Adaptation + Evolution (rule gate via the bridge)."""

    name = "stage1.synthesize_tools"
    alg_id = "Alg-5"

    def run(self, state: dict, ctx: RunContext) -> dict:
        deps: PipelineDeps = state["deps"]
        # Alg-5 — rule_checker wired to the core ToolACE-DLV rule layer
        # through the dual-arity bridge (the plan §5 DAG note line 846 —
        # the single forward reference the bridge resolves).
        synth = synthesize_tools(
            state["context_tree"],
            example_buffer=[],
            targets=deps.targets,
            synthesizer=deps.tool_spec_synthesizer,
            rule_checker=lambda spec: _rule_layer(spec),
        )
        state["synth_tools"] = synth
        ctx.metric("n_synth_tools", len(synth))
        return state


class Stage1AssembleRepository(_DepsStage):
    """Alg-6 — dedup + t-SNE coverage check (embed backend switch)."""

    name = "stage1.assemble_repository"
    alg_id = "Alg-6"

    def run(self, state: dict, ctx: RunContext) -> dict:
        deps: PipelineDeps = state["deps"]
        repo = assemble_repository(
            state["real_tools"],
            state["synth_tools"],
            coverage_balance_ratio=deps.coverage_balance_ratio,
            embed_backend=deps.embed_backend,  # type: ignore[arg-type]
        )
        state["repo"] = repo
        state["repo_indexed"] = _index_repo(repo)
        ctx.metric("n_repo_tools", len(repo))
        return state


class Stage2GenerateAgents(_DepsStage):
    """Alg-8 — ToolLLM I1/I2/I3 agent sampling + system-prompt synthesis."""

    name = "stage2.generate_agents"
    alg_id = "Alg-8"

    def run(self, state: dict, ctx: RunContext) -> dict:
        deps: PipelineDeps = state["deps"]
        agents = generate_agents(state["repo"], deps.n_agents, deps.prompt_synthesizer)
        state["agents"] = agents
        ctx.metric("n_agents", len(agents))
        return state


class Stage2GenerateTasks(_DepsStage):
    """Alg-9 — ToolACE self-guided complication + rubric + hallucination filter."""

    name = "stage2.generate_tasks"
    alg_id = "Alg-9"

    def run(self, state: dict, ctx: RunContext) -> dict:
        deps: PipelineDeps = state["deps"]
        tasks_by_agent: list[tuple[Agent, list[Task]]] = [
            (
                agent,
                generate_tasks(
                    agent,
                    deps.n_tasks_per_agent,
                    deps.student_model,
                    deps.task_generator,
                    loss_lower=deps.loss_lower,
                    loss_upper=deps.loss_upper,
                ),
            )
            for agent in state["agents"]
        ]
        state["tasks_by_agent"] = tasks_by_agent
        ctx.metric("n_tasks", sum(len(ts) for _a, ts in tasks_by_agent))
        return state


class Stage3GenerateTrajectories(_DepsStage):
    """Alg-12 — rollouts over ``(agent, task)`` pairs, env-routed per task."""

    name = "stage3.generate_trajectory"
    alg_id = "Alg-12"

    def run(self, state: dict, ctx: RunContext) -> dict:
        deps: PipelineDeps = state["deps"]
        dataset_index = state.get("dataset_index_stream")
        if dataset_index is None:
            dataset_index = itertools.count(start=0, step=1)
            state["dataset_index_stream"] = dataset_index
        rollouts: list[Trajectory] = []
        for agent, task_list in state["tasks_by_agent"]:
            for task in task_list:
                # Route env by fidelity-sensitivity (reconstruction §3.3
                # lines 336–340; ``[paper]`` line 276 verbatim predicate).
                env = _route_env(task, deps, state["repo_indexed"], dataset_index)
                for _ in range(deps.n_traj_per_task):
                    rollouts.append(
                        generate_trajectory(
                            agent,
                            task,
                            env,
                            deps.max_turns,
                            user_model=deps.user_model,
                            teacher=deps.teacher_model,
                            max_tool_steps=deps.max_tool_steps,
                        )
                    )
        state["rollouts"] = rollouts
        ctx.metric("n_rollouts", len(rollouts))
        return state


class Stage4RejectionSample(_DepsStage):
    """Alg-13 — the acceptance test A over every rollout (corpus assembly)."""

    name = "stage4.rejection_sample"
    alg_id = "Alg-13"

    def run(self, state: dict, ctx: RunContext) -> dict:
        deps: PipelineDeps = state["deps"]
        corpus: list[Trajectory] = []
        n_rejected = 0
        for traj in state["rollouts"]:
            accepted, reason = rejection_sample_with_reason(
                traj,
                deps.judge,
                tau_process_accuracy=deps.tau_process_accuracy,
                repo_indexed=state["repo_indexed"],
            )
            # The historical runner's rollout logging (accepted + rejected)
            # to ``debug/rollouts.jsonl`` — now native via ``ctx.append``.
            ctx.append("rollouts", {**_traj_to_record(traj), "accepted": accepted})
            if not accepted:
                # Separate observability stream: WHICH of the three Alg-13
                # layers rejected (rollout records keep their historical
                # shape — the golden fixtures pin it).
                ctx.append("rejections", reason)
                n_rejected += 1
            else:
                corpus.append(traj)
        state["corpus"] = corpus
        ctx.metric("n_accepted", len(corpus))
        ctx.metric("n_rejected", n_rejected)
        return state


# =====================================================================
# The pipeline
# =====================================================================


def _build_llm_client(settings: LLMSettings) -> OpenAICompatLLMClient:
    return OpenAICompatLLMClient(
        base_url=settings.base_url,
        api_key=settings.api_key,
        model_id=settings.model,
        timeout=settings.timeout,
        sdk_max_retries=settings.max_retries,
    )


@register_method
class K2AgenticPipeline(BasePipeline[dict]):
    """The K2 agentic tool-data synthesis driver (§3.1.1 / Alg-14).

    Linear 8-stage run (traced ``stage1.ingest_real_mcp`` → … →
    ``stage4.rejection_sample``); ``emit`` writes the accepted corpus in
    the historical runner record format. ``setup`` assembles
    :class:`PipelineDeps` from the config (LLM client → the 8 DeepSeek
    role adapters + the core emitter; the core ``LocalCausalLMNLLScorer``
    student; the sandbox client) unless the caller injects ``deps`` (or a
    ``client`` / ``student_model`` / ``k8s_sandbox``) — the injection
    seams the golden tests use.
    """

    name = "k2-agentic"
    config_cls = K2AgenticConfig

    def __init__(
        self,
        config: MethodConfig,
        *,
        deps: Optional[PipelineDeps] = None,
        client: Optional[BaseLLMClient] = None,
        student_model: Optional[BaseNLLErrorScorer] = None,
        k8s_sandbox: Optional[K8sSandboxLike] = None,
    ) -> None:
        super().__init__(config)
        self._injected_deps = deps
        self._injected_client = client
        self._injected_student = student_model
        self._injected_k8s = k8s_sandbox

    # --- abstract-process overrides ------------------------------------------

    def setup(self, ctx: RunContext) -> dict:
        config: K2AgenticConfig = self.config  # type: ignore[assignment]
        deps = self._injected_deps
        if deps is None:
            deps = self._assemble_deps(config)
        state: dict[str, Any] = {"deps": deps}
        return state

    def build_stages(self, ctx: RunContext) -> Sequence[BaseStage[dict]]:
        return [
            Stage1IngestRealMcp(),
            Stage1BuildContextTree(),
            Stage1SynthesizeTools(),
            Stage1AssembleRepository(),
            Stage2GenerateAgents(),
            Stage2GenerateTasks(),
            Stage3GenerateTrajectories(),
            Stage4RejectionSample(),
        ]

    def emit(self, state: dict, ctx: RunContext) -> list[Path]:
        config: K2AgenticConfig = self.config  # type: ignore[assignment]
        records = [_traj_to_record(t) for t in state.get("corpus", [])]
        path = write_jsonl(config.resolved_out(), records)
        return [ctx.artifact(path)]

    # --- dependency assembly --------------------------------------------------

    def _assemble_deps(self, config: K2AgenticConfig) -> PipelineDeps:
        """Build :class:`PipelineDeps` from the config (the historical
        ``runner.run.build_pipeline_deps``)."""
        seed = load_seed(config.resolved_seed_path())
        github_repos = config.github_repos or seed["github_repos"]
        api_docs = config.api_related_docs or seed["api_docs"]

        client = self._injected_client
        if client is None:
            client = _build_llm_client(config.llm)
        adapters = build_deepseek_adapters(
            client,
            teacher_temperature=config.teacher_temperature,
            role_temperature=config.role_temperature,
        )
        student = self._injected_student
        if student is None:
            # The core LocalCausalLMNLLScorer replaces the historical
            # QwenStudentModel (same loader probing; torch/transformers
            # stay lazy inside the scorer).
            from toolsynth.llm.local_nll import LocalCausalLMNLLScorer

            student = LocalCausalLMNLLScorer(
                config.qwen_student_path, device=config.device
            )
        k8s = self._injected_k8s
        if k8s is None:
            k8s = K8sSandbox() if config.k8s_sandbox else FakeK8sSandbox()
        return PipelineDeps(
            github_repos=github_repos,
            api_related_docs=api_docs,
            student_model=student,
            response_emitter=LLMOutcomeResponseEmitter(client),
            k8s_sandbox=k8s,
            loss_lower=config.loss_lower,
            loss_upper=config.loss_upper,
            coverage_balance_ratio=config.coverage_balance_ratio,
            tau_process_accuracy=config.tau_process_accuracy,
            n_traj_per_task=config.n_traj_per_task,
            max_turns=config.max_turns,
            max_tool_steps=config.max_tool_steps,
            n_tasks_per_agent=config.n_tasks_per_agent,
            m=config.m,
            n_agents=config.n_agents,
            targets=config.targets,
            seed=config.seed,
            smoke_targets_real=config.smoke_targets_real,
            embed_backend=config.embed_backend,
            context_tree_max_depth=config.context_tree_max_depth,
            context_tree_max_children=config.context_tree_max_children,
            **adapters,
        )

    # --- CLI bridge -------------------------------------------------------------

    @classmethod
    def add_cli_args(cls, parser: Any) -> None:
        parser.add_argument("--targets", type=int, default=None,
                            help="Alg-5 synthetic-tool count [UNRESOLVED scale]")
        parser.add_argument("--agents", type=int, default=None, help="n_agents")
        parser.add_argument("--tasks-per-agent", type=int, default=None)
        parser.add_argument("--traj-per-task", type=int, default=None, help="K rollouts per task")
        parser.add_argument("--max-turns", type=int, default=None)
        parser.add_argument("--max-tool-steps", type=int, default=None)
        parser.add_argument("--m", type=int, default=None,
                            help="Alg-7 ZeroSearch schedule length")
        parser.add_argument("--coverage-balance-ratio", type=float, default=None)
        parser.add_argument("--tau-process-accuracy", type=float, default=None)
        parser.add_argument("--loss-lower", type=float, default=None)
        parser.add_argument("--loss-upper", type=float, default=None)
        parser.add_argument("--qwen-path", dest="qwen_student_path", default=None,
                            help="local StudentModel checkpoint path")
        parser.add_argument("--seed-path", default=None, help="seed JSON path")
        parser.add_argument("--smoke-targets-real", type=int, default=None,
                            help="Alg-3 real-tool floor (0 = smoke, 3000 = paper)")
        parser.add_argument("--embed-backend",
                            choices=["tfidf", "sentence-transformers"], default=None)
        parser.add_argument("--out", default=None, help="corpus JSONL path")

    @classmethod
    def overrides_from_args(cls, args: Any) -> dict[str, Any]:
        return {
            k: v
            for k, v in {
                "targets": getattr(args, "targets", None),
                "n_agents": getattr(args, "agents", None),
                "n_tasks_per_agent": getattr(args, "tasks_per_agent", None),
                "n_traj_per_task": getattr(args, "traj_per_task", None),
                "max_turns": getattr(args, "max_turns", None),
                "max_tool_steps": getattr(args, "max_tool_steps", None),
                "m": getattr(args, "m", None),
                "coverage_balance_ratio": getattr(args, "coverage_balance_ratio", None),
                "tau_process_accuracy": getattr(args, "tau_process_accuracy", None),
                "loss_lower": getattr(args, "loss_lower", None),
                "loss_upper": getattr(args, "loss_upper", None),
                "qwen_student_path": getattr(args, "qwen_student_path", None),
                "seed_path": getattr(args, "seed_path", None),
                "smoke_targets_real": getattr(args, "smoke_targets_real", None),
                "embed_backend": getattr(args, "embed_backend", None),
                "out": getattr(args, "out", None),
            }.items()
            if v is not None
        }


# =====================================================================
# Helpers (named in the §5 pseudocode)
# =====================================================================


def _index_repo(repo: Sequence[ToolSpec]) -> dict[str, ToolSpec]:
    """Return the ``name → ToolSpec`` map used by the simulator + rule layer.

    Plan §2 line 652 boundary condition: ``repo_indexed(repo)`` builds the
    ``name → ToolSpec`` map. The :class:`ToolSpec` ``name`` is unique
    post-:func:`assemble_repository` (Alg-6 deduplicates; Alg-3 resolves
    name collisions by longest description), so this is a plain dict
    build. A name collision here indicates Alg-6 dedup let a duplicate
    through — we keep the first occurrence (deterministic) so the driver
    does not crash on a corrupted repo.
    """
    indexed: dict[str, ToolSpec] = {}
    for spec in repo:
        if spec.name not in indexed:
            indexed[spec.name] = spec
    return indexed


def _route_env(
    task: Task,
    deps: PipelineDeps,
    repo_indexed: dict[str, ToolSpec],
    dataset_index_stream: Iterable[int],
) -> Environment:
    """Return the env for ``task``: RealSandbox for coding/SWE, sim otherwise.

    Reconstruction §3.3 lines 328–343 (``[paper]`` line 276 verbatim):
    *"real execution sandboxes for scenarios where authenticity is
    crucial, particularly in coding and software engineering"* — the
    routing predicate is ``task.domain in SANDBOX_DOMAINS`` (Alg-12
    boundary condition). :class:`RealSandbox` raises
    :class:`~toolsynth.environment.real_sandbox.RoutingError` if the
    domain is not in :data:`SANDBOX_DOMAINS`, so the branch is exhaustive.

    The :class:`WorldModelSimulator` is constructed fresh per task (its
    ``init_state`` resets per-task state; a shared instance would leak
    state across tasks). The K8s sandbox client is shared (it is a
    connection-pool handle, not a per-task resource). The global
    ``dataset_index_stream`` (reconstruction §3.4 line 357) is injected
    into the simulator so the controlled-outcome schedule advances over
    the whole dataset, exactly as the historical rollout's per-call
    ``dataset_index=next(stream)`` did.
    """
    if task.domain in SANDBOX_DOMAINS:
        return RealSandbox(task, deps.k8s_sandbox)
    return WorldModelSimulator(
        repo_indexed,
        deps.response_emitter,
        m=deps.m,
        dataset_index_stream=iter(dataset_index_stream),
    )


def _traj_to_record(traj: Trajectory) -> dict[str, Any]:
    """The HISTORICAL runner record shape (``runner/run.py::_traj_to_record``)."""
    return {
        "task": traj.task.instruction,
        "domain": traj.task.domain,
        "difficulty": traj.task.rubric.difficulty,
        "n_messages": len(traj.messages),
        "final_state": traj.final_state.vars,
        "messages": [{"role": m.role, "content": m.content} for m in traj.messages],
    }


__all__ = [
    "TARGETS_SYNTH",
    "DEFAULT_N_AGENTS",
    "PipelineDeps",
    "K2AgenticPipeline",
]
