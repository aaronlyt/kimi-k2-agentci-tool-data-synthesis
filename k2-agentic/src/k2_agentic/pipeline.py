"""Alg-14 — ``kimi_k2_agentic_synthesis`` (the unified end-to-end driver).

Realises ``pipeline_reconstruction.md §5`` (lines 407–435) and the plan
§2 Alg-14 entry. kimi-k2.md §3.1.1 (lines 240–278) is the whole
pipeline; the reconstruction-doc §5 turns K2's prose into the
reconstructable algorithm this module implements verbatim:

    Stage 1 (tool spec generation):
        real   = ingest_real_mcp(GITHUB_MCP_REPOS)             # Alg-3
        tree   = build_context_tree(API_RELATED_PRETRAIN_DOCS) # Alg-4
        synth  = synthesize_tools(tree, example_buffer=[], targets=20000)  # Alg-5
        repo   = assemble_repository(real, synth)              # Alg-6

    Stage 2 (agent & task generation):
        agents = generate_agents(repo, n_agents=1000)          # Alg-8
        tasks  = [(a, generate_tasks(a, n=N)) for a in agents] # Alg-9

    Stage 3 + 4 (trajectory generation & rejection sampling):
        sft_corpus = []
        for agent, task_list in tasks:
          for task in task_list:
            env = RealSandbox(task) if task.domain in SANDBOX_DOMAINS
                  else WorldModelSimulator(repo)
            for _ in range(K):
              traj = generate_trajectory(agent, task, env, max_turns=T,    # Alg-12
                                         max_tool_steps=S)
              if rejection_sample(traj, LLM_JUDGE):                       # Alg-13
                sft_corpus.append(traj)

The driver wires the ``rule_checker`` callable for Alg-5
``synthesize_tools`` to :func:`k2_agentic.stage4.rule_layer.rule_layer`
(the real ToolACE-DLV rule checker) — the single forward-reference the
plan §5 DAG note (line 846) calls out. The Stage-4 ``rejection_sample``
accepts the ``tau_process_accuracy`` ``[UNRESOLVED]`` threshold (no
invented default); the driver surfaces it through :class:`PipelineDeps`
as a required field.

**Hybrid env routing** (reconstruction §3.3 lines 328–343,
``[paper]`` line 276): ``task.domain ∈ SANDBOX_DOMAINS`` (coding/SWE)
→ :class:`~k2_agentic.stage3.real_sandbox.RealSandbox`; every other
domain → :class:`~k2_agentic.stage3.world_model.WorldModelSimulator`.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

from k2_agentic.llm_client import (
    ContextTreeExtractor,
    Judge,
    OutcomeResponseEmitter,
    StudentModel,
    SystemPromptSynthesizer,
    TaskGenerator,
    TeacherModel,
    ToolSpecSynthesizer,
    UserSimulatorModel,
)
from k2_agentic.schemas.agent import Agent
from k2_agentic.schemas.tool_spec import ToolSpec
from k2_agentic.schemas.trajectory import (
    SANDBOX_DOMAINS,
    Task,
    Trajectory,
)
from k2_agentic.stage1.assemble_repository import assemble_repository
from k2_agentic.stage1.context_tree import build_context_tree
from k2_agentic.stage1.ingest_real_mcp import ingest_real_mcp
from k2_agentic.stage1.synthesize_tools import synthesize_tools
from k2_agentic.stage2.generate_agents import generate_agents
from k2_agentic.stage2.generate_tasks import generate_tasks
from k2_agentic.stage3.real_sandbox import K8sSandboxLike, RealSandbox
from k2_agentic.stage3.rollout import Environment, generate_trajectory
from k2_agentic.stage3.world_model import WorldModelSimulator
from k2_agentic.stage4.rejection_sample import rejection_sample
from k2_agentic.stage4.rule_layer import rule_layer

# Doc/ancestor-stated counts (plan §2 Alg-14 hyperparameters).
# ``[paper, kimi-k2.md §3.1.1 line 262]`` ("over 20,000 synthetic tools").
TARGETS_SYNTH: int = 20000
# Reconstruction-doc driver §5 line 412 default (the doc's "thousands"
# rendered concrete; a tagged reconstruction-doc default, NOT paper-stated
# as a count). Injectable via :class:`PipelineDeps`.
DEFAULT_N_AGENTS: int = 1000


# =====================================================================
# PipelineDeps — every protocol instance + external input, in one place
# =====================================================================


@dataclass
class PipelineDeps:
    """Bundle every dependency the end-to-end driver needs (Alg-14).

    The driver is pure orchestration — every external touch (LLM calls,
    K8s client, external data sources) goes through one of the protocols
    on this dataclass. The plan §5 Alg-14 ``Public interface`` requires
    a single object that bundles:

    * the two external data sources — ``github_repos`` (real MCP) and
      ``api_related_docs`` (ToolACE Speciation source);
    * every Stage-1/2/3/4 protocol instance (the
      :mod:`k2_agentic.llm_client` protocols);
    * the K8s sandbox client for the hybrid real-execution path;
    * the scalar hyperparameters the doc does NOT fix as constants —
      ``n_agents``, ``n_tasks_per_agent``, ``n_traj_per_task`` (K),
      ``max_turns`` (T), ``m`` (DATASET_SIZE), ``tau_process_accuracy``,
      ``coverage_balance_ratio``, ``loss_lower`` / ``loss_upper``.
    """

    # --- external data sources (Stage 1) -----------------------------------
    # ``[paper]`` (kimi-k2.md §3.1.1 line 262): the curated MCP repo URL
    # list; the doc names no specific repos.
    github_repos: Iterable[str]
    # ``[ToolACE §2.1 Speciation]``: API-related raw docs from pretraining
    # data (technical manuals, API docs, product specs, user guides,
    # tutorials). ``[UNRESOLVED — pipeline_reconstruction.md §7 row
    # "context-tree source": the exact pretraining corpus slice is not
    # available]``; the caller supplies a curated stand-in.
    api_related_docs: Iterable[str]

    # --- Stage-1 protocol instances ----------------------------------------
    tool_spec_synthesizer: ToolSpecSynthesizer
    context_tree_extractor: ContextTreeExtractor

    # --- Stage-2 protocol instances ----------------------------------------
    prompt_synthesizer: SystemPromptSynthesizer
    student_model: StudentModel
    task_generator: TaskGenerator

    # --- Stage-3 protocol instances ----------------------------------------
    teacher_model: TeacherModel
    user_model: UserSimulatorModel
    response_emitter: OutcomeResponseEmitter

    # --- Stage-4 protocol instance -----------------------------------------
    judge: Judge

    # --- hybrid real-execution (Alg-12) ------------------------------------
    # ``[paper, kimi-k2.md §3.2.1]``: the K8s sandbox client (>10000
    # concurrent instances). Required even for non-coding runs because
    # the env-routing predicate routes coding/SWE tasks through it.
    k8s_sandbox: K8sSandboxLike

    # --- scalar hyperparameters the doc does NOT fix -----------------------
    # All ``[UNRESOLVED]`` per their owning algorithms' notes; required,
    # no invented defaults. The defaults recorded in §5 line 412
    # (``n_agents=1000``) and the ancestor-stated constants (``m=200``,
    # ``b=4``, ``targets=20000``) are exposed as module-level constants
    # and used when the caller does not override them.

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
    # ``[UNRESOLVED — ToolACE §2.2.1 "target turn length"; paper gives no
    # number]``.
    max_tool_steps: int

    # Alg-9 — tasks per agent N. ``[UNRESOLVED — §7 row "n_tasks per
    # agent"]``.
    n_tasks_per_agent: int

    # Alg-7 / Alg-11 — ZeroSearch schedule length m (DATASET_SIZE).
    # ZeroSearch default ``200`` (ancestor paper.md §3.4 line 94),
    # retargeted to dataset size. Injectable so a real run can pin it
    # to the actual corpus size; defaults to the ancestor-stated value.
    m: int = 200

    # Alg-8 — agent count. Reconstruction-doc driver §5 line 412 default
    # (the doc's "thousands" rendered concrete; tagged reconstruction-doc
    # default, NOT paper-stated as a count).
    n_agents: int = DEFAULT_N_AGENTS

    # Alg-5 — synthetic-tool target count. ``[paper, kimi-k2.md §3.1.1
    # line 262]`` ("over 20,000 synthetic tools").
    targets: int = TARGETS_SYNTH

    # Optional RNG seed for reproducible runs (threaded into the Stage-1/2
    # samplers when a future refactor exposes them; currently recorded
    # so callers can pin reproducibility without editing call-sites).
    seed: Optional[int] = None


# =====================================================================
# Alg-14 — kimi_k2_agentic_synthesis
# =====================================================================


def kimi_k2_agentic_synthesis(
    deps: PipelineDeps,
    *,
    targets: Optional[int] = None,
    n_agents: Optional[int] = None,
    n_traj_per_task: Optional[int] = None,
    max_turns: Optional[int] = None,
    max_tool_steps: Optional[int] = None,
    m: Optional[int] = None,
) -> list[Trajectory]:
    """Run the end-to-end synthesis pipeline; return the SFT corpus (Alg-14).

    Implements ``pipeline_reconstruction.md §5`` (lines 412–434) verbatim
    shape. The driver IS the end-to-end procedure:

    * **Stage 1** (Alg-3 → Alg-4 → Alg-5 → Alg-6): ingest real MCP,
      build the context tree, synthesise synthetic tools (with the
      ToolACE-DLV rule layer wired as the ``rule_checker``), assemble
      the unified repo.
    * **Stage 2** (Alg-8 → Alg-9): generate ``n_agents`` agents, then
      per agent generate up to ``n_tasks_per_agent`` rubric-paired tasks
      via ToolACE self-guided complication.
    * **Stage 3 + 4** (Alg-12 rollout × K → Alg-13 accept): per
      ``(agent, task)`` pair, route the env by ``task.domain ∈
      SANDBOX_DOMAINS`` (RealSandbox for coding/SWE,
      WorldModelSimulator otherwise), roll out ``n_traj_per_task``
      trajectories, and accept those that pass ``rejection_sample``
      into the SFT corpus.

    Boundary conditions (plan §2 line 652):

    * ``repo_indexed(repo)`` builds the ``name → ToolSpec`` map used by
      the simulator and the rule layer.
    * Empty ``task_list`` for an agent ⇒ that agent contributes nothing.
    * :class:`RealSandbox` only constructed for ``SANDBOX_DOMAINS``; all
      other domains use the simulator.

    Args:
        deps: the :class:`PipelineDeps` bundle.
        targets: override for ``deps.targets`` (synthetic-tool count).
        n_agents: override for ``deps.n_agents``.
        n_traj_per_task: override for ``deps.n_traj_per_task`` (K).
        max_turns: override for ``deps.max_turns`` (T).
        max_tool_steps: override for ``deps.max_tool_steps`` (per-turn tool cap).
        m: override for ``deps.m`` (ZeroSearch schedule length).

    Returns:
        The accepted-trajectory SFT corpus (``[paper §3.1.1 close]``).
        Each accepted trajectory is a sample from ``Q(· | A=1)`` —
        textbook rejection sampling (reconstruction-doc §4 lines 373–377).
    """
    # Resolve overrides (None ⇒ use the deps value).
    targets_eff = targets if targets is not None else deps.targets
    n_agents_eff = n_agents if n_agents is not None else deps.n_agents
    n_traj_eff = n_traj_per_task if n_traj_per_task is not None else deps.n_traj_per_task
    max_turns_eff = max_turns if max_turns is not None else deps.max_turns
    max_tool_steps_eff = (
        max_tool_steps if max_tool_steps is not None else deps.max_tool_steps
    )
    m_eff = m if m is not None else deps.m

    # ---- STAGE 1: tool spec generation  [paper, kimi-k2.md §3.1.1] --------
    real = ingest_real_mcp(deps.github_repos, deps.tool_spec_synthesizer)
    tree = build_context_tree(deps.api_related_docs, deps.context_tree_extractor)
    # Alg-5 — rule_checker wired to the real ToolACE-DLV rule layer
    # (plan §5 DAG note line 846 — the single forward reference that
    # extracting rule_layer.py into Phase-4 with a schemas-only surface
    # resolves).
    synth = synthesize_tools(
        tree,
        example_buffer=[],
        targets=targets_eff,
        synthesizer=deps.tool_spec_synthesizer,
        rule_checker=rule_layer,
    )
    repo = assemble_repository(
        real,
        synth,
        coverage_balance_ratio=deps.coverage_balance_ratio,
    )
    repo_indexed = _index_repo(repo)

    # ---- STAGE 2: agent & task generation  [paper] ------------------------
    agents = generate_agents(repo, n_agents_eff, deps.prompt_synthesizer)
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
        for agent in agents
    ]

    # ---- STAGE 3 + 4: trajectory generation & rejection sampling  [paper] -
    sft_corpus: list[Trajectory] = []
    dataset_index = itertools.count(start=0, step=1)
    for agent, task_list in tasks_by_agent:
        for task in task_list:
            # Route env by fidelity-sensitivity (reconstruction §3.3 lines
            # 336–340; ``[paper]`` line 276 verbatim routing predicate).
            env = _route_env(task, deps, repo_indexed, m_eff)
            for _ in range(n_traj_eff):
                traj = generate_trajectory(
                    agent,
                    task,
                    env,
                    max_turns_eff,
                    user_model=deps.user_model,
                    teacher=deps.teacher_model,
                    max_tool_steps=max_tool_steps_eff,
                    dataset_index_stream=dataset_index,
                )
                if rejection_sample(
                    traj,
                    deps.judge,
                    tau_process_accuracy=deps.tau_process_accuracy,
                ):
                    sft_corpus.append(traj)
    return sft_corpus


# =====================================================================
# Helpers (named in the §5 pseudocode)
# =====================================================================


def _index_repo(repo: Sequence[ToolSpec]) -> dict[str, ToolSpec]:
    """Return the ``name → ToolSpec`` map used by the simulator + rule layer.

    Plan §2 line 652 boundary condition: ``repo_indexed(repo)`` builds
    the ``name → ToolSpec`` map. The :class:`ToolSpec` ``name`` is unique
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
    m: int,
) -> Environment:
    """Return the env for ``task``: RealSandbox for coding/SWE, sim otherwise.

    Reconstruction §3.3 lines 328–343 (``[paper]`` line 276 verbatim):
    *"real execution sandboxes for scenarios where authenticity is
    crucial, particularly in coding and software engineering"* — the
    routing predicate is ``task.domain in SANDBOX_DOMAINS`` (Alg-12
    boundary condition). :class:`RealSandbox` raises
    :class:`~k2_agentic.stage3.real_sandbox.RoutingError` if the domain
    is not in :data:`SANDBOX_DOMAINS`, so the branch is exhaustive.

    The :class:`WorldModelSimulator` is constructed fresh per task (its
    ``init_state`` resets per-task state; a shared instance would leak
    state across tasks). The K8s sandbox client is shared (it is a
    connection-pool handle, not a per-task resource).
    """
    if task.domain in SANDBOX_DOMAINS:
        return RealSandbox(task, deps.k8s_sandbox)
    return WorldModelSimulator(
        repo_indexed,
        deps.response_emitter,
        m=m,
    )


__all__ = [
    "TARGETS_SYNTH",
    "DEFAULT_N_AGENTS",
    "PipelineDeps",
    "kimi_k2_agentic_synthesis",
]
