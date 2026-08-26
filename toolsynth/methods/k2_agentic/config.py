"""K2AgenticConfig — per-run knobs for the K2 FUSION pipeline (Kimi K2 §3.1.1).

Resolution rides :class:`~toolsynth.core.config.MethodConfig` (env >
``config.local.py`` > defaults > CLI). The historical runner's own
``RunConfig`` (``k2-agentic/src/k2_agentic/runner/config.py``) and its
``K2_*`` env names retire onto the framework's generic
``TOOLSYNTH__<FIELD>`` env binding plus the single root ``config.local.py``
(an UPPERCASE key equal to the field name binds, e.g. ``TAU_PROCESS_ACCURACY``
or the historical ``QWEN_STUDENT_PATH``).

Repo-wide fidelity rule: the ``[UNRESOLVED]`` scalars below stay REQUIRED
fields with **no invented default** — a run cannot start without an explicit
value (the historical ``PipelineDeps`` made the same fields required). The
historical runner's smoke-scale defaults are NOT silently inherited.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

from toolsynth.core.config import MethodConfig

#: Method package root (``data/`` + ``docs/`` live here).
METHOD_DIR = Path(__file__).resolve().parent


class K2AgenticConfig(MethodConfig):
    """Configuration for the K2 agentic-tool-data synthesis method.

    Required fields (no invented defaults — all ``[UNRESOLVED]`` per their
    owning algorithms' notes in the historical ``PipelineDeps``):

    * ``targets`` — Alg-5 synthetic-tool count (paper floor 20000).
    * ``n_agents`` — Alg-8 agent count (reconstruction default 1000).
    * ``n_tasks_per_agent`` — Alg-9 tasks per agent N.
    * ``n_traj_per_task`` — Alg-14 proposal draws per task K.
    * ``max_turns`` — Alg-12 turn cap T.
    * ``max_tool_steps`` — Alg-12 per-turn tool-call cap.
    * ``m`` — Alg-7 ZeroSearch schedule length (ancestor-stated 200).
    * ``tau_process_accuracy`` — Alg-13 PA threshold τ.
    * ``loss_lower`` / ``loss_upper`` — Alg-9 student-loss learnable band.
    * ``coverage_balance_ratio`` — Alg-6 cluster balance band r.
    """

    method = "k2-agentic"

    # --- [UNRESOLVED] scalars (required — see class docstring) ---------------
    targets: int
    n_agents: int
    n_tasks_per_agent: int
    n_traj_per_task: int
    max_turns: int
    max_tool_steps: int
    m: int
    tau_process_accuracy: float
    loss_lower: float
    loss_upper: float
    coverage_balance_ratio: float

    # --- operational inputs ---------------------------------------------------
    #: Local checkpoint path for the Alg-9 StudentModel (core
    #: ``LocalCausalLMNLLScorer``; the historical ``QwenStudentModel``). The
    #: field name keeps the historical ``config.local.py`` key
    #: ``QWEN_STUDENT_PATH`` binding. Required for a real run (the historical
    #: runner exited when it was missing); tests inject the scorer instead.
    qwen_student_path: str
    #: Seed file for Alg-3/Alg-4 external inputs (``api_docs`` +
    #: ``github_repos``); default: the packaged ``data/sample_seed.json``
    #: (historical ``src/sample_seed.json``).
    seed_path: Optional[Path] = None
    #: Explicit seed overrides; when non-empty they win over the seed file
    #: (the historical ``--seed`` file was the only source — these fields
    #: exist so a caller can drive Stage 1 without a file).
    github_repos: list[str] = []
    api_related_docs: list[str] = []

    # --- smoke switches (the historical runner monkey-patches, made native) ---
    #: Historical monkey-patch #1: ``sys.modules[...ingest_real_mcp].TARGETS_REAL
    #: = 0`` — the paper's 3000-real-tool floor is unreachable at small scale;
    #: with ``github_repos=[]`` Alg-3 returns nothing, so the repo is 100%
    #: synthetic. Default ``0`` replicates the smoke; set ``3000`` (the
    #: ``[paper, kimi-k2.md §3.1.1 line 262]`` floor) for a full run.
    smoke_targets_real: int = 0
    #: Historical monkey-patch #2: the TF-IDF embedding stand-in for
    #: ``sentence-transformers all-mpnet-base-v2`` (same dedup/coverage role,
    #: no HuggingFace download — scikit-learn only). Default ``"tfidf"``
    #: replicates the smoke; ``"sentence-transformers"`` uses the real
    #: backbone (requires the optional dependency).
    embed_backend: Literal["tfidf", "sentence-transformers"] = "tfidf"

    # --- adapter / environment knobs (historical defaults preserved) ----------
    #: DeepSeekTeacher temperature (historical ``--teacher-temperature``).
    teacher_temperature: float = 0.7
    #: Override the six non-teacher chat-role adapter temperatures (historical
    #: 0.2). Needed for endpoints that pin one temperature (kimi-k2.6 accepts
    #: only 1); None keeps the historical per-role defaults.
    role_temperature: Optional[float] = None
    #: Student scorer device (historical ``--device``).
    device: str = "cpu"
    #: Use the real (lazy-``kubernetes``) ``K8sSandbox`` instead of the inert
    #: :class:`~.fixtures.FakeK8sSandbox`. Only coding/SWE domains reach it.
    k8s_sandbox: bool = False

    # --- context-tree caps (core ContextTree constructor parameters) ---------
    #: ToolACE ``MAX_TREE_DEPTH`` (historical default 4): functionality depth
    #: below the domain node. The k2 tree terminated purely on the LLM's
    #: empty-children signal; the caps are the core tree's termination
    #: guarantee (safety bound, both ancestor-stated values).
    context_tree_max_depth: int = 4
    #: ToolACE ``MAX_CHILDREN_PER_NODE`` (historical default 16).
    context_tree_max_children: int = 16

    # --- output ---------------------------------------------------------------
    #: Accepted-corpus JSONL; default ``<run_dir>/corpus.jsonl`` (the
    #: historical ``corpus.jsonl`` runner output, same record shape).
    out: Optional[Path] = None

    def resolved_seed_path(self) -> Path:
        """The seed file path (explicit or the packaged ``data/sample_seed.json``)."""
        if self.seed_path is not None:
            return Path(self.seed_path)
        return METHOD_DIR / "data" / "sample_seed.json"

    def resolved_out(self) -> Path:
        """The corpus output path (explicit or ``<run_dir>/corpus.jsonl``)."""
        if self.out is not None:
            return Path(self.out)
        return self.resolved_output_dir() / "corpus.jsonl"


__all__ = ["K2AgenticConfig", "METHOD_DIR"]
