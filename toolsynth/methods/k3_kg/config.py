"""Internal configuration models for the K3 KG-guided pipeline (Kimi K3 §4.2.2).

Migrated verbatim from the standalone reproduction's ``src/config.py``. The
historical :func:`load_config` loader (its own ``config.local.py`` discovery +
``UPPERCASE`` env fallback) is RETIRED onto the framework's
:class:`~toolsynth.core.config.MethodConfig` resolution (root
``config.local.py`` → ``TOOLSYNTH__<FIELD>`` env → CLI overrides);
:class:`K3KGConfig.to_ops_config` below builds the retained :class:`Config`
from the resolved method config, so every migrated operator keeps reading the
dataclass it was written against — zero changes in ``operators/`` / ``graph/``
/ ``phases/``.

Provenance of fields (from the source module):
  - ``api_key`` / ``base_url`` / ``llm_model`` / ``embed_model`` /
    ``jina_reader_base`` / ``fetch_timeout`` / ``search_backend`` — substrate
    knobs whose keys/URLs stay out of version control.
  - ``seed_concepts`` — default is the reconstruction §3 line 112 【原文 Fig.9】
    illustrative coarse-grained seed set; configurable input.
  - ``target_dist`` — a placeholder the caller overrides (Alg-6: "Configurable
    input; the method requires it to be non-degenerate"). Defaults to ``None``.
  - ``graph_store_dir`` / ``budget`` / ``p_joint`` / ``max_resample`` /
    ``min_nodes_before_sampling`` / ``max_consecutive_drops`` /
    ``code_exec_verifier`` — 【推断】 runtime knobs; the budget / cap / warm-up
    knobs default to ``None`` to recover the source's unbounded
    self-evolving behaviour (reconstruction §3 line 116), and ``p_joint``
    defaults to ``0.4`` (mid of the reconstruction §11 line 356 advisory range
    0.3–0.5).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from toolsynth.core.config import MethodConfig
from pydantic import Field


# --- Method constants (cited) --------------------------------------------- #

#: Default Jina-Reader base URL (plan §2 / Alg-1, locked architecture decision).
DEFAULT_JINA_READER_BASE = "https://r.jina.ai/"

#: Default seed concepts — reconstruction §3 line 112 【原文 Fig.9】 ("如"
#: illustrative coarse-grained set; the method requires a non-empty seed set).
DEFAULT_SEED_CONCEPTS: tuple[str, ...] = (
    "CS/AI",
    "Coding",
    "Math",
    "Physics",
    "Chemistry",
    "Biomedicine",
    "Humanities",
)

#: Default joint-sampling Bernoulli probability — reconstruction §11 line 356
#: 【推断】 advisory range 0.3–0.5; plan §2 / Alg-6 picks the midpoint 0.4.
DEFAULT_P_JOINT = 0.4


# --- Nested config dataclasses -------------------------------------------- #


@dataclass
class Budget:
    """Phase A expansion budget (plan §2 / Alg-4 【推断】).

    Any one of these stopping the build loop. Each defaults to ``None`` =
    unbounded, which recovers the source's "可无限后台运行" self-evolving
    behaviour (reconstruction §3 line 116). Set them for an
    affordable/runnable build.
    """

    max_nodes: Optional[int] = None
    max_depth: Optional[int] = None
    max_expansions: Optional[int] = None
    wall_clock_s: Optional[float] = None

    def __post_init__(self) -> None:
        """Validate each bound is ``None`` or a non-negative number 【推断】.

        Negative bounds are rejected loudly: a negative ``max_nodes`` would
        make the Phase-A ``_exhausted`` predicate immediately True, silently
        turning the build into a no-op. ``max_nodes`` / ``max_depth`` /
        ``max_expansions`` must be ``None`` or a non-negative ``int``;
        ``wall_clock_s`` must be ``None`` or a non-negative ``float`` (an
        ``int`` is also accepted as a numeric value).
        """
        for fname in ("max_nodes", "max_depth", "max_expansions"):
            val = getattr(self, fname)
            if val is None:
                continue
            if (
                not isinstance(val, int)
                or isinstance(val, bool)
                or val < 0
            ):
                raise ValueError(
                    f"BUDGET.{fname} must be a non-negative int or None, "
                    f"got {val!r}"
                )
        wls = self.wall_clock_s
        if wls is not None:
            if (
                not isinstance(wls, (int, float))
                or isinstance(wls, bool)
                or wls < 0
            ):
                raise ValueError(
                    f"BUDGET.wall_clock_s must be a non-negative float or "
                    f"None, got {wls!r}"
                )


@dataclass
class TargetDist:
    """Target sampling distribution (plan §2 / Alg-6).

    The reconstruction §4 line 176 names a joint over ``domains ×
    granularity_by_depth × task_types``, but the pipeline only consumes three
    independent marginals (Alg-6 plan clarification), so this is three weight
    dicts — NOT a 3-D joint table. Each dict maps label → non-negative weight
    (weights need not be normalized; samplers normalize internally).
    """

    domains: dict[str, float] = field(default_factory=dict)
    granularity_by_depth: dict[int, float] = field(default_factory=dict)
    task_types: dict[str, float] = field(default_factory=dict)


@dataclass
class Config:
    """Resolved internal configuration for the operator stack.

    All substrate secrets/URLs default to empty string — the dependent client
    raises a descriptive error at construction when a required value is
    missing (Alg-1 boundary conditions; no hardcoded keys, no hardcoded
    absolute paths). The method pipeline fills this from the resolved
    :class:`K3KGConfig` (``to_ops_config``), including the chat-endpoint
    fields from the framework's ``LLMSettings``.
    """

    # --- substrate (plan §1 openai / httpx) --- #
    api_key: str = ""
    base_url: str = ""
    llm_model: str = ""
    embed_model: str = ""
    #: Optional SEPARATE embedding endpoint. When ``embed_base_url`` is non-empty,
    #: the method pipeline builds a dedicated OpenAI-compatible client for the
    #: shared embedder instead of sharing the chat client. This is required when
    #: the chat provider has no embedding endpoint (e.g. DeepSeek official chat +
    #: a local Ollama embedding server). Empty = reuse the shared chat client
    #: (the original single-substrate behaviour).
    embed_base_url: str = ""
    embed_api_key: str = ""
    jina_reader_base: str = DEFAULT_JINA_READER_BASE
    fetch_timeout: Optional[float] = None
    search_backend: Optional[dict[str, Any]] = None

    # --- method inputs --- #
    seed_concepts: tuple[str, ...] = DEFAULT_SEED_CONCEPTS
    target_dist: Optional[TargetDist] = None

    # --- 【推断】 runtime knobs (plan §2 Alg-3/4/6/12/14) --- #
    graph_store_dir: Optional[str] = None
    budget: Budget = field(default_factory=Budget)
    p_joint: float = DEFAULT_P_JOINT
    #: Max Phase-B filter-miss redraws before falling back to an unfiltered
    #: weighted pick (Alg-6 boundary). ``None`` = no retries: fall back
    #: immediately on the first miss (recovers the source's no-retry behaviour).
    max_resample: Optional[int] = None
    #: Phase-B warm-up threshold in graph nodes (Alg-14). ``None`` = no warm-up.
    min_nodes_before_sampling: Optional[int] = None
    #: Phase-F consecutive-drop cap (Alg-14). ``None`` = no cap (the source's
    #: unbounded loop); a finite value enables the ``SynthesisStalled`` guard.
    max_consecutive_drops: Optional[int] = None
    #: Callable injected into ``Ops`` (Alg-1/Alg-12) for Vision-task code-exec
    #: verification; ``None`` makes ``verifier_valid`` (Alg-13) fail Vision
    #: tasks with a descriptive reason instead of emitting an unverifiable task.
    code_exec_verifier: Optional[Callable[..., Any]] = None

    #: Seeded RNG seed for deterministic Phase-B / Phase-E sampling (Alg-6 /
    #: Alg-14); wired into ``Ops.rng`` by the method pipeline (plan §5
    #: Phase-4). Default 0 = deterministic; override via ``--seed`` or
    #: ``SEED``.
    seed: int = 0


def _coerce_budget(raw: Any) -> Budget:
    """Build a :class:`Budget` from a dict / Budget / ``None``."""
    if raw is None:
        return Budget()
    if isinstance(raw, Budget):
        return raw
    if isinstance(raw, dict):
        return Budget(
            max_nodes=raw.get("max_nodes"),
            max_depth=raw.get("max_depth"),
            max_expansions=raw.get("max_expansions"),
            wall_clock_s=raw.get("wall_clock_s"),
        )
    raise TypeError(
        f"BUDGET must be a dict or Budget, got {type(raw).__name__}"
    )


def _coerce_target_dist(raw: Any) -> Optional[TargetDist]:
    """Build a :class:`TargetDist` from a dict / TargetDist / ``None``."""
    if raw is None:
        return None
    if isinstance(raw, TargetDist):
        return raw
    if isinstance(raw, dict):
        known = {"domains", "granularity_by_depth", "task_types"}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(
                f"TARGET_DIST has unknown key(s): {sorted(unknown)}; "
                f"valid keys are {sorted(known)} (a typo here would silently "
                f"fall back to the uniform distribution in Alg-6)."
            )
        return TargetDist(
            domains=dict(raw.get("domains", {})),
            granularity_by_depth={
                int(k): float(v) for k, v in raw.get("granularity_by_depth", {}).items()
            },
            task_types=dict(raw.get("task_types", {})),
        )
    raise TypeError(
        f"TARGET_DIST must be a dict or TargetDist, got {type(raw).__name__}"
    )


# --------------------------------------------------------------------------- #
# Framework-facing method config                                              #
# --------------------------------------------------------------------------- #


class K3KGConfig(MethodConfig):
    """Configuration for the K3 KG-guided task-synthesis method (``k3-kg``).

    Resolution rides :class:`~toolsynth.core.config.MethodConfig` (root
    ``config.local.py`` UPPERCASE keys bind same-named fields →
    ``TOOLSYNTH__<FIELD>`` env → CLI overrides). Every default below is the
    migrated reproduction's own default (the historical ``Config``
    dataclass above) — no value is invented here. The chat endpoint
    (``api_key`` / ``base_url`` / ``model``) rides the inherited
    ``LLMSettings`` block (``DEFAULT_API_KEY`` / ``DEFAULT_BASE_URL`` /
    ``DEFAULT_MODEL`` in ``config.local.py``, or ``OPENAI_API_KEY`` /
    ``OPENAI_BASE_URL`` / ``TOOLSYNTH_MODEL`` env).

    ``code_exec_verifier`` (a callable — not config-serializable) is a
    constructor parameter on :class:`~toolsynth.methods.k3_kg.pipeline.K3KGPipeline`,
    mirroring the historical ``Ops`` injection.
    """

    method = "k3-kg"

    #: Target accepted-task count (Alg-14 ``N_tasks``; historical CLI default 10).
    n_tasks: int = 10
    #: Coarse-grained seed concepts for Phase A (Alg-4); default is the
    #: reconstruction §3 line 112 【原文 Fig.9】 illustrative set.
    seed_concepts: list[str] = Field(
        default_factory=lambda: list(DEFAULT_SEED_CONCEPTS)
    )
    #: Phase-A expansion budget keys → :class:`Budget` via ``_coerce_budget``
    #: (Alg-4 【推断】); ``{}`` = unbounded (the source's self-evolving default).
    budget: dict[str, Any] = Field(default_factory=dict)
    #: Target sampling distribution keys → :class:`TargetDist` via
    #: ``_coerce_target_dist`` (Alg-6); ``None`` = uniform.
    target_dist: Optional[dict[str, Any]] = None
    #: Graph checkpoint directory (resume + self-evolution across runs).
    #: Resolved RELATIVE TO THE CWD — the historical semantics; pass an
    #: absolute path when running from elsewhere. ``None`` = in-memory cold
    #: start (still checkpointed there for the next run when set at runtime).
    graph_store_dir: Optional[str] = None
    #: Joint (related-node) sampling probability (Alg-6; §11 line 356 midpoint).
    p_joint: float = DEFAULT_P_JOINT
    #: Phase-B filter-miss redraws (Alg-6 boundary); ``None`` = no retries.
    max_resample: Optional[int] = None
    #: Phase-B warm-up threshold in nodes (Alg-14); ``None`` = no warm-up.
    min_nodes_before_sampling: Optional[int] = None
    #: Phase-F consecutive-drop cap (Alg-14); ``None`` = no cap. A finite value
    #: enables the ``SynthesisStalled`` guard.
    max_consecutive_drops: Optional[int] = None

    # --- retrieval substrate --- #
    #: JSON web-search backend descriptor (Alg-1) — endpoint / auth / field
    #: mapping. ``None`` makes the default searcher raise a descriptive error
    #: at call time (degrade loudly, never silent).
    search_backend: Optional[dict[str, Any]] = None

    # --- embedding substrate (separate-endpoint capable) --- #
    #: Embedding model id (dedup + related recall vectors). Empty string makes
    #: the shared embedder fail fast at construction.
    embed_model: str = ""
    #: Optional SEPARATE embedding endpoint base URL (chat provider without an
    #: embedding API, e.g. DeepSeek chat + local Ollama); empty = share the
    #: chat client.
    embed_base_url: str = ""
    #: API key for the separate embedding endpoint (placeholder for local servers).
    embed_api_key: str = ""

    # --- fetcher knobs --- #
    jina_reader_base: str = DEFAULT_JINA_READER_BASE
    fetch_timeout: Optional[float] = None

    # --- schedule --- #
    #: ``True`` runs Phase A to budget first, then the B–F loop in-process
    #: (deterministic; the historical ``--sequential``). Default ``False`` =
    #: background Phase-A thread + snapshot-decoupled loop.
    sequential: bool = False

    # --- output --- #
    #: Tasks JSONL path; default ``<run_dir>/tasks.jsonl`` (one pydantic
    #: ``model_dump()`` per line with a ``task_kind`` discriminator).
    out: Optional[Path] = None

    # MethodConfig declares ``seed: Optional[int] = None``; the K3 default is 0
    # (deterministic sampling, the historical ``SEED``).
    seed: int = 0

    def to_ops_config(
        self, *, code_exec_verifier: Optional[Callable[..., Any]] = None
    ) -> Config:
        """Build the internal :class:`Config` the migrated operators read.

        The chat-endpoint fields come from the framework-resolved
        ``LLMSettings``; everything else copies 1:1, with ``budget`` /
        ``target_dist`` coerced through the migrated ``_coerce_*`` helpers so
        the operator stack sees exactly the shapes it was written against.
        """
        return Config(
            api_key=self.llm.api_key,
            base_url=self.llm.base_url,
            llm_model=self.llm.model,
            embed_model=self.embed_model,
            embed_base_url=self.embed_base_url,
            embed_api_key=self.embed_api_key,
            jina_reader_base=self.jina_reader_base,
            fetch_timeout=self.fetch_timeout,
            search_backend=self.search_backend,
            seed_concepts=tuple(self.seed_concepts),
            target_dist=_coerce_target_dist(self.target_dist),
            graph_store_dir=self.graph_store_dir,
            budget=_coerce_budget(self.budget),
            p_joint=self.p_joint,
            max_resample=self.max_resample,
            min_nodes_before_sampling=self.min_nodes_before_sampling,
            max_consecutive_drops=self.max_consecutive_drops,
            code_exec_verifier=code_exec_verifier,
            seed=self.seed,
        )

    def resolved_out(self) -> Path:
        """The tasks output path (explicit or ``<run_dir>/tasks.jsonl``)."""
        if self.out is not None:
            return Path(self.out)
        return self.resolved_output_dir() / "tasks.jsonl"


__all__ = [
    "Budget",
    "Config",
    "DEFAULT_JINA_READER_BASE",
    "DEFAULT_P_JOINT",
    "DEFAULT_SEED_CONCEPTS",
    "K3KGConfig",
    "TargetDist",
    "_coerce_budget",
    "_coerce_target_dist",
]
