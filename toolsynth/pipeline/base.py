"""BaseStage / BasePipeline — the abstract process (``PreTrainedModel`` analogue).

``BasePipeline.run`` is the template method every method executes
(transformers' ``Trainer.train`` analogue):

1. a :class:`~toolsynth.core.RunContext` is created (run dir, config
   snapshot, ``debug/stages.jsonl`` trace);
2. ``setup`` assembles the method's typed pipeline state (every external
   dependency injected — LLM clients, scorers, environments — no
   import-time side effects);
3. each stage returned by ``build_stages`` runs inside ``ctx.stage`` so
   provenance (``Alg-X``) and timing are recorded uniformly;
4. ``emit`` writes the method's artifacts through its on-disk serializer
   (each method keeps its historical JSONL/JSON output format).

Non-linear flows (SelfInstruct's bootstrap loop, ToolACE's Step-G4
regeneration loop) override :meth:`BasePipeline.run` but still trace their
inner steps through ``ctx.stage`` so every method produces the same run
trace shape.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, ClassVar, Generic, Sequence, TypeVar

from toolsynth.core.config import MethodConfig
from toolsynth.core.context import RunContext, RunResult

S = TypeVar("S")  # per-method typed pipeline state


class BaseStage(ABC, Generic[S]):
    """One named pipeline step.

    ``alg_id`` carries the source-paper provenance tag (e.g. ``"Alg-5"``)
    into the stage trace; ``state`` is the method's own typed pipeline
    state object threaded through the stages.
    """

    name: str = ""
    alg_id: str | None = None

    @abstractmethod
    def run(self, state: S, ctx: RunContext) -> S:
        """Consume and return the pipeline state."""


class BasePipeline(ABC, Generic[S]):
    """Base class for every concrete method pipeline.

    Class attributes a subclass must define:

    * ``name`` — registry key (e.g. ``"toolace"``);
    * ``config_cls`` — the method's :class:`MethodConfig` subclass.
    """

    name: ClassVar[str]
    config_cls: ClassVar[type[MethodConfig]]

    def __init__(self, config: MethodConfig) -> None:
        if not isinstance(config, self.config_cls):
            raise TypeError(
                f"{type(self).__name__} expects a {self.config_cls.__name__}, "
                f"got {type(config).__name__}"
            )
        self.config = config

    # --- abstract process ---------------------------------------------------

    def setup(self, ctx: RunContext) -> S:
        """Assemble the initial pipeline state (override to wire deps)."""
        return Any()  # type: ignore[return-value]  # default: method builds state in build_stages

    @abstractmethod
    def build_stages(self, ctx: RunContext) -> Sequence[BaseStage[S]]:
        """Return the ordered stages to execute."""

    @abstractmethod
    def emit(self, state: S, ctx: RunContext) -> list[Path]:
        """Write the method's artifacts (historical on-disk format preserved)."""

    def run(self, *, ctx: RunContext | None = None) -> RunResult:
        """Execute the template process; override only for non-linear flows."""
        ctx = ctx if ctx is not None else RunContext(self.config)
        state = self.setup(ctx)
        for stage in self.build_stages(ctx):
            with ctx.stage(stage.name, stage.alg_id):
                state = stage.run(state, ctx)
        return ctx.finalize(self.emit(state, ctx))

    # --- CLI bridge -----------------------------------------------------------

    @classmethod
    def add_cli_args(cls, parser: Any) -> None:
        """Register method-specific CLI flags on ``parser`` (default: none)."""

    @classmethod
    def overrides_from_args(cls, args: Any) -> dict[str, Any]:
        """Map an argparse namespace to config overrides (default: empty)."""
        return {}


__all__ = ["BasePipeline", "BaseStage"]
