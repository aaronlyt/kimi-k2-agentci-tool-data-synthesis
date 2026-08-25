"""RunContext — per-run bookkeeping (``TrainerState`` + logging-callback analogue).

One RunContext owns the run directory, snapshots the config, records every
stage (name, ``Alg-X`` provenance tag, wall time, status) to
``debug/stages.jsonl``, offers append-only event streams (e.g.
``debug/rollouts.jsonl``) and tracks emitted artifacts plus simple metrics.

This replaces k2-agentic's runner-level monkey-patch instrumentation with
a built-in seam: stages call ``ctx.append(...)`` / ``ctx.metric(...)``
directly, so every method gets the same run trace for free.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional, Sequence

from toolsynth.core.config import MethodConfig
from toolsynth.core.io import append_jsonl, write_json


@dataclass
class RunResult:
    """What ``BasePipeline.run`` returns."""

    method: str
    run_dir: Path
    stages: list[str] = field(default_factory=list)
    artifacts: list[Path] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    #: Method-defined payload (e.g. the generated corpus objects) for
    #: programmatic consumers; artifacts carry the on-disk form.
    payload: Any = None


class RunContext:
    """Bookkeeping for one pipeline run."""

    def __init__(self, config: MethodConfig, *, run_dir: Optional[Path] = None) -> None:
        self.config = config
        self.run_dir = Path(run_dir) if run_dir is not None else config.resolved_output_dir()
        self.debug_dir = self.run_dir / "debug"
        self.debug_dir.mkdir(parents=True, exist_ok=True)
        # Snapshot the resolved config so every run is reproducible offline.
        write_json(
            self.run_dir / "config.json",
            {"method": config.method, **config.model_dump(mode="json")},
        )
        self.stage_log = self.debug_dir / "stages.jsonl"
        self._stage_stack: list[str] = []
        self._stages: list[str] = []
        self._artifacts: list[Path] = []
        self._metrics: dict[str, Any] = {}
        self._t0 = time.perf_counter()

    # --- stage tracing ------------------------------------------------------

    @contextmanager
    def stage(self, name: str, alg: Optional[str] = None) -> Iterator["RunContext"]:
        """Trace one stage: timing + one ``stages.jsonl`` record on exit.

        ``alg`` carries the source-paper provenance tag (e.g. ``"Alg-5"``),
        preserving the repo-wide ``Alg-X -> owner module`` auditability.
        """
        self._stage_stack.append(name)
        start = time.perf_counter()
        error: Optional[str] = None
        try:
            yield self
        except BaseException as exc:  # noqa: BLE001 - record, then re-raise
            error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            wall_ms = round((time.perf_counter() - start) * 1000.0, 3)
            self._stage_stack.pop()
            if error is None:
                self._stages.append(name)
            append_jsonl(
                self.stage_log,
                {
                    "stage": name,
                    "alg": alg,
                    "wall_ms": wall_ms,
                    "ok": error is None,
                    "error": error,
                },
            )

    def stage_note(self, **payload: Any) -> None:
        """Attach extra payload fields to the innermost running stage's next record."""
        append_jsonl(self.stage_log, {"stage": self._current_stage(), "note": payload})

    def _current_stage(self) -> str:
        return self._stage_stack[-1] if self._stage_stack else ""

    # --- event streams / artifacts / metrics --------------------------------

    def append(self, stream: str, record: Mapping[str, Any]) -> Path:
        """Append one record to ``debug/<stream>.jsonl`` (e.g. rollouts)."""
        return append_jsonl(self.debug_dir / f"{stream}.jsonl", dict(record))

    def artifact(self, path: Path | str) -> Path:
        """Register an emitted artifact; returns the path unchanged."""
        path = Path(path)
        self._artifacts.append(path)
        return path

    def metric(self, key: str, value: Any) -> None:
        self._metrics[key] = value

    # --- completion ---------------------------------------------------------

    def finalize(
        self, artifacts: Sequence[Path] | None = None, *, payload: Any = None
    ) -> RunResult:
        result = RunResult(
            method=self.config.method,
            run_dir=self.run_dir,
            stages=list(self._stages),
            artifacts=[Path(p) for p in (artifacts or [])] + self._artifacts,
            metrics=dict(self._metrics),
            payload=payload,
        )
        write_json(
            self.run_dir / "summary.json",
            {
                "method": result.method,
                "stages": result.stages,
                "artifacts": [str(p) for p in result.artifacts],
                "metrics": result.metrics,
                "wall_s": round(time.perf_counter() - self._t0, 3),
            },
        )
        return result


__all__ = ["RunContext", "RunResult"]
