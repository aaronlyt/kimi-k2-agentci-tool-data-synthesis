"""ACEBenchConfig — per-run knobs (paper-anchored defaults preserved)."""

from __future__ import annotations

from pathlib import Path
from typing import List, Literal, Optional

from pydantic import Field

from toolsynth.core.config import MethodConfig


class ACEBenchConfig(MethodConfig):
    """Configuration for the ACEBench method (arXiv 2501.12851).

    Fields mirror the historical ``2501.12851_ACEBench/src/run.py`` argparse;
    defaults are the ``run.py`` defaults. The five ``--mode`` pipelines share
    one config: ``construct`` / ``special`` / ``agent`` are generation flows
    (they build an LLM client from ``llm``), ``grade`` / ``overall`` are
    offline eval flows (no client). Endpoint coordinates (the historical
    ``--api-key`` / ``--base-url`` / ``--model`` / ``--config`` flags) resolve
    through the framework's ``MethodConfig`` (root ``config.local.py`` + env)
    into the ``llm`` block.
    """

    method = "acebench"

    #: Which pipeline to run (historical ``--mode``, required there too).
    mode: Literal["construct", "special", "agent", "grade", "overall"]
    # --- construct ---------------------------------------------------------
    #: Normal subcategory (single_turn / multi_turn / similar_apis /
    #: preference / atom_{number,enum,list,bool,object} and the *_parallel /
    #: multi_turn_{switch,adjust} keys).
    subcategory: str = "single_turn"
    #: Number of instances to build.
    n: int = 5
    #: Synthesized API pool size (ToolACE TSS target).
    pool_size: int = 20
    #: Bilingual languages to emit.
    languages: List[str] = Field(default_factory=lambda: ["en", "zh"])
    #: Skip Automated Quality Inspection.
    no_inspect: bool = False
    #: LLM judges per quality check (majority vote, ties reject).
    n_judges: int = 3
    #: Also write the synthesized API pool here.
    emit_pool: Optional[Path] = None
    # --- special -----------------------------------------------------------
    #: Special defect category.
    category: Literal["incomplete", "error", "irrelevant"] = "incomplete"
    #: JSONL of tool defs for incomplete/error.
    pool: Optional[Path] = None
    #: Path to a single tool-def JSON.
    seed_tool: Optional[Path] = None
    #: normal.jsonl for irrelevant (produce it with mode="construct").
    from_normal: Optional[Path] = None
    # --- agent -------------------------------------------------------------
    #: Scenario subset (default: all 4).
    scenario: Optional[List[str]] = None
    #: User-simulator model name (metadata on the framework — the client
    #: carries the model; see the agent loop's port note).
    user_sim_model: Optional[str] = None
    #: Outer alternation cap (run.py default; the loop's own DEFAULT_MAX_TURNS
    #: is 15 — run.py always passed 8).
    max_turns: int = 8
    #: Inner tool-call cap.
    max_tool_rounds: int = 10
    #: Runs per scenario.
    repeats: int = 1
    # --- grade / overall inputs --------------------------------------------
    #: grade: instances JSONL.
    instances: Optional[Path] = None
    #: grade: parallel model-output JSONL.
    outputs: Optional[Path] = None
    #: overall: graded Normal JSONL.
    normal_graded: Optional[Path] = None
    #: overall: graded Special JSONL.
    special_graded: Optional[Path] = None
    #: overall: agent records JSONL.
    agent_results: Optional[Path] = None
    # --- outputs -----------------------------------------------------------
    #: Output path (default ``out/<mode>.jsonl`` / ``.json``, as in run.py).
    out: Optional[Path] = None


__all__ = ["ACEBenchConfig"]
