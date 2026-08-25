"""SelfInstructConfig — per-run knobs (paper-anchored defaults preserved)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from toolsynth.core.config import MethodConfig


class SelfInstructConfig(MethodConfig):
    """Configuration for the SelfInstruct method (arXiv 2212.10560).

    Defaults reproduce the historical ``run.py`` small-scale run: a target
    of 176 (the 175-seed pool + 1) executes exactly one bootstrap batch;
    raise ``target`` toward 52_000 (§1 line 21) for a paper-scale run.
    """

    method = "self-instruct"

    # Terminal pool size (~52K paper-scale; 176 = one batch, historical
    # run.py default). §2.2 / §3.1 line 57.
    target: int = 176
    # RNG seed for the 8-shot in-context sampler (historical --seed).
    rng_seed: int = 0
    # Released 175-seed pool (packaged with the method).
    seed_path: Optional[Path] = None  # default: method dir data/seed_tasks.jsonl
    # Output JSONL (historical on-disk format preserved).
    out: Path = Path("runs/self-instruct/machine_tasks.jsonl")
