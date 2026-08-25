"""Kimi K2 §3.1.1 agentic tool-data synthesis (the FUSION pipeline) —
method-only reproduction on ``toolsynth``.

Registered as ``"k2-agentic"``. The algorithmic stages (Alg-3..Alg-13)
port method-local; the old infrastructure retired onto core (see
``stages/__init__.py`` and ``pipeline.py`` docstrings for the map). The
source-paper documents live under ``docs/`` (``kimi-k2.md`` /
``pipeline_reconstruction.md`` / ``plan.md`` + refs), the packaged seed
under ``data/sample_seed.json``.
"""

from .config import K2AgenticConfig
from .pipeline import K2AgenticPipeline, PipelineDeps

__all__ = ["K2AgenticConfig", "K2AgenticPipeline", "PipelineDeps"]
