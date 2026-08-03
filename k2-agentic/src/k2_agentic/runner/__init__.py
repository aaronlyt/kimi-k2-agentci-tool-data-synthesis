"""End-to-end runner for the K2-agentic synthesis pipeline.

Entry point::

    PYTHONPATH=src python -m k2_agentic.runner.run

Wires the DeepSeek adapters + local Qwen StudentModel into a
:class:`~k2_agentic.pipeline.PipelineDeps` and drives the real method pipeline.
"""

from k2_agentic.runner.config import RunConfig
from k2_agentic.runner.fixtures import load_seed
from k2_agentic.runner.run import build_pipeline_deps, main

__all__ = ["RunConfig", "load_seed", "build_pipeline_deps", "main"]
