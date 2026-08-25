"""toolsynth — a unified framework for tool-use data synthesis.

Unified abstract base classes + abstract processes (``toolsynth.core``,
incl. ``BasePipeline``) with one concrete implementation per reproduced
paper under ``toolsynth.methods``:

* ``self_instruct``  — arXiv 2212.10560
* ``agent_instruct`` — arXiv 2407.03502
* ``acebench``       — arXiv 2501.12851
* ``toolace``        — ToolACE (the "grandparent" of Kimi K2's pipeline)
* ``k2_agentic``     — Kimi K2 §3.1.1, the fusion pipeline

Core abstractions: :class:`toolsynth.core.MethodConfig` (per-method
config; CLI > env > ``config.local.py`` > defaults),
:class:`toolsynth.core.BasePipeline` / ``BaseStage`` (the abstract
process template), :meth:`toolsynth.AutoPipeline.create` (the method
registry), and :class:`toolsynth.core.RunContext` (stage/metric/
artifact tracking). Shared algorithm components live in
``toolsynth.llm`` / ``schemas`` / ``generation`` / ``verification`` /
``environment`` / ``evaluation``.
"""

from __future__ import annotations

__version__ = "0.1.0"

from toolsynth.core.config import LLMSettings, MethodConfig
from toolsynth.core.context import RunContext, RunResult
from toolsynth.core.registry import AutoPipeline, list_methods, register_method
from toolsynth.core.pipeline import BasePipeline, BaseStage

__all__ = [
    "__version__",
    "AutoPipeline",
    "BasePipeline",
    "BaseStage",
    "LLMSettings",
    "MethodConfig",
    "RunContext",
    "RunResult",
    "list_methods",
    "register_method",
]
