"""toolsynth — a transformers-style framework for tool-use data synthesis.

Unified abstract base classes + abstract processes (``toolsynth.core``,
``toolsynth.pipeline``) with one concrete implementation per reproduced
paper under ``toolsynth.methods``:

* ``self_instruct``  — arXiv 2212.10560
* ``agent_instruct`` — arXiv 2407.03502
* ``acebench``       — arXiv 2501.12851
* ``toolace``        — ToolACE (the "grandparent" of Kimi K2's pipeline)
* ``k2_agentic``     — Kimi K2 §3.1.1, the fusion pipeline

The transformers analogue:

==========================  =============================================
transformers                toolsynth
==========================  =============================================
``PretrainedConfig``        :class:`toolsynth.core.MethodConfig`
``PreTrainedModel``         :class:`toolsynth.pipeline.BasePipeline`
``AutoModel.from_pretrained`` :meth:`toolsynth.AutoPipeline.create`
``Trainer`` state/callbacks :class:`toolsynth.core.RunContext`
shared backbones            ``toolsynth.llm`` / ``schemas`` / ``generation``
                            / ``verification`` / ``environment`` / ``evaluation``
``models/<family>/``        ``toolsynth/methods/<paper>/``
==========================  =============================================
"""

from __future__ import annotations

__version__ = "0.1.0"

from toolsynth.core.config import LLMSettings, MethodConfig
from toolsynth.core.context import RunContext, RunResult
from toolsynth.core.registry import AutoPipeline, list_methods, register_method
from toolsynth.pipeline.base import BasePipeline, BaseStage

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
