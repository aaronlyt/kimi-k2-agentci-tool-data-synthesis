"""ACEBench (arXiv 2501.12851) — method-only reproduction on toolsynth.

Ported from ``2501.12851_ACEBench/src/``: the five-mode pipeline
(``construct`` / ``special`` / ``agent`` / ``grade`` / ``overall``, the
historical ``python -m src.run`` dispatch), the Alg-9 data construction +
Automated Quality Inspection, and the Alg-7 agent loop — behavior preserved
(algorithm code verbatim, prompt templates byte-identical), with the LLM
spine re-based from the retired ``src/llm.py`` onto
:class:`toolsynth.llm.AsyncOpenAICompatLLMClient` (via the method's
:mod:`.llm_compat` shim), the evaluation layer onto
``toolsynth.evaluation``, the sandbox onto
``toolsynth.environment.sandbox``, and the config plumbing onto
:class:`toolsynth.core.config.MethodConfig`.
"""

from .config import ACEBenchConfig
from .pipeline import ACEBenchPipeline

__all__ = ["ACEBenchConfig", "ACEBenchPipeline"]
