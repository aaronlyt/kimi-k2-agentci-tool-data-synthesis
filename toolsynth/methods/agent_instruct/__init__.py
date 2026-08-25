"""AgentInstruct (arXiv 2407.03502) — method-only reproduction on toolsynth.

Ported from ``2407.03502_AgentInstruct/`` (src/**): the Figure-2 three-flow
loop (§2 / Alg-2/3/4/5), the 17-skill Table-1 registry (Alg-14) with the 3
case-study skills wired, and the Tool-Use native tool-calling substrate —
behavior preserved exactly (docstrings, prompt templates and verbatim-paper
transcriptions untouched), with the LLM substrate re-based from the retired
raw-``openai`` ``Backend`` onto :class:`toolsynth.llm.BaseLLMClient` and the
config plumbing onto :class:`toolsynth.core.config.MethodConfig`.
"""

from .config import AgentInstructConfig
from .pipeline import AgentInstructPipeline

__all__ = ["AgentInstructConfig", "AgentInstructPipeline"]
