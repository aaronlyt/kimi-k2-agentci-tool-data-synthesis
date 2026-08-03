"""Integration adapters that bind the abstract LLM protocols to a real run.

These are NOT part of the paper method. The method package
(:mod:`k2_agentic.llm_client`) defines its 10 LLM roles as abstract
``typing.Protocol`` interfaces; the stage algorithms call those abstract
methods but nothing in the package implements them against a real model. This
subpackage supplies the concrete integration glue:

* :mod:`k2_agentic.adapters.deepseek` — 8 DeepSeek-backed adapters for the
  chat-style protocols (ContextTreeExtractor, ToolSpecSynthesizer,
  SystemPromptSynthesizer, TaskGenerator, UserSimulator, Teacher,
  OutcomeResponseEmitter, Judge).
* :mod:`k2_agentic.adapters.qwen_student` — a local Qwen3.5-0.8B
  ``StudentModel`` that computes real mean negative-log-likelihood.

Each adapter makes a **real** model call and returns the typed object the
method algorithm expects (validated by the existing pydantic schemas).
"""

from k2_agentic.adapters._base import DeepSeekBase
from k2_agentic.adapters.deepseek import (
    DeepSeekContextTreeExtractor,
    DeepSeekJudge,
    DeepSeekOutcomeEmitter,
    DeepSeekSystemPromptSynthesizer,
    DeepSeekTaskGenerator,
    DeepSeekTeacher,
    DeepSeekToolSpecSynthesizer,
    DeepSeekUserSimulator,
    build_deepseek_adapters,
)
from k2_agentic.adapters.qwen_student import QwenStudentModel

__all__ = [
    "DeepSeekBase",
    "DeepSeekContextTreeExtractor",
    "DeepSeekJudge",
    "DeepSeekOutcomeEmitter",
    "DeepSeekSystemPromptSynthesizer",
    "DeepSeekTaskGenerator",
    "DeepSeekTeacher",
    "DeepSeekToolSpecSynthesizer",
    "DeepSeekUserSimulator",
    "QwenStudentModel",
    "build_deepseek_adapters",
]
