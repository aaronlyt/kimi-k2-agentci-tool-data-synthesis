"""Integration adapters that bind the method's LLM roles to a real run.

These are NOT part of the paper method. The historical package defined
its 10 LLM roles as abstract ``typing.Protocol`` interfaces
(``k2_agentic.llm_client``) — those RETIRE. This subpackage supplies the
concrete integration glue over one shared
:class:`toolsynth.llm.BaseLLMClient`:

* :mod:`.deepseek` — the 8 chat-style role bindings (ContextTreeExtractor,
  ToolSpecSynthesizer, SystemPromptSynthesizer, TaskGenerator,
  UserSimulator, Teacher, OutcomeEmitter, Judge), prompt construction
  verbatim; the historical ``_base.py`` helpers ride the core client.
* the Alg-9 ``StudentModel`` (historical ``QwenStudentModel``) RETIRES
  onto :class:`toolsynth.llm.LocalCausalLMNLLScorer`.
"""

from .deepseek import (
    DeepSeekBase,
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
    "build_deepseek_adapters",
]
