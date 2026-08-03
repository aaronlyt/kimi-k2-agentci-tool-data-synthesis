"""SELF-INSTRUCT (Wang et al., 2022; arXiv:2212.10560) -- method implementation.

Implements the paper's *method* (§2): the four-step self-instruction
data-generation pipeline (instruction generation / classification identification /
input-first + output-first instance generation / filtering) and the
instruction-tuning procedure. Experiments, evaluation metrics and baselines are
out of scope.

The base LM is pluggable. The paper used OpenAI's closed ``davinci``; this package
ships :class:`~self_instruct.lm_client.DeepSeekLMClient`, an OpenAI-compatible
adapter backed by DeepSeek's ``deepseek-v4-flash`` Chat Completions API. Any
client exposing ``completions.create(prompt=...) -> choices[0].text`` may be
injected into :class:`~self_instruct.pipeline.SelfInstructPipeline`.
"""

from .lm_client import DeepSeekLMClient

__all__ = ["DeepSeekLMClient"]
