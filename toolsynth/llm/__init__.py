"""LLM boundary primitives: message shapes, the BaseLLMClient ABC, JSON helpers.

The single unified replacement for the five historical per-project clients
(SelfInstruct ``lm_client`` / AgentInstruct ``llm_client`` / ACEBench
``llm`` / ToolACE ``llm_client`` / k2 ``llm_client`` + ``adapters/_base``),
merging each one's best capability:

* lazy HTTP session, no import-time side effects (k2);
* transient-error retry with exponential backoff + jitter, typed
  :class:`LLMCallError`, empty-``choices`` normalization (ACEBench);
* server-side ``n`` probe with sequential fallback and best-effort
  ``response_format`` (ToolACE);
* JSON-mode + pydantic self-correcting parse (k2 ``adapters/_base``).
"""

from toolsynth.llm.base import (
    BaseLLMClient,
    ChatCompletion,
    ChatMessage,
    LLMCallError,
)
from toolsynth.llm.embedder import Embedder, OpenAICompatEmbedder
from toolsynth.llm.json_utils import extract_json_text, strip_unknown
from toolsynth.llm.local_nll import BaseNLLErrorScorer, LocalCausalLMNLLScorer

__all__ = [
    "BaseLLMClient",
    "BaseNLLErrorScorer",
    "ChatCompletion",
    "ChatMessage",
    "Embedder",
    "LLMCallError",
    "LocalCausalLMNLLScorer",
    "OpenAICompatEmbedder",
    "extract_json_text",
    "strip_unknown",
]
