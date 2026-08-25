"""DeepSeek chat-completions multi-agent interaction loop for Agent evaluation (§2 / Alg-7).

Ported from ``2501.12851_ACEBench/src/agent/``; the async spine is the
framework's :class:`toolsynth.llm.AsyncOpenAICompatLLMClient` (via
:mod:`toolsynth.methods.acebench.llm_compat`), the grading half lives in
``toolsynth.evaluation`` and the sandbox in
``toolsynth.environment.sandbox``.
"""
