"""Data construction + verification package (§2 / Alg-9).

Ported from ``2501.12851_ACEBench/src/data/__init__.py``. Holds both halves
of Alg-9 data construction:

- **Special** — :mod:`.construction` builders (Incomplete / Error /
  Irrelevant) + the :func:`~.construction.multi_agent_dialogue` entry
  point (now delegates to the Normal 3-agent pipeline).
- **Normal** — :mod:`.api_synthesis` (ToolACE TSS API-synthesis pool; kept
  verbatim, see its top NOTE), :mod:`.tool_graph` (ToolFlow graph +
  Algorithm 1 candidate sampling), :mod:`.dialogue_plan` (ToolFlow plan
  generation, Table 14), :mod:`.normal_dialogue` (ToolFlow 3-agent
  protocol, Tables 16-18), and :mod:`.normal` (subcategory builders +
  :func:`~.normal.build_normal_data`).

plus the Automated Quality Inspection (:mod:`.quality` — rule-based
4-dimension check ported locally + LLM voting on the framework's shared
``toolsynth.verification.judges.n_judge_votes``) that both halves flow
through. Human Quality Inspection (§3.1.2 line 82) is a manual expert
procedure and is out of code scope — documented in the docstrings of
:mod:`.quality`, not implemented.

The historical evaluation/sandbox imports of these modules now come from
the shared ``toolsynth.evaluation`` / ``toolsynth.environment.sandbox``
layers; the LLM spine is the retired-``src.llm`` compatibility shim over
:class:`toolsynth.llm.AsyncOpenAICompatLLMClient`.
"""
