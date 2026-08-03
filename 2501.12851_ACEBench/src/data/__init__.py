"""Data construction + verification package (§2 / Alg-9).

Holds both halves of Alg-9 data construction:

- **Special** — :mod:`src.data.construction` builders (Incomplete / Error /
  Irrelevant) + the :func:`~src.data.construction.multi_agent_dialogue` entry
  point (now delegates to the Normal 3-agent pipeline).
- **Normal** — :mod:`src.data.api_synthesis` (ToolACE TSS API-synthesis pool),
  :mod:`src.data.tool_graph` (ToolFlow graph + Algorithm 1 candidate sampling),
  :mod:`src.data.dialogue_plan` (ToolFlow plan generation, Table 14),
  :mod:`src.data.normal_dialogue` (ToolFlow 3-agent protocol, Tables 16-18), and
  :mod:`src.data.normal` (subcategory builders + :func:`build_normal_data`).

plus the Automated Quality Inspection (:mod:`src.data.quality` — rule-based
4-dimension + LLM voting) that both halves flow through. Human Quality
Inspection (§3.1.2 line 82) is a manual expert procedure and is out of code
scope — documented in the docstrings of :mod:`src.data.quality`, not implemented.
"""
