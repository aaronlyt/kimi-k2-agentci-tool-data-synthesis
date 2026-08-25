"""Agent and Persona — Stage-2 agent-config data structures.

Realizes the ``Agent`` / ``Persona`` half of **Alg-2** (``plan.md §2``),
grounded in:

* kimi-k2.md §3.1.1 (line 264): *"thousands of distinct agents by
  synthesizing various system prompts and equipping them with different
  combinations of tools."* An ``Agent`` is exactly the ``(system_prompt,
  tool_subset)`` pair (``pipeline_reconstruction.md §2.1`` lines 165–179).
* kimi-k2.md §3.1.1 (line 270): *"LLM-generated user personas with distinct
  communication styles and preferences."* The three persona axes named —
  communication style, expertise, preferences — are the cited floor; the
  paper does **not** enumerate values per axis, so :class:`Persona` carries
  free-form strings and defines no enum (per ``pipeline_reconstruction.md
  §7`` — not doc-fixed).
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class Persona(BaseModel):
    """A user persona for Stage-3 user simulation (Alg-10).

    The three axes are kimi-k2.md §3.1.1 line 270's "distinct communication
    styles and preferences" plus the expertise dimension the
    reconstruction-doc's persona-prompt rendering requires. Each axis is a
    free-form string: the paper does not fix a value set, so no enum is
    invented.
    """

    model_config = ConfigDict(extra="forbid")

    communication_style: str
    expertise_level: str
    preference_set: str


class Agent(BaseModel):
    """A tool-augmented agent = ``(system_prompt, tools)``.

    ``tools`` is a list of ``ToolSpec.name`` strings (repo lookups
    downstream — Alg-8 ``generate_agents`` stores names, not the full
    specs). The system prompt is the LLM-synthesised persona + expertise +
    behaviour-pattern prompt (Alg-8).
    """

    model_config = ConfigDict(extra="forbid")

    system_prompt: str = Field(
        min_length=1,
        description="Persona + expertise + behaviour-pattern prompt [paper, kimi-k2.md §3.1.1 line 264].",
    )
    tools: list[str] = Field(
        default_factory=list,
        description="Tool names (indices into the repo); populated by Alg-8 sample_tool_subset.",
    )
