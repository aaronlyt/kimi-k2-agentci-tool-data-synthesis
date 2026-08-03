"""Reading Comprehension skill wiring for AgentInstruct.

Realizes three §2 algorithms by bundling the RC-specific Content
Transformation, Seed Instruction, and Refinement flows into a
:class:`src.types.SkillFlows` consumed by the orchestrator (§2 / Alg-5):

* §2 / Alg-6 + §2 / Alg-7 — the 9 content-transformation agents and the 15
  seed-instruction taxonomy agents are built by
  :func:`src.taxonomies.reading_comprehension.build_rc_agents` (Phase 2).
  This module wires them into the generic
  :class:`src.flows.content_transformation.ContentTransformationFlow`
  (random-pick-one per seed, §2.1 line 99) and the generic
  :class:`src.flows.seed_instruction.SeedInstructionFlow`
  (random-one engagement per seed — a paper-silent placeholder for the
  CT-agent-determined subset of §2.1 line 131; see "Paper-silent defaults").
* §2 / Alg-8 — the RC Refinement flow: **multiple** Suggester-Editor pairs
  (§2.1 line 147: "The refinement flow contains multiple suggester-editor
  agents") whose Suggester system message embeds the three verbatim RC
  refinement goals (§2.1 line 147) and whose Editor system message directs
  the LLM to "modify the instructions in accordance with these suggestions"
  (§2 line 74). Built by :func:`build_rc_refinement_pairs` and wrapped in a
  :class:`src.flows.refinement.RefinementFlow`.

Paper-silent defaults
--------------------
**1. RC Suggester-Editor pair count.** The exact count is **paper-silent**:
§2.1
line 147 says only "multiple suggester-editor agents" and gives no integer.
``[UNRESOLVED — search target: §2.1 line 147 pins "multiple" but no exact
count]`` per Alg-8. :func:`build_rc_refinement_pairs` therefore takes a
``num_pairs: int = 3`` default (≥2, since the paper contrasts "multiple"
with Text-Modification's "only one Suggester-Editor pair", §2.2 line 185);
this default is documented as paper-silent and is overridable by the caller.

**2. RC Seed-Instruction engagement = ``"random_one"``.** §2.1 line 131 says
the orchestration "will engage a subset of these agents, determined by the
content transformation agent in the preceding step" — i.e. the *Content
Transformation* agent selects which taxonomy agents engage. That CT→SI
subset handoff is ``[UNRESOLVED]`` (the CT flow emits no subset and the
orchestrator passes none), so as a paper-silent placeholder the SI flow uses
the ``"random_one"`` policy (the Text-Modification rule, §2.2 line 183):
exactly one of the 15 taxonomy agents engages per seed. This bounds the
per-seed cost (one taxonomy call instead of 15); to restore multi-agent
engagement, construct
``SeedInstructionFlow(..., engagement_policy="subset")`` and wire the
CT-determined subset yourself. No paper content is invented.
"""

from src.agent import Agent
from src.flows.content_transformation import ContentTransformationFlow
from src.flows.refinement import RefinementFlow, SuggesterEditorPair
from src.flows.seed_instruction import SeedInstructionFlow
from src.taxonomies.reading_comprehension import build_rc_agents
from src.types import SkillFlows

# §2.1 line 147, transcribed verbatim — the three RC refinement goals the
# Suggester agents target. Used verbatim to stay faithful to the paper; do
# not paraphrase.
_RC_REFINEMENT_GOALS = (
    "1. Modify the passage to make the question unanswerable.",
    "2. Modify the passage to alter the answer, if possible, in opposite direction.",
    "3. Modify the questions or answer choices (if applicable) to make them complex.",
)

# §2 line 74, transcribed verbatim — the Suggester's directive to "propose
# various approaches to increase the intricacy"; mirrors the paper's
# Suggester example (§2.1 lines 149-151: numbered suggestions like
# "Introduce a hypothetical study ...", "Add a layer of complexity ...",
# "Include a distractor option ...").
_RC_SUGGESTER_INSTRUCTIONS = (
    "You are a Suggester agent in the Reading Comprehension Refinement Flow. "
    "You receive a (passage, question) pair and must "
    "initially propose various approaches to increase the intricacy of the "
    "initial instructions — making them more complex, unsolvable, or tricky. "
    "Create more such (passage, question) pairs pursuing the "
    "following goals, stated verbatim:\n"
    + "\n".join(_RC_REFINEMENT_GOALS)
    + "\n\nEmit each approach as a discrete numbered suggestion (e.g. "
    "'Suggestion 1: ...'). Goal 2 is conditional ('if possible') and may be "
    "skipped for a given pair; goals 1 and 3 should always be addressed when "
    "applicable. Mirror the style of suggestions such as 'Introduce a "
    "hypothetical study ...', 'Add a layer of complexity ...', 'Include a "
    "distractor option ...'."
)

# §2 line 74, transcribed verbatim — the Editor's directive to "modify the
# instructions in accordance with these suggestions"; mirrors the paper's
# Editor example (§2.1 lines 149-151: "Modification 3 ..." producing a
# revised multiple-choice question per suggestion).
_RC_EDITOR_INSTRUCTIONS = (
    "You are an Editor agent in the Reading Comprehension Refinement Flow. "
    "You receive a (passage, question) pair together with "
    "a single suggestion from a Suggester agent. Modify the instructions in "
    "accordance with these suggestions: produce a revised "
    "(passage, question) pair that realizes the suggestion. Output only the "
    "modified passage and question (and answer choices if applicable), "
    "mirroring the 'Modification N' style."
)


def build_rc_refinement_pairs(
    model,
    *,
    api_key=None,
    base_url=None,
    num_pairs: int = 3,
) -> list[SuggesterEditorPair]:
    """Build the multiple RC Suggester-Editor pairs (§2 / Alg-8).

    §2.1 line 147 specifies "multiple suggester-editor agents"; each pair's
    Suggester embeds the three verbatim RC refinement goals (§2.1 line 147)
    and the Editor applies each suggestion (§2 line 74).

    Args:
        model: The teacher LLM model id (default ``"gpt-4"`` per §1 line 27
            is applied inside :class:`src.agent.Agent` when ``None``).
        api_key: Optional API key for a custom OpenAI-compatible provider.
        base_url: Optional base URL for a custom OpenAI-compatible provider.
        num_pairs: Number of Suggester-Editor pairs to construct.
            **Paper-silent default = 3** (§2.1 line 147 says "multiple" but
            pins no integer; 3 is chosen ≥2 to contrast with Text-Mod's
            single pair, §2.2 line 185). Must be ≥ 1.

    Returns:
        A list of ``num_pairs`` :class:`SuggesterEditorPair` objects, each
        carrying a fresh Suggester and Editor :class:`Agent` sharing the RC
        refinement system messages.

    Raises:
        ValueError: If ``num_pairs < 1`` (§2.1 line 147 requires "multiple",
            i.e. at least one pair; zero pairs would disable refinement
            entirely, contradicting the stated flow).
    """
    if num_pairs < 1:
        raise ValueError(
            "num_pairs must be >= 1: §2.1 line 147 specifies 'multiple "
            "suggester-editor agents' for the RC Refinement Flow."
        )

    pairs: list[SuggesterEditorPair] = []
    for i in range(num_pairs):
        suggester = Agent(
            role=f"RC Refinement Suggester {i + 1}",
            instructions=_RC_SUGGESTER_INSTRUCTIONS,
            model=model,
            api_key=api_key,
            base_url=base_url,
        )
        editor = Agent(
            role=f"RC Refinement Editor {i + 1}",
            instructions=_RC_EDITOR_INSTRUCTIONS,
            model=model,
            api_key=api_key,
            base_url=base_url,
        )
        pairs.append(SuggesterEditorPair(suggester=suggester, editor=editor))
    return pairs


def build_rc_skill(
    model,
    *,
    api_key=None,
    base_url=None,
) -> SkillFlows:
    """Wire the Reading Comprehension skill into a :class:`SkillFlows`.

    Realizes §2 / Alg-6 (9 transformation agents), §2 / Alg-7 (15 taxonomy
    agents), and §2 / Alg-8 (multiple Suggester-Editor pairs) by:

      * Building the RC transformation + taxonomy agents via
        :func:`build_rc_agents` (Phase 2).
      * Content Transformation Flow = the 9-agent registry with the paper's
        random-pick-one-per-seed policy (§2.1 line 99).
      * Seed Instruction Flow = the 15-agent taxonomy with the
        ``"random_one"`` engagement policy (paper-silent placeholder for the
        CT-determined subset of §2.1 line 131 — see "Paper-silent defaults"),
        stamped ``skill="Reading Comprehension"`` (Table 1, §2 line 78).
      * Refinement Flow = :func:`build_rc_refinement_pairs` (multiple pairs,
        §2.1 line 147; paper-silent default count).

    Args:
        model: The teacher LLM model id (default ``"gpt-4"`` per §1 line 27
            is applied inside :class:`src.agent.Agent` when ``None``).
        api_key: Optional API key for a custom OpenAI-compatible provider.
        base_url: Optional base URL for a custom OpenAI-compatible provider.

    Returns:
        A :class:`SkillFlows` bundling the three RC flows for the
        orchestrator (§2 / Alg-5).
    """
    transformation_agents, taxonomy_agents = build_rc_agents(
        model, api_key=api_key, base_url=base_url
    )

    content_transformation = ContentTransformationFlow(transformation_agents)

    seed_instruction = SeedInstructionFlow(
        taxonomy_agents,
        engagement_policy="random_one",
        skill="Reading Comprehension",
    )

    refinement = RefinementFlow(
        build_rc_refinement_pairs(
            model, api_key=api_key, base_url=base_url
        )
    )

    return SkillFlows(
        content_transformation=content_transformation,
        seed_instruction=seed_instruction,
        refinement=refinement,
    )
