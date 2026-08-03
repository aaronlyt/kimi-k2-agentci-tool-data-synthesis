"""Text Modification skill wiring for AgentInstruct.

Realizes two §2 algorithms by bundling the Text-Modification-specific
Content Transformation, Seed Instruction, and Refinement flows into a
:class:`src.types.SkillFlows` consumed by the orchestrator (§2 / Alg-5):

* §2 / Alg-9 — the 18 seed-instruction taxonomy agents are built by
  :func:`src.taxonomies.text_modification.build_textmod_agents` (Phase 2).
  This module wires them into the generic
  :class:`src.flows.seed_instruction.SeedInstructionFlow` using the
  ``"random_one"`` engagement policy (§2.2 line 183: "randomly picks one of
  the 18 agents"), and wires Content Transformation as an **identity
  no-op** (§2.2 line 155: Text-Mod operates on the raw seed; content-
  transformation agents are optional here).
* §2 / Alg-10 — the Text-Mod Refinement flow: **exactly one**
  Suggester-Editor pair (§2.2 line 185: "only one Suggester-Editor pair").
  The Suggester's system message directs the LLM to "increase the
  complexity of the generated instructions while taking as input the text
  and the task modification instruction" (§2.2 line 185); the Editor
  produces the corresponding "Modified Instruction" (§2.2 lines 185-187).

Paper-silent note
-----------------
The Text-Mod refinement goals are **paper-silent**: §2.2 lines 185-187
demonstrate the Suggester's behavior *by example only* (suggestions such as
"Incorporate a fictional narrative ...", "Translate the event details into
a poetic format ...", "Frame the event details as a social media post ..."
→ modified instructions). No enumerated goal list is given.
``[UNRESOLVED — search target: §2.2 lines 185-187 gives only by-example
suggestions; no formal goal set]`` per Alg-10. The Suggester/Editor system
messages below are therefore constructed from the by-example behavior
(§2.2 lines 185-187) plus the single stated directive (§2.2 line 185); no
paper content is invented.
"""

from src.agent import Agent
from src.flows.content_transformation import ContentTransformationFlow
from src.flows.refinement import RefinementFlow, SuggesterEditorPair
from src.flows.seed_instruction import SeedInstructionFlow
from src.taxonomies.text_modification import build_textmod_agents
from src.types import SkillFlows

# §2.2 line 185, transcribed verbatim — the Suggester-Editor duo's single
# stated directive: "increase the complexity of the generated instructions
# while taking as input the text and the task modification instruction as
# input." Combined with the by-example behavior of §2.2 lines 185-187
# (narrative / poetic / social-media style suggestions → modified
# instructions) since the paper gives no enumerated goal list.
_TEXTMOD_SUGGESTER_INSTRUCTIONS = (
    "You are the Suggester agent in the Text Modification Refinement Flow. "
    "The Suggester-Editor duo increase the complexity of "
    "the generated instructions while taking as input the text and the task "
    "modification instruction as input. Given a (text, "
    "text modification instruction) pair, propose various approaches to "
    "increase the intricacy of the instruction — for example reframing the "
    "modification as a fictional narrative with colloquial language and a "
    "humorous element, translating the task into a poetic format with "
    "rhyming couplets, or framing it as a social media post using internet "
    "slang and emojis. Emit each approach as a "
    "discrete numbered suggestion (e.g. 'Suggestion 1: ...')."
)

# §2.2 lines 185-187 — the Editor produces the corresponding "Modified
# Instruction" per the Suggester's suggestion.
_TEXTMOD_EDITOR_INSTRUCTIONS = (
    "You are the Editor agent in the Text Modification Refinement Flow. "
    "You receive a (text, text modification instruction) "
    "pair together with a single suggestion from the Suggester agent. "
    "Produce the corresponding 'Modified Instruction' "
    "that rewrites the original modification instruction in accordance with "
    "the suggestion, preserving the underlying text the instruction acts on. "
    "Output only the modified instruction."
)


def build_textmod_refinement_pair(
    model,
    *,
    api_key=None,
    base_url=None,
) -> SuggesterEditorPair:
    """Build the single Text-Modification Suggester-Editor pair (§2 / Alg-10).

    §2.2 line 185 specifies "only one Suggester-Editor pair". The Suggester's
    system message directs the LLM to "increase the complexity of the
    generated instructions" taking "the text and the task modification
    instruction" as input (§2.2 line 185); the Editor produces the
    corresponding "Modified Instruction" (§2.2 lines 185-187). The
    enumerated goal list is paper-silent (see module docstring) — the system
    messages are built from the by-example behavior of §2.2 lines 185-187.

    Args:
        model: The teacher LLM model id (default ``"gpt-4"`` per §1 line 27
            is applied inside :class:`src.agent.Agent` when ``None``).
        api_key: Optional API key for a custom OpenAI-compatible provider.
        base_url: Optional base URL for a custom OpenAI-compatible provider.

    Returns:
        A single :class:`SuggesterEditorPair` (the Text-Mod Refinement Flow
        iterates exactly this one pair, §2.2 line 185).
    """
    suggester = Agent(
        role="Text Modification Refinement Suggester",
        instructions=_TEXTMOD_SUGGESTER_INSTRUCTIONS,
        model=model,
        api_key=api_key,
        base_url=base_url,
    )
    editor = Agent(
        role="Text Modification Refinement Editor",
        instructions=_TEXTMOD_EDITOR_INSTRUCTIONS,
        model=model,
        api_key=api_key,
        base_url=base_url,
    )
    return SuggesterEditorPair(suggester=suggester, editor=editor)


def build_textmod_skill(
    model,
    *,
    api_key=None,
    base_url=None,
) -> SkillFlows:
    """Wire the Text Modification skill into a :class:`SkillFlows`.

    Realizes §2 / Alg-9 (18 taxonomy agents) and §2 / Alg-10 (single
    Suggester-Editor pair) by:

      * Building the 18 Text-Mod taxonomy agents via
        :func:`build_textmod_agents` (Phase 2).
      * Content Transformation Flow = **identity no-op**
        (``ContentTransformationFlow(agents=[])``): §2.2 line 155 states
        Text-Mod "focus[es] here on showing the how the instructions are
        created and refined" and that content-transformation agents "can be
        introduced" but are optional; an empty registry makes the generic
        flow (§2 / Alg-2) return the seed unchanged as the
        :class:`~src.types.TransformedSeed`.
      * Seed Instruction Flow = the 18-agent taxonomy with the
        ``"random_one"`` engagement policy (§2.2 line 183: "randomly picks
        one of the 18 agents"), stamped ``skill="Text Modification"``
        (Table 1, §2 line 78).
      * Refinement Flow = a single-element list wrapping
        :func:`build_textmod_refinement_pair` (§2.2 line 185: "only one
        Suggester-Editor pair").

    Args:
        model: The teacher LLM model id (default ``"gpt-4"`` per §1 line 27
            is applied inside :class:`src.agent.Agent` when ``None``).
        api_key: Optional API key for a custom OpenAI-compatible provider.
        base_url: Optional base URL for a custom OpenAI-compatible provider.

    Returns:
        A :class:`SkillFlows` bundling the three Text-Mod flows for the
        orchestrator (§2 / Alg-5).
    """
    taxonomy_agents = build_textmod_agents(
        model, api_key=api_key, base_url=base_url
    )

    # §2.2 line 155: content-transformation agents are optional for Text-Mod;
    # an empty registry makes ContentTransformationFlow a no-op identity
    # pass (returns the seed unchanged as the TransformedSeed — §2/Alg-2
    # boundary condition; this is NOT the RC "Identity Agent").
    content_transformation = ContentTransformationFlow(agents=[])

    seed_instruction = SeedInstructionFlow(
        taxonomy_agents,
        engagement_policy="random_one",
        skill="Text Modification",
    )

    refinement = RefinementFlow(
        [build_textmod_refinement_pair(model, api_key=api_key, base_url=base_url)]
    )

    return SkillFlows(
        content_transformation=content_transformation,
        seed_instruction=seed_instruction,
        refinement=refinement,
    )
