"""Reading Comprehension taxonomy registries for AgentInstruct.

Realizes two §2 algorithms:

* §2 / Alg-6 — the **Content Transformation** registry: 9 agents, transcribed
  verbatim from Appendix A.1 lines 664-680. Per §2.1 line 99 the Reading
  Comprehension flow "encompasses a suite of nine content transformation
  agents"; the generic Content Transformation Flow (Alg-2) randomly picks one
  per seed (§2.1 line 99: "Given a seed article, the flow will randomly pick
  one of the Content Transformation Agents") and the chosen agent will
  "assess the seed article and attempt to generate the text passages"
  (§2.1 line 99).
* §2 / Alg-7 — the **Seed Instruction** taxonomy registry: 15 enumerated
  question types (a subset of the 43 compiled in §2.1 line 127; the other 28
  are paper-silent), transcribed verbatim from Appendix A.1 lines 684-712.
  Per §2.1 line 131 "We have defined multiple Agents targeting these
  categories. Each of these agent receives as input a piece of text and
  generates a list of questions based on a predefined question type."

Both registries are plain ``list[tuple[str, str]]`` so a user can ``.append``
to extend them (§2 line 72: "pre-defined, but extensible, taxonomy"). The
``instructions`` of every entry embeds the agent's verbatim Appendix A.1
description wrapped into a directive to perform the transformation / question
generation from a seed passage.
"""

from typing import List, Tuple

from src.agent import Agent

# ---------------------------------------------------------------------------
# §2 / Alg-6 — Content Transformation agents (9)
# Appendix A.1 lines 664-680, transcribed verbatim.
# ---------------------------------------------------------------------------

RC_TRANSFORMATION_AGENTS: List[Tuple[str, str]] = [
    (
        "Argument Passage Generator",
        "You are the Argument Passage Generator. This agent is adept at "
        "creating passages that articulate arguments, which may occasionally "
        "contain logical inconsistencies. Given a seed article, assess the "
        "seed article and attempt to generate the text passages.",
    ),
    (
        "Debate Passage Generator",
        "You are the Debate Passage Generator. It specializes in crafting "
        "passages that mimic the structure and content of debate transcripts. "
        "Given a seed article, assess the seed article and attempt to generate "
        "the text passages.",
    ),
    (
        "Conversation Passage Generator",
        "You are the Conversation Passage Generator. This agent generates "
        "passages that depict dialogues. Given a seed article, assess the "
        "seed article and attempt to generate the text passages.",
    ),
    (
        "Meeting Transcript Generator",
        "You are the Meeting Transcript Generator. It is designed to produce "
        "meeting transcripts. Given a seed article, assess the seed article "
        "and attempt to generate the text passages.",
    ),
    (
        "Poem Generator",
        "You are the Poem Generator. This agent generates poems. Given a seed "
        "article, assess the seed article and attempt to generate the text "
        "passages.",
    ),
    (
        "Satirical Passage Generator",
        "You are the Satirical Passage Generator. It creates texts infused "
        "with satirical wit. Given a seed article, assess the seed article "
        "and attempt to generate the text passages.",
    ),
    (
        "Instructional Passage Generator",
        "You are the Instructional Passage Generator. This agent generates "
        "passages resembling instructional manuals. Given a seed article, "
        "assess the seed article and attempt to generate the text passages.",
    ),
    (
        "Long Text Generator",
        "You are the Long Text Generator. It extends the original text by "
        "incorporating additional information, thereby increasing its length. "
        "Given a seed article, assess the seed article and attempt to "
        "generate the text passages.",
    ),
    (
        "Identity Agent",
        "You are the Identity Agent. A straightforward agent that replicates "
        "the input text verbatim. Given a seed article, assess the seed "
        "article and attempt to generate the text passages.",
    ),
]

# ---------------------------------------------------------------------------
# §2 / Alg-7 — Seed Instruction taxonomy (15 enumerated of 43 question types)
# Appendix A.1 lines 684-712, transcribed verbatim. The remaining 28 of the 43
# (§2.1 line 127) are paper-silent; the registry is extensible per §2 line 72.
# ---------------------------------------------------------------------------

RC_QUESTION_TYPES: List[Tuple[str, str]] = [
    (
        "Literal Comprehension Question (Short Answer (or list))",
        "You generate Literal Comprehension Question (Short Answer (or list)) "
        "questions: a question that asks for a specific detail(s) or fact(s) "
        "clearly stated in the text. Given a passage, generate a list of "
        "questions based on this predefined question type.",
    ),
    (
        "Numerical Discrete Reasoning (Reasoning)",
        "You generate Numerical Discrete Reasoning (Reasoning) questions: "
        "questions that require the reader to use numerical reasoning over "
        "many facts from the text. Given a passage, generate a list of "
        "questions based on this predefined question type.",
    ),
    (
        "Critical Comprehension Question (True/False)",
        "You generate Critical Comprehension Question (True/False) questions: "
        "construct two statements about the purpose or point of view that the "
        "reader must assess as true or false, with one being true and the "
        "other false. Given a passage, generate a list of questions based on "
        "this predefined question type.",
    ),
    (
        "Evaluative Comprehension Question (Essay)",
        "You generate Evaluative Comprehension Question (Essay) questions: an "
        "open-ended question that prompts an in-depth analysis of the text's "
        "theme or the effectiveness of an argument. Given a passage, generate "
        "a list of questions based on this predefined question type.",
    ),
    (
        "Vocabulary and Language Use (Fill-in-the-Blank)",
        "You generate Vocabulary and Language Use (Fill-in-the-Blank) "
        "questions: a fill-in-the-blank question that tests understanding of a "
        "particular word or phrase used in the text. Given a passage, "
        "generate a list of questions based on this predefined question type.",
    ),
    (
        "Relationship Comprehension Question (Matching)",
        "You generate Relationship Comprehension Question (Matching) "
        "questions: a matching question where respondents pair items based on "
        "a specific criterion. Given a passage, generate a list of questions "
        "based on this predefined question type.",
    ),
    (
        "Sequencing Events (Ordering)",
        "You generate Sequencing Events (Ordering) questions: a series of "
        "events from the text arranged in the correct chronological order. "
        "Given a passage, generate a list of questions based on this "
        "predefined question type.",
    ),
    (
        "Strengthen",
        "You generate Strengthen questions: identify information that would "
        "make the argument's conclusion more likely to be true. Given a "
        "passage, generate a list of questions based on this predefined "
        "question type.",
    ),
    (
        "Weaken",
        "You generate Weaken questions: find evidence or an argument that "
        "would make the conclusion less likely to be true. Given a passage, "
        "generate a list of questions based on this predefined question type.",
    ),
    (
        "Assumption (Necessary Assumption)",
        "You generate Assumption (Necessary Assumption) questions: determine "
        "what must be true for the argument to hold. Given a passage, "
        "generate a list of questions based on this predefined question type.",
    ),
    (
        "Flaw",
        "You generate Flaw questions: point out a mistake in the argument's "
        "reasoning. Given a passage, generate a list of questions based on "
        "this predefined question type.",
    ),
    (
        "Inference (Must Be True)",
        "You generate Inference (Must Be True) questions: Choose an option "
        "that logically follows from the information provided. Given a "
        "passage, generate a list of questions based on this predefined "
        "question type.",
    ),
    (
        "Principle (Identify the Principle)",
        "You generate Principle (Identify the Principle) questions: Recognize "
        "the general rule or principle that underlies the argument. Given a "
        "passage, generate a list of questions based on this predefined "
        "question type.",
    ),
    (
        "Method of Reasoning (Describe the Argument)",
        "You generate Method of Reasoning (Describe the Argument) questions: "
        "Describe how the argument is constructed logically. Given a passage, "
        "generate a list of questions based on this predefined question type.",
    ),
    (
        "Resolve the Paradox",
        "You generate Resolve the Paradox questions: Offer an explanation "
        "that reconciles seemingly contradictory information. Given a "
        "passage, generate a list of questions based on this predefined "
        "question type.",
    ),
]


def build_rc_agents(
    model,
    *,
    api_key=None,
    base_url=None,
) -> Tuple[List[Agent], List[Agent]]:
    """Instantiate the Reading Comprehension transformation and taxonomy agents.

    Realizes §2 / Alg-6 (9 transformation agents, Appendix A.1 lines 664-680)
    and §2 / Alg-7 (15 taxonomy agents, Appendix A.1 lines 684-712). Each
    registry tuple is turned into a running ``Agent`` via the Phase-1 contract
    ``Agent(role, instructions, model=..., api_key=..., base_url=...)``.

    Args:
        model: The teacher LLM model id (default ``"gpt-4"`` per §1 line 27 is
            applied inside :class:`src.agent.Agent` when ``None``).
        api_key: Optional API key for a custom OpenAI-compatible provider.
        base_url: Optional base URL for a custom OpenAI-compatible provider.

    Returns:
        A ``(transformation_agents, taxonomy_agents)`` pair — 9 transformation
        agents and 15 taxonomy agents.
    """
    transformation_agents: List[Agent] = [
        Agent(
            role,
            instructions,
            model=model,
            api_key=api_key,
            base_url=base_url,
        )
        for role, instructions in RC_TRANSFORMATION_AGENTS
    ]
    taxonomy_agents: List[Agent] = [
        Agent(
            label,
            instructions,
            model=model,
            api_key=api_key,
            base_url=base_url,
        )
        for label, instructions in RC_QUESTION_TYPES
    ]
    return transformation_agents, taxonomy_agents
