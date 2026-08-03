"""Text Modification taxonomy registry for AgentInstruct.

Realizes §2 / Alg-9 — the **Seed Instruction** taxonomy registry of 18 text
modification task types, transcribed verbatim from Appendix A.2 lines 718-752.
Per §2.2 lines 157-159 "We have currently compiled a collection of 18 types of
text modification tasks ... We define an Agent for each of the task type. Each
agent takes as input a piece of text and creates several text modification
tasks of the associated type."

The registry is a plain ``list[tuple[str, str]]`` so a user can ``.append`` to
extend it (§2 line 72: "pre-defined, but extensible, taxonomy"). Each
``instructions`` embeds the type's verbatim Appendix A.2 description wrapped
into a directive to create several tasks of that type from a piece of text
(§2.2 line 159).
"""

from typing import List, Tuple

from src.agent import Agent

# ---------------------------------------------------------------------------
# §2 / Alg-9 — Seed Instruction taxonomy (18 text modification types)
# Appendix A.2 lines 718-752, transcribed verbatim.
# ---------------------------------------------------------------------------

TEXT_MODIFICATION_TYPES: List[Tuple[str, str]] = [
    (
        "Paraphrasing",
        "You create Paraphrasing tasks: Rewriting text using different words "
        "and sentence structures while maintaining the original meaning. "
        "Given a piece of text, create several text modification tasks of "
        "this type.",
    ),
    (
        "Text Simplification",
        "You create Text Simplification tasks: Making text easier to read and "
        "understand by using simpler words and sentence structures, often for "
        "children or language learners. Given a piece of text, create several "
        "text modification tasks of this type.",
    ),
    (
        "Text Expansion",
        "You create Text Expansion tasks: Adding more information or detail to "
        "make text more comprehensive or to meet a certain word count. Given "
        "a piece of text, create several text modification tasks of this type.",
    ),
    (
        "Text Translation",
        "You create Text Translation tasks: Converting text from one language "
        "to another while attempting to preserve the original meaning as "
        "closely as possible. Given a piece of text, create several text "
        "modification tasks of this type.",
    ),
    (
        "Text Formatting",
        "You create Text Formatting tasks: Altering the appearance of text to "
        "improve readability or for stylistic purposes. Given a piece of "
        "text, create several text modification tasks of this type.",
    ),
    (
        "Sentiment Modification",
        "You create Sentiment Modification tasks: Changing the tone of the "
        "text to alter its emotional impact, such as making a sentence sound "
        "more positive or negative. Given a piece of text, create several "
        "text modification tasks of this type.",
    ),
    (
        "Text Annotation",
        "You create Text Annotation tasks: Adding notes, comments, or "
        "explanations to a text, often for the purpose of analysis or to "
        "provide additional context. Given a piece of text, create several "
        "text modification tasks of this type.",
    ),
    (
        "Keyword Replacement",
        "You create Keyword Replacement tasks: Substituting specific words or "
        "phrases with synonyms or related terms. Given a piece of text, "
        "create several text modification tasks of this type.",
    ),
    (
        "Text Removing",
        "You create Text Removing tasks: Redacting or removing content from "
        "text. Given a piece of text, create several text modification tasks "
        "of this type.",
    ),
    (
        "Text Capitalization",
        "You create Text Capitalization tasks: Adjusting the case of letters "
        "in text, such as converting to uppercase, lowercase, title case, or "
        "sentence case, starting every sentence with a particular letter, "
        "word. Given a piece of text, create several text modification tasks "
        "of this type.",
    ),
    (
        "Text Styling",
        "You create Text Styling tasks: Applying styles like bold, italics, "
        "underline, etc., to emphasize certain parts of the text or for "
        "aesthetic purposes. Given a piece of text, create several text "
        "modification tasks of this type.",
    ),
    (
        "Content Rewriting",
        "You create Content Rewriting tasks: Extensively modifying a text to "
        "produce a new version, which could involve changing the perspective, "
        "style, or target audience. Given a piece of text, create several "
        "text modification tasks of this type.",
    ),
    (
        "Data Normalization",
        "You create Data Normalization tasks: Standardizing text to ensure "
        "consistency, such as converting dates and times to a standard format "
        "or unifying the spelling of words. Given a piece of text, create "
        "several text modification tasks of this type.",
    ),
    (
        "Plagiarism Rewording",
        "You create Plagiarism Rewording tasks: Altering text to avoid "
        "plagiarism, ensuring that the content is original. Given a piece of "
        "text, create several text modification tasks of this type.",
    ),
    (
        "Code Switching",
        "You create Code Switching tasks: Alternating between languages or "
        "dialects within a text, often to reflect bilingual speakers' "
        "patterns or for creative writing. Given a piece of text, create "
        "several text modification tasks of this type.",
    ),
    (
        "Text Obfuscation",
        "You create Text Obfuscation tasks: Intentionally making text vague "
        "or harder to understand, sometimes for security purposes (like "
        "masking personal data). Given a piece of text, create several text "
        "modification tasks of this type.",
    ),
    (
        "Textual Entailment",
        "You create Textual Entailment tasks: Modifying a sentence or phrase "
        "to either entail or contradict another sentence, often used in "
        "natural language processing tasks. Given a piece of text, create "
        "several text modification tasks of this type.",
    ),
    (
        "Rewriting with vocabulary limitations",
        "You create Rewriting with vocabulary limitations tasks: Rewriting "
        "the entire text or a piece of it while using a limited vocabulary. "
        "For example, all words should start with letter 'a', all n-th word "
        "should start with letter 'b', each sentence should start with a "
        "'vowel', etc. Given a piece of text, create several text "
        "modification tasks of this type.",
    ),
]


def build_textmod_agents(
    model,
    *,
    api_key=None,
    base_url=None,
) -> List[Agent]:
    """Instantiate the Text Modification taxonomy agents.

    Realizes §2 / Alg-9 — one ``Agent`` per text modification type (18 types,
    Appendix A.2 lines 718-752), built via the Phase-1 contract
    ``Agent(role, instructions, model=..., api_key=..., base_url=...)``.

    Args:
        model: The teacher LLM model id (default ``"gpt-4"`` per §1 line 27 is
            applied inside :class:`src.agent.Agent` when ``None``).
        api_key: Optional API key for a custom OpenAI-compatible provider.
        base_url: Optional base URL for a custom OpenAI-compatible provider.

    Returns:
        A list of 18 taxonomy ``Agent`` objects, one per text modification
        type. The generic Seed Instruction Flow (Alg-3) randomly picks one per
        seed for Text-Modification (§2.2 line 183).
    """
    return [
        Agent(
            label,
            instructions,
            model=model,
            api_key=api_key,
            base_url=base_url,
        )
        for label, instructions in TEXT_MODIFICATION_TYPES
    ]
