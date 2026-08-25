"""The gpt-4o user-simulator system prompt (Figure 29, VERBATIM).

Realizes §2 / Alg-7 (Agent multi-agent interaction loop) and §2 / Alg-9
(data-construction prompt registry — the user-simulator prompt is also used
during construction). The template is the VERBATIM text of Figure 29
(paper.md lines 590-592): every guideline, every word, and the trailing
``Question: question`` placeholder are copied character-for-character. The
only transformation is exposing the trailing ``Question: question`` line's
``question`` token as a ``str.format`` slot (``{question}``), per §2 / Alg-7
pseudocode step 1 ("the ``Question: question`` placeholder is substituted at
runtime"). The literal apostrophes in Figure 29 are straight ASCII apostrophes
(the decoded markdown of the table cell — ``&#x27;`` → ``'``).

Figure 29 is machine-readable (a table block at paper.md line 590), unlike
Figure 28 (the assistant scenario prompt) which is an image and is therefore
accepted as the caller-supplied ``scenario_prompt`` parameter of
:func:`src.agent.loop.run_agent_dialogue` — see that function's docstring for
the ``[UNRESOLVED — Appendix D.3 Figure 28]`` note.
"""

from __future__ import annotations

# VERBATIM Figure 29 (paper.md line 590). The five numbered guidelines + the
# trailing ``Question: question`` line, with ``question`` opened as the
# ``{question}`` format slot. Do NOT reformat, rewrap, or repunctuate — the
# user-simulator's behavior depends on the exact text (guideline 5's literal
# ``'finish conversation'`` string is the §2 / Alg-7 termination signal).
USER_SIMULATOR_PROMPT_TEMPLATE: str = (
    "As a user, your role is to interact with an agent. However, during the "
    "interaction, you need to follow these guidelines:"
    "1 Break down your inquiries and only raise one question per exchange to "
    "simulate a real user's messages."
    "2 Provide all the necessary information for the current step. For "
    "instance, when setting a reminder, you must give details such as the "
    "reminder's description, title, and time."
    "3 When asked if you require further assistance, ensure that the main "
    "tasks in the instruction have been completed. If not, continue to "
    "present the next step to the agent."
    "4 When the agent asks which message needs to be deleted, proceed with "
    "the deletion as specified in the instructions. You cannot offer "
    "proactive help to the agent; respond to the agent's questions according "
    "to the instructions, and do not invent any information that you do not "
    "know."
    "5 Once all tasks are complete, generate a 'finish conversation' message "
    "as a standalone line to end the discussion."
    "Question: {question}"
)


def render_user_simulator_prompt(question: str) -> str:
    """Render the Figure 29 user-simulator prompt for ``question``.

    Substitutes the ``{question}`` slot in the VERBATIM Figure 29 template
    (§2 / Alg-7 pseudocode step 1). ``question`` is the Agent task
    instruction (Figure 29 placeholder ``Question: question``).
    """
    return USER_SIMULATOR_PROMPT_TEMPLATE.format(question=question)
