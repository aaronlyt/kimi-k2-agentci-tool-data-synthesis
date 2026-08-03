"""Tool Use taxonomy registry and API-use system message for AgentInstruct.

Realizes §2 / Alg-12 — the **Seed Instruction** taxonomy registry of 7 leaf
task categories, transcribed verbatim from §2.3 lines 302-318 (organized under
4 top-level numbered items: 1(a,b,c), 2(a,b), 3, 4). Per §2.3 line 300 "The
seed instruction creation flow, consume the list of APIs and employs variety
of agents to create several tasks of the following types".

Also exposes two API-use system messages:

``TOOL_USE_SYSTEM_MESSAGE_TEMPLATE`` is the **transcription of record** —
verbatim from §2.3 lines 326-350 (the "As an AI assistant, your role is to
assist users..." preamble, the two Choices, the ``ACTION_TYPE : API_CALL`` /
``ACTION: name(parameter=value, ...)`` format, and the ``ACTION_TYPE : STOP`` /
``FINAL_ANSWER`` / ``FAILED`` protocol, ending at "Below is a list of APIs that
you have access to:"). The paper's own typo "makdown" (§2.3 line 332) is
preserved verbatim — fidelity over correction. A trailing ``{api_list}``
placeholder marks where the paper injects the available-API list (its example
shows the API list immediately follows this preamble, §2.3 lines 350-352). It
is kept for reference and is **not** what the runtime sends.

``TOOL_USE_SYSTEM_MESSAGE_NATIVE`` is what the runtime actually sends. This
implementation drives tool use on the native Chat-Completions ``tools`` /
``tool_calls`` substrate (see :func:`src.skills.tool_use.run_tool_conversation`),
which supersedes two parts of the paper's message and would otherwise contradict
them:

* The ``ACTION_TYPE : API_CALL`` / ``ACTION: name(param=value, ...)`` markdown
  wire format tells the model to *print* calls as text, while the substrate
  expects structured ``tool_calls``. Sending both gives the model two mutually
  exclusive protocols for the same act.
* The ``{api_list}`` injection duplicates the ``tools`` array, which already
  carries every API's name, description, and parameter schema. Two copies that
  can drift give the model conflicting views of what is available.

Everything the paper specifies *semantically* is preserved: the role preamble,
the two Choices, the three stop reasons (a) answer obtained, (b) appropriate
APIs not available, (c) user did not supply a required parameter, and the
``FINAL_ANSWER`` / ``FAILED`` distinction — the last of which is the training
signal for taxonomy categories 3/6/7 below, so it is carried over as the shape
of the assistant's final text message.

The registry is a plain ``list[tuple[str, str]]`` so a user can ``.append`` to
extend it (§2 line 72: "pre-defined, but extensible, taxonomy"). Each
``instructions`` directs the agent to consume a ``list[ApiSpec]`` and create
exactly **one** task of the category type; the 7 category agents together
produce the "several tasks" of §2.3 line 300 (the per-category descriptions,
§2.3 lines 302-318, ask for one task type each, not several instances).
"""

from typing import List, Tuple

from src.agent import Agent

# ---------------------------------------------------------------------------
# §2 / Alg-12 — API-use system message, verbatim from §2.3 lines 326-350.
# TRANSCRIPTION OF RECORD — kept for reference/fidelity, not sent at runtime.
# The runtime message is TOOL_USE_SYSTEM_MESSAGE_NATIVE below (see the module
# docstring for why the markdown ACTION format and the {api_list} injection are
# superseded by the native tools / tool_calls substrate).
# ---------------------------------------------------------------------------

TOOL_USE_SYSTEM_MESSAGE_TEMPLATE: str = (
    "As an AI assistant, your role is to assist users in achieving their "
    "desired outcomes. You have the capability to utilize a variety of APIs, "
    "and at each step of the process, you are required to produce a markdown "
    "output.\n"
    "\n"
    "At any given moment, you have two choices to proceed:\n"
    "\n"
    "Choice 1: Initiate an API Call If you choose to call an API, you must "
    "generate a makdown including the \"name\" of the API and the necessary "
    "\"parameters\" for the call. After creating the response, you must wait "
    "for the system to execute the API with the provided parameters and "
    "return the results to you. The markdown you output should follow this "
    "structure:\n"
    "\n"
    "ACTION_TYPE : API_CALL\n"
    "\n"
    "ACTION: name(parameter_name=value, another_parameter_name=value, ....)\n"
    "\n"
    "Choice 2: Conclude the Process There are times when you may decide to "
    "end the process, either because a) you have successfully obtained the "
    "answer\n"
    "\n"
    "b) you have determined that the appropriate APIs are not available.\n"
    "\n"
    "c) you discovered that user did not provide values for some required "
    "parameter\n"
    "\n"
    "In case you successfully obtained the answer use FINAL_ANSWER as the "
    "action name with only one parameter being the final answer. In case you "
    "decided to stop due to other reasons, use FAILED as the action with one "
    "parameter describing the reason you decided to stop. Overall you should "
    "follow this structure:\n"
    "\n"
    "ACTION_TYPE : STOP\n"
    "\n"
    "ACTION: [ACTION_NAME] ([VALUE])\n"
    "\n"
    "Below is a list of APIs that you have access to:\n"
    "{api_list}"
)

# ---------------------------------------------------------------------------
# §2 / Alg-12 — API-use system message, native tools / tool_calls substrate.
# THE RUNTIME MESSAGE. Preserves the paper's semantics (§2.3 lines 326-350):
# the role preamble, the two Choices, the three stop reasons (a)/(b)/(c), and
# the FINAL_ANSWER / FAILED distinction. Drops the ACTION_TYPE/ACTION markdown
# wire format (the substrate carries calls as structured tool_calls) and the
# {api_list} injection (the `tools` array already carries every API's name,
# description, and parameter schema) — see the module docstring.
# ---------------------------------------------------------------------------

TOOL_USE_SYSTEM_MESSAGE_NATIVE: str = (
    "As an AI assistant, your role is to assist users in achieving their "
    "desired outcomes. You have the capability to utilize a variety of APIs, "
    "which are made available to you as callable tools.\n"
    "\n"
    "At any given moment, you have two choices to proceed:\n"
    "\n"
    "Choice 1: Initiate an API Call. Call one of the available tools with the "
    "necessary parameters. After doing so, you must wait for the system to "
    "execute the API with the provided parameters and return the results to "
    "you, then continue from those results.\n"
    "\n"
    "Choice 2: Conclude the Process. There are times when you may decide to "
    "end the process, either because a) you have successfully obtained the "
    "answer\n"
    "\n"
    "b) you have determined that the appropriate APIs are not available.\n"
    "\n"
    "c) you discovered that user did not provide values for some required "
    "parameter\n"
    "\n"
    "To conclude, make no further tool call and reply with a single final "
    "message. In case you successfully obtained the answer, begin that "
    "message with FINAL_ANSWER: followed by the final answer. In case you "
    "decided to stop due to other reasons, begin it with FAILED: followed by "
    "the reason you decided to stop."
)

# ---------------------------------------------------------------------------
# §2 / Alg-12 — Seed Instruction taxonomy (7 leaf task categories)
# §2.3 lines 302-318, transcribed verbatim.
# ---------------------------------------------------------------------------

TOOL_USE_TASK_CATEGORIES: List[Tuple[str, str]] = [
    (
        "Single-API task — all necessary parameters supplied",
        "You create Single-API tasks where the input supplies all necessary "
        "parameters: Tasks that require the use of a single API where the "
        "input supplies all necessary parameters. Given a list of APIs "
        "(list[ApiSpec]), create ONE task of this category type. Output only "
        "the task (the USER turn) as a single instruction — no numbering, "
        "preamble, or explanation.",
    ),
    (
        "Single-API task — superfluous parameters",
        "You create Single-API tasks where the input includes superfluous "
        "parameters: Tasks that require the use of a single API where the "
        "input includes superfluous parameters. Given a list of APIs "
        "(list[ApiSpec]), create ONE task of this category type. Output only "
        "the task (the USER turn) as a single instruction — no numbering, "
        "preamble, or explanation.",
    ),
    (
        "Single-API task — missing some required parameters",
        "You create Single-API tasks where the input is missing some required "
        "parameters: Tasks that require the use of a single API where the "
        "input is missing some required parameters. Given a list of APIs "
        "(list[ApiSpec]), create ONE task of this category type. Output only "
        "the task (the USER turn) as a single instruction — no numbering, "
        "preamble, or explanation.",
    ),
    (
        "Multi-API task — all necessary parameters supplied",
        "You create Multi-API tasks where the input provides all necessary "
        "parameters: Tasks that necessitate the use of multiple APIs where "
        "the input provides all necessary parameters. Given a list of APIs "
        "(list[ApiSpec]), create ONE task of this category type. Output only "
        "the task (the USER turn) as a single instruction — no numbering, "
        "preamble, or explanation.",
    ),
    (
        "Multi-API task — missing some required parameters",
        "You create Multi-API tasks where the input is missing some required "
        "parameters: Tasks that necessitate the use of multiple APIs where "
        "the input is missing some required parameters. Given a list of APIs "
        "(list[ApiSpec]), create ONE task of this category type. Output only "
        "the task (the USER turn) as a single instruction — no numbering, "
        "preamble, or explanation.",
    ),
    (
        "Single-API task — the required API is NOT listed among the available APIs",
        "You create Single-API tasks where the required API is not listed "
        "among the available APIs: Tasks that require a single API which is "
        "not listed among the available APIs. Given a list of APIs "
        "(list[ApiSpec]), create ONE task of this category type. Output only "
        "the task (the USER turn) as a single instruction — no numbering, "
        "preamble, or explanation.",
    ),
    (
        "Multi-API task — lacking some of the essential APIs in the provided list",
        "You create Multi-API tasks that lack some of the essential APIs in "
        "the provided list: Tasks that require multiple APIs but lack some of "
        "the essential APIs in the provided list. Given a list of APIs "
        "(list[ApiSpec]), create ONE task of this category type. Output only "
        "the task (the USER turn) as a single instruction — no numbering, "
        "preamble, or explanation.",
    ),
]


def build_tooluse_agents(
    model,
    *,
    api_key=None,
    base_url=None,
) -> List[Agent]:
    """Instantiate the Tool Use taxonomy agents.

    Realizes §2 / Alg-12 — one ``Agent`` per leaf task category (7 categories,
    §2.3 lines 302-318), built via the Phase-1 contract ``Agent(role,
    instructions, model=..., api_key=..., base_url=...)``. The
    Neither API-use system message is applied here — they are the runtime
    contract for the generated multi-turn conversations, applied at
    conversation-build time in Phase 4 (§2.3 lines 326-350). The message the
    runtime sends is ``TOOL_USE_SYSTEM_MESSAGE_NATIVE``.

    Args:
        model: The teacher LLM model id (default ``"gpt-4"`` per §1 line 27 is
            applied inside :class:`src.agent.Agent` when ``None``).
        api_key: Optional API key for a custom OpenAI-compatible provider.
        base_url: Optional base URL for a custom OpenAI-compatible provider.

    Returns:
        A list of 7 taxonomy ``Agent`` objects, one per leaf task category.
        The generic Seed Instruction Flow (Alg-3) engages these over the
        ``list[ApiSpec]`` synthesized by the Tool-Use Content Transformation
        Flow (Alg-11); each emits one task of its category (§2.3 line 300).
    """
    return [
        Agent(
            label,
            instructions,
            model=model,
            api_key=api_key,
            base_url=base_url,
        )
        for label, instructions in TOOL_USE_TASK_CATEGORIES
    ]
