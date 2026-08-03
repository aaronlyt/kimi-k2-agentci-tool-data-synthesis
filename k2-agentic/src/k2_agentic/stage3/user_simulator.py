"""Alg-10 — user_simulator (Stage-3 user simulation).

Realises ``plan.md §2`` Alg-10 and ``pipeline_reconstruction.md §3.1``
(lines 222–228). kimi-k2.md §3.1.1 (line 270) says: *"LLM-generated user
personas with distinct communication styles and preferences engage in
multi-turn dialogues."* The user-simulator primitive is ACEBench's
gpt-4o-class user simulator (ancestor ``refs/2501.12851_ACEBench/paper.md``
§3.2.3 / Appendix D.4 Figure 29):

* *"Break down your inquiries and only raise one question per exchange."*
* *"Provide all the necessary information for the current step."*
* *"generate a 'finish conversation' message … to end the discussion."*

The persona axes (``communication_style``, ``expertise_level``,
``preference_set``) are the cited ``[paper]`` floor — kimi-k2.md §3.1.1
line 270 names "communication styles and preferences" verbatim; the doc
does not enumerate axis values, so :class:`~k2_agentic.schemas.agent.Persona`
carries free-form strings (no invented enum, per §7).
"""

from __future__ import annotations

import random
from typing import Optional, Sequence

from k2_agentic.llm_client import ChatMessage, UserSimulatorModel
from k2_agentic.schemas.agent import Persona
from k2_agentic.schemas.trajectory import Message, Task

# kimi-k2.md §3.1.1 (line 270) — *"distinct communication styles and
# preferences"*. The reconstruction-doc (§7) records that the paper does
# NOT enumerate axis values, so these are non-exhaustive example pools for
# :func:`sample_persona` to draw from. They are the faithful reading of
# "styles and preferences" — communication style + expertise + preference
# axes the Persona schema carries. Callers may inject their own pool via
# the function's ``rng``-driven selection; the lists are NOT a closed enum.
PERSONA_COMMUNICATION_STYLES: tuple[str, ...] = (
    "concise",
    "verbose",
    "formal",
    "casual",
    "direct",
    "tentative",
)
PERSONA_EXPERTISE_LEVELS: tuple[str, ...] = (
    "novice",
    "intermediate",
    "expert",
)
PERSONA_PREFERENCE_SETS: tuple[str, ...] = (
    "step_by_step_guidance",
    "final_answer_first",
    "wants_caveats",
    "wants_alternatives",
    "cost_sensitive",
    "latency_sensitive",
)

# ACEBench Appendix D.4 Figure 29 verbatim rules, embedded into the
# persona-prompt prefix so the user simulator honors them. The three
# quoted sentences are ACEBench's own user-simulator instructions.
ACEBENCH_PERSONA_RULES: str = (
    "Break down your inquiries and only raise one question per exchange. "
    "Provide all the necessary information for the current step. "
    "When the user's goal is fully addressed, generate a "
    "'finish conversation' message to end the discussion."
)

# The "finish conversation" sentinel the rollout loop (Alg-12) detects to
# break the turn loop (plan §2 line 437 boundary condition).
FINISH_CONVERSATION_TOKEN: str = "finish conversation"


def user_simulator(
    task: Task,
    persona: Persona,
    trajectory_so_far: Optional[Sequence[Message]],
    user_model: UserSimulatorModel,
) -> Message:
    """Return one user-turn :class:`Message` (Alg-10).

    Implements ``pipeline_reconstruction.md §3.1`` lines 226–228:

    * **Opening turn** (``trajectory_so_far is None``) —
      :meth:`UserSimulatorModel.generate` produces the first user message
      grounded in ``task.instruction`` + ``task.rubric``, under the
      ACEBench persona prompt.
    * **Reactive turns** (otherwise) —
      :meth:`UserSimulatorModel.react` produces the next user message
      given the trajectory so far (multi-turn, ``[paper]`` line 270).

    The persona prompt is rendered by :func:`persona_prompt`, which fuses
    the persona's three axes with the ACEBench Appendix D.4 rules.

    Args:
        task: the rubric-paired task the user is engaging with.
        persona: the user persona (communication_style + expertise +
            preference_set).
        trajectory_so_far: ``None`` for the opening turn; the message
            list so far for reactive turns.
        user_model: the gpt-4o-class user simulator protocol.

    Returns:
        A :class:`Message` with ``role="user"`` carrying the simulator's
        turn content. The content may include
        :data:`FINISH_CONVERSATION_TOKEN` to signal end-of-conversation.
    """
    p_prompt = persona_prompt(persona)
    if trajectory_so_far is None:
        # Opening turn — ground in the task instruction.
        chat_msg = user_model.generate(p_prompt, task.instruction)
    else:
        # Reactive turn — the trajectory so far, cast to ChatMessage for
        # the UserSimulatorModel protocol's react contract.
        chat_history = [_message_to_chat(m) for m in trajectory_so_far]
        chat_msg = user_model.react(p_prompt, chat_history)
    return _chat_to_message(chat_msg)


def sample_persona(
    *,
    communication_styles: Sequence[str] = PERSONA_COMMUNICATION_STYLES,
    expertise_levels: Sequence[str] = PERSONA_EXPERTISE_LEVELS,
    preference_sets: Sequence[str] = PERSONA_PREFERENCE_SETS,
    rng: Optional[random.Random] = None,
) -> Persona:
    """Draw a :class:`Persona` from the persona pool (Alg-10 step 1).

    The three axes are kimi-k2.md §3.1.1 line 270's "distinct
    communication styles and preferences". The pools are example values
    (the paper does not enumerate them — §7); callers may inject their
    own pool via the sequence arguments. Each axis is drawn independently
    and uniformly.

    Args:
        communication_styles: pool for the ``communication_style`` axis.
        expertise_levels: pool for the ``expertise_level`` axis.
        preference_sets: pool for the ``preference_set`` axis.
        rng: optional :class:`random.Random`; a fresh one is constructed
            when ``None``.
    """
    sampler = rng if rng is not None else random.Random()
    return Persona(
        communication_style=sampler.choice(list(communication_styles)),
        expertise_level=sampler.choice(list(expertise_levels)),
        preference_set=sampler.choice(list(preference_sets)),
    )


def persona_prompt(persona: Persona) -> str:
    """Render the ACEBench-style user-simulator system prompt for ``persona``.

    Combines the persona's three axes (``[paper]`` floor:
    communication_style + expertise_level + preference_set) with the
    ACEBench Appendix D.4 Figure 29 rules (verbatim, encoded in
    :data:`ACEBENCH_PERSONA_RULES`). This is the ``persona_prompt(persona)``
    helper the reconstruction-doc §3.1 pseudocode names.
    """
    return (
        "You are simulating a user with the following profile:\n"
        f"- communication_style: {persona.communication_style}\n"
        f"- expertise_level: {persona.expertise_level}\n"
        f"- preference_set: {persona.preference_set}\n\n"
        "Follow these conversation rules (ACEBench user simulator):\n"
        f"{ACEBENCH_PERSONA_RULES}"
    )


def is_finish_conversation(message: Message) -> bool:
    """Return True if ``message`` signals end-of-conversation (Alg-10).

    The ACEBench *"generate a 'finish conversation' message … to end the
    discussion"* rule (Appendix D.4 Figure 29). The rollout loop (Alg-12)
    checks this to break the turn loop (plan §2 line 437).
    """
    return FINISH_CONVERSATION_TOKEN.lower() in message.content.lower()


def _message_to_chat(message: Message) -> ChatMessage:
    """Cast a trajectory :class:`Message` to the protocol's :class:`ChatMessage`.

    The :class:`UserSimulatorModel.react` contract takes a
    :class:`ChatMessage` sequence (llm_client.py); the rollout loop stores
    :class:`Message` instances in the trajectory. This adapter preserves
    role, content, and tool-call metadata so the user simulator sees the
    full multi-turn context.
    """
    return ChatMessage(
        role=message.role,
        content=message.content,
        tool_calls=[
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.tool, "arguments": _args_to_json(tc.args)},
            }
            for tc in message.tool_calls
        ],
        tool_call_id=message.tool_call_id,
    )


def _args_to_json(args: dict[str, object]) -> str:
    """Render a tool-call's args dict as a JSON string (OpenAI shape).

    The :class:`ChatMessage.tool_calls` OpenAI shape carries
    ``function.arguments`` as a JSON string. Lazy import of ``json`` keeps
    the module import-time minimal.
    """
    import json

    return json.dumps(args, default=str, sort_keys=True)


def _chat_to_message(chat: ChatMessage) -> Message:
    """Cast the protocol's :class:`ChatMessage` back to a trajectory :class:`Message`.

    The opening/reactive turn comes back as a :class:`ChatMessage` from
    the :class:`UserSimulatorModel` protocol; the rollout loop stores
    :class:`Message` instances. This adapter is the inverse of
    :func:`_message_to_chat` for the user-role path.
    """
    return Message(role=chat.role, content=chat.content)


__all__ = [
    "PERSONA_COMMUNICATION_STYLES",
    "PERSONA_EXPERTISE_LEVELS",
    "PERSONA_PREFERENCE_SETS",
    "ACEBENCH_PERSONA_RULES",
    "FINISH_CONVERSATION_TOKEN",
    "user_simulator",
    "sample_persona",
    "persona_prompt",
    "is_finish_conversation",
]
