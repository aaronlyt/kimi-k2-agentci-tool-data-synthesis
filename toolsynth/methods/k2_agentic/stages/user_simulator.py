"""Alg-10 — user_simulator (Stage-3 user simulation).

Ported from ``k2-agentic/src/k2_agentic/stage3/user_simulator.py`` (persona
pools, persona-prompt rendering, opening/reactive turns) onto the
``toolsynth`` schemas + :class:`~toolsynth.llm.ChatMessage`; the
finish-conversation predicate RETIRES onto
:func:`toolsynth.generation.is_finish_conversation` (the same
case-insensitive substring semantics the historical local helper
implemented — ``exact_line=False`` is the default there).
"""

from __future__ import annotations

import random
from typing import Any, Optional, Sequence

from toolsynth.llm.base import ChatMessage
from toolsynth.schemas.agent import Persona
from toolsynth.schemas.trajectory import Message, Task

#: The user-simulator protocol object (duck-typed): ``generate(persona,
#: instruction) -> ChatMessage`` / ``react(persona, history) -> ChatMessage``.
AnyUserSimulatorModel = Any

# kimi-k2.md §3.1.1 (line 270) — *"distinct communication styles and
# preferences"*. The reconstruction-doc (§7) records that the paper does
# NOT enumerate axis values, so these are non-exhaustive example pools for
# :func:`sample_persona` to draw from. They are the faithful reading of
# "styles and preferences" — communication style + expertise + preference
# axes the Persona schema carries. The lists are NOT a closed enum.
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
# break the turn loop (plan §2 line 437 boundary condition). The
# predicate itself rides toolsynth.generation.is_finish_conversation.
FINISH_CONVERSATION_TOKEN: str = "finish conversation"


def user_simulator(
    task: Task,
    persona: Persona,
    trajectory_so_far: Optional[Sequence[Message]],
    user_model: AnyUserSimulatorModel,
) -> Message:
    """Return one user-turn :class:`Message` (Alg-10).

    Implements ``pipeline_reconstruction.md §3.1`` lines 226–228:

    * **Opening turn** (``trajectory_so_far is None``) —
      ``user_model.generate`` produces the first user message grounded in
      ``task.instruction`` + ``task.rubric``, under the ACEBench persona
      prompt.
    * **Reactive turns** (otherwise) — ``user_model.react`` produces the
      next user message given the trajectory so far (multi-turn,
      ``[paper]`` line 270).

    The persona prompt is rendered by :func:`persona_prompt`, which fuses
    the persona's three axes with the ACEBench Appendix D.4 rules.
    """
    p_prompt = persona_prompt(persona)
    if trajectory_so_far is None:
        # Opening turn — ground in the task instruction.
        chat_msg = user_model.generate(p_prompt, task.instruction)
    else:
        # Reactive turn — the trajectory so far, cast to ChatMessage for
        # the user-sim protocol's react contract.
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
    checks this to break the turn loop (plan §2 line 437). The predicate
    RIDES :func:`toolsynth.generation.is_finish_conversation` — the same
    case-insensitive substring semantics the historical local helper
    implemented.
    """
    from toolsynth.generation.user_sim import is_finish_conversation as _core

    return _core(message.content)


def _message_to_chat(message: Message) -> ChatMessage:
    """Cast a trajectory :class:`Message` to the protocol's :class:`ChatMessage`.

    The ``react`` contract takes a :class:`ChatMessage` sequence; the
    rollout loop stores :class:`Message` instances in the trajectory. This
    adapter preserves role, content, and tool-call metadata so the user
    simulator sees the full multi-turn context.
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
    """Render a tool-call's args dict as a JSON string (OpenAI shape)."""
    import json

    return json.dumps(args, default=str, sort_keys=True)


def _chat_to_message(chat: ChatMessage) -> Message:
    """Cast the protocol's :class:`ChatMessage` back to a trajectory :class:`Message`."""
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
