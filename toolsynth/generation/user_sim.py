"""The user-simulator contract + the finish-conversation protocol.

Unifies the three historical user simulators (ACEBench ``agent/loop``
gpt-4o simulator, ToolACE ``sdg/agents.UserAgent``, k2
``stage3/user_simulator``): they all (a) ground the opening user turn in
the task/persona, (b) react to the in-progress trajectory, and (c) signal
end-of-conversation with the literal token ``"finish conversation"``
(ACEBench Appendix D.4 Figure 29's rule, inherited by the other two).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional, Sequence

from toolsynth.llm.base import ChatMessage

#: The end-of-conversation sentinel (ACEBench Appendix D.4 Figure 29).
DEFAULT_FINISH_TOKEN: str = "finish conversation"


def is_finish_conversation(
    content: str,
    token: str = DEFAULT_FINISH_TOKEN,
    *,
    exact_line: bool = False,
) -> bool:
    """Whether a user reply signals end-of-conversation.

    Default semantics: case-insensitive substring (k2
    ``stage3/user_simulator``). ``exact_line=True`` switches to ACEBench's
    stricter whole-line match — the two historical implementations differ
    only in strictness, so both are available.
    """
    text = content.strip().lower()
    lowered = token.lower()
    if exact_line:
        for line in text.splitlines():
            stripped = line.strip()
            if stripped == lowered or (
                stripped.startswith(lowered) and len(stripped) <= len(lowered) + 2
            ):
                return True
        return False
    return lowered in text


class BaseUserSimulator(ABC):
    """Abstract persona-driven user simulator (Alg-10 lineage).

    Subclasses own their prompts/persona sampling (per-method, verbatim
    from each paper); this base fixes the two-turn contract and the
    finish-conversation protocol.
    """

    finish_token: str = DEFAULT_FINISH_TOKEN

    @abstractmethod
    def opening(self, instruction: str, *, persona: Optional[str] = None) -> ChatMessage:
        """Return the opening user turn grounded in the task."""

    @abstractmethod
    def react(
        self, messages: Sequence[ChatMessage], *, persona: Optional[str] = None
    ) -> ChatMessage:
        """Return the next user turn given the in-progress conversation."""

    def is_finish(self, message: ChatMessage) -> bool:
        return is_finish_conversation(message.content, token=self.finish_token)


__all__ = ["BaseUserSimulator", "DEFAULT_FINISH_TOKEN", "is_finish_conversation"]
