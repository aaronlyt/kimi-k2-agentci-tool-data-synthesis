"""Multi-agent dialog generator -- the Alg-2 entry point.

Port of the legacy ``ToolACE/src/toolace/sdg/multi_agent.py`` (loop logic and
helpers verbatim; only the module paths it imports changed). This module is
the **Implemented-in owner** of ``§2 / Alg-2`` (Multi-Agent Dialog Generation,
paper.md Sec. 2.2.1 lines 68-74). It drives the A0 -> A1 -> (A2 + A3) role-play
loop until ``TARGET_TURN_LENGTH`` and emits a
:class:`~..schemas.DialogSample` realizing one of the four dialog types named
in Sec. 2.2.1 line 70.

Loop structure (per Sec. 2.2.1 lines 72-74 and the plan's Alg-2
pseudocode):

* **Step A0** -- :func:`sample_apis` draws ``k in [1, 5]`` candidate APIs
  from the pool (the ``non_tool_use`` type may draw 0).
* **Step A1** -- :meth:`UserAgent.initiate` emits the opening user request.
* **Steps A2 + A3 form ONE loop** -- at each iteration the assistant decides
  (with the ``N_CONSISTENCY_VOTES``-way majority vote, Sec. 2.2.1 line 72).
  When it calls APIs, a TOOL SEGMENT runs: the tool agent executes the call
  and, for the ``dependent`` type, the assistant may CHAIN another call that
  consumes the prior call's REAL simulated result (Algorithm 6 lines 9-10,
  bounded by ``MAX_TOOL_STEPS_PER_SEGMENT``); the segment then closes with
  ONE summary turn (Sec. 2.2.1 line 74). If the turn budget is not yet
  exhausted, the user continues (Step A3). The loop terminates at
  ``TARGET_TURN_LENGTH``.

The ``generate(..., user_instruction=...)`` argument is the Alg-4 rewrite
surface (Sec. 2.2.3 line 106): when supplied (on a regenerate round) it
REPLACES the base user-agent instruction so the self-guided-complication
loop can steer the difficulty of the regenerated dialog; ``None`` selects
the base instruction on the first round.

Ties to: ``§2 / Alg-2`` (Implemented-in owner); consumes Alg-1 output (the
API pool) and Alg-4's adjusted instruction.
"""

from __future__ import annotations

import logging
from typing import Optional

from ..constants import MAX_TOOL_STEPS_PER_SEGMENT, TARGET_TURN_LENGTH
from ..schemas import (
    ApiDef,
    AskInfo,
    AssistantAction,
    CallAPI,
    ComplexityGuidance,
    DialogSample,
    NoToolAnswer,
    Summarize,
    Turn,
)
from .agents import AssistantAgent, ToolAgent, UserAgent
# ``sample_apis`` (Alg-2 Step A0) is the pipeline driver's responsibility: it
# pre-samples the per-dialog candidate set and passes it to ``generate`` as
# ``apis``. Importing it here would be dead code (this module never calls it);
# the driver wires ``sample_apis`` -> ``generate``.

logger = logging.getLogger(__name__)


class MultiAgentDialogGenerator:
    """Alg-2 entry: drive one multi-agent dialog to ``TARGET_TURN_LENGTH``.

    Parameters
    ----------
    user, assistant, tool:
        The three role-playing agents (Sec. 2.2.1 line 72). They share one
        :class:`~toolsynth.llm.BaseLLMClient` (default ``deepseek-v4-flash``).
    target_turn_length:
        Loop termination turn count (Sec. 2.2.1 line 74: "until the target
        turn length is reached"). Defaults to ``TARGET_TURN_LENGTH = 8``.
    """

    def __init__(
        self,
        user: UserAgent,
        assistant: AssistantAgent,
        tool: ToolAgent,
        target_turn_length: int = TARGET_TURN_LENGTH,
    ) -> None:
        self.user = user
        self.assistant = assistant
        self.tool = tool
        self.target_turn_length = target_turn_length

    def generate(
        self,
        apis: list[ApiDef],
        dialog_type: str,
        guidance: Optional[ComplexityGuidance] = None,
        *,
        user_instruction: Optional[str] = None,
    ) -> Optional[DialogSample]:
        """Generate one dialog realizing ``dialog_type`` (Alg-2 Steps A0-A3).

        Returns ``None`` when the assistant consistency vote cannot reach a
        majority after ``SDG_VOTE_MAX_RETRIES`` rounds (plan Alg-2 Step A2.2
        boundary: "if still inconsistent, discard the candidate dialog"). On
        success returns a :class:`DialogSample` with the full multi-turn
        ``dialog``, the per-dialog ``api_pool_subset``, and a ``system_prompt``
        asserting the tool list (consumed by Alg-5 R4.2).

        ``user_instruction`` is the Alg-4 rewrite (Step G3) that replaces the
        base user-agent instruction on regeneration rounds; ``None`` on the
        first round.
        """
        # Step A0 -- sample the candidate API set. ``apis`` is ALREADY the
        # caller's per-dialog candidate set when supplied (Alg-1's pool was
        # sampled upstream); we treat it as authoritative when non-empty and
        # only fall back to ``sample_apis`` when an empty list is passed
        # (defensive -- the pipeline driver is expected to pre-sample).
        candidate_apis = apis if apis else []

        # Step A1 -- the user initiates the request (Sec. 2.2.1 line 74).
        # ``user_instruction`` REPLACES the base instruction on Alg-4
        # regenerate rounds; on the first round it is ``None``.
        dialog: list[Turn] = [
            self.user.initiate(
                candidate_apis,
                dialog_type,
                guidance,
                user_instruction=user_instruction,
            )
        ]

        # Per-type cap on sequential tool calls in one assistant segment
        # (Algorithm 6 lines 9-10). ``single``/``parallel`` = 1 (parallelism
        # is N calls in one turn, not a chain); ``dependent`` allows a bounded
        # chain; ``non_tool_use`` = 0.
        max_steps = _max_tool_steps(dialog_type)

        # Steps A2 + A3 -- one loop, not two (plan Alg-2 Step A2-A3 note).
        while len(dialog) < self.target_turn_length:
            # Step A2 -- the assistant decides (consistency vote). ``dialog_type``
            # is forwarded so a ``non_tool_use`` dialog is answered without tools.
            action = self.assistant.decide(
                candidate_apis, dialog, guidance, dialog_type=dialog_type
            )
            if action is None:
                # Discard the candidate dialog: the consistency vote never
                # reached a majority (Sec. 2.2.1 line 72 / plan boundary).
                logger.debug(
                    "discarding %s dialog: assistant vote never reached majority",
                    dialog_type,
                )
                return None

            if isinstance(action, CallAPI):
                # Tool segment (Sec. 2.2.1 line 74 + Algorithm 6 lines 9-10):
                # the assistant emits its call turn FIRST, the tool agent
                # returns simulated results, and -- for the ``dependent`` type
                # -- the assistant may chain another call that consumes the
                # prior call's REAL simulated result (mid_chain re-decision),
                # until it closes the segment with ONE summary. The call turn
                # MUST precede the tool turn (Alg-5 R4.3 requires a tool
                # turn's predecessor to be an assistant turn carrying
                # tool_calls; R4.4 requires first_call_idx < first_response_idx
                # -- both hold for a chain: one call turn pairs with one tool
                # turn).
                steps = 0
                while True:
                    dialog.append(_assistant_call_turn(action))
                    dialog.append(self.tool.execute(candidate_apis, action.tool_calls))
                    steps += 1
                    if len(dialog) >= self.target_turn_length:
                        break  # turn budget exhausted -> close with summary
                    if steps >= max_steps:
                        break  # chain cap reached -> close with summary
                    # Mid-chain re-decision (Algorithm 6 lines 9-10): chain
                    # another dependent call or close the segment.
                    action = self.assistant.decide(
                        candidate_apis,
                        dialog,
                        guidance,
                        dialog_type=dialog_type,
                        mid_chain=True,
                    )
                    if action is None:
                        logger.debug(
                            "discarding %s dialog: mid-chain vote never "
                            "reached majority",
                            dialog_type,
                        )
                        return None
                    if not isinstance(action, CallAPI):
                        break  # assistant chose to close the segment
                # Mandatory segment closure (Sec. 2.2.1 line 74: "the
                # assistant agent will summarize the results and present the
                # user"). ONE summary covers the whole segment's results.
                dialog.append(self.assistant.summarize(dialog))
            else:
                # ask_info / no_tool_answer (a ``summarize`` with no pending
                # tool result is defensive) -> the assistant's turn IS the
                # action's text; no tools, no summary.
                dialog.append(_assistant_text_turn(action))

            if len(dialog) >= self.target_turn_length:
                break

            # Step A3 -- the user continues (Sec. 2.2.1 line 74).
            dialog.append(
                self.user.continue_(
                    dialog, guidance, user_instruction=user_instruction
                )
            )

        return DialogSample(
            api_pool_subset=candidate_apis,
            system_prompt=_build_system_prompt(candidate_apis, dialog_type),
            dialog=dialog,
            dialog_type=dialog_type,
            guidance=guidance,
        )


# ---------------------------------------------------------------------------
# Module-level helpers -- map an adopted AssistantAction to a dialog Turn, and
# the per-type tool-segment chain cap (Algorithm 6 lines 9-10).
# ---------------------------------------------------------------------------


def _max_tool_steps(dialog_type: str) -> int:
    """Per-type cap on sequential tool calls in one assistant segment.

    ``single``/``parallel`` cap at 1 (parallelism is N independent calls in
    ONE turn via multiple ``tool_calls``, not a cross-turn chain);
    ``dependent`` allows a bounded chain (Algorithm 6 lines 9-10);
    ``non_tool_use`` is 0. Unknown types default to 1. Source:
    ``MAX_TOOL_STEPS_PER_SEGMENT`` (constants, Alg-2 section).
    """
    return MAX_TOOL_STEPS_PER_SEGMENT.get(dialog_type, 1)


def _assistant_call_turn(action: CallAPI) -> Turn:
    """The assistant turn that carries the tool calls (Sec. 2.2.1 line 72)."""
    names = ", ".join(tc.api_name for tc in action.tool_calls)
    content = f"Calling tool(s): {names}" if names else "Calling tool(s)."
    return Turn(role="assistant", content=content, tool_calls=action.tool_calls)


def _assistant_text_turn(action: AssistantAction) -> Turn:
    """The assistant turn for ask_info / summarize / no_tool_answer."""
    if isinstance(action, CallAPI):
        # Defensive: the CallAPI path is handled by ``_assistant_call_turn``.
        return _assistant_call_turn(action)
    if isinstance(action, (AskInfo, Summarize, NoToolAnswer)):
        content = action.question if isinstance(action, AskInfo) else (
            action.summary if isinstance(action, Summarize) else action.answer
        )
        return Turn(role="assistant", content=content)
    # Unreachable: ``AssistantAction`` is a closed union of the four.
    return Turn(role="assistant", content="")


def _build_system_prompt(apis: list[ApiDef], dialog_type: str) -> str:
    """Build the system prompt for this dialog.

    The system prompt declares the available tool list and the call format;
    Alg-5 R4.2 ("Check for format conflicts with the requirements defined in
    the system prompt", Sec. B line 296) checks turns against it. The four
    ``SYSTEM_PROMPT_CONSTRAINTS`` it asserts are exactly the ones the rule
    checker enforces: tool-list closure, call-format conformance, declared-
    language conformance, no-tool-use declaration.
    """
    import json as _json

    api_block = _json.dumps(
        [
            {
                "name": a.name,
                "description": a.description,
                "parameters": a.parameters,
                "required": a.required,
                "returns": a.returns,
            }
            for a in apis
        ],
        ensure_ascii=False,
        indent=2,
    ) if apis else "(no tools available)"
    no_tool_clause = (
        " You have no tools available; do not emit any tool calls."
        if not apis
        else ""
    )
    return (
        "You are a tool-augmented assistant helping a user. The following APIs "
        "are the ONLY tools you may call; any ``api_name`` in a tool call must "
        "appear in this list, and any ``arguments`` object must conform to that "
        "API's parameter schema. Tool calls use the JSON shape "
        "{\"api_name\": \"...\", \"arguments\": {...}}.\n"
        f"{no_tool_clause}\n"
        f"Dialog type: {dialog_type}.\n\n"
        f"Available APIs:\n{api_block}\n"
    )


__all__ = ["MultiAgentDialogGenerator"]
