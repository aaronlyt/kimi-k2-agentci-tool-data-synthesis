"""The three role-playing agents of Alg-2 (user / assistant / tool).

Port of the legacy ``ToolACE/src/toolace/sdg/agents.py``. This module realizes
the three LLM-simulated agents of ``§2 / Alg-2`` (paper.md Sec. 2.2.1 line 72):
a :class:`UserAgent`, an :class:`AssistantAgent`, and a :class:`ToolAgent`.
Each wraps the single framework
:class:`~toolsynth.llm.BaseLLMClient` shared across the pipeline (default
model ``deepseek-v4-flash`` per addendum D1 line 26); they differ only in the
system prompt they feed the client and in how they post-process its output.

UNIFICATION CHANGES vs the legacy module (behavior preserved):

* agents hold a :class:`~toolsynth.llm.BaseLLMClient`; single-sample calls go
  through the legacy-``generate`` shim (:func:`.._llm.complete`) and the
  ``N_CONSISTENCY_VOTES``-way vote fans out through
  :meth:`BaseLLMClient.chat_n` (:func:`.._llm.complete_n`) -- the canonical
  home of the server-``n`` probe + sequential fallback the legacy
  ``LLMClient.generate(..., n=k)`` implemented;
* the JSON decoders parse via
  :func:`toolsynth.llm.json_utils.parse_json_sloppy` (the canonical merge of
  the legacy per-module ``_extract_json_object`` copies) instead of a local
  brace-matching helper.

Key Alg-2 behaviours concentrated here:

* **Consistency vote** (Sec. 2.2.1 line 72: "each assistant action is
  generated multiple times, and only responses with consistent decisions
  across multiple instances are adopted") -- :class:`AssistantAgent.decide`
  generates the action ``N_CONSISTENCY_VOTES`` times and adopts the action
  whose ``action.type`` label wins a majority (``>= ceil(n/2)``). On no
  majority it re-samples up to ``SDG_VOTE_MAX_RETRIES`` rounds and then
  returns ``None`` so the dialog driver can discard the candidate dialog
  (plan Alg-2 Step A2.2 boundary).
* **Structured-thinking decode** -- the assistant prompt's
  ``intent`` / ``tool_plan`` / ``action`` JSON object is parsed into the
  4-action :class:`~..schemas.AssistantAction` union (``CallAPI`` /
  ``AskInfo`` / ``Summarize`` / ``NoToolAnswer``, Sec. 2.2.1 line 72).

Ties to: ``§2 / Alg-2`` (the three agents + the consistency vote).
"""

from __future__ import annotations

import logging
import math
from collections import Counter
from typing import Any, Optional

from toolsynth.llm.base import BaseLLMClient
from toolsynth.llm.json_utils import parse_json_sloppy

from .._llm import complete, complete_n
from ..constants import N_CONSISTENCY_VOTES, SDG_AGENT_TEMPERATURE, SDG_VOTE_MAX_RETRIES
from ..schemas import (
    AssistantAction,
    AskInfo,
    CallAPI,
    NoToolAnswer,
    Summarize,
    ToolCall,
    Turn,
)
from .prompts import (
    build_assistant_prompt,
    build_summarize_prompt,
    build_tool_exec_prompt,
    build_user_continue_prompt,
    build_user_init_prompt,
)

logger = logging.getLogger(__name__)

# Max-tokens budgets for each agent. The paper gives none; these are the
# smallest values that comfortably accommodate the structured-thinking
# scaffold + a multi-tool ``call_api`` action (assistant) or a multi-result
# tool response (tool), while bounding cost.
_USER_MAX_TOKENS = 512
_ASSISTANT_MAX_TOKENS = 768
_TOOL_MAX_TOKENS = 768


# ---------------------------------------------------------------------------
# User agent -- Sec. 2.2.1 line 74
# ---------------------------------------------------------------------------


class UserAgent:
    """The user agent (Alg-2 Step A1 initiate / Step A3 continue).

    Role-plays a realistic user. ``initiate`` produces the opening request;
    ``continue_`` produces each follow-up. Both honour the ``user_instruction``
    override (the Alg-4 rewrite, Sec. 2.2.3 line 106) by passing it through to
    the prompt builders.
    """

    def __init__(
        self,
        llm: BaseLLMClient,
        temperature: float = SDG_AGENT_TEMPERATURE,
    ) -> None:
        self.llm = llm
        self.temperature = temperature

    def initiate(
        self,
        apis: list,
        dialog_type: str,
        guidance,
        *,
        user_instruction: Optional[str] = None,
    ) -> Turn:
        """Step A1 -- emit the opening user turn (Sec. 2.2.1 line 74)."""
        prompt = build_user_init_prompt(
            apis, dialog_type, guidance, user_instruction=user_instruction
        )
        text = self._generate(prompt, _USER_MAX_TOKENS)
        return Turn(role="user", content=text)

    def continue_(
        self,
        dialog: list[Turn],
        guidance,
        *,
        user_instruction: Optional[str] = None,
    ) -> Turn:
        """Step A3 -- emit the next user turn (Sec. 2.2.1 line 74)."""
        prompt = build_user_continue_prompt(
            dialog, guidance, user_instruction=user_instruction
        )
        text = self._generate(prompt, _USER_MAX_TOKENS)
        return Turn(role="user", content=text)

    def _generate(self, prompt: str, max_tokens: int) -> str:
        return complete(
            self.llm, prompt, temperature=self.temperature, max_tokens=max_tokens
        )


# ---------------------------------------------------------------------------
# Assistant agent -- Sec. 2.2.1 line 72 (consistency vote + 4-action decode)
# ---------------------------------------------------------------------------


class AssistantAgent:
    """The tool-augmented assistant agent (Alg-2 Step A2).

    On each :meth:`decide` call it builds the assistant prompt, generates the
    structured-thinking + action object ``N_CONSISTENCY_VOTES`` times, and
    adopts the action whose ``action.type`` label wins a majority. The vote
    realizes Sec. 2.2.1 line 72's "consistent decisions across multiple
    instances" requirement; on no majority after ``SDG_VOTE_MAX_RETRIES``
    re-sample rounds it returns ``None`` so the dialog driver discards the
    candidate (plan Alg-2 Step A2.2 boundary condition).
    """

    def __init__(
        self,
        llm: BaseLLMClient,
        temperature: float = SDG_AGENT_TEMPERATURE,
        n_votes: int = N_CONSISTENCY_VOTES,
    ) -> None:
        self.llm = llm
        self.temperature = temperature
        self.n_votes = n_votes

    def decide(
        self,
        apis: list,
        dialog: list[Turn],
        guidance,
        *,
        dialog_type: str = "single",
        mid_chain: bool = False,
    ) -> Optional[AssistantAction]:
        """Run the consistency vote and return the adopted action.

        ``dialog_type`` is forwarded to the assistant prompt so a
        ``non_tool_use`` dialog constrains the assistant to a non-tool action
        (Sec. 2.2.1 line 72).

        ``mid_chain`` is forwarded to the assistant prompt for a RE-decision
        inside a multi-step dependent tool segment (Algorithm 6 lines 9-10):
        the assistant has just received a tool result and chooses between
        chaining another dependent call (``call_api``) or closing the segment
        (``summarize``).

        Returns ``None`` when no action label reaches a majority after
        ``SDG_VOTE_MAX_RETRIES`` re-sample rounds -- the caller treats this
        as a discard signal (plan Alg-2 Step A2.2 boundary).
        """
        prompt = build_assistant_prompt(
            apis, dialog, guidance, dialog_type, mid_chain=mid_chain
        )
        threshold = math.ceil(self.n_votes / 2)

        for attempt in range(SDG_VOTE_MAX_RETRIES + 1):
            votes_raw = complete_n(
                self.llm,
                prompt,
                temperature=self.temperature,
                max_tokens=_ASSISTANT_MAX_TOKENS,
                n=self.n_votes,
            )
            parsed: list[AssistantAction] = []
            labels: list[str] = []
            for text in votes_raw:
                action = parse_assistant_action(text)
                if action is None:
                    continue
                parsed.append(action)
                labels.append(_action_label(action))
            if not labels:
                continue
            # Majority vote on the action LABEL (Sec. 2.2.1 line 72: "only
            # responses with consistent decisions across multiple instances
            # are adopted"). The canonical output is the first vote whose
            # label matches the winning label.
            winning_label, winning_count = Counter(labels).most_common(1)[0]
            if winning_count >= threshold:
                return parsed[labels.index(winning_label)]
            logger.debug(
                "assistant vote round %d: no majority (top label %s with %d/%d)",
                attempt,
                winning_label,
                winning_count,
                len(labels),
            )
        return None

    def summarize(self, dialog: list[Turn]) -> Turn:
        """Step A2.4.4 -- the segment-closing summary turn.

        Emitted once at the end of a tool segment (a single call OR a
        multi-step dependent chain) as a dedicated generation, not by
        re-entering the 4-action consistency vote: the segment's closure is
        mandatory (Sec. 2.2.1 line 74: "the assistant agent will summarize
        the results and present the user"), so the only question is phrasing.
        """
        prompt = build_summarize_prompt(dialog)
        # Guard an empty reply (content-policy refusal / an overloaded
        # 200-with-empty response): degrade to an empty summary turn instead
        # of IndexError-ing the whole run. An empty summary turn is
        # recoverable by the downstream rules / experts.
        text = complete(
            self.llm, prompt, temperature=self.temperature,
            max_tokens=_ASSISTANT_MAX_TOKENS,
        )
        return Turn(role="assistant", content=text)


# ---------------------------------------------------------------------------
# Tool agent -- Sec. 2.2.1 line 72
# ---------------------------------------------------------------------------


class ToolAgent:
    """The simulated tool executor (Alg-2 Step A2.4).

    "The tool agent acts as the API executor, processing tool descriptions
    and input parameters provided by the assistant, and outputs the potential
    execution results" (Sec. 2.2.1 line 72). It emits ONE plausible JSON
    result per ``ToolCall`` and returns a ``tool`` turn carrying the parsed
    ``tool_responses`` list.
    """

    def __init__(
        self,
        llm: BaseLLMClient,
        temperature: float = SDG_AGENT_TEMPERATURE,
    ) -> None:
        self.llm = llm
        self.temperature = temperature

    def execute(self, apis: list, tool_calls: list[ToolCall]) -> Turn:
        """Step A2.4.2-3 -- emit the simulated tool-result turn."""
        prompt = build_tool_exec_prompt(apis, tool_calls)
        text = complete(
            self.llm, prompt, temperature=self.temperature, max_tokens=_TOOL_MAX_TOKENS
        )
        # Guard an empty reply (see AssistantAgent.summarize): an empty
        # tool-result turn yields no parsed responses, which Alg-6 M4 handles.
        results = parse_tool_results(text)
        return Turn(role="tool", content=text, tool_responses=results)


# ---------------------------------------------------------------------------
# Decoders -- map the LLM JSON output to the typed schemas
# ---------------------------------------------------------------------------


def parse_assistant_action(text: str) -> Optional[AssistantAction]:
    """Parse the assistant's ``{intent, tool_plan, action}`` JSON into an
    :data:`AssistantAction` variant.

    Returns ``None`` when the response does not carry a parsable action (the
    consistency-vote loop treats this as an uncounted vote).
    """
    try:
        data: Any = parse_json_sloppy(text)
    except (ValueError, TypeError):
        return None
    if not isinstance(data, dict):
        return None
    action = data.get("action")
    if not isinstance(action, dict):
        return None
    action_type = action.get("type")
    if action_type == "call_api":
        calls_raw = action.get("tool_calls") or []
        if not isinstance(calls_raw, list) or not calls_raw:
            return None
        tool_calls: list[ToolCall] = []
        for entry in calls_raw:
            if not isinstance(entry, dict):
                continue
            name = entry.get("api_name")
            args = entry.get("arguments")
            if not isinstance(name, str) or not isinstance(args, dict):
                continue
            tool_calls.append(ToolCall(api_name=name, arguments=args))
        if not tool_calls:
            return None
        return CallAPI(tool_calls=tool_calls)
    if action_type == "ask_info":
        question = action.get("question")
        if not isinstance(question, str) or not question:
            return None
        return AskInfo(question=question)
    if action_type == "summarize":
        summary = action.get("summary")
        if not isinstance(summary, str) or not summary:
            return None
        return Summarize(summary=summary)
    if action_type == "no_tool_answer":
        answer = action.get("answer")
        if not isinstance(answer, str) or not answer:
            return None
        return NoToolAnswer(answer=answer)
    return None


def parse_tool_results(text: str) -> list[dict]:
    """Parse the tool agent's ``{"results": [...]}`` JSON into a list of dicts.

    Returns ``[]`` when no parsable object is present. Each entry is the
    matched ``result`` value (or an ``{"error": ...}`` object) so downstream
    checks (Alg-5 R4, Alg-6 M4) can read it uniformly.
    """
    try:
        data: Any = parse_json_sloppy(text)
    except (ValueError, TypeError):
        return []
    if not isinstance(data, dict):
        return []
    raw_results = data.get("results")
    if not isinstance(raw_results, list):
        return []
    out: list[dict] = []
    for entry in raw_results:
        if not isinstance(entry, dict):
            continue
        result = entry.get("result")
        if isinstance(result, dict):
            out.append(result)
        elif result is not None:
            # Wrap a scalar result so the list element is always a dict.
            out.append({"value": result})
        elif "error" in entry:
            out.append({"error": str(entry["error"])})
    return out


def _action_label(action: AssistantAction) -> str:
    """Return the action's discriminative label for the majority vote.

    Sec. 2.2.1 line 72 votes on the *decision*, i.e. the action type; the
    specific arguments of a ``call_api`` are not what "consistency" is judged
    on (the paper's intent is that the model agrees on WHAT to do, not on
    the exact JSON it emits while doing it).
    """
    if isinstance(action, CallAPI):
        return "call_api"
    if isinstance(action, AskInfo):
        return "ask_info"
    if isinstance(action, Summarize):
        return "summarize"
    return "no_tool_answer"


__all__ = ["UserAgent", "AssistantAgent", "ToolAgent", "parse_assistant_action", "parse_tool_results"]
