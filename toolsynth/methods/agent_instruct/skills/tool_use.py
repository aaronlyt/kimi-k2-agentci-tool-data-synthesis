"""Tool Use skill wiring for AgentInstruct (§2.3), on the raw Chat-Completions
tool-calling substrate.

Realizes the three §2.3 flows with **no OpenAI Agents SDK** — multi-turn tool
use is driven explicitly via ``messages`` + ``tools`` + ``tool_calls`` +
``role:"tool"`` results, exactly as DeepSeek documents
(https://api-docs.deepseek.com/guides/tool_calls/), in
:func:`run_tool_conversation`:

* §2 / Alg-11 — :class:`ToolUseContentTransformationFlow` synthesizes a
  ``list[ApiSpec]`` from the seed (§2.3 line 193), expanding it via strategy 1
  (:class:`ApiRetrievalAgent`, a search-tool conversation) or strategy 2
  (``"hypothesize"``).
* §2 / Alg-12 — :class:`ToolUseSeedInstructionFlow` consumes the
  ``list[ApiSpec]``, runs the 7 leaf-task-category taxonomy agents to create
  tasks (§2.3 line 300), and — crucially — **generates the multi-turn API-use
  conversation for each task right here** (via
  :func:`generate_tooluse_conversation`), so the conversation exists *before*
  Refinement. Each task becomes an :class:`~..types.Instruction` with payload
  ``{"system_message", "user_turn", "conversation", "api_list_json"}``.
* §2 / Alg-13 — :func:`build_tooluse_refinement_flow` builds the single
  Tool-Use Suggester-Editor pair whose goal is "to increase the number of steps
  required to solve the task" (§2.3 line 320). The Suggester/Editor see the task
  **and its conversation**; the Editor rewrites the task to require more steps,
  and the refined variant's conversation is **regenerated** for the new task (so
  the stored conversation reflects the increased complexity).

API-use protocol on the native substrate (§2.3 lines 326-350)
-------------------------------------------------------------
The paper's API-use system message states a markdown wire format
(``ACTION_TYPE : API_CALL`` / ``ACTION: name(param=value, ...)``) and inlines
the available-API list into the message body. Both are superseded here by the
native substrate and would contradict it if sent: the model would be told to
*print* calls as text while the runtime expects structured ``tool_calls``, and
it would receive the API list twice (message body + ``tools`` array) from two
copies that can drift. The runtime therefore sends
:data:`~..taxonomies.tool_use.TOOL_USE_SYSTEM_MESSAGE_NATIVE`, which keeps
every semantic element of the paper's message — the role preamble, the two
Choices, the three stop reasons, and the ``FINAL_ANSWER`` / ``FAILED``
distinction (the training signal for taxonomy categories 3/6/7) — and declares
the APIs exactly once, through ``tools``. The verbatim paper message remains in
:data:`~..taxonomies.tool_use.TOOL_USE_SYSTEM_MESSAGE_TEMPLATE` as the
transcription of record.

Simulated tool outputs (paper §2.3 lines 376-399)
-------------------------------------------------
The paper's ``"USER:"`` API-result turns have no real runtime — they are
LLM-generated. :class:`ApiOutputSimulator` realizes this: each reconstructed-
library API becomes a Chat-Completions function tool whose executor asks the
teacher LLM to return a realistic JSON result, grounded in the API list itself
(names, descriptions, parameters — the "context" the simulator is given).

Paper-silent injectable slots (documented, no invented content)
--------------------------------------------------------------
1. ``max_iterations`` of the strategy-1 retrieval loop (§2.3 line 193 says
   "iteratively searches" with no count). Default ``max_iterations=5``; the loop
   also stops as soon as a pass yields no novel APIs.
2. ``max_turns`` of a tool-use conversation (§2.3 shows the multi-turn dialog by
   example only, no turn cap). Default ``_DEFAULT_MAX_TURNS=10``; the loop also
   stops naturally when the assistant emits no further ``tool_calls``.
3. The number of Tool-Use Suggester-Editor pairs (§2.3 line 320 is singular).
   Default **1** pair.
4. The search provider backing :class:`ApiRetrievalAgent` (§1 lines 27-31 name
   "search" only generically); injected as ``search_api_tool`` (a
   :class:`~..api_spec.ToolDef` from :func:`~..api_spec.make_search_tool`).
5. ``force_final_turn`` — whether a ``max_turns`` cut-off forces one final
   tool-less assistant turn so the transcript ends on a FINAL_ANSWER / FAILED
   message (§2.3 lines 344-348). Default ``True``.
6. ``verify_outcomes`` / ``outcome_retries`` — best-effort check that the
   negative categories 3/6/7 (§2.3 lines 308/314/316/318) actually fail; a
   mismatched conversation is regenerated up to ``outcome_retries`` times
   (default 2). Defaults on; the teacher LLM does not always honor the FAILED
   outcome, and the workflow otherwise had no such check.
"""

import json

from toolsynth.llm.base import BaseLLMClient, ChatCompletion, ChatMessage

from .. import progress
from ..agent import Agent
from ..api_spec import (
    ApiSpec,
    ToolDef,
    apispec_to_tool_schema,
)
from ..flows.refinement import RefinementFlow, SuggesterEditorPair
from ..taxonomies.tool_use import (
    TOOL_USE_SYSTEM_MESSAGE_NATIVE,
    build_tooluse_agents,
)
from ..types import Instruction, Seed, SkillFlows

# §2.3 line 320, transcribed verbatim — the Tool-Use Refinement goal.
_TOOLUSE_REFINEMENT_GOAL = (
    "increase the complexity, for e.g., looking at the task and the "
    "conversation and to suggest refinements to increase the number of "
    "steps required to solve the task"
)

# Default iteration cap for the strategy-1 retrieval loop (§2.3 line 193 says
# "iteratively searches" but pins no count). Paper-silent.
_DEFAULT_MAX_ITERATIONS = 5

# Default per-conversation turn cap (§2.3 shows the dialog by example only, no
# cap). Paper-silent — the loop also ends naturally when the assistant stops
# calling tools.
_DEFAULT_MAX_TURNS = 10


def _render_api_list(api_list: list[ApiSpec]) -> str:
    """Render a ``list[ApiSpec]`` to an indented JSON string for agent/tool
    consumption (§2.3 line 300 "consume the list of APIs"; §2.3 lines 350-352
    where the API list follows the system-message preamble)."""
    return json.dumps([spec.model_dump() for spec in api_list], indent=2)


def _parse_api_list(text: str) -> list[ApiSpec]:
    """Parse an agent-emitted API list (JSON or JSON-in-prose) into
    ``list[ApiSpec]`` (§2.3 lines 217-298).

    Tolerates a bare JSON list, a fenced code block, or the first bracketed
    ``[...]`` block. Each element is validated via :meth:`ApiSpec.model_validate`;
    invalid elements are skipped. Returns ``[]`` for empty/unparseable input.
    """
    if not text or not text.strip():
        return []

    candidates: list[str] = []
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()
    candidates.append(stripped)

    start = stripped.find("[")
    end = stripped.rfind("]")
    if start != -1 and end != -1 and end > start:
        candidates.append(stripped[start : end + 1])

    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if not isinstance(data, list):
            continue
        specs: list[ApiSpec] = []
        for item in data:
            if not isinstance(item, dict):
                continue
            try:
                specs.append(ApiSpec.model_validate(item))
            except Exception:
                continue
        if specs:
            return specs
    return []


# ---------------------------------------------------------------------------
# Multi-turn tool-calling loop (DeepSeek-style: messages + tools + tool_calls)
# ---------------------------------------------------------------------------


def _to_chat_messages(messages: list[dict]) -> list[ChatMessage]:
    """Convert the raw-dict transcript into :class:`ChatMessage` objects for
    one :meth:`BaseLLMClient.chat` call.

    The transcript itself stays in the historical raw-dict wire format (with
    ``"content": None`` on tool-call-only assistant turns); this conversion
    exists only at the client boundary. A ``None`` transcript content maps to
    ``""`` (``ChatMessage.content`` is a string) — the transcript dict is never
    touched, so the on-disk format is unchanged.
    """
    return [
        ChatMessage(
            role=m.get("role", ""),
            content=m.get("content") or "",
            tool_calls=list(m.get("tool_calls") or []),
            tool_call_id=m.get("tool_call_id"),
        )
        for m in messages
    ]


def _assistant_message_dict(completion: ChatCompletion) -> dict:
    """Rebuild the historical assistant wire dict from one :class:`ChatCompletion`.

    Mirrors the legacy ``message.model_dump(exclude_none=True)`` +
    ``setdefault("content", None)`` semantics exactly: ``content`` is always
    present (``None`` when the turn carries only ``tool_calls``) and the
    ``tool_calls`` key is present only when the turn has tool calls.
    """
    assistant_msg: dict = {
        "role": "assistant",
        "content": completion.content or None,
    }
    if completion.tool_calls:
        assistant_msg["tool_calls"] = [dict(tc) for tc in completion.tool_calls]
    return assistant_msg


def run_tool_conversation(
    *,
    client: BaseLLMClient,
    instructions: str,
    user_turn: str,
    tools: list[dict],
    executors: dict,
    max_turns: int = _DEFAULT_MAX_TURNS,
    temperature=None,
    force_final_turn: bool = True,
) -> list[dict]:
    """Drive one multi-turn tool-calling conversation and return the transcript.

    Implements the DeepSeek tool_calls loop
    (https://api-docs.deepseek.com/guides/tool_calls/): send ``messages`` +
    ``tools`` to the chat-completions endpoint; if the assistant returns
    ``tool_calls``, execute each locally and append a ``{"role":"tool",
    "tool_call_id":..., "content":...}`` result, then call again; repeat until
    the assistant returns no ``tool_calls`` (natural completion) or ``max_turns``
    is reached (safety cap — both are the loop's termination conditions).

    When ``max_turns`` cuts the loop off mid-tool-use the last appended message
    is a ``tool`` result with no concluding assistant turn. The paper's dialogs
    always end on an assistant message (``FINAL_ANSWER`` / ``FAILED``, §2.3 lines
    344-348), so when ``force_final_turn`` is set (default) one further
    *tool-less* call is issued and its assistant message appended, leaving the
    transcript ending on an assistant turn. Paper-silent; disable by passing
    ``force_final_turn=False``.

    # NOTE(toolsynth): kept verbatim; the core
    # ``toolsynth.generation.tool_loop.run_tool_segment`` differs in (a) turn-cap
    # stop conditions — on budget exhaustion it re-solicits with ``tools=None``
    # while the model still wants tools (one extra teacher call whose
    # unexecuted tool-call reply is discarded, plus a "(summary)" fallback),
    # whereas this loop simply exits the ``for _ in range(max_turns)`` body and
    # forces the final turn only when the transcript ends on a ``tool`` message;
    # (b) message format — the core loop records ``ChatMessage`` objects
    # (``content=""``), while this method's serialized payload keeps the raw
    # OpenAI wire dicts (``"content": None`` on tool-call-only assistant turns,
    # ``tool_calls`` omitted when absent); and (c) executor dispatch — the
    # method-specific missing-executor ``{"error": "no such API: ..."}`` tool
    # message. Equivalence beats unification, so the historical loop is
    # preserved; only the LLM call itself was re-based onto
    # :class:`~toolsynth.llm.BaseLLMClient`.

    Args:
        client: The shared :class:`~toolsynth.llm.BaseLLMClient`.
        instructions: The ``system`` message (the API-use protocol system
            message with the API list injected, §2.3 lines 326-350).
        user_turn: The first ``user`` turn (the task, §2.3 lines 354-356).
        tools: Chat-Completions tool schemas (``{"type":"function",...}``).
        executors: ``{function_name -> (arguments: dict) -> str}`` — the local
            handlers the loop invokes for each ``tool_call`` (for Tool Use these
            are :class:`ApiOutputSimulator` LLM calls; §2.3 lines 376-399).
        max_turns: Assistant-step cap (paper-silent; default 10).
        temperature: Optional decoding temperature (paper-silent; omitted when
            ``None``).
        force_final_turn: When ``True`` (default) and the loop is cut off by
            ``max_turns`` with a trailing ``tool`` message, issue one final
            tool-less call so the transcript ends on an assistant turn.

    Returns:
        The full ``messages`` transcript: ``system``, ``user``, then interleaved
        ``assistant`` (with ``tool_calls``) and ``tool`` result turns, ending
        with the assistant's final message.
    """
    messages: list[dict] = [
        {"role": "system", "content": instructions},
        {"role": "user", "content": user_turn},
    ]
    for _ in range(max_turns):
        completion = client.chat(
            _to_chat_messages(messages),
            tools=tools,
            temperature=temperature,
        )
        # Keep `content` (None when the assistant emits only tool_calls) so a
        # strict OpenAI-compatible provider does not reject the assistant message
        # when it is re-sent on the next turn.
        assistant_msg = _assistant_message_dict(completion)
        messages.append(assistant_msg)

        tool_calls = completion.tool_calls or []
        if not tool_calls:
            break  # termination 1: assistant produced a final answer (no tool call)

        for call_id, name, arguments in completion.parsed_tool_calls():
            executor = executors.get(name)
            if executor is None:
                content = json.dumps(
                    {"error": f"no such API: {name}"}, ensure_ascii=False
                )
            else:
                content = executor(arguments)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": content,
                }
            )
    # termination 2 (max_turns): if cut off mid-tool-use the last message is a
    # ``tool`` result with no concluding assistant turn. The paper's dialogs end
    # on an assistant message (FINAL_ANSWER / FAILED, §2.3 lines 344-348); force
    # one tool-less call so the model must wrap up and the transcript ends on an
    # assistant turn. Paper-silent; default on (disable via force_final_turn).
    if force_final_turn and messages and messages[-1].get("role") == "tool":
        final_completion = client.chat(
            _to_chat_messages(messages),
            temperature=temperature,
        )
        messages.append(_assistant_message_dict(final_completion))
    return messages


def _final_assistant_text(messages: list[dict]) -> str:
    """Return the content of the last ``assistant`` message in a transcript
    (used by :class:`ApiRetrievalAgent` to read the emitted JSON API list)."""
    for message in reversed(messages):
        if message.get("role") == "assistant" and message.get("content"):
            return message["content"]
    return ""


def _render_conversation(messages: list[dict]) -> str:
    """Render a tool-use transcript into readable text for the Suggester/Editor.

    Skips the ``system`` turn and formats each ``user`` / ``assistant`` (with any
    ``tool_calls``) / ``tool`` turn as labeled lines. Paper-silent format
    (§2.3 shows the dialog by example only); used only to feed the Refinement
    agents the "task and the conversation" (§2.3 line 320).
    """
    lines: list[str] = []
    for message in messages:
        role = message.get("role")
        if role == "system":
            continue
        content = message.get("content") or ""
        if role == "user":
            lines.append(f"USER: {content}")
        elif role == "assistant":
            calls = message.get("tool_calls") or []
            call_str = ""
            if calls:
                rendered_calls = ", ".join(
                    f"{c['function']['name']}({c['function'].get('arguments', '')})"
                    for c in calls
                )
                call_str = f" [API_CALL: {rendered_calls}]"
            lines.append(f"ASSISTANT: {content}{call_str}")
        elif role == "tool":
            lines.append(f"TOOL_RESULT: {content}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Conversation outcome classification (§2.3 lines 344-348)
# ---------------------------------------------------------------------------
#
# The paper's two stop reasons produce two final-assistant shapes:
#   * Choice 2a (answer obtained)     → message begins with FINAL_ANSWER
#   * Choice 2b/2c (unavailable API /  → message begins with FAILED
#                    missing parameter)
# Categories 1(c), 2(b), 3 and 4 (§2.3 lines 308, 314, 316, 318) are *negative*
# categories whose intended outcome is FAILED, not FINAL_ANSWER. The teacher LLM
# does not always honor this (it sometimes completes a tool call and wraps up as
# a success), so the seed flow below verifies the outcome and best-effort
# regenerates mismatches — the check the workflow otherwise lacked.

# Substrings identifying the negative categories (lower-cased category labels).
_NEGATIVE_CATEGORY_MARKERS = (
    "missing some required parameters",  # 1(c) and 2(b)
    "not listed among the available",  # 3
    "lacking some of the essential",  # 4
)

# Failure-signal substrings in a concluding assistant message (lower-cased).
_FAILURE_SIGNALS = (
    "failed", "not available", "cannot", "can't", "unable", "don't have",
    "do not have", "no such api", "insufficient", "required parameter",
    "missing", "not provided", "i need", "could you provide", "please provide",
)


def _is_negative_category(category: str) -> bool:
    """True for the Tool-Use categories whose intended outcome is FAILED
    (§2.3 lines 308, 314, 316, 318) — the assistant should NOT reach a
    FINAL_ANSWER."""
    cat = (category or "").lower()
    return any(marker in cat for marker in _NEGATIVE_CATEGORY_MARKERS)


def _last_assistant_text(messages: list[dict]) -> str:
    """Content of the last ``assistant`` message in a transcript (``""`` if
    none)."""
    for message in reversed(messages):
        if message.get("role") == "assistant":
            return message.get("content") or ""
    return ""


def classify_conversation_outcome(messages: list[dict]) -> str:
    """Classify the terminal outcome of a Tool-Use conversation (§2.3 lines
    344-348).

    Returns one of:

    * ``"final_answer"`` — the last assistant message begins with
      ``FINAL_ANSWER`` (Choice 2a: answer obtained).
    * ``"failed"`` — the last assistant message begins with ``FAILED``
      (Choice 2b/2c: APIs unavailable / required parameter missing).
    * ``"open"`` — no concluding assistant turn (cut off at the turn cap) or
      the last assistant message carries neither marker.

    Note: the teacher LLM often omits the literal ``FINAL_ANSWER`` / ``FAILED``
    prefix even though the native system message requests it, so ``"open"`` is
    common in practice — see :func:`default_outcome_verifier` for the heuristic
    used by the seed flow's retry.
    """
    text = _last_assistant_text(messages).lstrip()
    if text.startswith("FINAL_ANSWER"):
        return "final_answer"
    if text.startswith("FAILED"):
        return "failed"
    return "open"


def _completed_tool_call(messages: list[dict]) -> bool:
    """True if the transcript contains at least one ``tool`` result turn."""
    return any(m.get("role") == "tool" for m in messages)


def _signals_failure(messages: list[dict]) -> bool:
    """True if the concluding assistant message reads as a failure / inability
    to proceed (heuristic — the literal ``FAILED`` prefix is unreliable)."""
    text = _last_assistant_text(messages).lower()
    return any(sig in text for sig in _FAILURE_SIGNALS)


def default_outcome_verifier(category: str, messages: list[dict]) -> bool:
    """Default outcome verifier for the Tool-Use seed flow (paper-silent).

    Only the *clear-cut* mislabel is rejected: a **negative** category
    (§2.3 lines 308/314/316/318) that nonetheless completed a real tool call and
    wrapped up as a success — e.g. category 7 ("lacking essential APIs") that
    created the task and declared success. Positive categories are accepted
    as-is, because the teacher LLM does not reliably emit the ``FINAL_ANSWER``
    prefix and requiring it would spuriously retry every positive conversation.

    Returns ``True`` when the outcome is acceptable (keep), ``False`` when it is
    a mismatch (regenerate). Override via the seed flow's ``outcome_verifier``
    for a stricter policy.
    """
    if (
        _is_negative_category(category)
        and _completed_tool_call(messages)
        and not _signals_failure(messages)
    ):
        return False
    return True


# ---------------------------------------------------------------------------
# LLM-simulated API outputs (§2.3 lines 376-399 — no real runtime)
# ---------------------------------------------------------------------------


class ApiOutputSimulator:
    """Simulate API-call results with the teacher LLM (§2.3 lines 376-399).

    The paper's ``"USER:"`` JSON returns have no real runtime; they are
    LLM-generated. Given the API list as context (its names, descriptions, and
    parameters — the "context" the simulator is grounded in), :meth:`executor_for`
    yields a ``(arguments: dict) -> str`` callable that asks the LLM for a
    realistic JSON result for one API call. Used as the ``executors`` of
    :func:`run_tool_conversation`.

    Args:
        client: The shared :class:`~toolsynth.llm.BaseLLMClient`.
        api_list: The reconstructed library (§2.3 lines 217-298) — the grounding
            context for every simulated result.
        temperature: Optional decoding temperature (paper-silent).
    """

    def __init__(self, *, client: BaseLLMClient, api_list: list[ApiSpec], temperature=None):
        self._client = client
        self._rendered_apis = _render_api_list(api_list)
        self._temperature = temperature

    def executor_for(self, api_display_name: str):
        """Return the ``(arguments: dict) -> str`` executor for one API."""

        def _execute(arguments: dict) -> str:
            return self._simulate(api_display_name, arguments)

        return _execute

    def _simulate(self, api_display_name: str, arguments: dict) -> str:
        system = (
            "You are the backend that executes API calls for the library of "
            "APIs given below. Given one API name and its JSON arguments, return "
            "ONLY a single realistic JSON object that this API would return — "
            "consistent with the API's description and parameters. Output JSON "
            "only, no prose, no code fences."
        )
        try:
            args_json = json.dumps(arguments, ensure_ascii=False)
        except (TypeError, ValueError):
            args_json = str(arguments)
        user = (
            f"API library:\n{self._rendered_apis}\n\n"
            f"Execute this call:\n{api_display_name}(arguments={args_json})\n\n"
            "Return ONLY the JSON result."
        )
        completion = self._client.chat(
            [
                ChatMessage(role="system", content=system),
                ChatMessage(role="user", content=user),
            ],
            temperature=self._temperature,
        )
        return completion.content or "{}"


def _build_tools_and_executors(
    api_list: list[ApiSpec], simulator: ApiOutputSimulator
) -> tuple[list[dict], dict]:
    """Build the ``tools`` schemas and ``executors`` map for a tool-use run.

    Each :class:`ApiSpec` becomes a Chat-Completions function tool (via
    :func:`~..api_spec.apispec_to_tool_schema`, which slugifies the display
    name into a valid ``function.name``). Slug collisions are de-duplicated with
    a numeric suffix; the executor for each slug is the simulator's LLM handler
    for the original display name.
    """
    tools: list[dict] = []
    executors: dict = {}
    seen: dict[str, int] = {}
    for spec in api_list:
        schema, slug = apispec_to_tool_schema(spec)
        if slug in seen:
            seen[slug] += 1
            slug = f"{slug}_{seen[slug]}"
            schema["function"]["name"] = slug
        else:
            seen[slug] = 1
        tools.append(schema)
        executors[slug] = simulator.executor_for(spec.name)
    return tools, executors


def generate_tooluse_conversation(
    *,
    client: BaseLLMClient,
    system_message: str,
    user_turn: str,
    api_list: list[ApiSpec],
    max_turns: int = _DEFAULT_MAX_TURNS,
    temperature=None,
    force_final_turn: bool = True,
) -> list[dict]:
    """Generate one multi-turn API-use conversation for a task (§2.3 lines 324-407).

    Builds a :class:`ApiOutputSimulator` (grounded in ``api_list``), turns every
    API into a function tool, and drives :func:`run_tool_conversation` with the
    API-use ``system_message`` (§2.3 lines 326-350, in its native-substrate form
    :data:`~..taxonomies.tool_use.TOOL_USE_SYSTEM_MESSAGE_NATIVE`) and the task
    as the first user turn. The ``tools`` built from ``api_list`` are the sole
    declaration of what is available — callers should not also inline the API
    list into ``system_message``. Returns the full transcript (``messages`` list).

    ``force_final_turn`` (default ``True``) is forwarded to
    :func:`run_tool_conversation` so a ``max_turns`` cutoff still ends the
    transcript on a concluding assistant turn.
    """
    simulator = ApiOutputSimulator(
        client=client, api_list=api_list, temperature=temperature
    )
    tools, executors = _build_tools_and_executors(api_list, simulator)
    return run_tool_conversation(
        client=client,
        instructions=system_message,
        user_turn=user_turn,
        tools=tools,
        executors=executors,
        max_turns=max_turns,
        temperature=temperature,
        force_final_turn=force_final_turn,
    )


# ---------------------------------------------------------------------------
# §2 / Alg-11 — Content Transformation (API synthesis / library reconstruction)
# ---------------------------------------------------------------------------


class ApiRetrievalAgent:
    """Strategy-1 expansion agent (§2.3 line 193): "an API retrieval agent that
    iteratively searches for similar code to expand the API list".

    Runs a tool-calling conversation (:func:`run_tool_conversation`) in which the
    LLM may call the injected ``search_api_tool`` (a
    :class:`~..api_spec.ToolDef`) and then emits the newly discovered APIs as
    a JSON list, parsed into ``list[ApiSpec]``.

    Args:
        client: The shared :class:`~toolsynth.llm.BaseLLMClient`.
        search_api_tool: The search :class:`~..api_spec.ToolDef`. Required —
            the owning flow falls back to strategy 2 when no search is wired.
        max_turns: Per-conversation turn cap (paper-silent; default 10).
    """

    def __init__(
        self,
        client: BaseLLMClient,
        *,
        search_api_tool: ToolDef = None,
        max_turns: int = _DEFAULT_MAX_TURNS,
    ) -> None:
        if search_api_tool is None:
            raise ValueError(
                "ApiRetrievalAgent (§2.3 line 193 strategy 1) requires a "
                "search_api_tool; pass one from "
                "toolsynth.methods.agent_instruct.api_spec.make_search_tool."
            )
        self._client = client
        self._search = search_api_tool
        self._max_turns = max_turns
        self._instructions = (
            "You are the API Retrieval Agent in the Tool Use Content "
            "Transformation Flow. Given the current "
            "list of APIs, use the search tool to find source code similar to "
            "the library these APIs belong to, then synthesize additional API "
            "descriptions that are NOT already in the current list. Emit ONLY a "
            'JSON list of new API descriptions, each shaped {"name": ..., '
            '"description": ..., "parameters": {"type": "object", "properties": '
            '{...}}, "required": [...]}. If no new APIs are discovered, emit [].'
        )

    def discover(self, api_list: list[ApiSpec]) -> list[ApiSpec]:
        """Run one retrieval conversation and return the newly discovered APIs.

        The caller filters duplicates of APIs already in ``api_list`` by
        :attr:`ApiSpec.name` (§2.3 line 193: expand the list with novel APIs).
        """
        prompt = (
            "Current API list (do not re-emit these — discover NEW ones):\n"
            f"{_render_api_list(api_list)}\n\n"
            "Search for similar code, then emit the JSON list of NEW API "
            "descriptions you discovered."
        )
        messages = run_tool_conversation(
            client=self._client,
            instructions=self._instructions,
            user_turn=prompt,
            tools=[self._search.schema],
            executors={self._search.name: self._search.execute},
            max_turns=self._max_turns,
        )
        return _parse_api_list(_final_assistant_text(messages))


class ToolUseContentTransformationFlow:
    """The Tool-Use Content Transformation Flow (§2 / Alg-11).

    Synthesizes a ``list[ApiSpec]`` from the seed (§2.3 line 193): a code seed
    (``seed.kind == "code"``) is synthesized into one ``ApiSpec`` by an agent; a
    text seed (``seed.kind == "text"``) is parsed directly as an API description.
    The list is then expanded by strategy ``"retrieval"`` (an
    :class:`ApiRetrievalAgent` loop, deduped by ``name``, until a pass yields no
    novel APIs or ``max_iterations`` is reached) or ``"hypothesize"`` (one agent
    call). Retrieval falls back to hypothesize when no ``search_api_tool`` is
    wired (§2.3 line 193 boundary).
    """

    def __init__(
        self,
        client: BaseLLMClient,
        *,
        search_api_tool: ToolDef = None,
        strategy="retrieval",
        max_iterations=_DEFAULT_MAX_ITERATIONS,
        max_turns=_DEFAULT_MAX_TURNS,
    ) -> None:
        if strategy not in ("retrieval", "hypothesize"):
            raise ValueError(
                f"unknown Tool-Use expansion strategy {strategy!r}; "
                "expected 'retrieval' or 'hypothesize' (§2.3 line 193)."
            )
        self._client = client
        self._search_api_tool = search_api_tool
        self._strategy = strategy
        self._max_iterations = max_iterations
        self._max_turns = max_turns

    def _synthesize_from_code(self, code: str) -> ApiSpec:
        """Synthesize a single ``ApiSpec`` from a source-code snippet (§2.3
        line 193). Raises a clear :class:`ValueError` if the JSON cannot be
        parsed."""
        synthesizer = Agent(
            role="API Synthesizer",
            instructions=(
                "You are the API Synthesizer in the Tool Use Content "
                "Transformation Flow. Given a source code "
                "snippet, synthesize a single API description JSON object shaped "
                '{"name": ..., "description": ..., "parameters": {"type": '
                '"object", "properties": {...}}, "required": [...]} describing '
                "the API the code implements. Emit ONLY the JSON object, no prose."
            ),
            client=self._client,
        )
        text = synthesizer.run(user_message=code)
        try:
            return ApiSpec.model_validate_json(text)
        except Exception as exc:  # noqa: BLE001 — re-raise as a clear ValueError
            raise ValueError(
                "API Synthesizer output could not be parsed into an ApiSpec "
                "(§2.3 line 193 synthesize-from-code path). Output was:\n"
                f"{text!r}"
            ) from exc

    def _hypothesize(self, api_list: list[ApiSpec]) -> list[ApiSpec]:
        """Strategy 2 (§2.3 line 193): hypothesize other APIs in the library."""
        hypothesizer = Agent(
            role="API Hypothesizer",
            instructions=(
                "You are the API Hypothesizer in the Tool Use Content "
                "Transformation Flow. Given the "
                "current list of APIs from a library, hypothesize OTHER APIs "
                "present in the same library that are NOT already listed. Emit "
                "ONLY a JSON list of hypothesized API descriptions, each shaped "
                '{"name": ..., "description": ..., "parameters": {"type": '
                '"object", "properties": {...}}, "required": [...]}. If no other '
                "APIs are plausible, emit []."
            ),
            client=self._client,
        )
        prompt = (
            "Current API list from the library:\n"
            f"{_render_api_list(api_list)}\n\n"
            "Hypothesize OTHER APIs present in the same library. Emit the JSON "
            "list of hypothesized API descriptions."
        )
        text = hypothesizer.run(user_message=prompt)
        return _parse_api_list(text)

    def run(self, seed: Seed) -> list[ApiSpec]:
        """Synthesize and expand the API list from ``seed`` (§2 / Alg-11)."""
        # Step 1 — normalize the seed to a single ApiSpec (§2.3 line 193).
        if seed.kind == "code":
            seed_api = self._synthesize_from_code(seed.text)
        else:
            try:
                seed_api = ApiSpec.model_validate_json(seed.text)
            except Exception as exc:  # noqa: BLE001 — clear re-raise
                raise ValueError(
                    "Text seed could not be parsed into an ApiSpec (§2.3 line "
                    "193 / lines 201-214: a text seed must already be an API "
                    f"description). Seed text was: {seed.text!r}"
                ) from exc

        # Step 2 — initialize the list (§2.3 line 193).
        api_list: list[ApiSpec] = [seed_api]
        known_names: set[str] = {seed_api.name}

        # Step 3 — expand per strategy (§2.3 line 193, two strategies).
        strategy = self._strategy
        if strategy == "retrieval" and self._search_api_tool is None:
            strategy = "hypothesize"  # retrieval needs a search API (§2.3 line 193)

        if strategy == "retrieval":
            retrieval = ApiRetrievalAgent(
                self._client,
                search_api_tool=self._search_api_tool,
                max_turns=self._max_turns,
            )
            for _ in range(self._max_iterations):
                discovered = retrieval.discover(api_list)
                novel = [s for s in discovered if s.name not in known_names]
                if not novel:
                    break  # a pass yielded no new APIs (§2.3 line 193)
                api_list.extend(novel)
                known_names.update(s.name for s in novel)
        else:  # strategy == "hypothesize"
            hypothesized = self._hypothesize(api_list)
            for spec in hypothesized:
                if spec.name not in known_names:
                    api_list.append(spec)
                    known_names.add(spec.name)

        # Step 4 — return the reconstructed API list (§2.3 lines 217-298).
        return api_list


# ---------------------------------------------------------------------------
# §2 / Alg-12 — Tool-Use Seed Instruction Flow (7 categories → tasks + convos)
# ---------------------------------------------------------------------------


class ToolUseSeedInstructionFlow:
    """The Tool-Use Seed Instruction Flow (§2 / Alg-12).

    Consumes the ``list[ApiSpec]`` (§2.3 line 300) and runs each of the 7 leaf-
    task-category taxonomy agents. **Each agent emits exactly one task** (its
    category's USER turn); the 7 agents together produce the "several tasks" of
    §2.3 line 300 (the per-category descriptions, §2.3 lines 302-318, name one
    task type each, not several instances). For each task — so that Refinement
    can operate on "the task and the conversation" (§2.3 line 320) — the flow
    **generates the multi-turn API-use conversation here**, before Refinement.
    Each task becomes an :class:`~..types.Instruction` with payload::

        {"system_message": <native-substrate API-use system message>,
         "user_turn":      <task>,
         "conversation":   <messages transcript from generate_tooluse_conversation>,
         "api_list_json":  <the rendered API list — the `tools` source of truth,
                            also used by Refinement to regenerate>}

    The conversation is always generated (it is the Tool-Use training signal and
    the Refinement flow's required input, §2.3 line 320); there is no prompt-only
    mode.

    Args:
        taxonomy_agents: The 7 Tool-Use taxonomy agents
            (:func:`~..taxonomies.tool_use.build_tooluse_agents`).
        client: The shared :class:`~toolsynth.llm.BaseLLMClient` used to
            generate the conversations.
        skill: The skill name stamped on every emitted Instruction
            (default ``"Tool Use"``, Table 1).
        max_turns: Per-conversation turn cap (paper-silent; default 10).
        temperature: Optional decoding temperature (paper-silent).
        force_final_turn: Forwarded to :func:`generate_tooluse_conversation`
            (default ``True``) so a ``max_turns`` cutoff still ends the
            transcript on a concluding assistant turn (§2.3 lines 344-348).
        verify_outcomes: When ``True`` (default), each generated conversation is
            checked by ``outcome_verifier``; mismatches are regenerated up to
            ``outcome_retries`` times (paper-silent — the teacher LLM does not
            always emit FAILED for the negative categories 3/6/7).
        outcome_retries: Max regeneration attempts for a mismatched outcome
            (paper-silent; default 2). ``0`` disables retry but keeps the check.
        outcome_verifier: ``(category, messages) -> bool`` deciding whether a
            conversation's outcome is acceptable (``True`` keep / ``False``
            regenerate). Defaults to :func:`default_outcome_verifier`, which
            rejects only the clear-cut mislabel (a negative category that
            completed a tool call and wrapped up as a success).
    """

    def __init__(
        self,
        taxonomy_agents: list[Agent],
        *,
        client: BaseLLMClient,
        skill: str = "Tool Use",
        max_turns: int = _DEFAULT_MAX_TURNS,
        temperature=None,
        force_final_turn: bool = True,
        verify_outcomes: bool = True,
        outcome_retries: int = 2,
        outcome_verifier=None,
    ) -> None:
        self._taxonomy_agents = list(taxonomy_agents)
        self._client = client
        self._skill = skill
        self._max_turns = max_turns
        self._temperature = temperature
        self._force_final_turn = force_final_turn
        self._verify_outcomes = verify_outcomes
        self._outcome_retries = max(0, int(outcome_retries))
        self._outcome_verifier = outcome_verifier or default_outcome_verifier

    def _generate(self, system_message, task, api_list) -> list[dict]:
        """Generate one multi-turn API-use conversation for ``task``
        (§2.3 lines 324-407) using this flow's client / turn / temperature /
        force-final-turn settings."""
        return generate_tooluse_conversation(
            client=self._client,
            system_message=system_message,
            user_turn=task,
            api_list=api_list,
            max_turns=self._max_turns,
            temperature=self._temperature,
            force_final_turn=self._force_final_turn,
        )

    def _verified_conversation(
        self, category, system_message, task, api_list
    ) -> list[dict]:
        """Generate a conversation for ``task`` and, when ``verify_outcomes`` is
        set, regenerate it up to ``outcome_retries`` times until
        ``outcome_verifier`` accepts it (paper-silent best-effort check that the
        negative categories 3/6/7 actually fail). The first accepted attempt is
        kept; if none accept, the last attempt is kept (a sample is never
        silently dropped) and a warning is logged."""
        conversation = self._generate(system_message, task, api_list)
        if not self._verify_outcomes:
            return conversation
        for attempt in range(self._outcome_retries):
            if self._outcome_verifier(category, conversation):
                return conversation
            progress.log(
                f"    [{category}] outcome mismatch "
                f"({classify_conversation_outcome(conversation)}); "
                f"regenerate {attempt + 1}/{self._outcome_retries}"
            )
            conversation = self._generate(system_message, task, api_list)
        if not self._outcome_verifier(category, conversation):
            progress.log(
                f"    [{category}] outcome still mismatched after "
                f"{self._outcome_retries} retry/retries; keeping last attempt"
            )
        return conversation

    def run(self, api_list: list[ApiSpec]) -> list[Instruction]:
        """Generate the task+conversation collection for ``api_list`` (§2/Alg-12).

        Each of the 7 category agents is run once over the API list and emits
        exactly one task (§2.3 lines 302-318); the flow generates that task's
        multi-turn API-use conversation (§2.3 lines 324-407), verifies its
        outcome against the category's intended terminal signature (best-effort,
        paper-silent), and wraps both in an :class:`~..types.Instruction`. An
        agent that emits an empty task contributes nothing (§2/Alg-12 boundary).
        """
        rendered_apis = _render_api_list(api_list)
        # The native-substrate API-use system message (§2.3 lines 326-350): the
        # `tools` array built from `api_list` is the single source of truth for
        # what is available, so the API list is NOT also inlined here.
        system_message = TOOL_USE_SYSTEM_MESSAGE_NATIVE

        instructions: list[Instruction] = []
        for agent in self._taxonomy_agents:
            # One task per category agent (§2.3 lines 302-318); the agent is
            # instructed to output only the task text (the USER turn).
            task = agent.run(user_message=rendered_apis).strip()
            if not task:
                continue  # empty output contributes nothing (§2/Alg-12 boundary)
            conversation = self._verified_conversation(
                agent.role, system_message, task, api_list
            )
            payload = {
                "system_message": system_message,
                "user_turn": task,
                "api_list_json": rendered_apis,
                "conversation": conversation,
            }
            instructions.append(
                Instruction(
                    payload=payload,
                    skill=self._skill,
                    category=agent.role,
                )
            )
        return instructions


# ---------------------------------------------------------------------------
# §2 / Alg-13 — Tool-Use Refinement (single Suggester-Editor pair, regen convo)
# ---------------------------------------------------------------------------


def build_tooluse_refinement_flow(
    client: BaseLLMClient,
    *,
    max_turns: int = _DEFAULT_MAX_TURNS,
    temperature=None,
    force_final_turn: bool = True,
) -> RefinementFlow:
    """Build the Tool-Use Refinement Flow (§2 / Alg-13): one Suggester-Editor
    pair whose goal is to "increase the number of steps required to solve the
    task" (§2.3 line 320).

    The Suggester and Editor see the task **and its conversation**; the Editor
    rewrites the USER task to require more steps; and the refined variant's
    conversation is **regenerated** for the new task (via
    :func:`generate_tooluse_conversation`) so the stored conversation reflects the
    increased complexity. Wired into the generic :class:`RefinementFlow` via its
    injectable ``render_suggester`` / ``render_editor`` / ``build_refined_payload``
    hooks (the Tool-Use payload keys differ from the RC/Text-Mod default
    ``{context, instruction}``).
    """
    suggester = Agent(
        role="Tool Use Refinement Suggester",
        instructions=(
            "You are the Suggester agent in the Tool Use Refinement Flow. "
            f"The goal is to {_TOOLUSE_REFINEMENT_GOAL}. Given a "
            "task and its associated multi-turn API-use conversation, propose "
            "various refinements that increase the number of steps required to "
            "solve the task. Emit each refinement as a numbered 'Suggestion N: "
            "...'."
        ),
        client=client,
        temperature=temperature,
    )
    editor = Agent(
        role="Tool Use Refinement Editor",
        instructions=(
            "You are the Editor agent in the Tool Use Refinement Flow. "
            "You receive a task, its associated multi-turn "
            "API-use conversation, and a single suggestion from the Suggester. "
            "Rewrite ONLY the USER task so that solving it requires more steps "
            "(more API calls), applying the suggestion. Output only the revised "
            "USER task text, nothing else."
        ),
        client=client,
        temperature=temperature,
    )
    pair = SuggesterEditorPair(suggester=suggester, editor=editor)

    def render_suggester(instruction: Instruction) -> str:
        payload = instruction.payload
        conversation = _render_conversation(payload.get("conversation", []))
        return (
            f"Task (USER turn):\n{payload.get('user_turn', '')}\n\n"
            f"Associated multi-turn API-use conversation:\n{conversation}\n\n"
            "Propose refinements that increase the number of steps required to "
            "solve the task."
        )

    def render_editor(instruction: Instruction, suggestion: str) -> str:
        payload = instruction.payload
        conversation = _render_conversation(payload.get("conversation", []))
        return (
            f"Task (USER turn):\n{payload.get('user_turn', '')}\n\n"
            f"Associated conversation:\n{conversation}\n\n"
            f"Suggestion:\n{suggestion}\n\n"
            "Rewrite ONLY the USER task so that solving it requires more steps, "
            "applying the suggestion. Output only the revised USER task text."
        )

    def build_refined_payload(instruction: Instruction, edited_task: str) -> dict:
        payload = instruction.payload
        api_list_json = payload.get("api_list_json", "")
        system_message = payload.get("system_message", "")
        refined: dict = {
            "system_message": system_message,
            "user_turn": edited_task,
            "api_list_json": api_list_json,
            "refined_from": instruction,
        }
        # Regenerate the conversation for the harder task (§2.3 line 320: the
        # refined sample's conversation must reflect the increased steps).
        api_list = _parse_api_list(api_list_json)
        if api_list and system_message:
            refined["conversation"] = generate_tooluse_conversation(
                client=client,
                system_message=system_message,
                user_turn=edited_task,
                api_list=api_list,
                max_turns=max_turns,
                temperature=temperature,
                force_final_turn=force_final_turn,
            )
        return refined

    return RefinementFlow(
        [pair],
        render_suggester=render_suggester,
        render_editor=render_editor,
        build_refined_payload=build_refined_payload,
    )


# ---------------------------------------------------------------------------
# §2 / Alg-11 / Alg-12 / Alg-13 bundle — build_tooluse_skill
# ---------------------------------------------------------------------------


def build_tooluse_skill(
    client: BaseLLMClient,
    *,
    search_api_tool: ToolDef = None,
    strategy="retrieval",
    max_turns: int = _DEFAULT_MAX_TURNS,
    temperature=None,
    force_final_turn: bool = True,
    verify_outcomes: bool = True,
    outcome_retries: int = 2,
) -> SkillFlows:
    """Wire the Tool Use skill into a :class:`SkillFlows` (§2 / Alg-11/12/13).

    Threads ONE shared :class:`~toolsynth.llm.BaseLLMClient` through all
    three flows: Content Transformation (``run(seed) -> list[ApiSpec]``), Seed
    Instruction (``run(api_list) -> list[Instruction]`` — one task per category
    agent, each with its generated conversation), and Refinement (the single
    Suggester-Editor pair that regenerates conversations).

    Args:
        client: The shared teacher :class:`~toolsynth.llm.BaseLLMClient`
            (the historical ``Backend`` — one client, threaded once).
        search_api_tool: Optional search :class:`~..api_spec.ToolDef` for
            strategy 1; falls back to ``"hypothesize"`` when ``None``.
        strategy: ``"retrieval"`` (default) or ``"hypothesize"`` (§2.3 line 193).
        max_turns: Per-conversation turn cap (paper-silent; default 10).
        temperature: Optional decoding temperature (paper-silent).
        force_final_turn: End cut-off conversations on a concluding assistant
            turn (default ``True``; §2.3 lines 344-348).
        verify_outcomes: Best-effort verify/regenerate negative-category
            conversations that wrongly succeed (default ``True``; paper-silent).
        outcome_retries: Max regeneration attempts per mismatch (default 2).
    """
    content_transformation = ToolUseContentTransformationFlow(
        client,
        search_api_tool=search_api_tool,
        strategy=strategy,
        max_turns=max_turns,
    )

    taxonomy_agents = build_tooluse_agents(client)
    seed_instruction = ToolUseSeedInstructionFlow(
        taxonomy_agents,
        client=client,
        skill="Tool Use",
        max_turns=max_turns,
        temperature=temperature,
        force_final_turn=force_final_turn,
        verify_outcomes=verify_outcomes,
        outcome_retries=outcome_retries,
    )

    refinement = build_tooluse_refinement_flow(
        client,
        max_turns=max_turns,
        temperature=temperature,
        force_final_turn=force_final_turn,
    )

    return SkillFlows(
        content_transformation=content_transformation,
        seed_instruction=seed_instruction,
        refinement=refinement,
    )
