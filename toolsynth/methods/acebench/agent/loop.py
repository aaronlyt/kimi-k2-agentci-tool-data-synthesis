"""The outer orchestration loop of the Agent multi-agent dialogue (§2 / Alg-7).

Implements the alternating two-peer dialogue between the tool-using assistant
(model under test) and the user-simulator (§3.2.3 lines 107-109; §A.1 lines
312-318), driven as an explicit ``while``-loop over DeepSeek chat-completion
calls (:func:`src.llm.chat_complete`). No OpenAI Agents SDK is used: the
package talks to DeepSeek through :mod:`src.llm` only, so the Agent loop and
the data pipeline share ONE mechanism.

Design choice (loop mapping — §2 / Alg-7): ACEBench's assistant ↔
user-simulator ping-pong is a two-peer ALTERNATING dialogue. Each "turn" of a
peer is one or more DeepSeek ``chat.completions.create`` calls:
  - the **user-simulator** has no tools → exactly one call per turn;
  - the **assistant** has the sandbox interfaces as DeepSeek ``tools`` → an
    INNER tool-call loop: call the model, and while it emits ``tool_calls``,
    execute each via :meth:`Sandbox.invoke`, feed the ``role:"tool"`` results
    back, and call again, until it emits a final text reply (or
    :data:`max_tool_rounds` elapses — the safety cap the SDK used to provide
    implicitly, now explicit).

A single clean ``transcript`` of ``user`` / ``assistant`` (text) turns is
threaded to both peers; an assistant turn's tool calls live only in that
turn's working message list, so the user-simulator only ever sees text turns
(mirroring a real user who reads the assistant's replies, not its raw tool
calls). Each peer prepends its own system prompt (Figure 29 for the
user-simulator; the Figure 28 ``scenario_prompt`` for the assistant).

``transcript`` is written from the ASSISTANT's point of view (the simulator's
utterances are ``role:"user"``). The user-simulator is the other peer, so its
own point of view is the mirror image — its messages are re-labelled
``assistant`` and the model-under-test's are re-labelled ``user`` before the
simulator is called (:func:`_mirror_roles`). Without the swap the simulator is
asked to continue the ``assistant`` position while its Figure 29 system prompt
tells it to act as the user, which pulls it toward agent-style replies.

Termination (§2 / Alg-7; Figure 29 line 590 guideline 5): the user-simulator
emits ``finish conversation`` as a standalone line when all tasks are
complete. The loop detects that token in the user-simulator's output and
stops. Fallback: if ``finish conversation`` never appears within ``max_turns``
iterations, the loop terminates and the caller grades the partial state
(§2 / Alg-7 boundary conditions).

Multi-step vs Multi-turn (§A.1 lines 316-318): ``multi_step`` = the user
participates in only a single interaction (the loop body runs once — the user
is NOT re-invoked after the assistant's first response); ``multi_turn`` = the
user re-engages each loop iteration. The seed turn always runs the
user-simulator on ``question`` (§2 / Alg-7 pseudocode step 3).

Boundaries (accepted divergences, documented here so they are not re-litigated):
  - ``Sandbox.invoke`` is synchronous by design (in-process handlers) and is
    called WITHOUT ``await`` from this async loop; if a handler ever becomes
    I/O-bound it must grow an ``await`` at the single call site below.
  - Tool results are serialized with ``json.dumps(..., default=str)`` so a
    non-JSON-native handler value (datetime / set / custom object) is
    stringified for the model rather than crashing; handlers SHOULD return
    JSON-native types (this is the latent cleanup).

DeepSeek API references:
  - tool calls:    https://api-docs.deepseek.com/zh-cn/guides/tool_calls
  - multi-round:   https://api-docs.deepseek.com/zh-cn/guides/multi_round_chat
(DeepSeek multi-round is stateless — the full message history is sent every
call, which is exactly how this loop threads ``transcript``.)

Port note: the historical async spine ``src.llm`` is retired; ``chat_complete``
below is the compatibility surface over the framework's
:class:`toolsynth.llm.AsyncOpenAICompatLLMClient` (same retry /
``response_format`` / empty-``choices`` policy, see
:mod:`toolsynth.methods.acebench.llm_compat`). The loop body itself is the
historical code, verbatim.
"""

from __future__ import annotations

import json
from typing import Any
from typing import Literal


from toolsynth.methods.acebench.llm_compat import DEFAULT_MODEL
from toolsynth.methods.acebench.llm_compat import chat_complete
from toolsynth.methods.acebench.prompts.user_simulator import render_user_simulator_prompt
from toolsynth.environment.sandbox.base import Sandbox

# DeepSeek sampling temperatures. The assistant under test is run greedily
# (temperature 0) for reproducibility; the user-simulator uses mild variation
# so it does not parrot the same turn every run.
_ASSISTANT_TEMPERATURE: float = 0.0
_USER_SIM_TEMPERATURE: float = 0.7

# The §2 / Alg-7 termination signal (Figure 29 line 590 guideline 5, VERBATIM):
# "generate a 'finish conversation' message as a standalone line". The loop
# checks whether the user-simulator emitted this token as a standalone line.
# A substring match on the line form guards against minor surrounding
# whitespace/punctuation variations in the simulator's output while still
# requiring the token to appear on its own line (not embedded mid-sentence).
_FINISH_CONVERSATION = "finish conversation"

#: Default outer alternation cap. ``[UNRESOLVED — Appendix D.3 Figure 28]`` —
#: the paper states no cap; it relies solely on the Figure 29 ``finish
#: conversation`` signal. A simulator that never emits that token would loop
#: forever against a paid API, so the default is finite. §3.1.3 line 93 puts the
#: benchmark's dialogues at 1-8 turns, so 15 leaves ample headroom while staying
#: bounded. Pass ``max_turns=None`` explicitly for the paper's literal
#: (unbounded) reading.
DEFAULT_MAX_TURNS: int = 15


def _mirror_roles(transcript: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Re-label ``transcript`` from the user-simulator's point of view.

    ``transcript`` is kept in the ASSISTANT's frame: the simulator's utterances
    are ``role:"user"`` and the model-under-test's are ``role:"assistant"``. The
    simulator is the opposite peer, so before it is called every ``user`` turn
    becomes ``assistant`` and every ``assistant`` turn becomes ``user`` — the
    simulator then sees its own prior turns as its own (``assistant``) messages
    and the agent's as the incoming (``user``) ones, and the completion it is
    asked to produce is its next user-facing utterance. Any other role is passed
    through unchanged.
    """
    mirrored: list[dict[str, Any]] = []
    for turn in transcript:
        role = turn.get("role")
        if role == "user":
            role = "assistant"
        elif role == "assistant":
            role = "user"
        mirrored.append({**turn, "role": role})
    return mirrored


def _emitted_finish_conversation(text: str) -> bool:
    """Return True iff ``text`` contains ``finish conversation`` as a line.

    §2 / Alg-7 / Figure 29 guideline 5: the signal is "a standalone line".
    Splitting on newlines and testing each stripped line for equality with
    the token (case-insensitive on the leading verb, since LLMs sometimes
    capitalize the first word) matches the figure's intent while tolerating
    trivial capitalization. A token buried inside a longer sentence does not
    match.
    """
    if not isinstance(text, str):
        return False
    for raw_line in text.splitlines():
        line = raw_line.strip().strip("'\"").strip()
        if not line:
            continue
        if line.lower() == _FINISH_CONVERSATION:
            return True
        # Tolerate a leading verb-capitalized form ("Finish conversation").
        if line.lower().startswith("finish conversation") and len(line) <= len(_FINISH_CONVERSATION) + 2:
            return True
    return False


def _assistant_msg_to_dict(message: Any) -> dict[str, Any]:
    """Reconstruct an assistant chat message as a plain dict for re-submission.

    DeepSeek multi-round is stateless, so the assistant's prior message —
    including any ``tool_calls`` it emitted — must be echoed back in the
    message list before the matching ``role:"tool"`` results. The OpenAI
    response-message object is not directly re-submittable, so it is rebuilt
    here in the canonical chat-message dict shape.
    """
    msg: dict[str, Any] = {"role": "assistant", "content": message.content or ""}
    if message.tool_calls:
        msg["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments or "",
                },
            }
            for tc in message.tool_calls
        ]
    return msg


def _parse_tool_arguments(raw_arguments: str | None) -> dict[str, Any]:
    """Parse a DeepSeek tool-call's ``arguments`` JSON string into a dict.

    ``function.arguments`` is a JSON **string** (DeepSeek tool-calls doc). An
    empty payload → ``{}`` (a parameterless interface can still be invoked); a
    non-JSON payload → ``{}`` too, so :meth:`Sandbox.invoke`'s validation
    surfaces the missing required parameters as a normal error (feeding the
    §4.2 error taxonomy) rather than crashing the loop.
    """
    if not raw_arguments:
        return {}
    try:
        parsed = json.loads(raw_arguments)
    except (ValueError, SyntaxError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _result(sandbox: Sandbox, **extra: Any) -> dict[str, Any]:
    """Build the grading payload from the sandbox's final state.

    ``**extra`` lets a termination path tag the result (e.g.
    ``tool_rounds_exhausted=True`` from the inner tool-call cap) without the
    caller needing a second channel.
    """
    return {
        "final_instance": sandbox.instance.snapshot(),
        "actual_process": sandbox.monitor.process(),
        **extra,
    }


async def run_agent_dialogue(
    question: str,
    sandbox: Sandbox,
    client: Any,
    assistant_model: str = DEFAULT_MODEL,
    user_sim_model: str = DEFAULT_MODEL,
    scenario_type: Literal["multi_step", "multi_turn"] = "multi_turn",
    scenario_prompt: str = "",
    max_turns: int | None = DEFAULT_MAX_TURNS,
    max_tool_rounds: int = 20,
    user_sim_client: Any = None,
) -> dict[str, Any]:
    """Run the Agent multi-agent dialogue (§2 / Alg-7) over DeepSeek.

    Alternates assistant turns and user-simulator turns. An assistant turn is
    an inner tool-call loop (call the model → execute any ``tool_calls`` via
    :meth:`Sandbox.invoke` → feed ``role:"tool"`` results back → repeat until a
    final text reply or :data:`max_tool_rounds`). A user-simulator turn is one
    call with no tools. The loop ends when the user-simulator emits ``finish
    conversation`` (Figure 29 guideline 5) or ``max_turns`` outer iterations
    elapse. Returns the sandbox's final instance snapshot (→ Alg-4 End-to-End
    Accuracy) and the ordered ``actual_process`` call log (→ Alg-3 Process
    Accuracy).

    Parameters
    ----------
    question
        The Agent task instruction (Figure 29 placeholder ``Question: question``).
    sandbox
        The initialized scenario sandbox (§2 / Alg-6). Its
        :meth:`Sandbox.tool_definitions` becomes the assistant's DeepSeek
        ``tools``; every tool call is dispatched back through
        :meth:`Sandbox.invoke`, which mutates the :class:`Instance` and logs to
        the :class:`ExecutionMonitor`.
    client
        The assistant's chat client — an
        :class:`toolsynth.llm.AsyncOpenAICompatLLMClient` (or any object with
        an awaitable ``chat``), built from the method config and injected by
        the caller — the same pattern the data pipeline uses, so the two
        halves of the package share one client mechanism.
    assistant_model
        The model under test (§2 / Alg-7 inputs). Metadata on the framework:
        the client carries its ``model_id`` (the ``model=`` kwarg is accepted
        and ignored), so a run that actually needs a different assistant
        model injects a different ``client``; the name is kept for the
        Table-2/4 result records.
    user_sim_model
        Defaults to ``deepseek-v4-flash``. The paper pins the user-simulator to
        ``gpt-4o`` (§3.2.3 line 109); this implementation standardizes on
        DeepSeek across all roles, so the default is DeepSeek and the gpt-4o
        pin is overridable per call (documented deviation). Like
        ``assistant_model``, on the framework this is metadata — inject a
        distinct ``user_sim_client`` to actually route the simulator's calls
        to a different endpoint/model.
    scenario_type
        ``"multi_step"`` (user participates once — §A.1 line 316) or
        ``"multi_turn"`` (user re-engages each iteration — §A.1 line 318).
    scenario_prompt
        The Figure 28 assistant scenario prompt (the assistant's system
        message). ``[UNRESOLVED — Appendix D.3 Figure 28]`` — Figure 28 is an
        image; the caller transcribes it.
    max_turns
        Outer alternation cap on assistant↔user round-trips; on exhaustion the
        loop terminates and the caller grades the partial state. Defaults to
        :data:`DEFAULT_MAX_TURNS`. ``[UNRESOLVED — Appendix D.3 Figure 28]`` —
        the paper states no value and relies solely on the ``finish
        conversation`` signal; pass ``None`` for that literal (unbounded)
        reading, at the cost of an unbounded paid loop when the simulator never
        emits the token.
    max_tool_rounds
        Inner tool-call cap per assistant turn. Guards against a model that
        never stops emitting tool calls. On exhaustion (the model still emits
        ``tool_calls`` after ``max_tool_rounds`` rounds) the dialogue stops and
        the result carries ``tool_rounds_exhausted=True``.
    user_sim_client
        Optional distinct client for the user-simulator's calls (defaults to
        ``client`` — one client for both peers, the historical behavior once
        both roles standardized on DeepSeek).

    Returns
    -------
    dict
        ``{"final_instance": dict, "actual_process": list,
        "tool_rounds_exhausted"?: bool}`` — ``final_instance`` is
        :meth:`Sandbox.instance.snapshot`
        (→ :func:`src.eval.agent.end_to_end_accuracy`, Alg-4);
        ``actual_process`` is :meth:`Sandbox.monitor.process`
        (→ :func:`src.eval.agent.process_accuracy`, Alg-3). The
        ``tool_rounds_exhausted`` key is present only when the inner tool-call
        cap halted the dialogue.
    """
    tool_defs = sandbox.tool_definitions()
    usim_system = render_user_simulator_prompt(question)
    usim_client = client if user_sim_client is None else user_sim_client

    # Honor an explicit zero/negative outer cap BEFORE any LLM call (A3): the
    # seed turn is itself a user-simulator call, so max_turns<=0 means "do
    # nothing" and returns the untouched sandbox (the seed previously ran
    # unconditionally, costing one LLM call and ignoring the cap).
    if max_turns is not None and max_turns <= 0:
        return _result(sandbox)

    # Seed turn (§2 / Alg-7 pseudocode step 3): the user-simulator speaks
    # first on the raw `question` (its system prompt is Figure 29 with the
    # question already embedded; the question is also passed as the user
    # message — system=Figure29(question), user=question).
    seed_resp = await chat_complete(
        usim_client,
        [
            {"role": "system", "content": usim_system},
            {"role": "user", "content": question},
        ],
        model=user_sim_model,
        temperature=_USER_SIM_TEMPERATURE,
    )
    seed_text = seed_resp.choices[0].message.content or ""
    if _emitted_finish_conversation(seed_text):
        return _result(sandbox)
    transcript: list[dict[str, Any]] = [
        {"role": "user", "content": seed_text}
    ]

    turns = 0
    # Multi-step: the user participates in only a single interaction
    # (§A.1 line 316) → the loop body runs once and the user is NOT re-invoked
    # afterwards. Multi-turn: the user re-engages each iteration (§A.1 line
    # 318). The loop below re-invokes the user-simulator only when
    # scenario_type == "multi_turn".
    while True:
        if max_turns is not None and turns >= max_turns:
            break
        turns += 1

        # (a) Assistant turn: INNER tool-call loop. Each call may emit
        #     tool_calls; execute them against the sandbox, feed the
        #     role:"tool" results back, and call again until the model emits a
        #     final text reply (no tool_calls) or max_tool_rounds elapses. The
        #     sandbox validates, checks preconditions, mutates the Instance
        #     (Alg-6 component b), and logs every call (component c).
        #
        # NOTE: this manual tool-call inner loop is kept VERBATIM from the
        # historical ``src/agent/loop.py``. The framework's generic
        # tool-segment runner re-solicits on a tool-call budget and therefore
        # has different semantics (it would consume a re-solicit round where
        # this loop keeps executing within one assistant turn); it is
        # deliberately NOT substituted.
        asst_msgs: list[dict[str, Any]] = [
            {"role": "system", "content": scenario_prompt},
            *transcript,
        ]
        message: Any = None
        for _ in range(max_tool_rounds):
            resp = await chat_complete(
                client, asst_msgs,
                model=assistant_model,
                tools=tool_defs,
                temperature=_ASSISTANT_TEMPERATURE,
            )
            message = resp.choices[0].message
            asst_msgs.append(_assistant_msg_to_dict(message))
            if not message.tool_calls:
                break  # final text reply — assistant turn done
            for tool_call in message.tool_calls:
                arguments = _parse_tool_arguments(tool_call.function.arguments)
                result = sandbox.invoke(tool_call.function.name, arguments)
                asst_msgs.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(result, ensure_ascii=False, default=str),
                })
        else:
            # Exhausted max_tool_rounds while the model STILL emitted tool_calls
            # (A2): stop the dialogue here and surface the sentinel rather than
            # threading an empty assistant text turn the user-simulator cannot
            # recover from (which previously spun to max_turns).
            return _result(sandbox, tool_rounds_exhausted=True)
        assistant_text = (message.content or "") if message is not None else ""
        transcript.append({"role": "assistant", "content": assistant_text})

        # Multi-step: stop after the assistant's single response — the user
        # does not re-engage (§A.1 line 316).
        if scenario_type != "multi_turn":
            break

        # (c) User turn: the user-simulator produces its next user message. The
        #     transcript is mirrored into the simulator's own frame first (its
        #     turns -> assistant, the agent's -> user) so it continues as the
        #     user its Figure 29 system prompt tells it to be.
        sim_msgs = [
            {"role": "system", "content": usim_system},
            *_mirror_roles(transcript),
        ]
        sim_resp = await chat_complete(
            usim_client, sim_msgs,
            model=user_sim_model,
            temperature=_USER_SIM_TEMPERATURE,
        )
        sim_text = sim_resp.choices[0].message.content or ""

        # (d) Termination check (Figure 29 guideline 5): if the user emitted
        #     `finish conversation`, the dialogue is done — do NOT thread this
        #     turn back into the assistant.
        if _emitted_finish_conversation(sim_text):
            break

        # (e) Thread the user turn and repeat from (a).
        transcript.append({"role": "user", "content": sim_text})

    return _result(sandbox)
