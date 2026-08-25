"""Alg-11 — WorldModelSimulator (the 6-step composite).

Realises ``plan.md §2`` Alg-11 and ``pipeline_reconstruction.md §3.2``
(lines 230–321). kimi-k2.md §3.1.1 (line 272) says the simulator is
*"functionally equivalent to a world model"* and *"maintains and updates
state … controlled stochasticity … successes, partial failures, and edge
cases."* The composite fuses three ancestors:

* **Primitive A — state model** (ACEBench §3.1.1 / §B.1): the
  ``(vars, instances, clock)`` triple + standardized I/O + dynamic
  attribute management + execution log.
* **Primitive B — outcome-conditioned response** (StableToolBench §3.1
  / Table 13): an LLM prompted with API doc + ≤5 cached few-shot pairs +
  API input → JSON ``{"error": "", "response": "..."}``.
* **Primitive C — controlled stochasticity** (ZeroSearch §3.3–§3.4
  Eq.1): the annealed outcome distribution (Alg-7), generalized from
  ZeroSearch's binary ``{useful, noisy}`` to K2's trichotomy.

The 6-step ``execute`` procedure is VERBATIM from the reconstruction doc
§3.2 (lines 292–319): precondition → cache → outcome → outcome-conditioned
response → state transition → cache+log+clock++. The temperature split
``T=0.1`` for success / ``T=0.7`` for failure-edge is the doc's verbatim
default (§3.2 line 311).

Ported from ``k2-agentic/src/k2_agentic/stage3/world_model.py`` onto the
``toolsynth`` schemas and the :class:`~toolsynth.environment.base.
BaseEnvironment` contract: the k2 signature ``execute(tool_call:
ToolCall, dataset_index=...) -> (Obs, State)`` is split into the
BaseEnvironment method :meth:`WorldModelSimulator.execute`
(``execute(tool_name, arguments) -> Obs``) plus the k2-shaped
:meth:`WorldModelSimulator.execute_call` for rollout-loop callers that
need the ``(obs, new_state)`` pair. The ``dataset_index`` stream the k2
rollout threaded in (``dataset_index_stream`` in ``stage3/rollout.py``)
moves to a constructor-injected ``dataset_index_stream: Iterator[int]``
(default ``None`` → the simulator uses ``state.clock``, exactly as k2
does when no stream is given).
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Iterator, Optional, Protocol, Sequence, runtime_checkable

from toolsynth.environment.base import BaseEnvironment
from toolsynth.environment.outcome_dist import (
    B as DEFAULT_B,
    M as DEFAULT_M,
    P_SUCC_E as DEFAULT_P_SUCC_E,
    P_SUCC_S as DEFAULT_P_SUCC_S,
    EDGE_TAG,
    PARTIAL_TAG,
    SUCCESS_TAG,
    outcome_dist,
    sample_outcome,
)
from toolsynth.llm.base import BaseLLMClient, ChatMessage
from toolsynth.schemas.observation import Obs
from toolsynth.schemas.predicates import eval_predicate, eval_value_expr
from toolsynth.schemas.state import State
from toolsynth.schemas.tool_spec import StateMutation, ToolSpec
from toolsynth.schemas.trajectory import Task, ToolCall

# StableToolBench §3.1 (ancestor paper.md line 86), verbatim: *"We keep
# the maximum number of examples at five."* The few-shot bound on the
# API-simulator prompt.
CACHE_FEW_SHOT_K: int = 5

# Temperature split (reconstruction §3.2 line 311, verbatim): *"more temp
# for failure/edge"*. Success-conditioned responses are near-deterministic
# (the canonical flow); failure/edge responses branch (recoverable errors
# need variety). Reconstruction-doc defaults.
TEMPERATURE_SUCCESS: float = 0.1
TEMPERATURE_FAILURE: float = 0.7

# The StableToolBench Table 13 API-simulator system prompt (verbatim
# contract): *"you are an API server"*. The OutcomeResponseEmitter binds
# the structured-output JSON ``{"error": "", "response": "..."}``.
API_SERVER_PROMPT: str = (
    "You are an API server. Given an API input, formulate a response that "
    "adheres to the API's functionality and the input provided. "
    'Return a JSON object {"error": "", "response": "Your_Response"}. '
    'The error field should remain empty, indicating no errors in '
    "processing. The response field should contain the content you "
    "formulate based on the API's functionality and the input provided."
)

# The StableToolBench Table 13 JSON contract the emitter is asked to
# produce. Used as the ``schema`` argument to
# :meth:`OutcomeResponseEmitter.generate`.
API_RESPONSE_SCHEMA: dict[str, Any] = {"error": "", "response": "..."}

# Outcome directives (reconstruction §3.2 line 501): instruct the LLM how
# to respond conditioned on the sampled outcome. Verbatim trichotomy from
# kimi-k2.md §3.1.1 line 272.
_OUTCOME_DIRECTIVES: dict[str, str] = {
    SUCCESS_TAG: (
        "Respond as if the call succeeded: return the canonical, "
        "well-formed response for this API and these arguments."
    ),
    PARTIAL_TAG: (
        "Respond as if the call partially failed: emit a RECOVERABLE "
        "error (e.g. insufficient funds, rate limit, validation warning) "
        "that the agent can diagnose and route around; keep the response "
        "shape consistent with the API definition."
    ),
    EDGE_TAG: (
        "Respond as if an edge case occurred: emit an unusual-but-plausible "
        "response (empty result, boundary value, deprecated-field warning) "
        "that is still consistent with the API definition."
    ),
}


@runtime_checkable
class OutcomeResponseEmitter(Protocol):
    """Alg-11 step 4 — the StableToolBench-style API simulator response.

    Realises ``pipeline_reconstruction.md §3.2`` lines 303–311: an LLM
    prompted with (API doc + ≤5 cached few-shot pairs + state summary +
    outcome directive) → JSON ``{"error": "", "response": "..."} ``
    (StableToolBench Table 13 verbatim contract). K2's generalisation adds
    the state conditioning and the outcome directive.

    Ported from ``k2-agentic/src/k2_agentic/llm_client.py`` (protocol
    body is docstring-only — the body *is* the contract).
    """

    def generate(
        self,
        *,
        system: str,
        context: Sequence[str],
        user: str,
        schema: dict[str, Any],
        temperature: float,
    ) -> Obs:
        """Return an :class:`Obs` parsed from the JSON-shaped response."""


class LLMOutcomeResponseEmitter:
    """Alg-11 step 4 — StableToolBench-style API simulator response.

    Ports the ``DeepSeekOutcomeEmitter`` binding from
    ``k2-agentic/src/k2_agentic/adapters/deepseek.py`` onto
    :class:`~toolsynth.llm.base.BaseLLMClient`: the same prompt
    construction (system + schema hint, context joined by ``---``-rules,
    user slot with API context + call args), the same failure fallback
    (``Obs(error="emitter_unavailable")``), but the JSON→``Obs`` parse is
    delegated to :meth:`BaseLLMClient.json_model` (which strips unknown
    keys and validates against the :class:`~toolsynth.schemas.observation.Obs`
    schema with self-correction retries).
    """

    def __init__(self, client: BaseLLMClient) -> None:
        self.client = client

    def generate(
        self,
        *,
        system: str,
        context: Sequence[str],
        user: str,
        schema: dict[str, Any],
        temperature: float,
    ) -> Obs:
        """Return an :class:`Obs` parsed from the JSON-shaped response."""
        sys = (
            f"{system}\nYou are an API server simulator. Given the API doc and "
            f"the call, return a realistic response payload as JSON matching: "
            f"{json.dumps(schema)}"
        )
        ctx = "\n---\n".join(str(c) for c in context)
        user_msg = f"API context:\n{ctx}\n\nCall args:\n{user}\n\nReturn the JSON response."
        messages = [
            ChatMessage(role="system", content=sys),
            ChatMessage(role="user", content=user_msg),
        ]
        try:
            return self.client.json_model(messages, Obs, temperature=temperature)
        except Exception:
            return Obs(error="emitter_unavailable", response="")


class WorldModelSimulator(BaseEnvironment):
    """The 6-step composite tool-call executor (Alg-11).

    Construction injects the tool repository (``name → ToolSpec``), an
    optional pre-warmed cache, the :class:`OutcomeResponseEmitter`, and
    the ZeroSearch schedule length ``m``. Per-task state is initialised
    by :meth:`init_state` (alias :meth:`initialize`, the
    BaseEnvironment contract); each :meth:`execute` call advances the
    world model one step (``s_{t+1}, o_t = f(s_t, a_t)`` with controlled
    noise).
    """

    def __init__(
        self,
        repo: dict[str, ToolSpec],
        response_emitter: OutcomeResponseEmitter,
        *,
        cache: Optional[dict[tuple[str, str, str], Obs]] = None,
        m: int = DEFAULT_M,
        p_succ_s: float = DEFAULT_P_SUCC_S,
        p_succ_e: float = DEFAULT_P_SUCC_E,
        b: float = DEFAULT_B,
        dataset_index_stream: Optional[Iterator[int]] = None,
    ) -> None:
        """Construct the simulator.

        Args:
            repo: ``ToolSpec.name → ToolSpec`` map. Built by the pipeline
                from the Alg-6 repository output.
            response_emitter: the StableToolBench-style API simulator
                response LLM (Alg-11 step 4).
            cache: optional pre-warmed cache; a fresh dict is constructed
                when ``None``. Keyed by ``(tool_name, args_hash,
                state_signature)`` (StableToolBench §3.1 cache→simulator
                chain, made stateful per reconstruction §3.2 line 297).
            m: ZeroSearch schedule length (Alg-7 default ``200``).
            p_succ_s: success-prob start (Alg-7 default ``0.7``).
            p_succ_e: success-prob end (Alg-7 default ``0.4``).
            b: exponential base (Alg-7 default ``4``).
            dataset_index_stream: optional iterator yielding the global
                dataset index per executed step (the k2 rollout's
                ``dataset_index_stream``, reconstruction §3.4 line 357).
                When ``None`` the simulator uses ``state.clock`` (per-
                trajectory schedule; plan §2 line 335), exactly as k2
                does when no stream is given.
        """
        self.repo: dict[str, ToolSpec] = dict(repo)
        self.cache: dict[tuple[str, str, str], Obs] = dict(cache) if cache else {}
        self.state: Optional[State] = None
        self.log: list[dict[str, Any]] = []  # ACEBench §B.1 execution log
        self.response_emitter = response_emitter
        self.m = m
        self.p_succ_s = p_succ_s
        self.p_succ_e = p_succ_e
        self.b = b
        self.dataset_index_stream = dataset_index_stream

    def init_state(self, task: Task) -> State:
        """Initialise ``self.state`` from ``task`` (Alg-11 ``init_state``).

        Reconstruction §3.2 line 289: ``State(vars=task.init_vars,
        instances=task.init_instances, clock=0)``. Returns the new state
        and resets the per-task execution log.
        """
        self.state = State(
            vars=dict(task.init_vars),
            instances={
                iid: dict(attrs) for iid, attrs in task.init_instances.items()
            },
            clock=0,
        )
        self.log = []
        return self.state

    def initialize(self, task: Any = None) -> State:
        """BaseEnvironment contract — alias of :meth:`init_state`.

        Prepares per-task state from a
        :class:`~toolsynth.schemas.trajectory.Task` and returns the
        initial :class:`~toolsynth.schemas.state.State`.
        """
        if task is None:
            raise ValueError(
                "WorldModelSimulator.initialize requires a Task "
                "(init_vars/init_instances seed the state)."
            )
        return self.init_state(task)

    def execute(self, tool_name: str, arguments: dict[str, Any]) -> Obs:
        """BaseEnvironment contract — execute one tool call; return the Obs.

        Delegates to the k2-shaped :meth:`execute_call` with the
        ``dataset_index`` pulled from the constructor-injected
        ``dataset_index_stream`` (when given; else ``None`` so step 3
        falls back to ``state.clock``). The ``(obs, new_state)`` pair of
        the k2 signature collapses to the observation — the state is
        readable via ``self.state``.
        """
        dataset_index = (
            next(self.dataset_index_stream)
            if self.dataset_index_stream is not None
            else None
        )
        call = ToolCall(
            id=f"call_{self.state.clock if self.state is not None else 0}",
            tool=tool_name,
            args=dict(arguments),
        )
        obs, _state = self.execute_call(call, dataset_index=dataset_index)
        return obs

    def execute_call(
        self,
        call: ToolCall,
        dataset_index: Optional[int] = None,
    ) -> tuple[Obs, State]:
        """Execute ``call`` and return ``(obs, new_state)`` (Alg-11).

        The k2-signature entry point, kept verbatim for the rollout loop
        (Alg-12) which threads ``ToolCall`` objects and reads the
        post-transition state back.

        The 6-step composite VERBATIM from ``pipeline_reconstruction.md
        §3.2`` (lines 292–319):

        1. **Precondition** (ACEBench §B.1) — evaluate each
           ``spec.preconditions`` predicate over ``(state, call.args)``.
           On failure, return ``Obs(error="precondition_failed")`` with
           NO state transition and NO cache write.
        2. **Cache lookup** (StableToolBench §3.1) — keyed by
           ``(tool_name, args_hash, state_signature)``. On hit, return
           the cached :class:`Obs` but still advance ``clock`` (the call
           consumed a turn).
        3. **Controlled outcome** (ZeroSearch Eq.1, 3-way) — sample one
           outcome tag from :func:`outcome_dist` at index
           ``dataset_index`` (or ``state.clock`` when not given).
        4. **Outcome-conditioned response** (StableToolBench Table 13 +
           state + outcome) — :meth:`OutcomeResponseEmitter.generate`
           with the API-server system prompt, the spec's description +
           interface + ≤5 few-shot + state summary + outcome directive;
           temperature ``0.1`` for success, ``0.7`` for failure/edge.
        5. **State transition** (ACEBench §B.1 dynamic attribute
           management) — :func:`apply_effect` executes the spec's
           declarative ``effect`` over ``(state, args, obs, outcome)``.
        6. **Cache write-back + log append + clock++** (ACEBench §B.1
           execution log + StableToolBench §3.1 cache write-back).
        """
        if self.state is None:
            raise RuntimeError(
                "WorldModelSimulator.execute called before init_state"
            )
        if call.tool not in self.repo:
            # Unknown tool — surface as a precondition-style failure with
            # no transition. The rule layer (Alg-13) would have rejected
            # this trajectory; the simulator keeps the rollout going by
            # returning an error Obs the teacher can react to.
            return (
                Obs(error="unknown_tool", response=f"tool {call.tool!r} not in repo"),
                self.state,
            )
        spec = self.repo[call.tool]

        # (1) PRECONDITION — ACEBench §B.1 standardized interface + preconditions.
        for precondition in spec.preconditions:
            if not eval_predicate(precondition, self.state, call.args):
                # No transition, no cache write (plan §2 line 502).
                return Obs(error="precondition_failed"), self.state

        # (2) CACHE lookup — StableToolBench §3.1 (state-signature in key,
        # since stateful; reconstruction §3.2 line 297).
        key = (call.tool, hash_args(call.args), signature(self.state))
        if key in self.cache:
            cached = self.cache[key]
            # Cache hit still consumes a turn (plan §2 line 502).
            self.state.clock += 1
            return cached, self.state

        # (3) CONTROLLED OUTCOME — ZeroSearch Eq.1, 3-way (Alg-7).
        i = dataset_index if dataset_index is not None else self.state.clock
        dist = outcome_dist(
            i,
            m=self.m,
            p_succ_s=self.p_succ_s,
            p_succ_e=self.p_succ_e,
            b=self.b,
        )
        outcome = sample_outcome(dist)

        # (4) OUTCOME-CONDITIONED RESPONSE — StableToolBench Table 13 +
        # state + outcome (reconstruction §3.2 lines 303–311).
        temperature = (
            TEMPERATURE_SUCCESS if outcome == SUCCESS_TAG else TEMPERATURE_FAILURE
        )
        # Per-tool failure_mode override: when a failure_mode's trigger
        # matches, its response_template refines the directive (Alg-1;
        # plan §2 line 500). The outcome tag must agree.
        directive = outcome_directive(outcome, spec, self.state, call.args)
        obs = self.response_emitter.generate(
            system=API_SERVER_PROMPT,
            context=[
                spec.description,
                _interface_str(spec),
                few_shot(self.cache, call.tool, k=CACHE_FEW_SHOT_K),
                summarize(self.state),
                directive,
            ],
            user=_serialize_args(call.args),
            schema=dict(API_RESPONSE_SCHEMA),
            temperature=temperature,
        )
        # Stamp the outcome on the Obs (Alg-7 tag consumed by Alg-13 and
        # the rollout log).
        obs.outcome = outcome

        # (5) STATE TRANSITION — ACEBench §B.1 dynamic attribute management.
        self.state = apply_effect(
            spec.effect, self.state, call.args, obs, outcome
        )

        # (6) CACHE write-back + LOG append + clock++ (reconstruction §3.2
        # lines 315–317).
        self.cache[key] = obs
        self.log.append(
            {
                "call": call,
                "obs": obs,
                "outcome": outcome,
                "state": self.state.copy(deep=True),
            }
        )
        self.state.clock += 1
        return obs, self.state

    def tool_definitions(self) -> list[dict[str, Any]]:
        """BaseEnvironment contract — the repo's OpenAI tool schemas.

        Projects each :class:`ToolSpec` via
        :meth:`~toolsynth.schemas.tool_spec.ToolSpec.to_openai_schema`
        (the operational-semantics fields stay executor-internal), the
        same projection the k2 rollout's ``_tool_schemas_for`` built from
        ``env.repo``.
        """
        return [spec.to_openai_schema() for spec in self.repo.values()]

    def render_observation(self, result: Any) -> str:
        """Render an :class:`Obs` as the ``tool``-message content.

        Same rendering as the k2 rollout's ``_obs_to_tool_message``
        (``stage3/rollout.py``): the bare ``response`` on success, else
        ``"error=<err>: <response>"``.
        """
        obs: Obs = result
        return obs.response if obs.error == "" else f"error={obs.error}: {obs.response}"


# --- helpers (named in the §3.2 pseudocode) ---------------------------------


def apply_effect(
    effect: Sequence[StateMutation],
    state: State,
    args: dict[str, Any],
    obs: Obs,
    outcome: str,
) -> State:
    """Apply the declarative transition ``δ`` to ``state`` (Alg-11 step 5).

    For each :class:`StateMutation` in ``effect``:

    * evaluate ``condition`` (if present) over ``(state, args, obs,
      outcome)`` — the plan §2 line 500 namespace; skip when it does not
      hold. The condition is evaluated via :func:`eval_value_expr` cast to
      ``bool`` (NOT :func:`eval_predicate`): ``eval_predicate`` exposes
      only ``(state, args)`` (it is designed for preconditions and
      checkpoint gates — predicates.py docstring), but ``StateMutation.
      condition`` legitimately branches on the just-sampled ``outcome``
      (plan §2 line 500: *"evaluate condition … against (state, args,
      obs, outcome)"* — e.g. ``condition="outcome == 'success'"`` gates
      the canonical balance decrement).
    * execute the mutation (``set`` / ``increment`` / ``append`` /
      ``delete``) by evaluating ``value_expr`` in the sandboxed
      ``(state, args, obs, outcome)`` namespace via :func:`eval_value_expr`.

    This is the declarative transition ``δ`` (reconstruction §3.2 line
    321). The mutation targets either ``state.vars[target_var]`` or
    ``state.instances[target_var]`` depending on the dotted-shape of the
    target name (``"instance_id.attr"`` → instances; otherwise vars).
    """
    new_vars = dict(state.vars)
    new_instances = {iid: dict(attrs) for iid, attrs in state.instances.items()}
    for mutation in effect:
        if mutation.condition is not None:
            # StateMutation.condition sees (state, args, obs, outcome) per
            # plan §2 line 500 — use the value-expr evaluator (full
            # namespace) and cast to bool. ``eval_predicate`` would leave
            # ``outcome`` as None and silently mis-fire outcome-branching
            # conditions.
            holds = bool(
                eval_value_expr(
                    mutation.condition, state, args, obs=obs, outcome=outcome
                )
            )
            if not holds:
                continue
        value = eval_value_expr(mutation.value_expr, state, args, obs=obs, outcome=outcome)
        _apply_one_mutation(mutation, new_vars, new_instances, value)
    return State(vars=new_vars, instances=new_instances, clock=state.clock)


def _apply_one_mutation(
    mutation: StateMutation,
    new_vars: dict[str, Any],
    new_instances: dict[str, dict[str, Any]],
    value: Any,
) -> None:
    """Apply one :class:`StateMutation` to the in-progress state dicts."""
    target = mutation.target_var
    kind = mutation.kind
    # ``instance.attr`` → state.instances; plain name → state.vars.
    if "." in target:
        iid, attr = target.split(".", 1)
        instance = new_instances.setdefault(iid, {})
        if kind == "set":
            instance[attr] = value
        elif kind == "increment":
            instance[attr] = instance.get(attr, 0) + value
        elif kind == "append":
            seq = instance.get(attr, [])
            if not isinstance(seq, list):
                seq = []
            seq.append(value)
            instance[attr] = seq
        elif kind == "delete":
            instance.pop(attr, None)
        else:
            raise ValueError(f"apply_effect: unknown mutation kind {kind!r}")
        return
    if kind == "set":
        new_vars[target] = value
    elif kind == "increment":
        new_vars[target] = new_vars.get(target, 0) + value
    elif kind == "append":
        seq = new_vars.get(target, [])
        if not isinstance(seq, list):
            seq = []
        seq.append(value)
        new_vars[target] = seq
    elif kind == "delete":
        new_vars.pop(target, None)
    else:
        raise ValueError(f"apply_effect: unknown mutation kind {kind!r}")


def few_shot(
    cache: dict[tuple[str, str, str], Obs],
    tool_name: str,
    *,
    k: int = CACHE_FEW_SHOT_K,
) -> str:
    """Return the ≤5 cached ``(input, response)`` few-shot pairs (Alg-11 step 4).

    StableToolBench §3.1 (ancestor paper.md line 86), verbatim: *"We keep
    the maximum number of examples at five."* The cache is keyed by
    ``(tool, args_hash, state_signature)``; we project to the
    ``tool_name`` axis, take the most recent ``k`` entries, and render
    them as ``input → response`` pairs for the API-simulator prompt.
    """
    pairs: list[tuple[str, str]] = []
    for (cached_tool, args_hash, _state_sig), obs in cache.items():
        if cached_tool != tool_name:
            continue
        pairs.append((args_hash, obs.response))
        if len(pairs) >= k:
            break
    if not pairs:
        return "(no cached examples yet)"
    rendered = "\n".join(
        f"input_hash={ah} -> response={resp!r}" for ah, resp in pairs
    )
    return f"Few-shot cached responses (≤{k}):\n{rendered}"


def summarize(state: State) -> str:
    """Return a compact summary of ``state`` for the API-simulator prompt.

    The K2-added state conditioning (reconstruction §3.2 line 308). The
    summary lets the outcome-conditioned response LLM ground its response
    in the current world state (e.g. so a ``debit`` call sees the current
    balance). Format: a compact JSON dump of ``vars`` and ``instances``
    (clock included so the LLM can see the turn index).
    """
    return (
        "Current world state: "
        + json.dumps(
            {"vars": state.vars, "instances": state.instances, "clock": state.clock},
            default=str,
            sort_keys=True,
        )
    )


def outcome_directive(
    outcome: str,
    spec: ToolSpec,
    state: State,
    args: dict[str, Any],
) -> str:
    """Return the outcome-conditioned directive for the response LLM.

    Plan §2 line 501: *"respond as if {outcome}"*. For ``partial_failure``
    / ``edge_case``, if the spec carries a :class:`FailureMode` whose
    ``outcome_tag`` matches AND whose ``trigger_predicate`` holds over
    ``(state, args)``, the mode's ``response_template`` refines the
    directive (Alg-1 per-tool failure spec seeds the stochasticity).
    """
    base = _OUTCOME_DIRECTIVES.get(outcome, "")
    if outcome == SUCCESS_TAG:
        return base
    for fm in spec.failure_modes:
        if fm.outcome_tag != outcome:
            continue
        if eval_predicate(fm.trigger_predicate, state, args):
            return base + "\n" + fm.response_template
    return base


# --- keying helpers ---------------------------------------------------------


def hash_args(args: dict[str, Any]) -> str:
    """Return a stable hash of ``args`` for the cache key.

    Deterministic JSON canonicalisation (``sort_keys=True``) so identical
    argument dicts hash identically across runs (plan §2 line 502:
    *"hash_args is stable across runs"*).
    """
    canonical = json.dumps(args, default=str, sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def signature(state: State) -> str:
    """Return a stable signature of ``state`` for the cache key.

    Includes a hash of ``vars`` + ``instances`` + ``clock`` so identical
    args at DIFFERENT states are distinct cache keys (the stateful
    generalisation the doc highlights in §3.2 line 297).
    """
    payload = {
        "vars": state.vars,
        "instances": state.instances,
        "clock": state.clock,
    }
    canonical = json.dumps(payload, default=str, sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _interface_str(spec: ToolSpec) -> str:
    """Render the spec's interface as a compact JSON string for the prompt."""
    return (
        "Interface: "
        + json.dumps(
            {
                "parameters": {
                    pname: {
                        "type": pspec.type,
                        **({"description": pspec.description} if pspec.description else {}),
                        **({"enum": pspec.enum} if pspec.enum is not None else {}),
                        **({"pattern": pspec.pattern} if pspec.pattern is not None else {}),
                    }
                    for pname, pspec in spec.interface.parameters.items()
                },
                "required": spec.interface.required,
                "returns": spec.interface.returns,
            },
            default=str,
            sort_keys=True,
        )
    )


def _serialize_args(args: dict[str, Any]) -> str:
    """Render the call's args as the ``user`` slot of the emitter prompt."""
    return json.dumps(args, default=str, sort_keys=True)


__all__ = [
    "CACHE_FEW_SHOT_K",
    "TEMPERATURE_SUCCESS",
    "TEMPERATURE_FAILURE",
    "API_SERVER_PROMPT",
    "API_RESPONSE_SCHEMA",
    "OutcomeResponseEmitter",
    "LLMOutcomeResponseEmitter",
    "WorldModelSimulator",
    "apply_effect",
    "few_shot",
    "summarize",
    "outcome_directive",
    "hash_args",
    "signature",
]
