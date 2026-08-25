"""WorldModelSimulator tests — the 6-step composite (Alg-11) driven by FakeLLMClient.

k2-agentic itself has no test files, so these are constructed from the module
docstring's 6-step description (precondition → cache → outcome →
outcome-conditioned response → state transition → cache+log+clock++):

* step 1 — a failing precondition returns ``Obs(error="precondition_failed")``
  with NO transition and NO LLM call;
* step 2 — a cache hit returns the cached Obs, still consumes a turn, and
  never reaches the LLM;
* step 3 — the ZeroSearch Eq.1 annealed outcome distribution tags each call
  (success / partial_failure / edge_case);
* step 4 — the outcome-conditioned response (temperature 0.1 success /
  0.7 failure-edge) and the per-tool failure-mode directive refinement;
* step 5 — the declarative ``effect`` transition (outcome-branching
  condition);
* step 6 — cache write-back + log append + clock++.
"""

from __future__ import annotations

import numpy as np
import pytest

from toolsynth.environment.world_model import (
    API_RESPONSE_SCHEMA,
    API_SERVER_PROMPT,
    CACHE_FEW_SHOT_K,
    TEMPERATURE_FAILURE,
    TEMPERATURE_SUCCESS,
    LLMOutcomeResponseEmitter,
    WorldModelSimulator,
    hash_args,
    signature,
)
from toolsynth.environment.outcome_dist import (
    B,
    EDGE_TAG,
    M,
    PARTIAL_TAG,
    P_SUCC_E,
    P_SUCC_S,
    SUCCESS_TAG,
    outcome_dist,
    sample_outcome,
)
from toolsynth.llm.fake import FakeLLMClient
from toolsynth.schemas.observation import OUTCOME_TAGS, Obs
from toolsynth.schemas.rubric import ExpectedCall, Rubric, TargetState
from toolsynth.schemas.state import State
from toolsynth.schemas.tool_spec import (
    FailureMode,
    Interface,
    ParamSpec,
    StateMutation,
    ToolSpec,
)
from toolsynth.schemas.trajectory import Task, ToolCall


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
def _debit_tool() -> ToolSpec:
    """A debit tool exercising precondition / effect / failure-mode slots."""
    return ToolSpec(
        name="debit",
        description="Debit the account balance.",
        interface=Interface(
            parameters={
                "account": ParamSpec(type="string", description="Account id"),
                "amount": ParamSpec(type="number"),
            },
            required=["account", "amount"],
        ),
        preconditions=["state.vars['balance'] >= args['amount']"],
        effect=[
            StateMutation(
                kind="set",
                target_var="balance",
                value_expr="state.vars['balance'] - args['amount']",
                condition="outcome == 'success'",
            ),
        ],
        failure_modes=[
            FailureMode(
                outcome_tag="partial_failure",
                trigger_predicate="args['amount'] > 0",
                response_template="Emit an insufficient-funds recoverable error.",
            ),
        ],
    )


def _task(init_balance: float = 1000.0) -> Task:
    return Task(
        instruction="Debit the account.",
        rubric=Rubric(
            success_criteria=[
                TargetState(attribute="balance", expected_value=init_balance)
            ],
            expected_tool_use=[
                ExpectedCall(tool_name="debit", arg_match={"amount": 100}, order=1)
            ],
            difficulty="simple",
        ),
        level=1.0,
        init_vars={"balance": init_balance},
        init_instances={"order_1": {"status": "open"}},
    )


def _sim(fake: FakeLLMClient, *, p_succ_s: float, p_succ_e: float,
         m: int = 200, b: float = B, cache=None, stream=None) -> WorldModelSimulator:
    return WorldModelSimulator(
        {"debit": _debit_tool()},
        LLMOutcomeResponseEmitter(fake),
        cache=cache,
        m=m,
        p_succ_s=p_succ_s,
        p_succ_e=p_succ_e,
        b=b,
        dataset_index_stream=stream,
    )


DEBIT_ARGS = {"account": "acc-1", "amount": 100}
# FakeLLMClient matches a substring of the LAST message content; the emitter
# user prompt ends with "Call args:\n<json of args>".
DEBIT_MATCH = '"amount": 100'
DEBIT_RESPONSE = '{"error": "", "response": "Balance is now 900."}'


# ---------------------------------------------------------------------------
# Step 4-6 — successful call: response emitted, transition applied, logged
# ---------------------------------------------------------------------------
def test_execute_success_applies_state_transition() -> None:
    fake = FakeLLMClient([
        {"match": DEBIT_MATCH, "content": DEBIT_RESPONSE},
    ])
    sim = _sim(fake, p_succ_s=1.0, p_succ_e=1.0)  # success certain
    state = sim.initialize(_task())
    assert state.vars == {"balance": 1000.0}
    assert state.instances == {"order_1": {"status": "open"}}
    assert state.clock == 0
    assert sim.log == []

    obs = sim.execute("debit", dict(DEBIT_ARGS))

    # Step 4 — the LLM-emitted outcome-conditioned response.
    assert isinstance(obs, Obs)
    assert obs.error == ""
    assert obs.response == "Balance is now 900."
    assert obs.outcome == SUCCESS_TAG
    assert fake.calls, "the response emitter must have been called"
    assert fake.calls[-1]["temperature"] == TEMPERATURE_SUCCESS
    # The API-server system prompt is forwarded (StableToolBench Table 13).
    assert "You are an API server" in fake.calls[-1]["messages"][0]["content"]

    # Step 5 — the declarative transition applied (condition: success).
    assert sim.state.vars["balance"] == 900.0
    assert sim.state.instances == {"order_1": {"status": "open"}}

    # Step 6 — cache write-back + log append + clock++.
    assert sim.state.clock == 1
    assert len(sim.cache) == 1
    assert len(sim.log) == 1
    entry = sim.log[0]
    assert entry["obs"] is obs
    assert entry["outcome"] == SUCCESS_TAG
    assert entry["call"].tool == "debit"
    assert entry["state"].vars["balance"] == 900.0

    # render_observation — same rendering as k2 rollout _obs_to_tool_message.
    assert sim.render_observation(obs) == "Balance is now 900."
    assert obs in [sim.cache[k] for k in sim.cache]


def test_execute_before_init_state_raises() -> None:
    sim = _sim(FakeLLMClient([]), p_succ_s=1.0, p_succ_e=1.0)
    with pytest.raises(RuntimeError, match="before init_state"):
        sim.execute("debit", dict(DEBIT_ARGS))


def test_execute_unknown_tool_no_transition() -> None:
    fake = FakeLLMClient([])  # any LLM call would raise LookupError (loud fail)
    sim = _sim(fake, p_succ_s=1.0, p_succ_e=1.0)
    sim.initialize(_task())
    obs = sim.execute("no_such_tool", {"x": 1})
    assert obs.error == "unknown_tool"
    assert "no_such_tool" in obs.response
    assert sim.state.clock == 0
    assert sim.state.vars["balance"] == 1000.0
    assert sim.cache == {}
    assert sim.log == []
    assert fake.calls == []
    assert sim.render_observation(obs).startswith("error=unknown_tool:")


# ---------------------------------------------------------------------------
# Step 1 — failing precondition
# ---------------------------------------------------------------------------
def test_execute_precondition_failure_no_transition() -> None:
    fake = FakeLLMClient([])  # no script: an LLM call would raise LookupError
    sim = _sim(fake, p_succ_s=1.0, p_succ_e=1.0)
    sim.initialize(_task())

    obs = sim.execute("debit", {"account": "acc-1", "amount": 2000})

    assert obs.error == "precondition_failed"
    assert obs.response == ""
    # NO state transition, NO cache write, NO log entry, NO turn consumed.
    assert sim.state.vars["balance"] == 1000.0
    assert sim.state.clock == 0
    assert sim.cache == {}
    assert sim.log == []
    assert fake.calls == []
    # k2 rollout rendering: error prefixed onto the (empty) response.
    assert sim.render_observation(obs) == "error=precondition_failed: "


# ---------------------------------------------------------------------------
# Step 2 — cache hit (pre-warmed cache, the StableToolBench cache chain)
# ---------------------------------------------------------------------------
def test_execute_cached_repeat_returns_cached_obs() -> None:
    fake = FakeLLMClient([])  # a cache hit must never reach the LLM
    task = _task()
    probe = _sim(fake, p_succ_s=1.0, p_succ_e=1.0)
    state = probe.initialize(task)
    key = ("debit", hash_args(DEBIT_ARGS), signature(state))
    assert hash_args(DEBIT_ARGS) == hash_args(dict(DEBIT_ARGS))  # stable
    assert signature(State(vars={"balance": 1000.0}, clock=0)) == signature(
        State(vars={"balance": 1000.0}, clock=0)
    )

    cached_obs = Obs(error="", response="cached response")
    sim = _sim(fake, p_succ_s=1.0, p_succ_e=1.0, cache={key: cached_obs})
    sim.initialize(task)

    obs = sim.execute("debit", dict(DEBIT_ARGS))

    assert obs is cached_obs
    assert obs.response == "cached response"
    # A cache hit still consumes a turn (clock++), writes nothing new.
    assert sim.state.clock == 1
    assert sim.log == []
    assert fake.calls == []
    assert sim.render_observation(obs) == "cached response"


# ---------------------------------------------------------------------------
# Step 3 — outcome distribution (ZeroSearch Eq.1 annealing) + tagging
# ---------------------------------------------------------------------------
def test_outcome_dist_eq1_values() -> None:
    # i=0 — the start of the schedule equals p_succ_s; the non-success mass
    # splits 0.6 partial / 0.4 edge (reconstruction §3.2 line 269).
    dist0 = outcome_dist(0)
    assert dist0[SUCCESS_TAG] == pytest.approx(P_SUCC_S)
    assert dist0[PARTIAL_TAG] == pytest.approx(0.6 * (1.0 - P_SUCC_S))
    assert dist0[EDGE_TAG] == pytest.approx(0.4 * (1.0 - P_SUCC_S))
    assert sum(dist0.values()) == pytest.approx(1.0)

    # i=m-1 — approaches p_succ_e (b=4: 4**0.995 ~ 3.966, so ~0.4034).
    dist_end = outcome_dist(M - 1)
    assert dist_end[SUCCESS_TAG] == pytest.approx(P_SUCC_E, abs=0.01)
    assert sum(dist_end.values()) == pytest.approx(1.0)
    # The failure mass grows monotonically along the schedule.
    assert dist_end[PARTIAL_TAG] > dist0[PARTIAL_TAG]
    assert dist_end[EDGE_TAG] > dist0[EDGE_TAG]

    # b == 1 degenerate guard — linear interpolation.
    lin = outcome_dist(5, m=10, p_succ_s=1.0, p_succ_e=0.0, b=1.0)
    assert lin[SUCCESS_TAG] == pytest.approx(0.5)
    assert lin[PARTIAL_TAG] == pytest.approx(0.3)
    assert lin[EDGE_TAG] == pytest.approx(0.2)


def test_sample_outcome_seeded_deterministic() -> None:
    dist = outcome_dist(0)
    # Determinism: two same-seeded generators produce the same draw sequence.
    draws_a = [sample_outcome(dist, rng=np.random.default_rng(0)) for _ in range(50)]
    draws_b = [sample_outcome(dist, rng=np.random.default_rng(0)) for _ in range(50)]
    assert draws_a == draws_b
    # Every draw is one of K2's verbatim trichotomy tags.
    assert set(draws_a) <= OUTCOME_TAGS
    # Fixed-seed empirical frequencies match the Eq.1 distribution.
    rng = np.random.default_rng(42)
    draws = [sample_outcome(dist, rng=rng) for _ in range(2000)]
    assert abs(draws.count(SUCCESS_TAG) / 2000 - 0.7) < 0.03
    assert abs(draws.count(PARTIAL_TAG) / 2000 - 0.18) < 0.03
    assert abs(draws.count(EDGE_TAG) / 2000 - 0.12) < 0.03


def test_sample_outcome_sanitizes_llm_malformed_distributions() -> None:
    # A WorldModelSimulator step-5 dist comes straight from the LLM and may
    # be negative / non-finite / unnormalized; sampling must never raise and
    # must stay a valid tag (clip+renormalize, uniform on all-degenerate).
    bad = {
        SUCCESS_TAG: 0.5,
        PARTIAL_TAG: -0.2,   # negative mass
        EDGE_TAG: 0.9,       # unnormalized total 1.4
    }
    draws = [sample_outcome(bad, rng=np.random.default_rng(7)) for _ in range(200)]
    assert set(draws) <= OUTCOME_TAGS
    # Negative tag never wins; renormalized 0.5/1.4 ≈ 0.357 vs 0.9/1.4 ≈ 0.643.
    assert draws.count(PARTIAL_TAG) == 0

    nonfinite = {SUCCESS_TAG: float("nan"), PARTIAL_TAG: float("inf"), EDGE_TAG: 1.0}
    draws = [sample_outcome(nonfinite, rng=np.random.default_rng(7)) for _ in range(10)]
    assert set(draws) <= OUTCOME_TAGS

    degenerate = {SUCCESS_TAG: 0.0, PARTIAL_TAG: -1.0, EDGE_TAG: float("nan")}
    rng = np.random.default_rng(7)
    draws = [sample_outcome(degenerate, rng=rng) for _ in range(30)]
    # Uniform fallback over the tags.
    assert set(draws) == OUTCOME_TAGS

    # Well-formed distributions are unchanged by the sanitize path.
    good = outcome_dist(10)
    a = [sample_outcome(good, rng=np.random.default_rng(3)) for _ in range(50)]
    b = [sample_outcome(good, rng=np.random.default_rng(3)) for _ in range(50)]
    assert a == b


def test_outcome_tagging_success_forced() -> None:
    fake = FakeLLMClient([
        {"match": DEBIT_MATCH, "content": DEBIT_RESPONSE},
    ])
    sim = _sim(fake, p_succ_s=1.0, p_succ_e=1.0)
    sim.initialize(_task())
    obs = sim.execute("debit", dict(DEBIT_ARGS))
    assert obs.outcome == SUCCESS_TAG
    assert sim.log[0]["outcome"] == SUCCESS_TAG


def test_outcome_tagging_non_success_failure_edge() -> None:
    # p_succ pinned to 0 → the draw is partial_failure (0.6) or edge_case
    # (0.4); both carry the failure temperature and skip the success-only
    # effect mutation.
    fake = FakeLLMClient([
        {"match": None, "content": '{"error": "rate_limited", "response": "retry later"}'},
    ])
    sim = _sim(fake, p_succ_s=0.0, p_succ_e=0.0)
    sim.initialize(_task())
    obs = sim.execute("debit", dict(DEBIT_ARGS))

    assert obs.outcome in {PARTIAL_TAG, EDGE_TAG}
    assert obs.error == "rate_limited"
    # Failure/edge temperature split (reconstruction §3.2 line 311).
    assert fake.calls[-1]["temperature"] == TEMPERATURE_FAILURE
    # The outcome-branching condition ("outcome == 'success'") is False →
    # the balance is NOT decremented.
    assert sim.state.vars["balance"] == 1000.0
    # The failure directive reached the prompt; on partial_failure the
    # per-tool failure-mode response_template refines it (trigger holds:
    # args['amount'] > 0).
    prompt = fake.calls[-1]["last_message"]
    if obs.outcome == PARTIAL_TAG:
        assert "Respond as if the call partially failed" in prompt
        assert "Emit an insufficient-funds recoverable error." in prompt
    else:
        assert "Respond as if an edge case occurred" in prompt
    assert sim.log[0]["outcome"] == obs.outcome


def test_dataset_index_stream_overrides_clock() -> None:
    # m=1, b=1 (linear), p_succ 1.0 → 0.0: index 0 = certain success,
    # index 1 = certain non-success. The injected stream must override the
    # state.clock default.
    task = _task()

    by_clock = _sim(
        FakeLLMClient([{"match": DEBIT_MATCH, "content": DEBIT_RESPONSE}]),
        p_succ_s=1.0, p_succ_e=0.0, m=1, b=1.0,
    )
    by_clock.initialize(task)  # clock = 0 → success certain
    assert by_clock.execute("debit", dict(DEBIT_ARGS)).outcome == SUCCESS_TAG

    by_stream = _sim(
        FakeLLMClient([{"match": None, "content": DEBIT_RESPONSE}]),
        p_succ_s=1.0, p_succ_e=0.0, m=1, b=1.0, stream=iter([1]),
    )
    by_stream.initialize(task)  # stream index 1 → p_succ = 0.0
    assert by_stream.execute("debit", dict(DEBIT_ARGS)).outcome in {PARTIAL_TAG, EDGE_TAG}


# ---------------------------------------------------------------------------
# k2-signature entry point + emitter binding
# ---------------------------------------------------------------------------
def test_execute_call_k2_signature_returns_obs_and_state() -> None:
    fake = FakeLLMClient([
        {"match": DEBIT_MATCH, "content": DEBIT_RESPONSE},
    ])
    sim = _sim(fake, p_succ_s=1.0, p_succ_e=1.0)
    sim.initialize(_task())
    call = ToolCall(id="call_1", tool="debit", args=dict(DEBIT_ARGS))
    obs, state = sim.execute_call(call)
    assert obs.outcome == SUCCESS_TAG
    assert state is sim.state
    assert state.vars["balance"] == 900.0
    # The logged call keeps the caller's ToolCall verbatim.
    assert sim.log[0]["call"] is call


def test_llm_outcome_response_emitter_binding() -> None:
    fake = FakeLLMClient([
        {"match": "API context", "content": '{"error": "", "response": "ok", "junk": 1}'},
    ])
    emitter = LLMOutcomeResponseEmitter(fake)
    obs = emitter.generate(
        system=API_SERVER_PROMPT,
        context=["doc", "Interface: {}", "(no cached examples yet)"],
        user='{"amount": 1}',
        schema=dict(API_RESPONSE_SCHEMA),
        temperature=TEMPERATURE_SUCCESS,
    )
    # json_model path: unknown keys stripped, Obs schema validated.
    assert isinstance(obs, Obs)
    assert obs.error == ""
    assert obs.response == "ok"
    # The DeepSeek prompt construction: schema hint in the system prompt,
    # context joined, call args in the user slot.
    system_sent = fake.calls[-1]["messages"][0]["content"]
    user_sent = fake.calls[-1]["messages"][-1]["content"]
    assert system_sent.startswith(API_SERVER_PROMPT)
    assert '"error"' in system_sent and '"response"' in system_sent
    assert "API context:\ndoc" in user_sent
    assert 'Call args:\n{"amount": 1}' in user_sent


def test_llm_outcome_response_emitter_unavailable_fallback() -> None:
    fake = FakeLLMClient([])  # no script → chat raises → emitter fallback
    emitter = LLMOutcomeResponseEmitter(fake)
    obs = emitter.generate(
        system=API_SERVER_PROMPT,
        context=["doc"],
        user="{}",
        schema=dict(API_RESPONSE_SCHEMA),
        temperature=TEMPERATURE_FAILURE,
    )
    assert obs.error == "emitter_unavailable"
    assert obs.response == ""


# ---------------------------------------------------------------------------
# BaseEnvironment surface
# ---------------------------------------------------------------------------
def test_world_model_environment_surface() -> None:
    fake = FakeLLMClient([
        {"match": DEBIT_MATCH, "content": DEBIT_RESPONSE},
    ])
    sim = _sim(fake, p_succ_s=1.0, p_succ_e=1.0)
    sim.initialize(_task())
    # tool_definitions: the repo projected to OpenAI tool schemas.
    defs = sim.tool_definitions()
    assert [d["function"]["name"] for d in defs] == ["debit"]
    assert defs[0]["type"] == "function"
    assert defs[0]["function"]["parameters"]["required"] == ["account", "amount"]
    # as_tool_executor bridges into the tool loop (execute + render).
    rendered = sim.as_tool_executor()("debit", dict(DEBIT_ARGS))
    assert rendered == "Balance is now 900."


def test_constants_verbatim() -> None:
    # Reconstruction-doc verbatim constants (kept from the k2 port).
    assert CACHE_FEW_SHOT_K == 5
    assert TEMPERATURE_SUCCESS == 0.1
    assert TEMPERATURE_FAILURE == 0.7
    assert API_RESPONSE_SCHEMA == {"error": "", "response": "..."}
    assert (B, M, P_SUCC_S, P_SUCC_E) == (4.0, 200, 0.7, 0.4)
