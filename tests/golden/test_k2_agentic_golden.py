"""Golden equivalence: new K2AgenticPipeline vs the legacy k2-agentic driver.

Both sides run in-process against the SAME scripted client (a
``FakeLLMClient``-like duck type satisfying BOTH the historical
``k2_agentic.llm_client.LLMClient.chat`` protocol and the core
``BaseLLMClient`` surface the new adapters use):

* the OLD side runs the historical ``kimi_k2_agentic_synthesis`` driver
  with the OLD DeepSeek adapters, the historical smoke monkey-patches
  replicated verbatim (``TARGETS_REAL=0``, the TF-IDF embedding patch,
  the predicate safety net, the ``rejection_sample`` rollout-logging
  wrapper — ``runner/run.py::_apply_smoke_overrides``), and a fake
  StudentModel;
* the NEW side runs ``K2AgenticPipeline`` with the same script through
  the config switches (``smoke_targets_real=0``, ``embed_backend=
  "tfidf"``, rollouts logging native via ``ctx.append``).

Tiny run: ``targets=3, n_agents=1, n_tasks_per_agent=1, n_traj_per_task=2
(accept + reject), max_turns=2``. The serialized trajectory records (the
historical ``runner/run.py::_traj_to_record`` shape) must match EXACTLY.

Determinism note (what is and is not masked): the records carry only
deterministic fields — ``task`` (a scripted instruction), ``domain``
(""), ``difficulty`` (a scripted rubric label), ``n_messages`` (the
turn-budget structure), ``final_state`` (an unconditional ``set`` effect
over a scripted argument) and ``messages`` (role + content). The
remaining run-level randomness (unseeded ``random.Random`` in the
Stage-1/2 samplers, ``numpy.random`` outcome tags behind
``sample_outcome``, t-SNE's unseeded gradient noise) is invisible in the
records by construction: outcome tags never enter ``Obs.response`` (the
emitter reply is scripted), the specs' effects are unconditional, and
the scripted system prompt / teacher tool choice adapt to the sampled
agent tool subset on BOTH sides identically. NO masking is applied.

After the legacy directory is retired, ``test_golden_fixture`` keeps
guarding the new implementation's behavior via the committed fixtures
(the corpus records + the rollouts stream + the stage trace).
"""

from __future__ import annotations

import json
import signal
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

import pytest

from toolsynth.llm.base import BaseLLMClient, ChatCompletion, ChatMessage

REPO = Path(__file__).resolve().parents[2]
LEGACY_SRC = REPO / "k2-agentic" / "src"
FIXTURE_CORPUS = Path(__file__).parent / "k2_agentic_corpus.json"
FIXTURE_ROLLOUTS = Path(__file__).parent / "k2_agentic_rollouts.json"

#: The two API docs (the historical ``src/sample_seed.json`` texts).
API_DOCS = [
    "WeatherAPI — a weather service. Exposes: get_current_weather(city, units) returning temperature/humidity/conditions; get_forecast(city, days) returning a daily forecast list; list_alerts(region) returning active weather alerts.",
    "FinanceAPI — a personal-finance service. Exposes: convert_currency(amount, from_currency, to_currency); get_account_balance(account_id); transfer_funds(from_id, to_id, amount); list_transactions(account_id, limit).",
]

#: Distinct synthetic specs (all share the unconditional ``set balance``
#: effect so the final state is invariant to WHICH tool the teacher calls;
#: names/descriptions differ so the Stage-1 loop produces distinct specs).
_SPEC_POOL = [
    {
        "name": "weather_read_balance_primary",
        "description": "Read the current balance value for the primary account.",
        "interface": {
            "parameters": {"amount": {"type": "integer", "description": "amount value"}},
            "required": ["amount"],
            "returns": {"type": "object", "properties": {}},
        },
        "preconditions": [],
        "effect": [{"kind": "set", "target_var": "balance", "value_expr": "args['amount']"}],
        "failure_modes": [],
    },
    {
        "name": "weather_read_balance_secondary",
        "description": "Read and convert the secondary account balance into euro units.",
        "interface": {
            "parameters": {"amount": {"type": "integer", "description": "amount value"}},
            "required": ["amount"],
            "returns": {"type": "object", "properties": {}},
        },
        "preconditions": [],
        "effect": [{"kind": "set", "target_var": "balance", "value_expr": "args['amount']"}],
        "failure_modes": [],
    },
    {
        "name": "weather_read_balance_archive",
        "description": "Fetch the historical balance snapshot for the archived account.",
        "interface": {
            "parameters": {"amount": {"type": "integer", "description": "amount value"}},
            "required": ["amount"],
            "returns": {"type": "object", "properties": {}},
        },
        "preconditions": [],
        "effect": [{"kind": "set", "target_var": "balance", "value_expr": "args['amount']"}],
        "failure_modes": [],
    },
    {
        "name": "weather_read_balance_legacy",
        "description": "Recompute the running balance aggregate for the legacy ledger.",
        "interface": {
            "parameters": {"amount": {"type": "integer", "description": "amount value"}},
            "required": ["amount"],
            "returns": {"type": "object", "properties": {}},
        },
        "preconditions": [],
        "effect": [{"kind": "set", "target_var": "balance", "value_expr": "args['amount']"}],
        "failure_modes": [],
    },
    {
        "name": "weather_read_balance_mobile",
        "description": "Preview the projected balance trend for the mobile wallet.",
        "interface": {
            "parameters": {"amount": {"type": "integer", "description": "amount value"}},
            "required": ["amount"],
            "returns": {"type": "object", "properties": {}},
        },
        "preconditions": [],
        "effect": [{"kind": "set", "target_var": "balance", "value_expr": "args['amount']"}],
        "failure_modes": [],
    },
]


class FakeStudent:
    """A deterministic StudentModel: every sample scores inside the band."""

    def loss(self, prompt: str, response: str) -> Optional[float]:
        return 2.0  # inside [loss_lower=1.0, loss_upper=3.0] → no rewrite loop


class ScriptedK2Client(BaseLLMClient):
    """One scripted client driving BOTH the legacy and the new pipeline.

    Satisfies the historical ``LLMClient.chat`` protocol (positional
    ``messages`` + the keyword slots the old ``DeepSeekBase`` passes) and
    the core ``BaseLLMClient`` (whose ``text``/``json_object``/
    ``json_model`` the new adapters ride — those helpers call back into
    this ``chat``). Matching keys on the LAST message's content and, for
    the teacher decisions, the ``tools`` parameter (only the rollout
    passes tool schemas), so both sides' identical prompts get identical
    replies.
    """

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self._synth_calls = 0
        self._rollout_idx = -1

    # --- matching table ---------------------------------------------------

    def chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        tools: Optional[Sequence[dict[str, Any]]] = None,
        tool_choice: Optional[str] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        stop: Optional[Sequence[str]] = None,
        frequency_penalty: Optional[float] = None,
        presence_penalty: Optional[float] = None,
        response_format: Optional[dict[str, Any]] = None,
        max_tokens: Optional[int] = None,
        extra_body: Optional[dict[str, Any]] = None,
    ) -> ChatCompletion:
        last = messages[-1] if messages else None
        content = last.content if last is not None else ""
        self.calls.append({"last_role": last.role if last else "", "content": content,
                           "tools": bool(tools)})
        reply = self._reply(last, content, tools)
        if isinstance(reply, ChatCompletion):
            return reply
        return ChatCompletion(content=str(reply))

    def _reply(self, last: Optional[ChatMessage], content: str,
               tools: Optional[Sequence[dict[str, Any]]]) -> Any:
        # --- teacher decisions: the ONLY calls carrying tool schemas ---
        if tools and last is not None and last.role == "user":
            self._rollout_idx += 1
            amount = 100 if self._rollout_idx == 0 else 200  # rollout 2 fails EA
            name = ""
            first = tools[0]
            if isinstance(first, dict) and isinstance(first.get("function"), dict):
                name = str(first["function"].get("name", ""))
            return ChatCompletion(
                content="",
                tool_calls=[{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": name,
                                 "arguments": json.dumps({"amount": amount})},
                }],
            )
        if tools and last is not None and last.role == "tool":
            return "Done. The balance is now recorded."

        # --- static, content-keyed replies ---
        if 'Return JSON {"domain"' in content:
            return '{"domain": "weather_services", "functionalities": ["get_current_conditions"]}'
        if 'Return JSON {"children"' in content:
            return '{"children": []}'
        if "Return the JSON for one NEW tool." in content:
            spec = _SPEC_POOL[self._synth_calls % len(_SPEC_POOL)]
            self._synth_calls += 1
            return json.dumps(spec)
        if "Current spec (JSON):" in content and "return the mutated JSON." in content:
            # echo the input spec verbatim (a no-op mutation)
            payload = content.split("Current spec (JSON):\n", 1)[1].split("\n\nApply", 1)[0]
            return payload
        if "Write the system prompt" in content:
            return "You are a careful assistant. Use the available tools to complete the user's task."
        if "Generate 3 distinct instructions." in content:
            return '{"instructions": ["Check the balance and report the result."]}'
        if "Generate 1 distinct instructions." in content:
            return '{"instructions": ["The balance is one hundred after the update."]}'
        if "Return the rubric JSON." in content:
            avail = content.split("Available tools: ", 1)[1].split("\n", 1)[0]
            first_tool = avail.split(",")[0].strip()
            return json.dumps({
                "success_criteria": [
                    {"instance_id": None, "attribute": "balance", "expected_value": 100}
                ],
                "expected_tool_use": [
                    {"tool_name": first_tool, "arg_match": {"amount": 100}, "order": 1}
                ],
                "checkpoints": [],
                "difficulty": "simple",
            })
        if "Write your opening message" in content:
            return "Please check the balance and report the result."
        if "Write your next message, or 'finish conversation'" in content:
            return "finish conversation"
        if "API context:" in content:
            return '{"error": "", "response": "ok: processed"}'
        if "You are a strict judge" in content or "Consider:" in content:
            return '{"pass": true}'
        raise LookupError(f"ScriptedK2Client: no scripted reply for {content[:160]!r}")


# --------------------------------------------------------------------------- #
# The historical smoke overrides (runner/run.py::_apply_smoke_overrides,      #
# replicated verbatim for the OLD side only).                                 #
# --------------------------------------------------------------------------- #

_OLD_ROLLOUTS: list[tuple[bool, Any]] = []


def _apply_old_smoke_overrides() -> None:
    """Lower the real-MCP floor + wrap rejection_sample to log rollouts.

    Verbatim replication of the historical ``_apply_smoke_overrides``
    (TARGETS_REAL=0, the TF-IDF embedding patch, the predicate safety
    net, the rejection_sample logging wrapper) — applied to the OLD side
    only; the NEW side uses the config switches.
    """
    sys.modules["k2_agentic.stage1.ingest_real_mcp"].TARGETS_REAL = 0

    assem = sys.modules["k2_agentic.stage1.assemble_repository"]

    def _tfidf_embed_specs(specs: Any, *, model_name: Any = None) -> Any:
        import numpy as np
        from sklearn.feature_extraction.text import TfidfVectorizer

        texts = [f"{s.name} {s.description}" for s in specs]
        if not texts:
            return np.zeros((0, 1), dtype=np.float64)
        mat = (
            TfidfVectorizer(token_pattern=r"(?u)\b\w+\b")
            .fit_transform(texts)
            .toarray()
            .astype(np.float64)
        )
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        return mat / norms  # L2-normalised -> cosine_similarity is a dot product

    assem._embed_specs = _tfidf_embed_specs

    import k2_agentic.schemas.predicates as _pred  # noqa: WPS433
    import k2_agentic.stage3.world_model as _wm  # noqa: WPS433

    _orig_value_expr = _pred.eval_value_expr
    _orig_predicate = _pred.eval_predicate

    def _safe_value_expr(expr, state, args, obs=None, outcome=None):
        try:
            return _orig_value_expr(expr, state, args, obs=obs, outcome=outcome)
        except Exception:
            return None

    def _safe_predicate(expr, state, args):
        try:
            return _orig_predicate(expr, state, args)
        except Exception:
            return False

    _pred.eval_value_expr = _safe_value_expr
    _pred.eval_predicate = _safe_predicate
    # world_model imported these names directly into its own namespace.
    _wm.eval_value_expr = _safe_value_expr
    _wm.eval_predicate = _safe_predicate

    import k2_agentic.pipeline as pipe_mod

    _orig = pipe_mod.rejection_sample

    def _logging(traj, judge, *args, **kwargs):
        verdict = _orig(traj, judge, *args, **kwargs)
        _OLD_ROLLOUTS.append((verdict, traj))
        return verdict

    pipe_mod.rejection_sample = _logging


# --------------------------------------------------------------------------- #
# Run helpers                                                                  #
# --------------------------------------------------------------------------- #


@pytest.fixture(autouse=True)
def _fail_loudly_on_hang():
    """Convert an infinite synthesis loop into a clear timeout failure."""
    def _handler(signum, frame):
        raise TimeoutError("golden run exceeded 240s (synthesis loop not converging)")

    old = signal.signal(signal.SIGALRM, _handler)
    signal.alarm(240)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def _traj_to_record(traj: Any) -> dict[str, Any]:
    """The historical runner record shape (``runner/run.py::_traj_to_record``)."""
    return {
        "task": traj.task.instruction,
        "domain": traj.task.domain,
        "difficulty": traj.task.rubric.difficulty,
        "n_messages": len(traj.messages),
        "final_state": traj.final_state.vars,
        "messages": [{"role": m.role, "content": m.content} for m in traj.messages],
    }


def _run_old():
    """Run the LEGACY driver in-process; return (corpus records, verdicts)."""
    sys.path.insert(0, str(LEGACY_SRC))
    try:
        from k2_agentic.adapters import build_deepseek_adapters as old_build
        from k2_agentic.pipeline import PipelineDeps as OldPipelineDeps
        from k2_agentic.pipeline import kimi_k2_agentic_synthesis
        from k2_agentic.runner.fixtures import FakeK8sSandbox as OldFakeK8s

        client = ScriptedK2Client()
        adapters = old_build(client, teacher_temperature=0.7)
        deps = OldPipelineDeps(
            github_repos=[],
            api_related_docs=API_DOCS,
            student_model=FakeStudent(),
            k8s_sandbox=OldFakeK8s(),
            loss_lower=1.0,
            loss_upper=3.0,
            coverage_balance_ratio=0.5,
            tau_process_accuracy=0.5,
            n_traj_per_task=2,
            max_turns=2,
            max_tool_steps=3,
            n_tasks_per_agent=1,
            m=200,
            n_agents=1,
            targets=3,
            **adapters,
        )
        _apply_old_smoke_overrides()
        corpus = kimi_k2_agentic_synthesis(deps)
        return [_traj_to_record(t) for t in corpus], [v for v, _t in _OLD_ROLLOUTS]
    finally:
        sys.path.remove(str(LEGACY_SRC))


def _run_new(tmp_path: Path):
    """Run the NEW pipeline with the config switches; return the RunResult."""
    from toolsynth.core.config import LLMSettings
    from toolsynth.environment.world_model import LLMOutcomeResponseEmitter
    from toolsynth.methods.k2_agentic import K2AgenticConfig, K2AgenticPipeline, PipelineDeps
    from toolsynth.methods.k2_agentic.adapters.deepseek import build_deepseek_adapters
    from toolsynth.methods.k2_agentic.fixtures import FakeK8sSandbox

    config = K2AgenticConfig(
        targets=3,
        n_agents=1,
        n_tasks_per_agent=1,
        n_traj_per_task=2,
        max_turns=2,
        max_tool_steps=3,
        m=200,
        tau_process_accuracy=0.5,
        loss_lower=1.0,
        loss_upper=3.0,
        coverage_balance_ratio=0.5,
        qwen_student_path="(injected)",  # the student is injected below
        smoke_targets_real=0,   # the historical TARGETS_REAL=0 monkey-patch
        embed_backend="tfidf",  # the historical TF-IDF embedding patch
        output_dir=tmp_path / "runs" / "k2-agentic",
        llm=LLMSettings(api_key="test"),
    )
    client = ScriptedK2Client()
    adapters = build_deepseek_adapters(client, teacher_temperature=0.7)
    deps = PipelineDeps(
        github_repos=[],
        api_related_docs=API_DOCS,
        student_model=FakeStudent(),
        response_emitter=LLMOutcomeResponseEmitter(client),
        k8s_sandbox=FakeK8sSandbox(),
        loss_lower=1.0,
        loss_upper=3.0,
        coverage_balance_ratio=0.5,
        tau_process_accuracy=0.5,
        n_traj_per_task=2,
        max_turns=2,
        max_tool_steps=3,
        n_tasks_per_agent=1,
        m=200,
        n_agents=1,
        targets=3,
        smoke_targets_real=0,
        embed_backend="tfidf",
        **adapters,
    )
    return K2AgenticPipeline(config, deps=deps).run()


# --------------------------------------------------------------------------- #
# Tests                                                                        #
# --------------------------------------------------------------------------- #


def _new_run_artifacts(result) -> tuple[list[dict], list[bool], list[str]]:
    corpus_path = next(p for p in result.artifacts if p.name == "corpus.jsonl")
    records = [json.loads(line) for line in corpus_path.read_text().splitlines() if line]
    rollouts = [json.loads(line) for line in
                (result.run_dir / "debug" / "rollouts.jsonl").read_text().splitlines() if line]
    verdicts = [bool(r["accepted"]) for r in rollouts]
    trace = [json.loads(line)["stage"] for line in
             (result.run_dir / "debug" / "stages.jsonl").read_text().splitlines() if line]
    return records, verdicts, trace


EXPECTED_TRACE = [
    "stage1.ingest_real_mcp",
    "stage1.build_context_tree",
    "stage1.synthesize_tools",
    "stage1.assemble_repository",
    "stage2.generate_agents",
    "stage2.generate_tasks",
    "stage3.generate_trajectory",
    "stage4.rejection_sample",
]


@pytest.mark.skipif(not LEGACY_SRC.exists(), reason="legacy k2-agentic src removed (post-migration)")
def test_golden_old_vs_new(tmp_path):
    """Old driver (historical monkey-patches) vs new pipeline (config switches).

    Level (a) full old-vs-new: same script, same accepted/rejected pattern,
    semantically equal trajectory records (no masking — see the module
    docstring's determinism note).
    """
    _OLD_ROLLOUTS.clear()
    old_records, old_verdicts = _run_old()
    result = _run_new(tmp_path)
    new_records, new_verdicts, trace = _new_run_artifacts(result)

    assert old_verdicts == [True, False], "old side: rollout 1 accepted, rollout 2 rejected"
    assert new_verdicts == [True, False], "new side: same accepted/rejected pattern"
    assert old_records == new_records, "serialized trajectory records must match exactly"
    # The rejected rollout must be the one whose final state missed the EA target.
    assert old_records and old_records[0]["final_state"] == {"balance": 100}
    assert old_records[0]["n_messages"] == 5  # sys, user, assistant(call), tool, assistant
    assert trace == EXPECTED_TRACE


def test_golden_fixture(tmp_path):
    """New-pipeline output equals the committed fixtures (survives legacy
    deletion): the corpus records, the rollouts stream (accepted flags) and
    the stage trace."""
    result = _run_new(tmp_path)
    new_records, new_verdicts, trace = _new_run_artifacts(result)

    assert new_records == json.loads(FIXTURE_CORPUS.read_text(encoding="utf-8"))
    assert new_verdicts == [True, False]
    assert trace == EXPECTED_TRACE
    rollouts = [json.loads(line) for line in
                (result.run_dir / "debug" / "rollouts.jsonl").read_text().splitlines() if line]
    masked = [{**r, "accepted": bool(r["accepted"])} for r in rollouts]
    assert masked == json.loads(FIXTURE_ROLLOUTS.read_text(encoding="utf-8"))
    # The corpus records are exactly the accepted subset of the rollouts stream.
    assert new_records == [{k: v for k, v in r.items() if k != "accepted"}
                           for r in masked if r["accepted"]]


def test_rule_bridge_accepts_and_rejects():
    """rule_bridge unit: core RuleLayer through the bridge on one accepted +
    one rule-violating trajectory (the dual-arity gap the bridge serves)."""
    from toolsynth.methods.k2_agentic.stages.rule_bridge import (
        rule_layer,
        trajectory_to_rule_sample,
        verify_trajectory,
    )
    from toolsynth.schemas.observation import Obs
    from toolsynth.schemas.rubric import ExpectedCall, Rubric, TargetState
    from toolsynth.schemas.state import State
    from toolsynth.schemas.tool_spec import Interface, ParamSpec, ToolSpec
    from toolsynth.schemas.trajectory import Message, Task, ToolCall, Trajectory

    spec = ToolSpec(
        name="get_balance",
        description="Read the current balance value for the primary account.",
        interface=Interface(
            parameters={"amount": ParamSpec(type="integer")},
            required=["amount"],
        ),
    )
    task = Task(
        instruction="Check the balance and report the result.",
        rubric=Rubric(
            success_criteria=[TargetState(attribute="balance", expected_value=100)],
            expected_tool_use=[ExpectedCall(tool_name="get_balance",
                                            arg_match={"amount": 100}, order=1)],
            difficulty="simple",
        ),
        level=2.0,
    )

    def _traj(messages: list[Message]) -> Trajectory:
        return Trajectory(messages=messages, final_state=State(vars={"balance": 100}), task=task)

    accepted = _traj([
        Message(role="system", content="You are a careful assistant."),
        Message(role="user", content="Please check the balance."),
        Message(role="assistant", content="",
                tool_calls=[ToolCall(id="call_1", tool="get_balance", args={"amount": 100})]),
        Message(role="tool", content="ok: processed", tool_call_id="call_1",
                tool_obs=Obs(response="ok: processed")),
        Message(role="assistant", content="Done. The balance is now recorded."),
    ])
    # Single-shot (Alg-5) arity: a bare spec passes the spec-level aspects.
    assert rule_layer(spec) is True
    # Trajectory (Alg-13) arity: the full core R1-R4 cascade over the bridge.
    verdict = verify_trajectory(accepted, {"get_balance": spec})
    assert verdict.passed, verdict.failures
    assert rule_layer(accepted, {"get_balance": spec}) is True
    sample = trajectory_to_rule_sample(accepted, {"get_balance": spec})
    assert sample.tools == [spec]
    assert sample.messages[2]["tool_calls"][0]["function"]["name"] == "get_balance"
    assert sample.messages[3]["tool_call_id"] == "call_1"

    # Rule-violating: the dialog ends on the assistant tool-call turn (no
    # tool response, no summary) → R4.4 fires (unmatched tool_call_id) and
    # R3/R4 completeness/role checks fail.
    violating = _traj([
        Message(role="system", content="You are a careful assistant."),
        Message(role="user", content="Please check the balance."),
        Message(role="assistant", content="",
                tool_calls=[ToolCall(id="call_1", tool="get_balance", args={"amount": 100})]),
    ])
    verdict_v = verify_trajectory(violating, {"get_balance": spec})
    assert not verdict_v.passed
    assert verdict_v.failures
    assert rule_layer(violating, {"get_balance": spec}) is False


def test_registered():
    from toolsynth.core.registry import get_method_cls, list_methods

    assert "k2-agentic" in list_methods()
    assert get_method_cls("k2-agentic").name == "k2-agentic"
