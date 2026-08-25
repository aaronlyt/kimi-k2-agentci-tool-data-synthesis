"""Golden equivalence: the toolsynth ToolACE port vs the legacy implementation.

Three parity surfaces, all offline (scripted clients; the LOCAL evaluator is
a deterministic fake on both sides):

1. **Rule-layer parity on real data** -- the 3 real verified samples from
   ``docs/tss_verify.jsonl`` + the 3 candidates + constructed failing samples
   run through the LEGACY ``toolace.dlv.rule_verifier.RuleVerifier`` and the
   NEW bridge over the canonical core ``RuleLayer``; ``passed`` and the SET of
   fired rule ids must be identical.
2. **Pipeline old-vs-new** (cached API pool, fake LLM, fake evaluator): the
   legacy ``ToolACEPipeline`` with a duck-typed ``LLMClient`` fake vs the new
   ``ToolACEPipeline`` with a ``FakeLLMClient``; the emitted ``DialogSample``
   JSONL records must be semantically equal (``==``).
3. **TSS old-vs-new** with scripted speciation/expansion/bootstrap prompts.

After the legacy directory is deleted, this file keeps guarding the new
implementation's behavior (the fixtures under ``docs/`` stay).
"""

from __future__ import annotations

import json
import random
import sys
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[2]
LEGACY_SRC = REPO / "ToolACE" / "src"
METHOD_DIR = REPO / "toolsynth" / "methods" / "toolace"
DOCS = METHOD_DIR / "docs"
DATA = METHOD_DIR / "data"


@pytest.fixture()
def legacy_toolace():
    """Import the legacy package in-process (self_instruct-golden pattern)."""
    if not LEGACY_SRC.exists():
        pytest.skip("legacy ToolACE directory removed (post-migration)")
    sys.path.insert(0, str(LEGACY_SRC))
    try:
        import toolace  # noqa: F401
        import toolace.config as legacy_config
        import toolace.dlv.rule_verifier as legacy_rule_verifier
        import toolace.pipeline as legacy_pipeline
        import toolace.schemas as legacy_schemas
        import toolace.tss.synthesis as legacy_synthesis

        yield SimpleNamespace(
            config=legacy_config,
            rule_verifier=legacy_rule_verifier,
            pipeline=legacy_pipeline,
            schemas=legacy_schemas,
            synthesis=legacy_synthesis,
        )
    finally:
        sys.path.remove(str(LEGACY_SRC))
        for name in [m for m in sys.modules if m == "toolace" or m.startswith("toolace.")]:
            sys.modules.pop(name, None)


# ---------------------------------------------------------------------------
# Fakes -- legacy-``LLMClient`` duck type + deterministic Eq.1 evaluator
# ---------------------------------------------------------------------------


class FakeLegacyClient:
    """Duck-typed legacy ``LLMClient``: pops one canned string per
    ``generate`` CALL and returns it repeated ``n`` times (so an
    ``N_CONSISTENCY_VOTES``-way vote is unanimous from a single pop)."""

    def __init__(self, scripts):
        self._scripts = deque(scripts)
        self.calls = 0

    def generate(self, prompt, *, temperature=None, max_tokens=None, n=1,
                 logprobs=False, top_logprobs=None, response_format=None, **kw):
        self.calls += 1
        text = self._scripts.popleft()
        return [SimpleNamespace(text=text, sampled_logprobs=None)
                for _ in range(max(1, n))]


class FakeTok:
    """Deterministic tokenizer: one token per character (ids of zeros)."""

    def __call__(self, text, return_tensors=None):
        return SimpleNamespace(input_ids=[0] * max(1, len(text)))

    def apply_chat_template(self, messages, tokenize=False,
                            add_generation_prompt=True, enable_thinking=False):
        return "X"


class FakeTorchModel:
    """Deterministic causal LM: single-vocab zero logits -> log-prob 0.0 for
    every response token (so legacy ``compute_complexity_loss`` returns exactly
    ``-0.0`` for every pair)."""

    def eval(self):
        return self

    def parameters(self):
        import torch

        return iter([torch.zeros(1)])

    def __call__(self, input_ids=None, **kw):
        import torch

        return SimpleNamespace(logits=torch.zeros(1, input_ids.shape[1], 1))


class FakeScorer:
    """New-side counterpart of FakeTorchModel: ``loss`` 0.0 for non-empty
    responses; the fake tokenizer supplies the token-weighted ``n_y``."""

    def __init__(self):
        self._tok = FakeTok()
        self._lm = FakeTorchModel()

    def loss(self, prompt, response):
        return 0.0 if response else None


def _fired(verdict) -> set:
    return {rv.rule for rv in verdict.rule_verdicts if not rv.passed}


# ---------------------------------------------------------------------------
# 1. Rule-layer parity on real data (+ constructed failing samples)
# ---------------------------------------------------------------------------


def _load_samples(path: Path):
    samples = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            samples.append(json.loads(line))
    return samples


def test_rule_layer_parity_real_samples(legacy_toolace):
    """The 3 real verified samples + the 3 candidates: identical verdicts."""
    from toolsynth.methods.toolace.dlv.bridge import RuleVerifier
    from toolsynth.methods.toolace.schemas import DialogSample

    records = (
        _load_samples(DOCS / "tss_verify.jsonl")
        + _load_samples(DOCS / "tss_verify_candidates.jsonl")
    )
    assert len(records) == 6
    for record in records:
        old = legacy_toolace.rule_verifier.RuleVerifier().verify(
            legacy_toolace.schemas.DialogSample.from_json(record)
        )
        new = RuleVerifier().verify(DialogSample.from_json(record))
        assert old.passed == new.passed, record["dialog_type"]
        assert _fired(old) == _fired(new)


def test_rule_layer_parity_failing_samples(legacy_toolace):
    """Constructed samples that FAIL rules: both sides fire the same ids."""
    from toolsynth.methods.toolace.dlv.bridge import RuleVerifier
    from toolsynth.methods.toolace.schemas import DialogSample

    good_api = {
        "name": "get_weather",
        "description": "Get the current weather for a given location.",
        "parameters": {"type": "object", "properties": {
            "location": {"type": "string"}}},
        "required": ["location"],
        "returns": {"type": "object", "properties": {
            "temperature": {"type": "number"}}},
    }
    cases = [
        # (a) unknown API name in a call -> R2.1 + R4.2.tool_list_closure.
        {
            "api_pool_subset": [good_api],
            "system_prompt": "You are a tool-augmented assistant.",
            "dialog": [
                {"role": "user", "content": "What is the weather in Paris?"},
                {"role": "assistant", "content": "Calling tool(s): lookup_weather",
                 "tool_calls": [{"api_name": "lookup_weather",
                                 "arguments": {"location": "Paris"}}]},
                {"role": "tool", "content": "{}",
                 "tool_responses": [{"location": "Paris", "temperature": 12}]},
                {"role": "assistant", "content": "It is 12 degrees in Paris."},
            ],
            "dialog_type": "single",
            "guidance": None,
        },
        # (b) first turn is assistant -> R4.3.
        {
            "api_pool_subset": [good_api],
            "system_prompt": "You are a tool-augmented assistant.",
            "dialog": [
                {"role": "assistant", "content": "Hello, how can I help?"},
                {"role": "user", "content": "What is the weather in Paris?"},
            ],
            "dialog_type": "non_tool_use",
            "guidance": None,
        },
        # (c) call/response count mismatch -> R4.4 (2 calls, 1 response).
        {
            "api_pool_subset": [good_api],
            "system_prompt": "You are a tool-augmented assistant.",
            "dialog": [
                {"role": "user", "content": "Weather in Paris and Lyon?"},
                {"role": "assistant", "content": "Calling tool(s): get_weather",
                 "tool_calls": [
                     {"api_name": "get_weather", "arguments": {"location": "Paris"}},
                     {"api_name": "get_weather", "arguments": {"location": "Lyon"}},
                 ]},
                {"role": "tool", "content": "{}",
                 "tool_responses": [{"location": "Paris", "temperature": 12}]},
                {"role": "assistant", "content": "It is 12 degrees in Paris."},
            ],
            "dialog_type": "parallel",
            "guidance": None,
        },
        # (d) invalid control character in an assistant response -> R3.3.
        {
            "api_pool_subset": [good_api],
            "system_prompt": "You are a tool-augmented assistant.",
            "dialog": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "bad\x01control"},
            ],
            "dialog_type": "non_tool_use",
            "guidance": None,
        },
    ]
    for record in cases:
        old = legacy_toolace.rule_verifier.RuleVerifier().verify(
            legacy_toolace.schemas.DialogSample.from_json(record)
        )
        new = RuleVerifier().verify(DialogSample.from_json(record))
        assert old.passed is False and new.passed is False
        assert _fired(old) == _fired(new), _fired(old)


def test_bridge_message_mapping_documented_shape():
    """The Turn -> OpenAI-message mapping: ids minted in order, one tool
    message per response, empty-response tool turns emit nothing."""
    from toolsynth.methods.toolace.dlv.bridge import dialog_sample_to_rule_sample
    from toolsynth.methods.toolace.schemas import ApiDef, DialogSample, ToolCall, Turn

    api = ApiDef(name="a", description="d",
                 parameters={"type": "object", "properties": {}},
                 required=[], returns={"type": "object"})
    sample = DialogSample(
        api_pool_subset=[api],
        system_prompt="sys",
        dialog=[
            Turn("user", "hi"),
            Turn("assistant", "calling", tool_calls=[ToolCall("a", {"x": 1})]),
            Turn("tool", "out", tool_responses=[{"api_name": "a", "result": 1}]),
            Turn("assistant", "empty-tool", tool_calls=[ToolCall("a", {})]),
            Turn("tool", "no parse", tool_responses=[]),
            Turn("assistant", "done"),
        ],
        dialog_type="dependent",
    )
    rs = dialog_sample_to_rule_sample(sample)
    roles = [m["role"] for m in rs.messages]
    assert roles == ["user", "assistant", "tool", "assistant", "assistant"]
    call = rs.messages[1]["tool_calls"][0]
    assert call["id"] == "call_0"
    assert call["function"]["name"] == "a"
    assert json.loads(call["function"]["arguments"]) == {"x": 1}
    tool_msg = rs.messages[2]
    assert tool_msg["tool_call_id"] == "call_0"
    assert tool_msg["name"] == "a"
    assert [t.name for t in rs.tools] == ["a"]


# ---------------------------------------------------------------------------
# 2. Pipeline old-vs-new (cached pool, fake LLM, fake evaluator)
# ---------------------------------------------------------------------------

# With seed 0 the driver draws dialog_type="non_tool_use", k=3 APIs
# [get_weather, search_web, send_email] from the packaged sample_pool.json
# (verified once, then frozen into the script below).
_USER_TURNS = ["Please tell me about the weather in Paris today.",
               "Thanks! What about tomorrow?",
               "Great, one more thing: any travel tips for June?",
               "Perfect, that is all I needed."]
_ASSISTANT_ACTION = json.dumps({
    "intent": "answer the user directly",
    "tool_plan": "none",
    "action": {"type": "no_tool_answer",
               "answer": "Here is a direct answer based on general knowledge."},
})
_ASSISTANT_TURN_TEXT = "Here is a direct answer based on general knowledge."
_CONSISTENCY_VERDICT = json.dumps({"consistent": True, "reason": "task completed"})


def _new_side_script() -> list:
    """Sequential FakeLLMClient script: 4 generation rounds (the fake
    evaluator's loss 0.0 is below the fallback range [0.40, 0.85], so the G4
    loop regenerates to the MAX_COMPLICATION_ROUNDS budget and then KEEPS the
    last sample) x 16 calls + the single DLV expert call."""
    block: list = []
    for i in range(4):  # one block per generation round
        block.append(_USER_TURNS[0])            # user.initiate
        block.extend([_ASSISTANT_ACTION] * 3)   # decide #1 (3 votes)
        block.append(_USER_TURNS[1])            # user.continue_
        block.extend([_ASSISTANT_ACTION] * 3)   # decide #2
        block.append(_USER_TURNS[2])            # user.continue_
        block.extend([_ASSISTANT_ACTION] * 3)   # decide #3
        block.append(_USER_TURNS[3])            # user.continue_
        block.extend([_ASSISTANT_ACTION] * 3)   # decide #4 (turn budget hit)
    return block + [_CONSISTENCY_VERDICT]


def _legacy_side_script() -> list:
    """Legacy pops: one per generate() CALL (votes come back as n copies)."""
    block: list = []
    for _ in range(4):
        block.extend([
            _USER_TURNS[0], _ASSISTANT_ACTION,
            _USER_TURNS[1], _ASSISTANT_ACTION,
            _USER_TURNS[2], _ASSISTANT_ACTION,
            _USER_TURNS[3], _ASSISTANT_ACTION,
        ])
    return block + [_CONSISTENCY_VERDICT]


def _run_new(tmp_path):
    from toolsynth.core.config import LLMSettings
    from toolsynth.llm.fake import FakeLLMClient
    from toolsynth.methods.toolace.config import ToolACEConfig
    from toolsynth.methods.toolace.pipeline import ToolACEPipeline

    out = tmp_path / "new_dataset.jsonl"
    config = ToolACEConfig(
        api_pool_path=DATA / "sample_pool.json",
        n_dialogs=1,
        out=out,
        seed=0,
        llm=LLMSettings(api_key="test"),
    )
    pipeline = ToolACEPipeline(
        config,
        llm_client=FakeLLMClient(
            [{"match": None, "content": s} for s in _new_side_script()],
            sequential=True,
        ),
        nll_scorer=FakeScorer(),
    )
    result = pipeline.run()
    records = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    return records, result, out


def _run_old(legacy_toolace, tmp_path):
    out = tmp_path / "old_dataset.jsonl"
    cfg = legacy_toolace.config.PipelineConfig(
        model="fake-model",
        base_url="https://example.invalid",
        api_key="test",
        supports_n=False,  # the fake ignores n semantics anyway
        evaluator_model="fake-evaluator",
        api_pool_path=str(DATA / "sample_pool.json"),
        out_path=str(out),
    )
    old = legacy_toolace.pipeline.ToolACEPipeline(cfg)
    fake = FakeLegacyClient(_legacy_side_script())
    old.gen_llm = fake
    for agent in (old.user_agent, old.assistant_agent, old.tool_agent):
        agent.llm = fake
    for expert in (old.model_verifier.hallucination_expert,
                   old.model_verifier.consistency_expert,
                   old.model_verifier.tool_response_expert):
        expert.llm = fake
    old.model_verifier.llm = fake
    old.rng = random.Random(0)
    # Inject the deterministic evaluator so no transformers model is loaded.
    old._evaluator_model = FakeTorchModel()
    old._evaluator_tokenizer = FakeTok()
    verified = old.run(n_dialogs=1, prior_dataset=None, raw_docs=[], real_apis=[])
    records = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    return records, verified, fake


def test_pipeline_old_vs_new(legacy_toolace, tmp_path):
    old_records, old_verified, fake = _run_old(legacy_toolace, tmp_path)
    assert len(old_verified) == 1
    assert fake._scripts == deque([])  # every scripted pop consumed

    new_records, result, out = _run_new(tmp_path)
    assert len(new_records) == 1

    # Semantic equality of the emitted historical DialogSample JSONL records.
    # NOTE: the fake evaluators produce legacy loss -0.0 vs new 0.0 (bit-equal
    # under ==, differing only in sign bit), so plain == comparison holds; no
    # field is masked.
    assert new_records == old_records

    # The written artifact matches the legacy one-line-per-sample JSONL shape.
    text = out.read_text(encoding="utf-8")
    assert text.count("\n") == 1
    record = new_records[0]
    assert set(record.keys()) == {
        "api_pool_subset", "system_prompt", "dialog", "dialog_type", "guidance"
    }
    assert record["dialog_type"] == "non_tool_use"
    assert [t["role"] for t in record["dialog"]] == [
        "user", "assistant", "user", "assistant", "user", "assistant",
        "user", "assistant",
    ]
    assert record["guidance"]["loss"] == 0.0  # the kept sample's final loss
    assert record["guidance"]["too_simple"] is True  # 0.0 < 0.40 (fallback range)
    # G4 terminal policy: ON_BUDGET_EXHAUSTED="keep" retains the sample.
    assert result.metrics["n_generated"] == 1
    assert result.metrics["n_verified"] == 1


def test_pipeline_fixture_without_legacy(tmp_path):
    """New-pipeline output survives legacy deletion (fixture re-check)."""
    new_records, result, _ = _run_new(tmp_path)
    assert len(new_records) == 1
    assert result.payload["verified"][0].dialog_type == "non_tool_use"


# ---------------------------------------------------------------------------
# 3. TSS old-vs-new with scripted speciation / expansion / bootstrap prompts
# ---------------------------------------------------------------------------

_TSS_DOC = (
    "WeatherPro API suite documentation. The suite exposes weather lookups: "
    "current conditions, hourly forecasts, and severe-alert feeds."
)
_SPECIATION_REPLY = json.dumps({
    "domain": "Weather",
    "functionalities": ["get the weather forecast", "get weather alerts"],
})
_EMPTY_EXPANSION = json.dumps({"functionalities": []})
_BOOTSTRAP_API_1 = json.dumps({
    "name": "get_forecast",
    "description": "Get the weather forecast for a location.",
    "parameters": {"type": "object",
                   "properties": {"location": {"type": "string"}}},
    "required": ["location"],
    "returns": {"type": "object",
                "properties": {"temperature": {"type": "number"}}},
})
_BOOTSTRAP_API_2 = json.dumps({
    "name": "get_weather_alerts",
    "description": "List active severe-weather alerts for an area.",
    "parameters": {"type": "object",
                   "properties": {"area": {"type": "string"}}},
    "required": ["area"],
    "returns": {"type": "object",
                "properties": {"severity": {"type": "string"}}},
})
# 1 speciation pop + 2 recursive-expansion pops (both stop: no new children)
# + 2 bootstrap pops (pool reaches the target of 2; the third bootstrap
# iteration breaks before popping; the S2->S3 evolution loop never runs).
_TSS_SCRIPT = [_SPECIATION_REPLY, _EMPTY_EXPANSION, _EMPTY_EXPANSION,
               _BOOTSTRAP_API_1, _BOOTSTRAP_API_2]


def test_tss_old_vs_new(legacy_toolace):
    old_client = FakeLegacyClient(list(_TSS_SCRIPT))
    old_tss = legacy_toolace.synthesis.ToolSelfEvolutionSynthesis(
        old_client, target_api_count=2, temperature=0.8, seed=0,
    )
    old_pool, old_tree = old_tss.synthesize_api_pool([_TSS_DOC])
    assert old_client._scripts == deque([])

    from toolsynth.llm.fake import FakeLLMClient
    from toolsynth.methods.toolace.tss.synthesis import ToolSelfEvolutionSynthesis

    new_tss = ToolSelfEvolutionSynthesis(
        FakeLLMClient(
            [{"match": None, "content": s} for s in _TSS_SCRIPT], sequential=True
        ),
        target_api_count=2,
        temperature=0.8,
        seed=0,
    )
    new_pool, new_tree = new_tss.synthesize_api_pool([_TSS_DOC])

    assert [a.to_json() for a in new_pool] == [a.to_json() for a in old_pool]
    assert new_tree.to_json() == old_tree.to_json()
    assert [a.name for a in new_pool] == ["get_forecast", "get_weather_alerts"]
    # The synthesized APIs carry the subtree's diversity level (Sec. 2.1 line 56).
    assert all(a.diversity_level is not None for a in new_pool)


# ---------------------------------------------------------------------------
# Registry smoke
# ---------------------------------------------------------------------------


def test_smoke_cli_registered():
    from toolsynth.core.registry import get_method_cls, list_methods

    assert "toolace" in list_methods()
    assert get_method_cls("toolace").name == "toolace"


def test_constants_preserved():
    """Verbatim [INFERRED] constant values ride their canonical homes."""
    from toolsynth.methods.toolace import constants as c

    assert c.TSS_TEMPERATURE == 0.8
    assert c.API_BUFFER_SIZE == 512
    assert c.EVOLUTION_MAX_RETRIES == 4
    assert c.MAX_TREE_DEPTH == 4
    assert c.MAX_CHILDREN_PER_NODE == 16
    assert c.INDICATOR_APPLICATION == "llm"
    assert c.N_CONSISTENCY_VOTES == 3
    assert c.SDG_VOTE_MAX_RETRIES == 2
    assert c.TARGET_TURN_LENGTH == 8
    assert c.API_SAMPLE_RANGE == (1, 5)
    assert c.MAX_TOOL_STEPS_PER_SEGMENT == {
        "single": 1, "parallel": 1, "dependent": 4, "non_tool_use": 0}
    assert c.N_CALIB == 500
    assert c.Q_LOWER == 0.90 and c.Q_UPPER == 0.10
    assert c.HARD_SPLIT_FRACTION == 0.10
    assert c.FALLBACK_RANGE_QUANTILES == (0.40, 0.85)
    assert c.LOGPROB_FLOOR == -50.0
    assert c.COMPLEXITY_REDUCTION == "token_weighted"
    assert c.OSCILLATION_DAMPING == 0.5
    assert c.MAX_COMPLICATION_ROUNDS == 3
    assert c.ON_BUDGET_EXHAUSTED == "keep"
    assert c.VERIFIER_TEMPERATURE == 0.2
    assert c.VERIFIER_MAX_RETRIES == 3
    assert c.REP_NGRAM == 8 and c.REP_MIN_REPEAT == 4
    assert c.MEANINGLESS_RUN == 3
    assert c.TARGET_API_COUNT == 26507
