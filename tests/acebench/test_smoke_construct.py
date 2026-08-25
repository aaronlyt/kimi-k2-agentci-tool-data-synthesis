"""Fake-client smoke: ``mode="construct"`` through the new pipeline end-to-end.

Drives :class:`ACEBenchPipeline` (n=2, bilingual) over one
:class:`tests.acebench.fakes.FakeAsyncClient` whose responder plays every
role the construct flow talks to — the ToolACE TSS tree-expansion /
synthesis / diversity calls, the route-A "Advanced Model Generation"
dialogue call, and the Alg-9 quality-judge votes — with NO network. Asserts
the emitted ``construct.jsonl`` records match the legacy ``_make_instance``
shape (``{question, candidate_apis, answer, reference{subcategory,
ground_truth, ...}}`` plus the run.py per-language flattening tags) and that
the gold answers round-trip through the Alg-1 grader.
"""

from __future__ import annotations

import json
import re

from tests.acebench.fakes import FakeAsyncClient

from toolsynth.methods.acebench.config import ACEBenchConfig
from toolsynth.methods.acebench.pipeline import ACEBenchPipeline
from toolsynth.core.io import read_jsonl
from toolsynth.evaluation import evaluate_normal, parse_function_calls

#: Marker separating a route-A format prompt's worked example from the tools
#: the generator must actually write for.
_CONTINUATION_MARKER = "Here is the dialogue continuation you need to write:"


def _construct_responder(state: dict) -> str:
    """Play every LLM role the construct flow calls, keyed on the prompt."""

    def _r(messages, kwargs):
        prompt = next((m.get("content", "") for m in reversed(messages)
                       if m.get("role") == "user"), "")
        if "organising an API domain hierarchy" in prompt:
            # Speciation pass 2: propose nothing (the 8 default seed domains
            # stay the leaves; synthesis anchors on them).
            return json.dumps({"children": []})
        if ("designing a new synthetic API" in prompt
                or "Rewrite the given API to ADD diversity" in prompt):
            # Evolution: synthesis + the 4 diversity rewrites — each a fresh,
            # schema-valid, dedup-distinct ApiDef with one required param.
            state["n"] += 1
            n = state["n"]
            return json.dumps({
                "name": f"svc.op_{n}",
                "description": f"Operation {n}: manage widget set number {n}.",
                "parameters": {"type": "dict",
                               "properties": {"city": {"type": "string",
                                                       "description": "city name"}},
                               "required": ["city"]},
            })
        if _CONTINUATION_MARKER in prompt:
            # Route A: read the CANDIDATE tool names off the prompt tail (the
            # worked example's tools are before the marker) and emit a grounded
            # <user> turn + one <tool_usage> call whose value the turn states.
            tail = prompt.split(_CONTINUATION_MARKER)[-1]
            names = re.findall(r'"name":\s*"([^"]+)"', tail)
            wanted = 2 if "requiring two of the given tools" in prompt else 1
            names = names[:wanted]
            args = {"city": "Beijing"}
            args_json = json.dumps(args, ensure_ascii=False)
            stated = ", ".join(f"{k} is {v}" for k, v in args.items())
            calls = "\n".join(
                f"<tool_usage>{name}|{args_json}</tool_usage>" for name in names)
            return (f"<user> Please help me with this request: {stated}. "
                    f"</user>\n{calls}")
        if "You are a strict quality judge" in prompt:
            return json.dumps({"decision": "ACCEPT", "reason": "well-formed"})
        raise AssertionError(f"smoke fake: unrecognized prompt: {prompt[:120]!r}")

    return _r


def test_construct_mode_fake_client_end_to_end(tmp_path):
    state = {"n": 0}
    client = FakeAsyncClient(_construct_responder(state))
    out = tmp_path / "construct.jsonl"
    config = ACEBenchConfig(
        mode="construct", subcategory="single_turn", n=2, pool_size=3,
        languages=["en", "zh"], out=out, output_dir=tmp_path / "runs")

    result = ACEBenchPipeline(config, client=client).run()

    # --- the emitted records: legacy _make_instance shape + run.py tags -----
    records = read_jsonl(out)
    assert len(records) == 4  # 2 instances x 2 languages
    for rec in records:
        # The legacy four-field shape (plus the normalized dialogue list).
        assert {"question", "candidate_apis", "answer", "reference",
                "dialogue"} <= set(rec)
        reference = rec["reference"]
        assert reference["subcategory"] == "Single-Turn"
        assert reference["multi_turn"] is False
        assert reference["defect_type"] is None
        assert reference["language"] in ("en", "zh")
        # ground_truth is the [[Call], ...] candidate pool.
        assert isinstance(reference["ground_truth"], list)
        for candidate in reference["ground_truth"]:
            assert all(set(call) == {"name", "arguments"}
                       for call in candidate)
        # run.py's flattening tags.
        assert rec["_subcategory"] == "single_turn"
        assert rec["_classification_fell_back"] is False
        # The gold answer serializes the primary candidate and grades 1 under
        # the Alg-1 grader against its own reference.
        assert parse_function_calls(rec["answer"]) is not None
        graded = evaluate_normal(
            rec["answer"], reference["ground_truth"],
            multi_turn=reference["multi_turn"])
        assert graded["accuracy"] == 1, graded
        # The candidate pool carries the synthesized ToolACE-shaped APIs.
        assert rec["candidate_apis"]
        assert all("name" in api and "parameters" in api
                   for api in rec["candidate_apis"])

    assert {r["reference"]["language"] for r in records} == {"en", "zh"}

    # --- the run trace: stage provenance + artifacts + payload --------------
    assert "data.api_synthesis" in result.stages
    assert "data.construct" in result.stages
    assert out in result.artifacts
    assert result.metrics["pool_size"] == 3
    assert result.metrics["n_records"] == 4
    assert result.payload["records"] == records

    # Every role was actually exercised (TSS synthesis + diversity, route A,
    # and the 3-vote quality judge per instance-language).
    prompts = [c["messages"][-1]["content"] for c in client.calls]
    assert any("designing a new synthetic API" in p for p in prompts)
    assert any("Rewrite the given API to ADD diversity" in p for p in prompts)
    assert sum("You are a strict quality judge" in p for p in prompts) \
        == 2 * 2 * 3  # 2 instances x 2 languages x 3 judges


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__, "-v"]))
