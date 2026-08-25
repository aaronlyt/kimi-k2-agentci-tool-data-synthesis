"""Offline tests for the five-mode ``ACEBenchPipeline`` (the historical
``python -m src.run`` CLI). No API key.

Ported from ``2501.12851_ACEBench/tests/test_run_cli.py``. Boundary: these
cover the pipeline's WIRING — mode dispatch, per-mode default output paths,
JSONL/JSON I/O, and composition of the wrapped functions. The wrapped
functions themselves are covered by their own test modules; the live-API
paths here are exercised by monkeypatching the underlying function to return
canned data (the orchestration runs; no key is needed — a client test double
is injected). ``grade`` and ``overall`` are fully offline and need no double.

DROPPED from the historical file (their subject retired into the framework):

  - ``test_config_resolution_order`` (flag > env > config.local.py >
    defaults) — now ``MethodConfig``/``LLMSettings`` mechanics, covered by
    ``tests/test_core.py::test_llm_settings_precedence`` and
    ``test_method_config_field_resolution``;
  - ``test_build_client_raises_without_key``'s ``_resolve_client_args``
    half — same replacement (kept below in its pipeline form: the no-key
    guard on client construction).

Run via ``pytest tests/acebench/``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import toolsynth.methods.acebench.agent.runner as runner
import toolsynth.methods.acebench.data.api_synthesis as api_synthesis
import toolsynth.methods.acebench.data.normal as normal_mod
from toolsynth.methods.acebench.config import ACEBenchConfig
from toolsynth.methods.acebench.pipeline import ACEBenchPipeline
from toolsynth.core.io import read_jsonl, write_jsonl


def _config(tmp_path, **kw: Any) -> ACEBenchConfig:
    kw.setdefault("output_dir", tmp_path / "runs")
    return ACEBenchConfig(**kw)


def _write_jsonl(path: Path, recs: list) -> None:
    write_jsonl(path, recs)


# ----------------------------------------------------------------------------
# client guard (construct/special/agent build a client unless one is injected)
# ----------------------------------------------------------------------------
def test_pipeline_requires_api_key_when_no_client(tmp_path):
    config = _config(tmp_path, mode="construct")
    pipeline = ACEBenchPipeline(config)  # no injected client, no api_key
    with pytest.raises(SystemExit):
        pipeline.run()


# ----------------------------------------------------------------------------
# grade mode -- fully offline, no double
# ----------------------------------------------------------------------------
def test_grade_mode_normal_and_special(tmp_path):
    normal = {
        "question": "q", "candidate_apis": [], "answer": 'f|{"x": 1}',
        "reference": {"defect_type": None, "language": "en",
                      "subcategory": "single_turn", "multi_turn": False,
                      "ground_truth": [[{"name": "f", "arguments": {"x": 1}}]]},
        "model_output": 'f|{"x": 1}',
    }
    special = {
        "question": "q2", "candidate_apis": [],
        "answer": "[Thought] Missing parameters: height",
        "reference": {"defect_type": "incomplete", "language": "en",
                      "expected": ["height"]},
        "model_output": "[Thought] Missing parameters: height",
    }
    inst = tmp_path / "in.jsonl"
    out = tmp_path / "out.jsonl"
    _write_jsonl(inst, [normal, special])
    result = ACEBenchPipeline(_config(
        tmp_path, mode="grade", instances=inst, out=out)).run()
    graded = read_jsonl(out)
    assert len(graded) == 2
    assert all("accuracy" in g for g in graded)
    # both model outputs reproduce the gold -> accuracy 1 each
    assert sum(g["accuracy"] for g in graded) == 2
    assert result.metrics["n_graded"] == 2


def test_grade_mode_parallel_outputs_file(tmp_path):
    inst_rec = {"question": "q", "candidate_apis": [],
                "reference": {"defect_type": None, "language": "en",
                              "subcategory": "single_turn", "multi_turn": False,
                              "ground_truth": [[{"name": "f", "arguments": {"x": 1}}]]}}
    inst = tmp_path / "in.jsonl"
    outs = tmp_path / "out_src.jsonl"
    _write_jsonl(inst, [inst_rec])
    _write_jsonl(outs, [{"model_output": 'WRONG|{"x": 1}'}])  # wrong name -> 0
    out = tmp_path / "graded.jsonl"
    ACEBenchPipeline(_config(
        tmp_path, mode="grade", instances=inst, outputs=outs, out=out)).run()
    graded = read_jsonl(out)
    assert len(graded) == 1 and graded[0]["accuracy"] == 0


# ----------------------------------------------------------------------------
# overall mode -- fully offline, no double
# ----------------------------------------------------------------------------
def test_overall_mode_three_categories(tmp_path):
    ng = [{"accuracy": 1, "subcategory": "single_turn"},
          {"accuracy": 0, "subcategory": "single_turn"}]
    sg = [{"accuracy": 1, "defect_type": "incomplete"}]
    ag = [{"scenario": "financial", "scenario_type": "multi_turn",
           "end_to_end_acc": 1, "process_acc": 1.0}]
    paths = {k: tmp_path / f"{k}.jsonl" for k in ("n", "s", "a")}
    _write_jsonl(paths["n"], ng)
    _write_jsonl(paths["s"], sg)
    _write_jsonl(paths["a"], ag)
    out = tmp_path / "o.json"
    ACEBenchPipeline(_config(
        tmp_path, mode="overall", normal_graded=paths["n"],
        special_graded=paths["s"], agent_results=paths["a"], out=out)).run()
    rep = json.loads(out.read_text(encoding="utf-8"))
    assert rep["n_normal"] == 2 and rep["n_special"] == 1 and rep["n_agent"] == 1
    assert abs(rep["Acc_Normal"] - 0.5) < 1e-9
    assert abs(rep["Acc_Special"] - 1.0) < 1e-9
    assert 0.0 <= rep["Overall"] <= 1.0


def test_overall_mode_agent_only_partial(tmp_path):
    ag = [{"scenario": "financial", "scenario_type": "multi_turn",
           "end_to_end_acc": 1, "process_acc": 1.0},
          {"scenario": "mobile", "scenario_type": "multi_step",
           "end_to_end_acc": 0, "process_acc": 0.0}]
    ap = tmp_path / "a.jsonl"
    _write_jsonl(ap, ag)
    out = tmp_path / "o.json"
    ACEBenchPipeline(_config(
        tmp_path, mode="overall", agent_results=ap, out=out)).run()
    rep = json.loads(out.read_text(encoding="utf-8"))
    # empty Normal/Special -> 0 accuracy, 0 sqrt-weight; Overall == Acc_Agent
    assert rep["n_normal"] == 0 and rep["n_special"] == 0 and rep["n_agent"] == 2
    assert abs(rep["Overall"] - 0.5) < 1e-9  # (1+0)/2


def test_overall_mode_requires_one_input(tmp_path):
    out = tmp_path / "o.json"
    with pytest.raises(SystemExit):
        ACEBenchPipeline(_config(tmp_path, mode="overall", out=out)).run()


# ----------------------------------------------------------------------------
# construct mode -- wiring (monkeypatch the two composed functions)
# ----------------------------------------------------------------------------
async def _fake_pool(client, *, target_size=20, model=None, **kw):
    return [{"name": "f", "description": "d",
             "parameters": {"type": "object",
                            "properties": {"x": {"type": "number"}},
                            "required": ["x"]}}]


async def _fake_build(subcategory, *, pool, client, languages=("en", "zh"),
                      inspect=True, n_judges=3):
    return {
        "subcategory": subcategory,
        "instances": {lang: {"question": f"q-{lang}", "candidate_apis": pool,
                             "answer": 'f|{"x": 1}',
                             "reference": {"defect_type": None,
                                           "subcategory": subcategory,
                                           "multi_turn": False,
                                           "ground_truth": [[{"name": "f",
                                                              "arguments": {"x": 1}}]]}}
                      for lang in languages},
        "quality": {lang: {"pass": True} for lang in languages},
        "candidate_apis": pool, "classification_fell_back": False,
    }


def test_construct_mode_writes_per_language_records(tmp_path, monkeypatch):
    monkeypatch.setattr(api_synthesis, "synthesize_api_pool", _fake_pool)
    monkeypatch.setattr(normal_mod, "build_normal_data", _fake_build)
    out = tmp_path / "c.jsonl"
    ACEBenchPipeline(_config(
        tmp_path, mode="construct", subcategory="single_turn", n=2,
        languages=["en", "zh"], out=out), client=object()).run()
    recs = read_jsonl(out)
    assert len(recs) == 4  # 2 instances x 2 languages
    assert {r["reference"]["language"] for r in recs} == {"en", "zh"}
    assert all(r["_subcategory"] == "single_turn" for r in recs)


# ----------------------------------------------------------------------------
# agent mode -- wiring (monkeypatch run_scenario)
# ----------------------------------------------------------------------------
async def _fake_scenario(name, client, *, assistant_model=None,
                         user_sim_model=None, max_turns=8, max_tool_rounds=10):
    return {"scenario": name, "assistant_model": assistant_model,
            "scenario_type": "multi_turn", "process_acc": 1.0,
            "error_kind": None, "end_to_end_acc": 1, "actual_process": [],
            "final_instance": {}, "tool_rounds_exhausted": False}


def test_agent_mode_loops_scenarios_and_summarizes(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "run_scenario", _fake_scenario)
    out = tmp_path / "a.jsonl"
    ACEBenchPipeline(_config(
        tmp_path, mode="agent", scenario=["financial", "mobile"], out=out),
        client=object()).run()
    recs = read_jsonl(out)
    assert len(recs) == 2 and {r["scenario"] for r in recs} == {"financial", "mobile"}
    summary = json.loads(out.with_suffix(".summary.json").read_text(encoding="utf-8"))
    assert summary["n_agent"] == 2 and summary["Acc_Agent"] is not None


# ----------------------------------------------------------------------------
# special mode -- irrelevant path (structural, sync, no key needed)
# ----------------------------------------------------------------------------
def test_special_mode_irrelevant_from_normal(tmp_path):
    normal = {"question": "do a",
              "candidate_apis": [{"name": "a"}, {"name": "b"}],
              "answer": 'a|{"x": 1}',
              "reference": {"defect_type": None,
                            "ground_truth": [[{"name": "a", "arguments": {"x": 1}}]]}}
    np = tmp_path / "n.jsonl"
    _write_jsonl(np, [normal])
    out = tmp_path / "s.jsonl"
    # irrelevant needs NO api key (build_irrelevant_instance is synchronous)
    ACEBenchPipeline(_config(
        tmp_path, mode="special", category="irrelevant",
        from_normal=np, n=1, out=out)).run()
    recs = read_jsonl(out)
    assert len(recs) == 1
    assert recs[0]["reference"]["defect_type"] == "irrelevant"
    assert "a" in recs[0]["reference"]["removed_apis"]
    assert [a["name"] for a in recs[0]["candidate_apis"]] == ["b"]


# ----------------------------------------------------------------------------
# default --out path per mode
# ----------------------------------------------------------------------------
def test_default_out_path_per_mode(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    inst = tmp_path / "x.jsonl"
    _write_jsonl(inst, [{"question": "q", "candidate_apis": [],
                         "reference": {"defect_type": None, "language": "en",
                                       "subcategory": "single_turn",
                                       "multi_turn": False,
                                       "ground_truth": [[{"name": "f",
                                                          "arguments": {"x": 1}}]]},
                         "model_output": 'f|{"x": 1}'}])
    ACEBenchPipeline(_config(tmp_path, mode="grade", instances=inst)).run()
    assert (tmp_path / "out" / "grade.jsonl").exists()


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__, "-v"]))
