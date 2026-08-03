"""Offline tests for ``src/run.py`` (the unified ``python -m src.run`` CLI). No API key.

Boundary: these cover the run.py **wiring** -- mode dispatch, config
resolution order, JSONL/JSON I/O, and composition of the wrapped functions.
The wrapped functions themselves (``build_normal_data``, ``run_scenario``,
``grade_*``, ``benchmark_report``) are covered by their own test modules, so
the live-API paths here are exercised by monkeypatching the underlying
function to return canned data (the orchestration runs; no key is needed).
``grade`` and ``overall`` are fully offline and need no monkeypatch.

Run: ``python -m tests.test_run_cli`` (paper root) or ``pytest tests/``.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import src.run as run  # noqa: E402
import src.data.api_synthesis as api_synthesis  # noqa: E402
import src.data.normal as normal_mod  # noqa: E402,E402
import src.agent.runner as runner  # noqa: E402

_CFG_ABSENT = "config.absent.py"  # _load_config_file returns {} for a missing file


def _write_jsonl(path: str, recs: list) -> None:
    Path(path).write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n",
        encoding="utf-8")


# ----------------------------------------------------------------------------
# config resolution order: flag > env > config.local.py > defaults
# ----------------------------------------------------------------------------
def test_config_resolution_order(tmp_path, monkeypatch):
    cfg = tmp_path / "config.local.py"
    cfg.write_text(
        'DEFAULT_API_KEY = "sk-config"\n'
        'DEFAULT_BASE_URL = "https://fromconfig"\n'
        'DEFAULT_MODEL = "cfg-model"\n', encoding="utf-8")

    def args(*flags):
        return run._build_parser().parse_args(
            ["--mode", "grade", "--config", str(cfg), *flags])

    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)

    # flag beats env beats config
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-env")
    key, _, model = run._resolve_client_args(
        args("--api-key", "sk-flag", "--model", "flag-model"))
    assert key == "sk-flag" and model == "flag-model"

    # no flag -> env beats config
    key, _, _ = run._resolve_client_args(args())
    assert key == "sk-env"

    # no env -> config fills key/url/model
    monkeypatch.delenv("DEEPSEEK_API_KEY")
    key, url, model = run._resolve_client_args(args())
    assert key == "sk-config" and url == "https://fromconfig" and model == "cfg-model"


def test_build_client_raises_without_key(tmp_path, monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    args = run._build_parser().parse_args(
        ["--mode", "construct", "--config", str(tmp_path / "absent.py")])
    try:
        run._build_client(args)
    except SystemExit:
        return
    raise AssertionError("expected SystemExit when no key is resolvable")


# ----------------------------------------------------------------------------
# grade mode -- fully offline, no monkeypatch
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
    inst = str(tmp_path / "in.jsonl")
    out = str(tmp_path / "out.jsonl")
    _write_jsonl(inst, [normal, special])
    run.main(["--mode", "grade", "--instances", inst, "--out", out])
    graded = run._read_jsonl(out)
    assert len(graded) == 2
    assert all("accuracy" in g for g in graded)
    # both model outputs reproduce the gold -> accuracy 1 each
    assert sum(g["accuracy"] for g in graded) == 2


def test_grade_mode_parallel_outputs_file(tmp_path):
    inst_rec = {"question": "q", "candidate_apis": [],
                "reference": {"defect_type": None, "language": "en",
                              "subcategory": "single_turn", "multi_turn": False,
                              "ground_truth": [[{"name": "f", "arguments": {"x": 1}}]]}}
    inst = str(tmp_path / "in.jsonl")
    outs = str(tmp_path / "out_src.jsonl")
    _write_jsonl(inst, [inst_rec])
    _write_jsonl(outs, [{"model_output": 'WRONG|{"x": 1}'}])  # wrong name -> 0
    out = str(tmp_path / "graded.jsonl")
    run.main(["--mode", "grade", "--instances", inst, "--outputs", outs, "--out", out])
    graded = run._read_jsonl(out)
    assert len(graded) == 1 and graded[0]["accuracy"] == 0


# ----------------------------------------------------------------------------
# overall mode -- fully offline, no monkeypatch
# ----------------------------------------------------------------------------
def test_overall_mode_three_categories(tmp_path):
    ng = [{"accuracy": 1, "subcategory": "single_turn"},
          {"accuracy": 0, "subcategory": "single_turn"}]
    sg = [{"accuracy": 1, "defect_type": "incomplete"}]
    ag = [{"scenario": "financial", "scenario_type": "multi_turn",
           "end_to_end_acc": 1, "process_acc": 1.0}]
    paths = {k: str(tmp_path / f"{k}.jsonl") for k in ("n", "s", "a")}
    _write_jsonl(paths["n"], ng); _write_jsonl(paths["s"], sg); _write_jsonl(paths["a"], ag)
    out = str(tmp_path / "o.json")
    run.main(["--mode", "overall", "--normal-graded", paths["n"],
              "--special-graded", paths["s"], "--agent-results", paths["a"],
              "--out", out])
    rep = json.loads(Path(out).read_text(encoding="utf-8"))
    assert rep["n_normal"] == 2 and rep["n_special"] == 1 and rep["n_agent"] == 1
    assert abs(rep["Acc_Normal"] - 0.5) < 1e-9
    assert abs(rep["Acc_Special"] - 1.0) < 1e-9
    assert 0.0 <= rep["Overall"] <= 1.0


def test_overall_mode_agent_only_partial(tmp_path):
    ag = [{"scenario": "financial", "scenario_type": "multi_turn",
           "end_to_end_acc": 1, "process_acc": 1.0},
          {"scenario": "mobile", "scenario_type": "multi_step",
           "end_to_end_acc": 0, "process_acc": 0.0}]
    ap = str(tmp_path / "a.jsonl"); _write_jsonl(ap, ag)
    out = str(tmp_path / "o.json")
    run.main(["--mode", "overall", "--agent-results", ap, "--out", out])
    rep = json.loads(Path(out).read_text(encoding="utf-8"))
    # empty Normal/Special -> 0 accuracy, 0 sqrt-weight; Overall == Acc_Agent
    assert rep["n_normal"] == 0 and rep["n_special"] == 0 and rep["n_agent"] == 2
    assert abs(rep["Overall"] - 0.5) < 1e-9  # (1+0)/2


def test_overall_mode_requires_one_input(tmp_path):
    out = str(tmp_path / "o.json")
    try:
        run.main(["--mode", "overall", "--out", out])
    except SystemExit:
        return
    raise AssertionError("expected SystemExit when no category input given")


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
    out = str(tmp_path / "c.jsonl")
    run.main(["--mode", "construct", "--subcategory", "single_turn", "--n", "2",
              "--languages", "en", "zh", "--api-key", "sk-test",
              "--config", _CFG_ABSENT, "--out", out])
    recs = run._read_jsonl(out)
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
    out = str(tmp_path / "a.jsonl")
    run.main(["--mode", "agent", "--scenario", "financial", "mobile",
              "--api-key", "sk-test", "--config", _CFG_ABSENT, "--out", out])
    recs = run._read_jsonl(out)
    assert len(recs) == 2 and {r["scenario"] for r in recs} == {"financial", "mobile"}
    summary = json.loads(Path(out).with_suffix(".summary.json").read_text(encoding="utf-8"))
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
    np = str(tmp_path / "n.jsonl"); _write_jsonl(np, [normal])
    out = str(tmp_path / "s.jsonl")
    # irrelevant needs NO api key (build_irrelevant_instance is synchronous)
    run.main(["--mode", "special", "--category", "irrelevant",
              "--from-normal", np, "--n", "1",
              "--config", _CFG_ABSENT, "--out", out])
    recs = run._read_jsonl(out)
    assert len(recs) == 1
    assert recs[0]["reference"]["defect_type"] == "irrelevant"
    assert "a" in recs[0]["reference"]["removed_apis"]
    assert [a["name"] for a in recs[0]["candidate_apis"]] == ["b"]


# ----------------------------------------------------------------------------
# end-to-end chain: construct(graded-stub) -> grade is covered above;
# here confirm dispatch default --out per mode
# ----------------------------------------------------------------------------
def test_default_out_path_per_mode(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run, "_mode_grade", _noop_mode)
    run.main(["--mode", "grade", "--instances", "x"])  # _noop ignores args
    assert (tmp_path / "out" / "grade.jsonl").exists()


async def _noop_mode(args):  # noqa: ARG001
    run._write_jsonl(args.out, [{"touched": True}])


# ----------------------------------------------------------------------------
# self-driving main -- the tests use pytest fixtures (tmp_path, monkeypatch),
# so self-driving delegates to pytest rather than hand-rolling them.
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__, "-v"]))
