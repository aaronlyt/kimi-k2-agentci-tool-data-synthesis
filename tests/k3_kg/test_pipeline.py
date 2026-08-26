"""tests/k3_kg/test_pipeline.py — FakeOps end-to-end golden + stall path."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.k3_kg.fake_ops import _ANSWER, make_fake_ops
from toolsynth.methods.k3_kg.config import K3KGConfig
from toolsynth.methods.k3_kg.phases.pipeline import SynthesisStalled
from toolsynth.methods.k3_kg.pipeline import K3KGPipeline


def _config(tmp_path: Path, **overrides) -> K3KGConfig:
    fields = dict(
        n_tasks=2,
        seed_concepts=["Alpha"],
        budget={"max_nodes": 2},
        graph_store_dir=str(tmp_path / "store"),
        p_joint=0.0,
        sequential=True,
        out=tmp_path / "tasks.jsonl",
        output_dir=tmp_path / "run",
        seed=0,
    )
    fields.update(overrides)
    return K3KGConfig(**fields)


def test_fake_ops_end_to_end_golden(tmp_path: Path) -> None:
    config = _config(tmp_path)
    pipeline = K3KGPipeline(config, ops=make_fake_ops())
    result = pipeline.run()

    # Payload + metrics: 2 accepted Knowledge-QA tasks, all operators exercised.
    assert len(result.payload) == 2
    assert result.metrics["tasks_accepted"] == 2
    assert result.metrics["tasks_QATask"] == 2
    for key in ("llm_calls", "embed_calls", "search_calls", "fetch_calls",
                "summarize_calls"):
        assert result.metrics[key] > 0, key

    # Tasks JSONL: one QATask per line, no answer leak into the question.
    lines = (tmp_path / "tasks.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    records = [json.loads(line) for line in lines]
    for record in records:
        assert record["task_kind"] == "QATask"
        assert record["answer"] == _ANSWER
        assert _ANSWER.lower() not in record["question"].lower()
        evidence = record["evidence"]
        assert evidence and evidence[0]["type"] == "blog"
        assert evidence[0]["summary"] == "Fake goal-scoped summary for golden tests."
        assert evidence[0]["image_urls"] == []

    # Trace: coarse stage + per-iteration events with Alg provenance tags.
    # (``ctx.stage_note`` emits its own record line next to the timing line.)
    stages = [
        json.loads(line)
        for line in (tmp_path / "run" / "debug" / "stages.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    by_name: dict[str, dict] = {}
    notes: dict[str, dict] = {}
    for record in stages:
        if "note" in record:
            notes.setdefault(record["stage"], record["note"])
        else:
            by_name[record["stage"]] = record
    assert by_name["kg-synthesis"]["alg"] == "Alg-4..14"
    assert by_name["phase-a-start"]["ok"] is True
    assert by_name["phase-a-done"]["ok"] is True
    assert by_name["iter-1-sample"]["alg"] == "Alg-6"
    assert by_name["iter-1-retrieve"]["alg"] == "Alg-8"
    assert notes["iter-1-dispatch"]["task_type"] == "Knowledge"
    assert notes["iter-1-synthesize"]["kind"] == "QATask"
    assert by_name["iter-1-accepted"]["alg"] == "Alg-14"
    assert notes["iter-2-accepted"]["total"] == 2
    assert notes["complete"]["n_tasks"] == 2

    # Graph checkpoint persisted (2 nodes; resumable store).
    nodes_file = tmp_path / "store" / "nodes.jsonl"
    assert nodes_file.is_file()
    assert len(nodes_file.read_text(encoding="utf-8").splitlines()) == 2

    # Summary landed with the run metrics.
    summary = json.loads((tmp_path / "run" / "summary.json").read_text("utf-8"))
    assert summary["metrics"]["tasks_accepted"] == 2


def test_fake_ops_run_is_deterministic(tmp_path: Path) -> None:
    """Same seed + fresh store -> byte-identical tasks.jsonl (golden stability)."""
    outputs = []
    for suffix in ("a", "b"):
        run_dir = tmp_path / f"run-{suffix}"
        config = _config(tmp_path, out=tmp_path / f"tasks-{suffix}.jsonl",
                         output_dir=run_dir)
        K3KGPipeline(config, ops=make_fake_ops()).run()
        outputs.append((tmp_path / f"tasks-{suffix}.jsonl").read_text(encoding="utf-8"))
    assert outputs[0] == outputs[1]


def test_fake_ops_golden_fixture(tmp_path: Path) -> None:
    """Committed golden: the FakeOps run reproduces tasks.jsonl byte-for-byte."""
    config = _config(tmp_path)
    K3KGPipeline(config, ops=make_fake_ops()).run()
    fixture = Path(__file__).parent / "fixtures" / "tasks.jsonl"
    produced = (tmp_path / "tasks.jsonl").read_text(encoding="utf-8")
    assert produced == fixture.read_text(encoding="utf-8")


def test_synthesis_stall_records_metrics_and_reraises(tmp_path: Path) -> None:
    config = _config(
        tmp_path,
        n_tasks=1,
        max_consecutive_drops=1,
    )
    pipeline = K3KGPipeline(config, ops=make_fake_ops(leaky=True))
    with pytest.raises(SynthesisStalled):
        pipeline.run()

    # The stall leaves an audit trail before the loud re-raise.
    summary = json.loads((tmp_path / "run" / "summary.json").read_text("utf-8"))
    assert summary["metrics"]["stalled"] is True
    assert summary["metrics"]["tasks_accepted"] == 0
    assert summary["metrics"]["llm_calls"] > 0
    # Nothing was serialized (the historical semantics: no partial output).
    assert not (tmp_path / "tasks.jsonl").exists()


def test_graph_store_resume_skips_seeding(tmp_path: Path) -> None:
    """A second run resumes the persisted graph instead of re-seeding it."""
    config = _config(tmp_path)
    K3KGPipeline(config, ops=make_fake_ops()).run()
    first = (tmp_path / "store" / "nodes.jsonl").read_text("utf-8")

    # Re-run against the same store: same node lines (no new seed duplicates).
    config2 = _config(tmp_path, out=tmp_path / "tasks-2.jsonl",
                      output_dir=tmp_path / "run-2")
    K3KGPipeline(config2, ops=make_fake_ops()).run()
    second = (tmp_path / "store" / "nodes.jsonl").read_text("utf-8")
    assert second == first
