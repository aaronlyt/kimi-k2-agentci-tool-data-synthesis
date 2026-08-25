"""tests/test_core.py — config precedence, io round-trip, registry, run context."""

from __future__ import annotations

import json

import pytest

from toolsynth.core.config import LLMSettings, MethodConfig
from toolsynth.core.context import RunContext, RunResult
from toolsynth.core.io import append_jsonl, read_json, read_jsonl, write_json, write_jsonl
from toolsynth.core.registry import list_methods, register_method


class _DummyConfig(MethodConfig):
    method = "dummy"

    qwen_student_path: str | None = None


def test_io_jsonl_roundtrip(tmp_path):
    path = tmp_path / "out.jsonl"
    write_jsonl(path, [{"a": 1}, {"b": "é"}])
    append_jsonl(path, {"c": [1, 2]})
    assert read_jsonl(path) == [{"a": 1}, {"b": "é"}, {"c": [1, 2]}]


def test_io_json_roundtrip(tmp_path):
    path = tmp_path / "out.json"
    write_json(path, {"x": 1})
    assert read_json(path) == {"x": 1}
    assert json.loads(path.read_text(encoding="utf-8"))["x"] == 1


def test_llm_settings_precedence(tmp_path, monkeypatch):
    local = tmp_path / "config.local.py"
    local.write_text(
        'DEFAULT_API_KEY = "local-key"\nDEFAULT_BASE_URL = "https://local"\nDEFAULT_MODEL = "local-model"\n',
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    # local file only
    s = LLMSettings.resolve()
    assert (s.api_key, s.base_url, s.model) == ("local-key", "https://local", "local-model")
    # env beats local file
    monkeypatch.setenv("OPENAI_API_KEY", "env-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://env")
    s = LLMSettings.resolve()
    assert (s.api_key, s.base_url) == ("env-key", "https://env")
    # cli overrides beat env
    s = LLMSettings.resolve(overrides={"api_key": "cli-key", "model": "cli-model"})
    assert (s.api_key, s.model) == ("cli-key", "cli-model")


def test_method_config_field_resolution(tmp_path, monkeypatch):
    local = tmp_path / "config.local.py"
    local.write_text(
        'DEFAULT_API_KEY = "k"\nQWEN_STUDENT_PATH = "/local/qwen"\n',
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TOOLSYNTH__QWEN_STUDENT_PATH", raising=False)
    cfg = _DummyConfig.load()
    assert cfg.qwen_student_path == "/local/qwen"
    assert cfg.llm.api_key == "k"
    monkeypatch.setenv("TOOLSYNTH__QWEN_STUDENT_PATH", "/env/qwen")
    cfg = _DummyConfig.load({"qwen_student_path": "/cli/qwen", "seed": 7})
    assert cfg.qwen_student_path == "/cli/qwen"  # cli > env > local
    assert cfg.seed == 7


def test_run_context_stage_log(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = _DummyConfig(output_dir=tmp_path / "run")
    ctx = RunContext(cfg)
    with ctx.stage("stage1.synthesize_tools", "Alg-5"):
        ctx.append("rollouts", {"accepted": True})
        ctx.metric("n_accepted", 1)
    with pytest.raises(RuntimeError):
        with ctx.stage("stage2.boom", None):
            raise RuntimeError("x")
    records = read_jsonl(ctx.stage_log)
    assert [r["stage"] for r in records] == ["stage1.synthesize_tools", "stage2.boom"]
    assert records[0]["alg"] == "Alg-5" and records[0]["ok"] is True
    assert records[1]["ok"] is False and "RuntimeError" in records[1]["error"]
    result = ctx.finalize([tmp_path / "artifact.jsonl"])
    assert isinstance(result, RunResult)
    assert result.stages == ["stage1.synthesize_tools"]  # failed stage not counted
    assert read_json(ctx.run_dir / "summary.json")["metrics"] == {"n_accepted": 1}
    assert read_jsonl(ctx.debug_dir / "rollouts.jsonl") == [{"accepted": True}]
    assert (ctx.run_dir / "config.json").is_file()


def test_registry_rejects_duplicate_and_unnamed(tmp_path):
    from toolsynth.pipeline.base import BasePipeline

    @register_method
    class _P1(BasePipeline):
        name = "dummy-registry-test"
        config_cls = _DummyConfig

        def build_stages(self, ctx):
            return []

        def emit(self, state, ctx):
            return []

    with pytest.raises(ValueError, match="already registered"):
        @register_method
        class _P2(BasePipeline):
            name = "dummy-registry-test"
            config_cls = _DummyConfig

            def build_stages(self, ctx):
                return []

            def emit(self, state, ctx):
                return []

    with pytest.raises(ValueError, match="non-empty"):
        @register_method
        class _P3(BasePipeline):
            name = ""
            config_cls = _DummyConfig

            def build_stages(self, ctx):
                return []

            def emit(self, state, ctx):
                return []

    assert "dummy-registry-test" in list_methods()
