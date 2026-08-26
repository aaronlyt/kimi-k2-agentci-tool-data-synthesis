"""tests/k3_kg/test_config.py — config binding, ops-config adaptation, registry."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from toolsynth.core.registry import get_method_cls, list_methods
from toolsynth.methods.k3_kg.config import (
    DEFAULT_P_JOINT,
    DEFAULT_SEED_CONCEPTS,
    Budget,
    K3KGConfig,
    TargetDist,
    _coerce_budget,
    _coerce_target_dist,
)
from toolsynth.methods.k3_kg.pipeline import K3KGPipeline


def test_defaults_are_the_migrated_originals() -> None:
    config = K3KGConfig()
    assert config.method == "k3-kg"
    assert config.n_tasks == 10
    assert tuple(config.seed_concepts) == DEFAULT_SEED_CONCEPTS
    assert config.budget == {}  # unbounded (the source's self-evolving default)
    assert config.target_dist is None
    assert config.graph_store_dir is None
    assert config.p_joint == DEFAULT_P_JOINT == 0.4
    assert config.max_resample is None
    assert config.min_nodes_before_sampling is None
    assert config.max_consecutive_drops is None
    assert config.search_backend is None
    assert config.embed_model == ""
    assert config.embed_base_url == ""
    assert config.jina_reader_base == "https://r.jina.ai/"
    assert config.fetch_timeout is None
    assert config.sequential is False
    assert config.seed == 0
    assert config.resolved_out().name == "tasks.jsonl"


def test_to_ops_config_maps_llm_settings_and_coercions() -> None:
    config = K3KGConfig(
        n_tasks=3,
        seed_concepts=["CS/AI", "Math"],
        budget={"max_nodes": 5},
        target_dist={"domains": {"CS/AI": 2}, "granularity_by_depth": {"1": 3}},
        search_backend={"endpoint": "https://serpapi.com/search"},
        embed_model="nomic-embed-text",
        embed_base_url="http://localhost:11434/v1",
        embed_api_key="ollama",
        fetch_timeout=30.0,
    )
    ops_config = config.to_ops_config(code_exec_verifier=None)
    # Chat endpoint fields come from the LLMSettings block.
    assert ops_config.llm_model == config.llm.model
    assert ops_config.api_key == config.llm.api_key
    assert ops_config.base_url == config.llm.base_url
    assert ops_config.seed_concepts == ("CS/AI", "Math")
    assert ops_config.budget == Budget(max_nodes=5)
    assert ops_config.target_dist == TargetDist(
        domains={"CS/AI": 2.0}, granularity_by_depth={1: 3.0}
    )
    assert ops_config.embed_model == "nomic-embed-text"
    assert ops_config.embed_base_url == "http://localhost:11434/v1"
    assert ops_config.embed_api_key == "ollama"
    assert ops_config.fetch_timeout == 30.0
    assert ops_config.search_backend == {"endpoint": "https://serpapi.com/search"}
    assert ops_config.code_exec_verifier is None


def test_coerce_helpers_reject_bad_shapes() -> None:
    with pytest.raises(TypeError):
        _coerce_budget(["max_nodes"])
    with pytest.raises(ValueError):
        Budget(max_nodes=-1)
    with pytest.raises(ValueError, match="unknown key"):
        _coerce_target_dist({"domians": {}})  # typo guard (Alg-6 safety)
    with pytest.raises(TypeError):
        _coerce_target_dist(7)


def test_method_config_resolution_env_and_overrides(monkeypatch) -> None:
    monkeypatch.setenv("TOOLSYNTH__N_TASKS", "4")
    monkeypatch.setenv("TOOLSYNTH__P_JOINT", "0.5")
    config = K3KGConfig.load({"sequential": True})
    assert config.n_tasks == 4
    assert config.p_joint == 0.5
    assert config.sequential is True


def test_method_config_resolution_local_keys() -> None:
    local = {
        "N_TASKS": 6,
        "SEED_CONCEPTS": ["Physics"],
        "BUDGET": {"max_expansions": 2},
        "EMBED_MODEL": "text-embedding-3-small",
    }
    config = K3KGConfig.load(local=local)
    assert config.n_tasks == 6
    assert config.seed_concepts == ["Physics"]
    assert config.budget == {"max_expansions": 2}
    assert config.embed_model == "text-embedding-3-small"


def test_cli_overrides_mapping() -> None:
    args = SimpleNamespace(
        n_tasks=3,
        seed_concepts="CS/AI, Math",
        seed=7,
        sequential=True,
        store="",
        out="/tmp/x.jsonl",
    )
    overrides = K3KGPipeline.overrides_from_args(args)
    assert overrides == {
        "n_tasks": 3,
        "seed_concepts": ["CS/AI", "Math"],
        "seed": 7,
        "sequential": True,
        "graph_store_dir": None,  # empty --store = cold start
        "out": "/tmp/x.jsonl",
    }
    # Flags left at their argparse defaults contribute nothing.
    empty = SimpleNamespace(
        n_tasks=None, seed_concepts=None, seed=None,
        sequential=False, store=None, out=None,
    )
    assert K3KGPipeline.overrides_from_args(empty) == {}


def test_registry_lists_k3_kg() -> None:
    assert "k3-kg" in list_methods()
    assert get_method_cls("k3-kg") is K3KGPipeline
