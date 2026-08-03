"""End-to-end run entry point: ``python -m k2_agentic.runner.run``.

Assembles a :class:`~k2_agentic.pipeline.PipelineDeps` with the DeepSeek
adapters + local Qwen StudentModel, then drives the real method pipeline
:func:`~k2_agentic.pipeline.kimi_k2_agentic_synthesis` and dumps the accepted
SFT corpus as JSONL.

Inputs are explicit on the command line (``--help`` lists them all); precedence
for every knob is **CLI > env > src/config.local.py > default**. The seed data
(API docs + github_repos) is read from a JSON file — ``src/sample_seed.json`` by
default, or any path passed via ``--seed`` — instead of being hardcoded.

Two runtime smoke overrides (the method source is NOT modified):

* ``ingest_real_mcp.TARGETS_REAL = 0`` — the paper's 3000-real-tool floor is
  unreachable at small scale; with ``github_repos=[]`` Alg-3 returns nothing,
  so the repo is 100% synthetic. Lowering the floor lets the driver run.
* ``pipeline.rejection_sample`` is wrapped to log every rollout (accepted +
  rejected) to ``debug_path``, so an empty corpus is diagnosable.
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import sys
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from k2_agentic.adapters import QwenStudentModel, build_deepseek_adapters
from k2_agentic.llm_client import OpenAICompatibleLLMClient
from k2_agentic.pipeline import PipelineDeps, kimi_k2_agentic_synthesis
from k2_agentic.runner.config import RunConfig
from k2_agentic.runner.fixtures import FakeK8sSandbox, load_seed

# Rollouts seen by the wrapped rejection_sample: list of (accepted, traj).
_ROLLOUTS: list[tuple[bool, Any]] = []

# Intermediate-stage logger (JSONL); installed by _install_stage_logging.
_LOG: "StageLog | None" = None


class StageLog:
    """Append-only JSONL log of every stage's artifacts, flushed per line.

    One record per stage-function call: ``{"stage", "alg", "func", <payload>}``.
    Read it as a timeline of what each stage produced (tools / agents / tasks /
    trajectories / judge votes) — the intermediate output ``corpus.jsonl`` and
    ``debug/rollouts.jsonl`` do NOT capture.
    """

    def __init__(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(path, "w", encoding="utf-8")

    def event(self, stage: str, alg: str, func: str, **payload: Any) -> None:
        rec: dict[str, Any] = {"stage": stage, "alg": alg, "func": func}
        rec.update(_jsonable(payload))
        self._fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()


def _jsonable(o: Any) -> Any:
    """Recursively turn pydantic models / dataclasses / seqs / dicts into JSON."""
    if isinstance(o, BaseModel):
        try:
            return _jsonable(o.model_dump(mode="json"))
        except Exception:
            return str(o)
    if dataclasses.is_dataclass(o) and not isinstance(o, type):
        return {f.name: _jsonable(getattr(o, f.name)) for f in dataclasses.fields(o)}
    if isinstance(o, (list, tuple, set)):
        return [_jsonable(x) for x in o]
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    return o


def _default_seed_path() -> str:
    """The bundled seed file: ``src/sample_seed.json`` (next to the package)."""
    import k2_agentic

    return str(Path(k2_agentic.__file__).resolve().parent.parent / "sample_seed.json")


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m k2_agentic.runner.run",
        description=(
            "Run the K2-agentic synthesis pipeline end-to-end (DeepSeek + local "
            "Qwen). Every flag overrides env > src/config.local.py > default."
        ),
    )
    # inputs
    p.add_argument(
        "--seed", default=None,
        help="path to seed JSON {api_docs, github_repos} (default: src/sample_seed.json)",
    )
    p.add_argument(
        "--config", default=None,
        help="path to config.local.py (default: src/config.local.py)",
    )
    # connection / models
    p.add_argument("--base-url", default=None, help="OpenAI-compatible endpoint")
    p.add_argument("--api-key", default=None, help="DeepSeek API key")
    p.add_argument("--model", default=None, help="DeepSeek model id (default: deepseek-v4-flash)")
    p.add_argument("--qwen-path", default=None, help="local StudentModel checkpoint path")
    # scale
    p.add_argument("--targets", type=int, default=None, help="Alg-6 target tool count (default: 20)")
    p.add_argument("--agents", type=int, default=None, help="n_agents (default: 2)")
    p.add_argument("--tasks-per-agent", type=int, default=None, help="default: 1")
    p.add_argument("--traj-per-task", type=int, default=None, help="K rollouts per task (default: 1)")
    p.add_argument("--max-turns", type=int, default=None, help="rollout turn cap (default: 3)")
    p.add_argument("--max-tool-steps", type=int, default=None, help="per-turn tool-call cap (default: 3)")
    p.add_argument("--m", type=int, default=None, help="Alg-6 candidate budget (default: 200)")
    # doc-UNRESOLVED scalars
    p.add_argument("--coverage-balance-ratio", type=float, default=None, help="Alg-6 balance band (default: 0.5)")
    p.add_argument("--tau-process-accuracy", type=float, default=None, help="Alg-13 PA gate (default: 0.5)")
    p.add_argument("--loss-lower", type=float, default=None, help="Alg-9 H_M lower (default: 1.0)")
    p.add_argument("--loss-upper", type=float, default=None, help="Alg-9 H_M upper (default: 3.0)")
    # adapter knobs
    p.add_argument("--teacher-temperature", type=float, default=None, help="default: 0.7")
    p.add_argument("--device", default=None, help="Qwen device (default: cpu)")
    # output
    p.add_argument("--out", default=None, help="accepted-corpus JSONL path (default: corpus.jsonl)")
    p.add_argument("--debug", default=None, help="all-rollouts JSONL path (default: debug/rollouts.jsonl)")
    p.add_argument("--log", default=None, help="intermediate-stage JSONL log path (default: debug/stages.jsonl)")
    return p


def build_pipeline_deps(cfg: RunConfig, seed: dict[str, list[str]]) -> PipelineDeps:
    """Wire every protocol + external input + scalar into one PipelineDeps."""
    client = OpenAICompatibleLLMClient(cfg.base_url, cfg.api_key, cfg.model)
    adapters = build_deepseek_adapters(client, teacher_temperature=cfg.teacher_temperature)
    student = QwenStudentModel(cfg.qwen_path, device=cfg.device)
    return PipelineDeps(
        # external data sources, read from the seed file (Alg-3 inert when empty)
        github_repos=seed["github_repos"],
        api_related_docs=seed["api_docs"],
        # the local StudentModel (NOT a chat protocol)
        student_model=student,
        k8s_sandbox=FakeK8sSandbox(),
        # doc-UNRESOLVED scalars
        loss_lower=cfg.loss_lower,
        loss_upper=cfg.loss_upper,
        coverage_balance_ratio=cfg.coverage_balance_ratio,
        tau_process_accuracy=cfg.tau_process_accuracy,
        n_traj_per_task=cfg.n_traj_per_task,
        max_turns=cfg.max_turns,
        max_tool_steps=cfg.max_tool_steps,
        n_tasks_per_agent=cfg.n_tasks_per_agent,
        m=cfg.m,
        # scale
        n_agents=cfg.n_agents,
        targets=cfg.targets,
        # the 8 DeepSeek chat-style protocols
        **adapters,
    )


def _apply_smoke_overrides() -> None:
    """Lower the real-MCP floor + wrap rejection_sample to log rollouts."""
    # ``ingest_real_mcp`` the FUNCTION shadows the submodule on the
    # ``stage1`` package namespace (by design — see stage1/__init__.py), so
    # ``import ... as`` would bind the function, not the module. Patch the
    # module global via sys.modules so the function (which reads its own
    # module global TARGETS_REAL at call time) sees the lowered floor.
    sys.modules["k2_agentic.stage1.ingest_real_mcp"].TARGETS_REAL = 0

    # Alg-6 embedding backbone stand-in. The method uses sentence-transformers
    # ``all-mpnet-base-v2``, which downloads from Hugging Face on first use —
    # unreachable on some networks. For the smoke we substitute a local TF-IDF
    # embedding (scikit-learn, already installed): same dedup/coverage role, no
    # download. To use the real embedding instead, make HF reachable and delete
    # this patch (method source is unchanged either way).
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

    # Expression-evaluator safety net. The simulator (Alg-11) evaluates
    # LLM-generated preconditions / effect value_exprs / failure triggers in a
    # strict sandbox; an uncurated expression (a dict literal, a missing key, a
    # disallowed attribute, ...) raises PredicateError and would crash the whole
    # multi-minute run. Wrap the eval functions the simulator actually calls so
    # a bad expression degrades to a safe default (value_expr -> None, predicate
    # -> False) instead of aborting. The real method would validate specs
    # upfront; this keeps an uncurated smoke runnable (method source unchanged).
    import k2_agentic.schemas.predicates as _pred  # noqa: WPS433
    import k2_agentic.stage3.world_model as _wm  # noqa: WPS433

    _orig_value_expr = _pred.eval_value_expr
    _orig_predicate = _pred.eval_predicate

    def _safe_value_expr(expr: Any, state: Any, args: Any, obs: Any = None, outcome: Any = None) -> Any:
        try:
            return _orig_value_expr(expr, state, args, obs=obs, outcome=outcome)
        except Exception:
            return None

    def _safe_predicate(expr: Any, state: Any, args: Any) -> bool:
        try:
            return _orig_predicate(expr, state, args)
        except Exception:
            return False

    _pred.eval_value_expr = _safe_value_expr
    _pred.eval_predicate = _safe_predicate
    # world_model imported these names directly into its own namespace.
    _wm.eval_value_expr = _safe_value_expr
    _wm.eval_predicate = _safe_predicate

    # The driver references rejection_sample as a pipeline-module global, so
    # patch that namespace (not the defining module).
    import k2_agentic.pipeline as pipe_mod

    _orig = pipe_mod.rejection_sample

    def _logging(traj: Any, judge: Any, *args: Any, **kwargs: Any) -> bool:
        verdict = _orig(traj, judge, *args, **kwargs)
        _ROLLOUTS.append((verdict, traj))
        return verdict

    pipe_mod.rejection_sample = _logging


def _install_stage_logging(deps: PipelineDeps, log_path: str) -> None:
    """Wrap each stage entry point to append its artifact to a JSONL log.

    Hooks the driver's stage functions on the ``pipeline`` module namespace
    (where the driver resolves them at call time) plus the judge's
    ``sub_query`` for granular Alg-13 votes. Method source is untouched; this
    is pure runtime instrumentation, sibling to :func:`_apply_smoke_overrides`.
    """
    global _LOG
    _LOG = StageLog(log_path)
    pipe = sys.modules["k2_agentic.pipeline"]

    def _wrap(name: str, stage: str, alg: str, key: str) -> None:
        orig = getattr(pipe, name)

        @functools.wraps(orig)
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            res = orig(*args, **kwargs)
            try:
                _LOG.event(stage, alg, name, **{key: res})
            except Exception as exc:  # never let logging break the run
                _LOG.event(stage, alg, name, _log_error=f"{type(exc).__name__}: {exc}")
            return res

        setattr(pipe, name, wrapped)

    _wrap("ingest_real_mcp", "1", "Alg-3", "real_tools")
    _wrap("build_context_tree", "1", "Alg-4", "context_tree")
    _wrap("synthesize_tools", "1", "Alg-5", "synth_tools")
    _wrap("assemble_repository", "1", "Alg-6", "repo")
    _wrap("generate_agents", "2", "Alg-8", "agents")
    _wrap("generate_tasks", "2", "Alg-9", "tasks")
    _wrap("generate_trajectory", "3", "Alg-12", "trajectory")

    # Stage 4 — verdict per trajectory. rejection_sample is already wrapped by
    # _apply_smoke_overrides to feed _ROLLOUTS; wrap once more to log the verdict.
    _orig_rs = pipe.rejection_sample

    @functools.wraps(_orig_rs)
    def _rs(traj: Any, judge: Any, *args: Any, **kwargs: Any) -> bool:
        verdict = _orig_rs(traj, judge, *args, **kwargs)
        try:
            _LOG.event(
                "4", "Alg-13", "rejection_sample",
                verdict=verdict, task=traj.task.instruction, final_state=traj.final_state,
            )
        except Exception:
            pass
        return verdict

    pipe.rejection_sample = _rs

    # Stage 4 granular — each judge sub-query vote.
    _orig_sq = deps.judge.sub_query

    @functools.wraps(_orig_sq)
    def _sq(traj: Any, query: Any, *args: Any, **kwargs: Any) -> Any:
        vote = _orig_sq(traj, query, *args, **kwargs)
        try:
            _LOG.event("4", "Alg-13", "Judge.sub_query", query=query, verdict=vote)
        except Exception:
            pass
        return vote

    deps.judge.sub_query = _sq


def _traj_to_record(traj: Any) -> dict[str, Any]:
    return {
        "task": traj.task.instruction,
        "domain": traj.task.domain,
        "difficulty": traj.task.rubric.difficulty,
        "n_messages": len(traj.messages),
        "final_state": traj.final_state.vars,
        "messages": [{"role": m.role, "content": m.content} for m in traj.messages],
    }


def _dump(path: str, records: list[dict[str, Any]]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, default=str, ensure_ascii=False) + "\n")


def main() -> int:
    args = _build_arg_parser().parse_args()
    cfg = RunConfig.from_env(args)

    seed_path = args.seed or _default_seed_path()
    seed = load_seed(seed_path)

    _apply_smoke_overrides()

    print(
        f"[run] model={cfg.model} targets={cfg.targets} agents={cfg.n_agents} "
        f"tasks/agent={cfg.n_tasks_per_agent} K={cfg.n_traj_per_task} "
        f"max_turns={cfg.max_turns} student={cfg.qwen_path}\n"
        f"[run] seed={seed_path} ({len(seed['api_docs'])} api_docs, "
        f"{len(seed['github_repos'])} github_repos) -> {cfg.out_path}",
        flush=True,
    )

    deps = build_pipeline_deps(cfg, seed)
    _install_stage_logging(deps, cfg.log_path)
    print(f"[run] stage log -> {cfg.log_path}", flush=True)

    corpus = kimi_k2_agentic_synthesis(deps)

    # Accepted corpus -> corpus.jsonl
    _dump(cfg.out_path, [_traj_to_record(t) for t in corpus])
    # Every rollout (accepted + rejected) -> debug/rollouts.jsonl
    debug_records = []
    for accepted, traj in _ROLLOUTS:
        rec = _traj_to_record(traj)
        rec["accepted"] = accepted
        debug_records.append(rec)
    _dump(cfg.debug_path, debug_records)

    print(
        f"[run] rollouts judged: {len(_ROLLOUTS)} | accepted: {len(corpus)} "
        f"-> {cfg.out_path} (all rollouts -> {cfg.debug_path})",
        flush=True,
    )
    if not corpus:
        print(
            "[run] WARNING: empty accepted corpus. Inspect "
            f"{cfg.debug_path} for the rejected trajectories and their "
            "rubric/state to see why Alg-13 rejected them.",
            flush=True,
        )
    if _LOG is not None:
        _LOG.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
