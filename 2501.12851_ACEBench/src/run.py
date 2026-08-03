"""Unified CLI entry: ``python -m src.run --mode {construct|special|agent|grade|overall}``.

The package is a *library* of reviewed functions (``build_normal_data``,
``run_scenario``, ``benchmark_report``, ``overall_accuracy`` ...), each a
separate entry point with no dispatch between them, and even the most complete
constructor (``build_normal_data``) does not chain stage-1 API synthesis (the
pool is a required argument). This module is a **thin wrapper** that chains
each pipeline end-to-end behind one ``--mode`` switch, auto-loads
``config.local.py`` for the DeepSeek key, and writes JSONL/JSON artifacts that
the next mode consumes::

    construct  -> out/construct.jsonl   (verified Normal instances)
    special    -> out/special.jsonl     (verified Special instances)
    agent      -> out/agent.jsonl       (per-scenario EA/PA + dialogue)
    grade      -> out/grade.jsonl       (offline re-scoring of instances+outputs)
    overall    -> out/overall.json      (Table-2 row, √-weighted Overall)

so ``construct -> grade -> overall`` (with ``agent``) forms one end-to-end
chain. **No existing module is modified** — this file only imports and composes
already-reviewed functions (see the table in the plan / module map). It depends
on nothing but the stdlib + ``src.*`` (the package keeps ``openai`` as its only
third-party import; the CLI uses ``argparse``).

Client resolution order (``_resolve_client_args``): ``--api-key`` /
``--base-url`` / ``--model`` flags > ``$DEEPSEEK_API_KEY`` > ``config.local.py``
(``DEFAULT_API_KEY`` / ``DEFAULT_BASE_URL`` / ``DEFAULT_MODEL``) >
``src.llm`` defaults. ``grade`` and ``overall`` are offline and build no client.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import os
import traceback
from pathlib import Path
from typing import Any

# ----------------------------------------------------------------------------
# config + client resolution
# ----------------------------------------------------------------------------
def _load_config_file(path: str) -> dict[str, str]:
    """Exec ``config.local.py`` (if present) and return its ``DEFAULT_*`` strings.

    The user's local config is a flat ``DEFAULT_API_KEY`` / ``DEFAULT_BASE_URL``
    / ``DEFAULT_MODEL`` module kept out of version control. Returns ``{}`` when
    the file is absent (so callers fall through to env / defaults).
    """
    p = Path(path)
    if not p.is_file():
        return {}
    spec = importlib.util.spec_from_file_location("_acebench_config_local", str(p))
    if spec is None or spec.loader is None:
        return {}
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # noqa: S302 - trusted local user config
    out: dict[str, str] = {}
    for key in ("DEFAULT_API_KEY", "DEFAULT_BASE_URL", "DEFAULT_MODEL"):
        value = getattr(module, key, None)
        if isinstance(value, str) and value.strip():
            out[key] = value
    return out


def _resolve_client_args(args: argparse.Namespace) -> tuple[str, str, str]:
    """Resolve ``(api_key, base_url, model)`` flag > env > config.local.py > defaults."""
    from src.llm import API_KEY_ENV_VAR, DEFAULT_BASE_URL, DEFAULT_MODEL

    cfg = _load_config_file(args.config)
    api_key = (
        args.api_key
        or os.environ.get(API_KEY_ENV_VAR, "")
        or cfg.get("DEFAULT_API_KEY", "")
    )
    base_url = args.base_url or cfg.get("DEFAULT_BASE_URL", DEFAULT_BASE_URL)
    model = args.model or cfg.get("DEFAULT_MODEL", DEFAULT_MODEL)
    return api_key, base_url, model


def _build_client(args: argparse.Namespace):
    """Build the DeepSeek client from resolved args (used by construct/special/agent)."""
    from src.llm import build_client

    api_key, base_url, _ = _resolve_client_args(args)
    if not api_key:
        raise SystemExit(
            "No DeepSeek API key: pass --api-key, set $DEEPSEEK_API_KEY, or put "
            "DEFAULT_API_KEY in config.local.py")
    return build_client(api_key=api_key, base_url=base_url)


# ----------------------------------------------------------------------------
# JSONL / JSON I/O
# ----------------------------------------------------------------------------
def _write_jsonl(path: str, records) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")


def _read_jsonl(path: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _read_json(path: str) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: str, obj: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)


# ----------------------------------------------------------------------------
# 1. construct — Normal data, full pipeline (synthesis -> instance -> inspect)
# ----------------------------------------------------------------------------
async def _mode_construct(args: argparse.Namespace) -> None:
    """synthesize_api_pool -> build_normal_data x N (chains graph+candidates+
    dialogue+quality internally). Closes the stage-1 gap build_normal_data
    leaves open (pool was a required arg)."""
    from src.data.api_synthesis import synthesize_api_pool
    from src.data.normal import build_normal_data

    client = _build_client(args)
    _, _, model = _resolve_client_args(args)
    pool = await synthesize_api_pool(
        client, target_size=args.pool_size, model=model)
    print(f"[construct] synthesized pool: {len(pool)} APIs")
    if args.emit_pool:
        _write_jsonl(args.emit_pool, pool)
        print(f"[construct] wrote pool -> {args.emit_pool}")

    languages = tuple(args.languages)
    records: list[dict[str, Any]] = []
    for i in range(args.n):
        try:
            res = await build_normal_data(
                args.subcategory, pool=pool, client=client,
                languages=languages, inspect=not args.no_inspect,
                n_judges=args.n_judges)
        except Exception as exc:  # noqa: BLE001 - one bad draw must not kill the run
            print(f"[construct] instance {i} FAILED {type(exc).__name__}: {exc}")
            continue
        for lang, inst in (res.get("instances") or {}).items():
            reference = {**(inst.get("reference") or {}), "language": lang}
            rec = {**inst, "reference": reference,
                   "_subcategory": res.get("subcategory"),
                   "_classification_fell_back": res.get("classification_fell_back")}
            records.append(rec)
        quality = res.get("quality") or {}
        passed = (all((v or {}).get("pass") for v in quality.values())
                  if quality else None)
        print(f"[construct] instance {i}: {len(res.get('instances') or {})} "
              f"lang(s) quality_pass={passed} fell_back={res.get('classification_fell_back')}")
    _write_jsonl(args.out, records)
    print(f"[construct] wrote {len(records)} instance-language records -> {args.out}")


# ----------------------------------------------------------------------------
# 2. special — Special data + quality inspection (wired in here; absent today)
# ----------------------------------------------------------------------------
_DEFAULT_SEED_TOOL: dict[str, Any] = {
    "name": "calculate_triangle_area",
    "description": "Given the base and height of a triangle, calculate its area.",
    "parameters": {
        "type": "object",
        "properties": {
            "base": {"type": "number", "description": "The base length."},
            "height": {"type": "number", "description": "The height."},
        },
        "required": ["base", "height"],
    },
}


def _special_tool_defs(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Tool definitions to drive Incomplete/Error construction."""
    if args.pool:
        pool = _read_jsonl(args.pool)
        return pool or [_DEFAULT_SEED_TOOL]
    if args.seed_tool and args.seed_tool.endswith(".json"):
        return [_read_json(args.seed_tool)]
    return [_DEFAULT_SEED_TOOL]


async def _mode_special(args: argparse.Namespace) -> None:
    """build_special_data x N -> automated_quality_inspection (the Special arm
    never calls the latter today; this wires it for parity with Normal)."""
    from src.data.construction import build_irrelevant_instance, build_special_data
    from src.data.quality import automated_quality_inspection

    records: list[dict[str, Any]] = []
    if args.category == "irrelevant":
        if not args.from_normal:
            raise SystemExit(
                "special --category irrelevant requires --from-normal <normal.jsonl> "
                "(produce it with: python -m src.run --mode construct ...)")
        normals = _read_jsonl(args.from_normal)[: args.n]
        for i, normal in enumerate(normals):
            try:
                inst = build_irrelevant_instance(normal)
            except Exception as exc:  # noqa: BLE001
                print(f"[special] irrelevant {i} FAILED {type(exc).__name__}: {exc}")
                continue
            records.append(inst)
            print(f"[special] irrelevant {i}: removed_apis="
                  f"{inst['reference'].get('removed_apis')}")
    else:  # incomplete / error
        client = _build_client(args)
        tools = _special_tool_defs(args)
        for i in range(args.n):
            tool = tools[i % len(tools)]
            try:
                inst = await build_special_data(
                    args.category, tool_definition=tool, client=client)
            except Exception as exc:  # noqa: BLE001
                print(f"[special] {args.category} {i} FAILED {type(exc).__name__}: {exc}")
                continue
            quality: Any = None
            if not args.no_inspect:
                try:
                    quality = await automated_quality_inspection(
                        inst, client, n_judges=args.n_judges)
                except Exception as exc:  # noqa: BLE001
                    quality = {"pass": None, "error": str(exc)}
            records.append({**inst, "_quality": quality})
            print(f"[special] {args.category} {i}: expected="
                  f"{inst['reference'].get('expected')} quality_pass="
                  f"{(quality or {}).get('pass')}")
    _write_jsonl(args.out, records)
    print(f"[special] wrote {len(records)} records -> {args.out}")


# ----------------------------------------------------------------------------
# 3. agent — run_scenario x scenarios x repeats -> summarize (Table 4)
# ----------------------------------------------------------------------------
async def _mode_agent(args: argparse.Namespace) -> None:
    """run_scenario (sandbox + Alg-7 dialogue + Alg-3/4 grade, one call) over the
    selected scenarios, then summarize_agent_results for the Table-4 columns."""
    from src.agent.runner import run_scenario
    from src.eval.benchmark import summarize_agent_results
    from src.sandbox.scenarios import ScenarioRegistry

    print("[agent] WARNING: build_task() task refs are PLACEHOLDERS (Figure 28 is "
          "an image, not transcribed) -- EA/PA validate the live wiring, they are "
          "not paper-comparable until a real Figure-28 prompt + tasks are supplied.")
    client = _build_client(args)
    _, _, model = _resolve_client_args(args)
    user_sim = args.user_sim_model or model
    names = args.scenario if args.scenario else ScenarioRegistry.names()
    records: list[dict[str, Any]] = []
    for name in names:
        for r in range(args.repeats):
            try:
                res = await run_scenario(
                    name, client,
                    assistant_model=model, user_sim_model=user_sim,
                    max_turns=args.max_turns, max_tool_rounds=args.max_tool_rounds)
            except Exception as exc:  # noqa: BLE001
                print(f"[agent] {name}#{r} FAILED {type(exc).__name__}: {exc}")
                traceback.print_exc()
                continue
            records.append(res)
            pa = res["process_acc"]
            pa_s = f"{pa:.3f}" if isinstance(pa, (int, float)) else str(pa)
            print(f"[agent] {name}#{r} EA={res['end_to_end_acc']} PA={pa_s} "
                  f"err={res['error_kind']} tool_exhausted={res['tool_rounds_exhausted']}")
    summary = summarize_agent_results(records)
    _write_jsonl(args.out, records)
    summary_path = str(Path(args.out).with_suffix(".summary.json"))
    _write_json(summary_path, summary)
    print(f"[agent] wrote {len(records)} records -> {args.out}")
    print(f"[agent] summary -> {summary_path}: Acc_Agent={summary.get('Acc_Agent')}")


# ----------------------------------------------------------------------------
# 4. grade — offline re-scoring of (instances, model outputs)
# ----------------------------------------------------------------------------
async def _mode_grade(args: argparse.Namespace) -> None:
    """Split records by reference.defect_type (None=Normal, else Special),
    grade with Alg-1/2, write per-instance grades + category accuracies. Offline."""
    from src.eval.benchmark import grade_normal_instances, grade_special_instances

    if not args.instances:
        raise SystemExit("grade requires --instances <jsonl>")
    records = _read_jsonl(args.instances)
    if args.outputs:
        outs = _read_jsonl(args.outputs)
        if len(outs) != len(records):
            raise SystemExit(
                f"--outputs ({len(outs)}) and --instances ({len(records)}) differ in length")
        for rec, o in zip(records, outs):
            rec["model_output"] = o.get("model_output") if isinstance(o, dict) else str(o)

    normal_inst: list[dict[str, Any]] = []
    normal_out: list[str] = []
    special_inst: list[dict[str, Any]] = []
    special_out: list[str] = []
    for rec in records:
        mo = rec.get("model_output")
        if mo is None:
            raise SystemExit(
                "grade: record missing 'model_output' (embed it or pass --outputs)")
        reference = rec.get("reference") or {}
        defect = reference.get("defect_type") if isinstance(reference, dict) else None
        if defect:
            special_inst.append(rec)
            special_out.append(mo)
        else:
            normal_inst.append(rec)
            normal_out.append(mo)

    graded: list[dict[str, Any]] = []
    if normal_inst:
        ng = grade_normal_instances(normal_inst, normal_out)
        graded.extend(ng)
        acc = sum(g["accuracy"] for g in ng) / len(ng)
        print(f"[grade] Normal : {len(ng)} instances, Acc={acc:.3f}")
    if special_inst:
        sg = grade_special_instances(special_inst, special_out)
        graded.extend(sg)
        acc = sum(g["accuracy"] for g in sg) / len(sg)
        print(f"[grade] Special: {len(sg)} instances, Acc={acc:.3f}")
    if not graded:
        raise SystemExit("grade: nothing to grade (no records / no model_output)")
    _write_jsonl(args.out, graded)
    print(f"[grade] wrote {len(graded)} graded records -> {args.out}")


# ----------------------------------------------------------------------------
# 5. overall — combine the three category results into one Table-2 row
# ----------------------------------------------------------------------------
async def _mode_overall(args: argparse.Namespace) -> None:
    """benchmark_report over the (graded) Normal/Special/Agent artifacts. Any
    subset is fine -- aggregate_normal([]) -> 0.0 with n=0, so a missing
    category just contributes zero √-weight (Appendix E)."""
    from src.eval.benchmark import benchmark_report

    normal = _read_jsonl(args.normal_graded) if args.normal_graded else []
    special = _read_jsonl(args.special_graded) if args.special_graded else []
    agent = _read_jsonl(args.agent_results) if args.agent_results else []
    if not (normal or special or agent):
        raise SystemExit(
            "overall: pass at least one of --normal-graded / --special-graded / "
            "--agent-results")
    report = benchmark_report(normal, special, agent)
    _write_json(args.out, report)
    print(f"[overall] Overall={report.get('Overall')}  "
          f"Normal={report.get('Acc_Normal')} Special={report.get('Acc_Special')} "
          f"Agent={report.get('Acc_Agent')}  "
          f"(n={report.get('n_normal')}/{report.get('n_special')}/{report.get('n_agent')})")
    print(f"[overall] wrote report -> {args.out}")


# ----------------------------------------------------------------------------
# argparse + dispatch
# ----------------------------------------------------------------------------
_MODE_DEFAULT_OUT = {
    "construct": "out/construct.jsonl",
    "special": "out/special.jsonl",
    "agent": "out/agent.jsonl",
    "grade": "out/grade.jsonl",
    "overall": "out/overall.json",
}


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m src.run",
        description="ACEBench unified entry -- mode-dispatched pipeline runner.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--mode", required=True,
                   choices=["construct", "special", "agent", "grade", "overall"],
                   help="which pipeline to run")
    p.add_argument("--out", default=None,
                   help="output path (default out/<mode>.jsonl or .json)")
    p.add_argument("--config", default="config.local.py",
                   help="path to config.local.py for the DeepSeek key/url/model")
    # client resolution (construct / special / agent)
    p.add_argument("--api-key", default=None, help="DeepSeek API key (else env/config)")
    p.add_argument("--base-url", default=None, help="DeepSeek base URL")
    p.add_argument("--model", default=None, help="DeepSeek model (e.g. deepseek-v4-flash)")
    # construct
    p.add_argument("--subcategory", default="single_turn",
                   help="Normal subcategory (single_turn/multi_turn/similar_apis/"
                        "preference/atom_{number,enum,list,bool,object})")
    p.add_argument("--n", type=int, default=5, help="number of instances to build")
    p.add_argument("--pool-size", type=int, default=20, help="synthesized API pool size")
    p.add_argument("--languages", nargs="+", default=["en", "zh"],
                   help="bilingual languages to emit")
    p.add_argument("--no-inspect", action="store_true", help="skip Automated Quality Inspection")
    p.add_argument("--n-judges", type=int, default=3, help="LLM judges per quality check")
    p.add_argument("--emit-pool", default=None, help="also write the synthesized pool here")
    # special
    p.add_argument("--category", default="incomplete",
                   choices=["incomplete", "error", "irrelevant"],
                   help="Special defect category")
    p.add_argument("--pool", default=None, help="JSONL of tool defs for incomplete/error")
    p.add_argument("--seed-tool", default=None, help="path to a single tool-def JSON")
    p.add_argument("--from-normal", default=None,
                   help="normal.jsonl for irrelevant (use construct mode to produce)")
    # agent
    p.add_argument("--scenario", nargs="+", default=None,
                   help="scenario subset (default: all 4)")
    p.add_argument("--user-sim-model", default=None, help="user-simulator model")
    p.add_argument("--max-turns", type=int, default=8, help="outer alternation cap")
    p.add_argument("--max-tool-rounds", type=int, default=10, help="inner tool-call cap")
    p.add_argument("--repeats", type=int, default=1, help="runs per scenario")
    # grade / overall inputs
    p.add_argument("--instances", default=None, help="grade: instances JSONL")
    p.add_argument("--outputs", default=None, help="grade: parallel model-output JSONL")
    p.add_argument("--normal-graded", default=None, help="overall: graded Normal JSONL")
    p.add_argument("--special-graded", default=None, help="overall: graded Special JSONL")
    p.add_argument("--agent-results", default=None, help="overall: agent records JSONL")
    return p


async def _run(args: argparse.Namespace) -> None:
    if args.out is None:
        args.out = _MODE_DEFAULT_OUT[args.mode]
    dispatch = {
        "construct": _mode_construct,
        "special": _mode_special,
        "agent": _mode_agent,
        "grade": _mode_grade,
        "overall": _mode_overall,
    }
    await dispatch[args.mode](args)


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    asyncio.run(_run(args))


if __name__ == "__main__":
    main()
