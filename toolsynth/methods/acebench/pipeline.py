"""ACEBenchPipeline — the five-mode ``src.run`` dispatch on the framework.

Ported from ``2501.12851_ACEBench/src/run.py``: one ``--mode`` switch
chaining each pipeline end-to-end — ``construct`` / ``special`` / ``agent``
are generation flows (traced through ``ctx.stage`` with the source-paper
``Alg-X`` tags), ``grade`` / ``overall`` are offline eval flows. The mode
functions, their guards (``SystemExit`` on missing inputs) and the progress
lines (now stdlib ``logging`` at the same points, tags kept verbatim) mirror
the historical file; the JSONL/JSON I/O rides
:mod:`toolsynth.core.io` and the client resolution rides
``MethodConfig.llm`` (the historical ``--api-key`` / ``--base-url`` /
``--model`` / ``--config`` flag > ``$DEEPSEEK_API_KEY`` >
``config.local.py`` chain is now the framework's env > root
``config.local.py`` > defaults order), producing the same artifacts::

    construct  -> out/construct.jsonl   (verified Normal instances)
    special    -> out/special.jsonl     (verified Special instances)
    agent      -> out/agent.jsonl       (per-scenario EA/PA + dialogue)
    grade      -> out/grade.jsonl       (offline re-scoring of instances+outputs)
    overall    -> out/overall.json      (Table-2 row, √-weighted Overall)

so ``construct -> grade -> overall`` (with ``agent``) forms one end-to-end
chain. ``grade`` and ``overall`` are offline and build no client.
"""

from __future__ import annotations

import asyncio
import logging
import traceback
from pathlib import Path
from typing import Any, Optional

from toolsynth.core.config import LLMSettings, MethodConfig
from toolsynth.core.context import RunContext, RunResult
from toolsynth.core.io import read_json, read_jsonl, write_json, write_jsonl
from toolsynth.core.registry import register_method
from toolsynth.llm.openai_compat import AsyncOpenAICompatLLMClient, OpenAICompatLLMClient
from toolsynth.pipeline.base import BasePipeline

from .config import ACEBenchConfig

logger = logging.getLogger(__name__)

#: Historical default output per mode (``src/run.py`` ``_MODE_DEFAULT_OUT``).
_MODE_DEFAULT_OUT = {
    "construct": "out/construct.jsonl",
    "special": "out/special.jsonl",
    "agent": "out/agent.jsonl",
    "grade": "out/grade.jsonl",
    "overall": "out/overall.json",
}

#: The default seed tool driving Incomplete/Error construction when neither
#: ``--pool`` nor ``--seed-tool`` is given (verbatim from ``src/run.py``).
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


def _build_llm_client(settings: LLMSettings) -> AsyncOpenAICompatLLMClient:
    """Build the async chat client from the method config's ``llm`` block."""
    return AsyncOpenAICompatLLMClient(
        OpenAICompatLLMClient(
            base_url=settings.base_url,
            api_key=settings.api_key,
            model_id=settings.model,
            timeout=settings.timeout,
            sdk_max_retries=settings.max_retries,
        )
    )


@register_method
class ACEBenchPipeline(BasePipeline[dict]):
    """One class dispatching on ``config.mode`` (the historical ``src.run``)."""

    name = "acebench"
    config_cls = ACEBenchConfig

    def __init__(self, config: MethodConfig, *, client: Optional[Any] = None) -> None:
        super().__init__(config)
        # ``client`` is the injected async chat client (a test double, or an
        # already-built AsyncOpenAICompatLLMClient); None = build from llm.
        self._injected_client = client

    # --- abstract-process overrides ------------------------------------------

    def setup(self, ctx: RunContext) -> dict:
        config: ACEBenchConfig = self.config  # type: ignore[assignment]
        client = self._injected_client
        # ``special --category irrelevant`` builds no client either (the
        # Irrelevant rule is synchronous API removal, per the historical CLI).
        needs_client = config.mode in ("construct", "agent") or (
            config.mode == "special" and config.category != "irrelevant")
        if client is None and needs_client:
            if not config.llm.api_key:
                raise SystemExit(
                    "No DeepSeek API key: set llm.api_key (config.local.py / "
                    "OPENAI_API_KEY) or inject a client")
            client = _build_llm_client(config.llm)
        return {"client": client, "model": config.llm.model}

    def build_stages(self, ctx: RunContext):
        return []  # mode-dispatched flow: run() is overridden below

    def emit(self, state: dict, ctx: RunContext) -> list[Path]:
        out = state["out_path"]
        artifacts: list[Path] = []
        if state.get("summary") is not None:
            artifacts.append(ctx.artifact(write_json(state["summary_path"], state["summary"])))
        if state.get("report") is not None:
            artifacts.append(ctx.artifact(write_json(out, state["report"])))
        elif state.get("records") is not None:
            artifacts.append(ctx.artifact(write_jsonl(out, state["records"])))
        else:  # pragma: no cover - a mode function must produce an output
            raise SystemExit(f"{self.config.mode}: mode produced no output")
        return artifacts

    def run(self, *, ctx: Optional[RunContext] = None) -> RunResult:
        config: ACEBenchConfig = self.config  # type: ignore[assignment]
        ctx = ctx if ctx is not None else RunContext(self.config)
        state = self.setup(ctx)
        state["out_path"] = (
            Path(config.out) if config.out is not None
            else Path(_MODE_DEFAULT_OUT[config.mode])
        )
        dispatch = {
            "construct": self._mode_construct,
            "special": self._mode_special,
            "agent": self._mode_agent,
            "grade": self._mode_grade,
            "overall": self._mode_overall,
        }
        asyncio.run(dispatch[config.mode](state, ctx))
        return ctx.finalize(self.emit(state, ctx), payload=state)

    # --------------------------------------------------------------------------
    # 1. construct — Normal data, full pipeline (synthesis -> instance -> inspect)
    # --------------------------------------------------------------------------
    async def _mode_construct(self, state: dict, ctx: RunContext) -> None:
        """synthesize_api_pool -> build_normal_data x N (chains graph+candidates+
        dialogue+quality internally). Closes the stage-1 gap build_normal_data
        leaves open (pool was a required arg)."""
        from toolsynth.methods.acebench.data.api_synthesis import synthesize_api_pool
        from toolsynth.methods.acebench.data.normal import build_normal_data

        config: ACEBenchConfig = self.config  # type: ignore[assignment]
        client, model = state["client"], state["model"]
        with ctx.stage("data.api_synthesis", "Alg-9"):
            pool = await synthesize_api_pool(
                client, target_size=config.pool_size, model=model)
        logger.info("[construct] synthesized pool: %d APIs", len(pool))
        ctx.metric("pool_size", len(pool))
        if config.emit_pool:
            write_jsonl(config.emit_pool, pool)
            logger.info("[construct] wrote pool -> %s", config.emit_pool)

        languages = tuple(config.languages)
        records: list[dict[str, Any]] = []
        with ctx.stage("data.construct", "Alg-9"):
            for i in range(config.n):
                try:
                    res = await build_normal_data(
                        config.subcategory, pool=pool, client=client,
                        languages=languages, inspect=not config.no_inspect,
                        n_judges=config.n_judges)
                except Exception as exc:  # noqa: BLE001 - one bad draw must not kill the run
                    logger.warning("[construct] instance %d FAILED %s: %s",
                                   i, type(exc).__name__, exc)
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
                logger.info("[construct] instance %d: %d lang(s) quality_pass=%s "
                            "fell_back=%s",
                            i, len(res.get("instances") or {}), passed,
                            res.get("classification_fell_back"))
        state["records"] = records
        ctx.metric("n_records", len(records))
        logger.info("[construct] wrote %d instance-language records -> %s",
                    len(records), state["out_path"])

    # --------------------------------------------------------------------------
    # 2. special — Special data + quality inspection (wired in here; absent today)
    # --------------------------------------------------------------------------
    def _special_tool_defs(self, config: ACEBenchConfig) -> list[dict[str, Any]]:
        """Tool definitions to drive Incomplete/Error construction."""
        if config.pool:
            pool = read_jsonl(config.pool)
            return pool or [_DEFAULT_SEED_TOOL]
        if config.seed_tool and str(config.seed_tool).endswith(".json"):
            return [read_json(config.seed_tool)]
        return [_DEFAULT_SEED_TOOL]

    async def _mode_special(self, state: dict, ctx: RunContext) -> None:
        """build_special_data x N -> automated_quality_inspection (the Special arm
        never calls the latter today; this wires it for parity with Normal)."""
        from toolsynth.methods.acebench.data.construction import (
            build_irrelevant_instance,
            build_special_data,
        )
        from toolsynth.methods.acebench.data.quality import automated_quality_inspection

        config: ACEBenchConfig = self.config  # type: ignore[assignment]
        records: list[dict[str, Any]] = []
        with ctx.stage("data.special", "Alg-9"):
            if config.category == "irrelevant":
                if not config.from_normal:
                    raise SystemExit(
                        "special --category irrelevant requires --from-normal <normal.jsonl> "
                        "(produce it with: mode=construct ...)")
                normals = read_jsonl(config.from_normal)[: config.n]
                for i, normal in enumerate(normals):
                    try:
                        inst = build_irrelevant_instance(normal)
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("[special] irrelevant %d FAILED %s: %s",
                                       i, type(exc).__name__, exc)
                        continue
                    records.append(inst)
                    logger.info("[special] irrelevant %d: removed_apis=%s",
                                i, inst["reference"].get("removed_apis"))
            else:  # incomplete / error
                client = state["client"]
                tools = self._special_tool_defs(config)
                for i in range(config.n):
                    tool = tools[i % len(tools)]
                    try:
                        inst = await build_special_data(
                            config.category, tool_definition=tool, client=client)
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("[special] %s %d FAILED %s: %s",
                                       config.category, i, type(exc).__name__, exc)
                        continue
                    quality: Any = None
                    if not config.no_inspect:
                        try:
                            quality = await automated_quality_inspection(
                                inst, client, n_judges=config.n_judges)
                        except Exception as exc:  # noqa: BLE001
                            quality = {"pass": None, "error": str(exc)}
                    records.append({**inst, "_quality": quality})
                    logger.info("[special] %s %d: expected=%s quality_pass=%s",
                                config.category, i,
                                inst["reference"].get("expected"),
                                (quality or {}).get("pass"))
        state["records"] = records
        ctx.metric("n_records", len(records))
        logger.info("[special] wrote %d records -> %s", len(records), state["out_path"])

    # --------------------------------------------------------------------------
    # 3. agent — run_scenario x scenarios x repeats -> summarize (Table 4)
    # --------------------------------------------------------------------------
    async def _mode_agent(self, state: dict, ctx: RunContext) -> None:
        """run_scenario (sandbox + Alg-7 dialogue + Alg-3/4 grade, one call) over the
        selected scenarios, then summarize_agent_results for the Table-4 columns."""
        from toolsynth.evaluation import summarize_agent_results
        from toolsynth.environment.sandbox.scenarios import ScenarioRegistry
        from toolsynth.methods.acebench.agent.runner import run_scenario

        config: ACEBenchConfig = self.config  # type: ignore[assignment]
        logger.warning("[agent] build_task() task refs are PLACEHOLDERS (Figure 28 is "
                       "an image, not transcribed) -- EA/PA validate the live wiring, "
                       "they are not paper-comparable until a real Figure-28 prompt + "
                       "tasks are supplied.")
        client, model = state["client"], state["model"]
        user_sim = config.user_sim_model or model
        names = config.scenario if config.scenario else ScenarioRegistry.names()
        records: list[dict[str, Any]] = []
        with ctx.stage("agent.scenarios", "Alg-7"):
            for name in names:
                for r in range(config.repeats):
                    try:
                        res = await run_scenario(
                            name, client,
                            assistant_model=model, user_sim_model=user_sim,
                            max_turns=config.max_turns,
                            max_tool_rounds=config.max_tool_rounds)
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("[agent] %s#%d FAILED %s: %s",
                                       name, r, type(exc).__name__, exc)
                        logger.debug("[agent] %s#%d traceback:\n%s",
                                     name, r, traceback.format_exc())
                        continue
                    records.append(res)
                    pa = res["process_acc"]
                    pa_s = f"{pa:.3f}" if isinstance(pa, (int, float)) else str(pa)
                    logger.info("[agent] %s#%d EA=%s PA=%s err=%s tool_exhausted=%s",
                                name, r, res["end_to_end_acc"], pa_s,
                                res["error_kind"], res["tool_rounds_exhausted"])
        summary = summarize_agent_results(records)
        state["records"] = records
        state["summary"] = summary
        state["summary_path"] = state["out_path"].with_suffix(".summary.json")
        ctx.metric("n_agent", len(records))
        ctx.metric("Acc_Agent", summary.get("Acc_Agent"))
        logger.info("[agent] wrote %d records -> %s", len(records), state["out_path"])
        logger.info("[agent] summary -> %s: Acc_Agent=%s",
                    state["summary_path"], summary.get("Acc_Agent"))

    # --------------------------------------------------------------------------
    # 4. grade — offline re-scoring of (instances, model outputs)
    # --------------------------------------------------------------------------
    async def _mode_grade(self, state: dict, ctx: RunContext) -> None:
        """Split records by reference.defect_type (None=Normal, else Special),
        grade with Alg-1/2, write per-instance grades + category accuracies. Offline."""
        from toolsynth.evaluation import grade_normal_instances, grade_special_instances

        config: ACEBenchConfig = self.config  # type: ignore[assignment]
        if not config.instances:
            raise SystemExit("grade requires --instances <jsonl>")
        records = read_jsonl(config.instances)
        if config.outputs:
            outs = read_jsonl(config.outputs)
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
        with ctx.stage("eval.grade", "Alg-1/2"):
            if normal_inst:
                ng = grade_normal_instances(normal_inst, normal_out)
                graded.extend(ng)
                acc = sum(g["accuracy"] for g in ng) / len(ng)
                logger.info("[grade] Normal : %d instances, Acc=%.3f", len(ng), acc)
            if special_inst:
                sg = grade_special_instances(special_inst, special_out)
                graded.extend(sg)
                acc = sum(g["accuracy"] for g in sg) / len(sg)
                logger.info("[grade] Special: %d instances, Acc=%.3f", len(sg), acc)
            if not graded:
                raise SystemExit("grade: nothing to grade (no records / no model_output)")
        state["records"] = graded
        ctx.metric("n_graded", len(graded))
        logger.info("[grade] wrote %d graded records -> %s", len(graded), state["out_path"])

    # --------------------------------------------------------------------------
    # 5. overall — combine the three category results into one Table-2 row
    # --------------------------------------------------------------------------
    async def _mode_overall(self, state: dict, ctx: RunContext) -> None:
        """benchmark_report over the (graded) Normal/Special/Agent artifacts. Any
        subset is fine -- aggregate_normal([]) -> 0.0 with n=0, so a missing
        category just contributes zero √-weight (Appendix E)."""
        from toolsynth.evaluation import benchmark_report

        config: ACEBenchConfig = self.config  # type: ignore[assignment]
        normal = read_jsonl(config.normal_graded) if config.normal_graded else []
        special = read_jsonl(config.special_graded) if config.special_graded else []
        agent = read_jsonl(config.agent_results) if config.agent_results else []
        if not (normal or special or agent):
            raise SystemExit(
                "overall: pass at least one of --normal-graded / --special-graded / "
                "--agent-results")
        with ctx.stage("eval.overall", "Alg-5"):
            report = benchmark_report(normal, special, agent)
        state["report"] = report
        for key in ("n_normal", "n_special", "n_agent", "Acc_Normal", "Acc_Special",
                    "Acc_Agent", "Overall"):
            ctx.metric(key, report.get(key))
        logger.info("[overall] Overall=%s  Normal=%s Special=%s Agent=%s  "
                    "(n=%s/%s/%s)",
                    report.get("Overall"), report.get("Acc_Normal"),
                    report.get("Acc_Special"), report.get("Acc_Agent"),
                    report.get("n_normal"), report.get("n_special"),
                    report.get("n_agent"))
        logger.info("[overall] wrote report -> %s", state["out_path"])

    # --- CLI bridge -------------------------------------------------------------

    @classmethod
    def add_cli_args(cls, parser: Any) -> None:
        parser.add_argument("--mode", default=None,
                            choices=["construct", "special", "agent", "grade", "overall"],
                            help="which pipeline to run (required)")
        parser.add_argument("--out", default=None,
                            help="output path (default out/<mode>.jsonl or .json)")
        # construct
        parser.add_argument("--subcategory", default=None,
                            help="Normal subcategory (single_turn/multi_turn/similar_apis/"
                                 "preference/atom_{number,enum,list,bool,object})")
        parser.add_argument("--n", type=int, default=None,
                            help="number of instances to build")
        parser.add_argument("--pool-size", type=int, default=None,
                            help="synthesized API pool size")
        parser.add_argument("--languages", nargs="+", default=None,
                            help="bilingual languages to emit")
        parser.add_argument("--no-inspect", action="store_true",
                            help="skip Automated Quality Inspection")
        parser.add_argument("--n-judges", type=int, default=None,
                            help="LLM judges per quality check")
        parser.add_argument("--emit-pool", default=None,
                            help="also write the synthesized pool here")
        # special
        parser.add_argument("--category", default=None,
                            choices=["incomplete", "error", "irrelevant"],
                            help="Special defect category")
        parser.add_argument("--pool", default=None, help="JSONL of tool defs for incomplete/error")
        parser.add_argument("--seed-tool", default=None, help="path to a single tool-def JSON")
        parser.add_argument("--from-normal", default=None,
                            help="normal.jsonl for irrelevant (use construct mode to produce)")
        # agent
        parser.add_argument("--scenario", nargs="+", default=None,
                            help="scenario subset (default: all 4)")
        parser.add_argument("--user-sim-model", default=None, help="user-simulator model")
        parser.add_argument("--max-turns", type=int, default=None, help="outer alternation cap")
        parser.add_argument("--max-tool-rounds", type=int, default=None,
                            help="inner tool-call cap")
        parser.add_argument("--repeats", type=int, default=None, help="runs per scenario")
        # grade / overall inputs
        parser.add_argument("--instances", default=None, help="grade: instances JSONL")
        parser.add_argument("--outputs", default=None, help="grade: parallel model-output JSONL")
        parser.add_argument("--normal-graded", default=None, help="overall: graded Normal JSONL")
        parser.add_argument("--special-graded", default=None, help="overall: graded Special JSONL")
        parser.add_argument("--agent-results", default=None, help="overall: agent records JSONL")

    @classmethod
    def overrides_from_args(cls, args: Any) -> dict[str, Any]:
        return {
            k: v
            for k, v in {
                "mode": getattr(args, "mode", None),
                "out": getattr(args, "out", None),
                "subcategory": getattr(args, "subcategory", None),
                "n": getattr(args, "n", None),
                "pool_size": getattr(args, "pool_size", None),
                "languages": getattr(args, "languages", None),
                "no_inspect": getattr(args, "no_inspect", None) or None,
                "n_judges": getattr(args, "n_judges", None),
                "emit_pool": getattr(args, "emit_pool", None),
                "category": getattr(args, "category", None),
                "pool": getattr(args, "pool", None),
                "seed_tool": getattr(args, "seed_tool", None),
                "from_normal": getattr(args, "from_normal", None),
                "scenario": getattr(args, "scenario", None),
                "user_sim_model": getattr(args, "user_sim_model", None),
                "max_turns": getattr(args, "max_turns", None),
                "max_tool_rounds": getattr(args, "max_tool_rounds", None),
                "repeats": getattr(args, "repeats", None),
                "instances": getattr(args, "instances", None),
                "outputs": getattr(args, "outputs", None),
                "normal_graded": getattr(args, "normal_graded", None),
                "special_graded": getattr(args, "special_graded", None),
                "agent_results": getattr(args, "agent_results", None),
            }.items()
            if v is not None
        }


__all__ = ["ACEBenchPipeline"]
