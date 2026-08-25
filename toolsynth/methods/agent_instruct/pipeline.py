"""AgentInstructPipeline — the Figure-2 end-to-end run on the framework.

Ported from ``2407.03502_AgentInstruct``'s ``run.py`` + ``src/pipeline.py``
(the seed construction, the ``run_skill`` orchestration, ``--limit``
truncation and the JSON output format preserved exactly); the per-seed
Figure-2 loop itself is :class:`~.orchestrator.AgentInstructOrchestrator.run`
(§2 / Alg-5), traced here through ``ctx.stage`` so the run trace is uniform
across methods. The historical ``Backend`` (one raw ``openai.OpenAI`` client)
is retired: one :class:`~toolsynth.llm.BaseLLMClient` is built from the
method config (or injected) and threaded through every agent.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Iterable, Optional, Union

from toolsynth.core.config import LLMSettings, MethodConfig
from toolsynth.core.context import RunContext, RunResult
from toolsynth.core.registry import register_method
from toolsynth.llm.base import BaseLLMClient
from toolsynth.llm.openai_compat import OpenAICompatLLMClient
from toolsynth.pipeline.base import BasePipeline

from .config import AgentInstructConfig
from .orchestrator import (
    AgentInstructOrchestrator,
    SkillRegistry,
    build_default_registry,
)
from .types import Instruction, Seed

# The 3 skills wired concretely by build_default_registry (Alg-14, §2 lines
# 80-85). The other 14 Table-1 skills are [UNRESOLVED] and left for the user
# to register via SkillRegistry.register.
WIRED_SKILLS: tuple[str, ...] = ("Reading Comprehension", "Text Modification", "Tool Use")


def _build_llm_client(settings: LLMSettings) -> OpenAICompatLLMClient:
    return OpenAICompatLLMClient(
        base_url=settings.base_url,
        api_key=settings.api_key,
        model_id=settings.model,
        timeout=settings.timeout,
        sdk_max_retries=settings.max_retries,
    )


# --------------------------------------------------------------------------- #
# Instruction serialization + --limit truncation (historical run.py behavior)  #
# --------------------------------------------------------------------------- #


def instruction_to_dict(inst: Instruction) -> dict:
    """Convert an :class:`Instruction` to a JSON-serializable dict.

    Handles the paper-silent ``refined_from`` provenance key (a nested
    ``Instruction`` inside refined payloads emitted by the Refinement Flow,
    Alg-4) recursively. All other payload values are passed through unchanged
    (they are already JSON primitives / dicts / lists).
    """
    payload: dict = {}
    for key, value in inst.payload.items():
        payload[key] = (
            instruction_to_dict(value) if isinstance(value, Instruction) else value
        )
    return {"skill": inst.skill, "category": inst.category, "payload": payload}


def _apply_limit(result: dict, limit: int) -> None:
    """Truncate the instruction list(s) in ``result`` in place (for --limit)."""
    runs = result.get("runs") if isinstance(result, dict) else None
    if runs is not None:
        for run in runs:
            run["instructions"] = run["instructions"][:limit]
            run["num_instructions"] = len(run["instructions"])
    elif isinstance(result, dict) and "instructions" in result:
        result["instructions"] = result["instructions"][:limit]
        result["num_instructions"] = len(result["instructions"])


# --------------------------------------------------------------------------- #
# Seed construction (historical run.py / src.pipeline.read_seeds)              #
# --------------------------------------------------------------------------- #


def read_seeds(
    *,
    text: Union[str, None] = None,
    file_path: Union[str, None] = None,
    kind: str = "text",
) -> list[Seed]:
    """Build a seed list from inline ``text`` and/or a ``file_path``.

    * ``text`` (if given and non-blank) becomes ONE seed.
    * ``file_path`` (if given; ``"-"`` reads stdin):
        * ``kind == "code"`` -- the whole file is ONE seed (a source-code
          snippet / API description, §2.3 line 193).
        * ``kind == "text"`` -- the file is split into seeds on blank-line
          paragraph boundaries (one document per block), so a single file can
          seed multiple documents.

    Args:
        text: Optional inline seed text.
        file_path: Optional path to a seed file (``"-"`` = stdin).
        kind: ``"text"`` or ``"code"`` (§1 line 25); applied to every seed.

    Returns:
        A list of :class:`~.types.Seed` objects (possibly empty if neither
        source yields content).
    """
    seeds: list[Seed] = []
    if text is not None and text.strip():
        seeds.append(Seed(text=text, kind=kind))

    if file_path is not None:
        if file_path == "-":
            content = sys.stdin.read()
        else:
            content = Path(file_path).read_text(encoding="utf-8")
        if kind == "code":
            if content.strip():
                seeds.append(Seed(text=content, kind="code"))
        else:
            # Split on blank lines (one or more empty lines).
            blocks = [b.strip() for b in re.split(r"\n\s*\n", content) if b.strip()]
            seeds.extend(Seed(text=b, kind="text") for b in blocks)

    return seeds


@register_method
class AgentInstructPipeline(BasePipeline[dict]):
    """The AgentInstruct end-to-end run: the Figure-2 loop (§2 / Alg-5) per
    skill per seed.

    ``run()`` drives the requested skill(s) — one Table-1 name or ``"all"``
    (the 3 wired case-study skills) — over the seed collection and emits the
    historical JSON output format (``{"skill", "strategy", "num_seeds",
    "num_instructions", "instructions": [...]}``, or ``{"runs": [...]}`` for
    ``"all"``) to ``config.output``.
    """

    name = "agent-instruct"
    config_cls = AgentInstructConfig

    def __init__(
        self,
        config: MethodConfig,
        *,
        client: Optional[BaseLLMClient] = None,
        registry: Optional[SkillRegistry] = None,
    ) -> None:
        super().__init__(config)
        # ``client`` / ``registry`` are the injection seams for tests (the
        # historical ``configure_backend`` + threaded ``Backend`` path).
        self._injected_client = client
        self._injected_registry = registry

    # --- abstract-process overrides ------------------------------------------

    def setup(self, ctx: RunContext) -> dict:
        config: AgentInstructConfig = self.config  # type: ignore[assignment]
        if config.verbose:
            # progress.log() reads this at call time (historical --verbose).
            os.environ["AGENTINSTRUCT_VERBOSE"] = "1"
        client = self._injected_client
        if client is None:
            client = _build_llm_client(config.llm)
        registry = self._injected_registry
        if registry is None:
            registry = build_default_registry(
                client,
                strategy=config.strategy,
                max_turns=config.max_turns,
            )
        seeds = read_seeds(
            text=config.seed, file_path=config.seed_file, kind=config.kind
        )
        state: dict[str, Any] = {
            "client": client,
            "registry": registry,
            "seeds": seeds,
        }
        return state

    def build_stages(self, ctx: RunContext):
        return []  # non-linear Figure-2 loop: run() is overridden below

    def emit(self, state: dict, ctx: RunContext) -> list[Path]:
        config: AgentInstructConfig = self.config  # type: ignore[assignment]
        # Historical output format: json.dumps(result, indent=2,
        # ensure_ascii=False) + trailing newline written by run.py --output.
        blob = json.dumps(state["result"], indent=2, ensure_ascii=False)
        path = Path(config.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(blob + "\n", encoding="utf-8")
        return [ctx.artifact(path)]

    def run(self, *, ctx: Optional[RunContext] = None) -> RunResult:
        config: AgentInstructConfig = self.config  # type: ignore[assignment]
        ctx = ctx if ctx is not None else RunContext(self.config)
        state = self.setup(ctx)
        seed_list: list[Seed] = state["seeds"]
        registry: SkillRegistry = state["registry"]

        targets: list[str]
        if config.skill == "all":
            targets = list(WIRED_SKILLS)
        else:
            targets = [config.skill]

        def _run_one(name: str) -> dict:
            flows = registry.get(name)  # KeyError if not wired -- propagated.
            instructions = AgentInstructOrchestrator(flows).run(seed_list)
            items = [instruction_to_dict(inst) for inst in instructions]
            return {
                "skill": name,
                "strategy": config.strategy,
                "num_seeds": len(seed_list),
                "num_instructions": len(items),
                "instructions": items,
            }

        result: dict
        if len(targets) == 1:
            # Single-skill run: strict -- surface failures to the caller.
            with ctx.stage(f"skill.{targets[0]}", "Alg-5"):
                result = _run_one(targets[0])
            ctx.metric(f"num_instructions.{targets[0]}", result["num_instructions"])
        else:
            # "all": best-effort per skill so one rejection (e.g. Tool-Use on
            # a prose seed) does not abort the batch.
            runs: list[dict] = []
            for name in targets:
                try:
                    with ctx.stage(f"skill.{name}", "Alg-5"):
                        runs.append(_run_one(name))
                    ctx.metric(
                        f"num_instructions.{name}", runs[-1].get("num_instructions", 0)
                    )
                except Exception as exc:  # noqa: BLE001 -- best-effort; reported per skill
                    runs.append({"skill": name, "error": f"{type(exc).__name__}: {exc}"})
            result = {"runs": runs}

        if config.limit and config.limit > 0:
            _apply_limit(result, config.limit)

        state["result"] = result
        ctx.metric("num_seeds", len(seed_list))
        return ctx.finalize(self.emit(state, ctx), payload=state)

    # --- CLI bridge -------------------------------------------------------------

    @classmethod
    def add_cli_args(cls, parser: Any) -> None:
        parser.add_argument(
            "--skill",
            help=(
                'Skill name (Table 1), or "all" to run the 3 wired skills over '
                "the same seeds. Required unless --list-skills is given."
            ),
        )
        parser.add_argument(
            "--list-skills",
            action="store_true",
            help="Print the 17 skills (Table 1) with wired/[UNRESOLVED] status and exit.",
        )
        parser.add_argument("--seed", help="Inline seed text (becomes one seed).")
        parser.add_argument(
            "--seed-file",
            help=(
                'Path to a seed file ("-" = stdin). Text: split into seeds on '
                "blank lines; code: the whole file is one seed."
            ),
        )
        parser.add_argument(
            "--kind",
            choices=["text", "code"],
            default="text",
            help="Seed kind (§1 line 25). Default: text.",
        )
        parser.add_argument(
            "--strategy",
            choices=["retrieval", "hypothesize"],
            default="retrieval",
            help=(
                "Tool-Use API-expansion strategy (§2.3 line 193). Default: "
                "retrieval (auto-falls-back to hypothesize when no search "
                "backend is wired)."
            ),
        )
        parser.add_argument(
            "--max-turns",
            type=int,
            default=None,
            help=(
                "Tool-Use per-conversation turn cap (paper-silent; defaults to "
                "the skill's 10 when unset). Only affects Tool Use."
            ),
        )
        parser.add_argument(
            "--limit",
            type=int,
            default=0,
            help="Cap the number of instructions serialized per skill (0 = all).",
        )
        parser.add_argument(
            "--output",
            "-o",
            help="Write JSON to this file (default: the config's output path).",
        )
        parser.add_argument(
            "--verbose",
            "-v",
            action="store_true",
            help=(
                "Emit per-seed / per-flow progress to stderr (equivalent to "
                "AGENTINSTRUCT_VERBOSE=1)."
            ),
        )

    @classmethod
    def overrides_from_args(cls, args: Any) -> dict[str, Any]:
        return {
            k: v
            for k, v in {
                "skill": getattr(args, "skill", None),
                "seed": getattr(args, "seed", None),
                "seed_file": getattr(args, "seed_file", None),
                "kind": getattr(args, "kind", None),
                "strategy": getattr(args, "strategy", None),
                "max_turns": getattr(args, "max_turns", None),
                "limit": getattr(args, "limit", None),
                "output": getattr(args, "output", None),
                "verbose": getattr(args, "verbose", None) or None,
            }.items()
            if v is not None
        }

    @classmethod
    def handle_special_args(cls, args: Any) -> Union[int, None]:
        """Handle ``--list-skills`` (and the missing-``--skill`` guard).

        Returns ``0`` after handling a special flag, else ``None`` so normal
        CLI wiring proceeds (mirrors the historical ``run.py`` checks).
        """
        if getattr(args, "list_skills", False):
            wired = set(WIRED_SKILLS)
            print(f"{'#':>2}  {'skill':<42} status")
            print("-" * 80)
            for idx, name in enumerate(SkillRegistry.SKILL_NAMES, 1):
                status = (
                    "wired (runnable)"
                    if name in wired
                    else "[UNRESOLVED] (register via SkillRegistry.register)"
                )
                print(f"{idx:>2}  {name:<42} {status}")
            return 0
        if not getattr(args, "skill", None):
            print(
                "error: --skill is required (or pass --list-skills to enumerate).",
                file=sys.stderr,
            )
            return 2
        return None


__all__ = ["AgentInstructPipeline", "WIRED_SKILLS", "read_seeds", "instruction_to_dict"]
