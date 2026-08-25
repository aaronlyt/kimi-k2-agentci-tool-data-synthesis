"""SelfInstructPipeline — the iterative bootstrap (Alg-1) on the framework.

Ported from ``2212.10560_SelfInstruct/src/self_instruct/pipeline.py``
(loop logic, paper-literal ordering and docstrings preserved); the
non-linear bootstrap overrides :meth:`BasePipeline.run`, tracing each
batch through ``ctx.stage`` so the run trace is uniform across methods.

The algorithm modules (``instruction_generation`` / ``classification_
identification`` / ``instance_generation`` / ``seed`` / ``data``) are the
historical files, verbatim; the Alg-6 filter now comes from the shared
``toolsynth.verification.filters``; the backend rides the framework's
unified client through the method's Completions→Chat shim.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Optional

from toolsynth.core.config import LLMSettings, MethodConfig
from toolsynth.core.context import RunContext, RunResult
from toolsynth.core.io import write_jsonl
from toolsynth.core.registry import register_method
from toolsynth.llm.base import BaseLLMClient
from toolsynth.llm.openai_compat import OpenAICompatLLMClient
from toolsynth.core.pipeline import BasePipeline
from toolsynth.verification.filters import filter_tasks, make_rouge_scorer

from .classification_identification import is_classification_task
from .completions_shim import CompletionsLMClient
from .config import SelfInstructConfig
from .data import Instance, Task
from .instance_generation import (
    INPUT_FIRST_TABLE7_TEMPLATE,
    OUTPUT_FIRST_TABLE8_TEMPLATE,
    generate_instances_input_first,
    generate_instances_output_first,
)
from .instruction_generation import generate_instructions
from .seed import identification_exemplars, load_seed_tasks, sample_seed_instructions

# --- Alg-1 method hyperparameters (all paper-anchored, verbatim) -----------------
# §2.2 line 37: "we initiate the task pool with 175 tasks".
NUM_SEED_TASKS = 175
# §2.2 line 37: "we sample 8 task instructions from this pool as in-context examples".
NUM_INCONTEXT = 8
# §2.2 line 37: "6 are from the human-written tasks".
NUM_INCONTEXT_HUMAN = 6
# §2.2 line 37: "2 are from the model-generated tasks in previous steps".
NUM_INCONTEXT_MODEL = 2


def _build_llm_client(settings: LLMSettings) -> OpenAICompatLLMClient:
    return OpenAICompatLLMClient(
        base_url=settings.base_url,
        api_key=settings.api_key,
        model_id=settings.model,
        timeout=settings.timeout,
        sdk_max_retries=settings.max_retries,
    )


@register_method
class SelfInstructPipeline(BasePipeline[dict]):
    """The SELF-INSTRUCT iterative bootstrapping controller (§2 / Alg-1)."""

    name = "self-instruct"
    config_cls = SelfInstructConfig

    def __init__(self, config: MethodConfig, *, lm_client: Optional[Any] = None) -> None:
        super().__init__(config)
        # ``lm_client`` is the injected Completions-surface client (the
        # method shim over a framework client, or a test double).
        self._injected_client = lm_client

    # --- abstract-process overrides ------------------------------------------

    def setup(self, ctx: RunContext) -> dict:
        config: SelfInstructConfig = self.config  # type: ignore[assignment]
        client = self._injected_client
        if client is None:
            client = CompletionsLMClient(_build_llm_client(config.llm))
        state: dict[str, Any] = {
            "client": client,
            "rng": random.Random(config.rng_seed),
            "clf_exemplars": None,  # built lazily in run()
            "scorer": make_rouge_scorer(),
        }
        return state

    def build_stages(self, ctx: RunContext):
        return []  # non-linear bootstrap: run() is overridden below

    def emit(self, state: dict, ctx: RunContext) -> list[Path]:
        config: SelfInstructConfig = self.config  # type: ignore[assignment]
        records = [
            {
                "id": task.id,
                "instruction": task.instruction,
                "instances": [{"input": x, "output": y} for x, y in task.instances],
                "is_classification": task.is_classification,
                "instances_input_first": task.instances_input_first,
            }
            for task in state["machine_tasks"]
        ]
        path = write_jsonl(config.out, records)
        return [ctx.artifact(path)]

    def run(self, *, ctx: Optional[RunContext] = None) -> RunResult:
        config: SelfInstructConfig = self.config  # type: ignore[assignment]
        ctx = ctx if ctx is not None else RunContext(self.config)
        state = self.setup(ctx)
        client = state["client"]
        rng: random.Random = state["rng"]
        scorer = state["scorer"]

        # The 12 classification + 19 non-classification Table 6 exemplars
        # (§2.2 line 39), encoded verbatim from the reference repo.
        clf_exemplars, nonclf_exemplars = identification_exemplars()

        seed_path = (
            str(config.seed_path)
            if config.seed_path is not None
            else str(Path(__file__).resolve().parent / "data" / "seed_tasks.jsonl")
        )

        # Step 1: initialize the pool with the 175 seed tasks (§2.2 line 37).
        seed_tasks: list[Task] = load_seed_tasks(seed_path)
        task_pool: list[Task] = list(seed_tasks)
        machine_task_pool: list[Task] = []
        batch = 0

        # Step 2: loop while the pool is below the target size.
        while len(task_pool) < config.target:
            batch += 1
            with ctx.stage(f"bootstrap.batch_{batch}", "Alg-1"):
                # Step 2a: 8 in-context instructions (6 seed + 2 model-gen,
                # back-filled from seeds on the first iteration; shuffled).
                incontext = self._sample_incontext_instructions(
                    seed_tasks, machine_task_pool, rng
                )
                # Step 2b: instruction generation (Alg-2).
                candidate_instructions = generate_instructions(client, incontext)
                if not candidate_instructions:
                    continue
                # Step 2c: classify + instantiate each candidate (Alg-3 +
                # Alg-4/5). Paper-literal order: instances BEFORE filtering
                # (§2.2 lines 35-45 + Figure 2 line 17).
                candidate_tasks = [
                    self._build_candidate_task(
                        client, instruction, clf_exemplars, nonclf_exemplars
                    )
                    for instruction in candidate_instructions
                ]
                # Step 2d: filtering (Alg-6), incremental ROUGE-L dedup.
                survivors = filter_tasks(candidate_tasks, task_pool, scorer)
                # Step 2e: re-add survivors (§2.2 line 35).
                task_pool.extend(survivors)
                machine_task_pool.extend(survivors)
                ctx.stage_note(
                    batch=batch,
                    n_candidates=len(candidate_tasks),
                    n_survivors=len(survivors),
                    pool_size=len(task_pool),
                )

        state["machine_tasks"] = machine_task_pool
        state["seed_tasks"] = seed_tasks
        ctx.metric("n_seed_tasks", len(seed_tasks))
        ctx.metric("n_machine_tasks", len(machine_task_pool))
        ctx.metric("n_batches", batch)
        return ctx.finalize(self.emit(state, ctx), payload=state)

    # --- bootstrap helpers (ported verbatim from the historical pipeline) ----

    @staticmethod
    def _sample_incontext_instructions(
        seed_tasks: list[Task], machine_task_pool: list[Task], rng: random.Random
    ) -> list[str]:
        """Alg-1 step 2a: the 8 in-context instructions (§2.2 line 37).

        6 from the seed pool, 2 from the model-generated pool (back-filled
        from seeds when the machine pool is short), shuffled so the 6+2
        origin is not positionally revealed (reference repo line 170).
        """
        human = sample_seed_instructions(seed_tasks, k=NUM_INCONTEXT_HUMAN, rng=rng)
        n_from_machine = min(NUM_INCONTEXT_MODEL, len(machine_task_pool))
        n_backfill = NUM_INCONTEXT_MODEL - n_from_machine
        machine_instructions = (
            [t.instruction for t in rng.sample(machine_task_pool, n_from_machine)]
            if n_from_machine > 0
            else []
        )
        backfill = (
            sample_seed_instructions(seed_tasks, k=n_backfill, rng=rng)
            if n_backfill > 0
            else []
        )
        incontext = human + machine_instructions + backfill
        rng.shuffle(incontext)
        return incontext

    @staticmethod
    def _build_candidate_task(
        client: Any,
        instruction: str,
        clf_exemplars: list[str],
        nonclf_exemplars: list[str],
    ) -> Task:
        """Alg-1 steps 2.c.i-iii: classify (Alg-3), instantiate (Alg-4/5), assemble."""
        is_clf = is_classification_task(client, instruction, clf_exemplars, nonclf_exemplars)
        if is_clf:
            instances: list[Instance] = generate_instances_output_first(
                client, instruction, OUTPUT_FIRST_TABLE8_TEMPLATE
            )
        else:
            instances = generate_instances_input_first(
                client, instruction, INPUT_FIRST_TABLE7_TEMPLATE
            )
        if not instances:
            instances = [("", "")]
        return Task(
            id=f"machine_{abs(hash(instruction))}",
            instruction=instruction,
            instances=instances,
            is_classification=is_clf,
            instances_input_first=not is_clf,
        )

    # --- CLI bridge -------------------------------------------------------------

    @classmethod
    def add_cli_args(cls, parser: Any) -> None:
        parser.add_argument(
            "--target", type=int, default=None,
            help="target pool size (default 176 = one batch; ~52000 paper-scale)",
        )
        parser.add_argument("--seed", dest="rng_seed", type=int, default=None,
                            help="RNG seed for in-context sampling")
        parser.add_argument("--out", default=None, help="output JSONL path")

    @classmethod
    def overrides_from_args(cls, args: Any) -> dict[str, Any]:
        return {
            k: v
            for k, v in {
                "target": getattr(args, "target", None),
                "rng_seed": getattr(args, "rng_seed", None),
                "out": getattr(args, "out", None),
            }.items()
            if v is not None
        }


__all__ = ["SelfInstructPipeline", "NUM_SEED_TASKS"]
