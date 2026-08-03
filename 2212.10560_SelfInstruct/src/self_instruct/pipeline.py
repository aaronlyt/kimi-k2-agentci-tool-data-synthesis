"""Iterative bootstrapping controller for SELF-INSTRUCT.

Realizes ``§2 / Alg-1`` (paper.md §1 line 19, "an iterative bootstrapping algorithm";
§2.2 lines 33-45, the four-step pipeline; Figure 2 caption line 17). The controller
loads the 175 hand-written seed tasks (§2.2 line 37 / §A.1 line 294) into the task pool,
then loops -- sample 8 in-context instructions, generate new instructions (Alg-2),
classify each (Alg-3), generate instances (Alg-4 input-first / Alg-5 output-first),
filter (Alg-6), re-add survivors -- until the pool reaches the target size (~52K,
§1 line 21 / §3.1 line 57). It emits ``(seed_tasks, machine_tasks)`` so the Phase-4
fine-tuning step (Alg-8) assembles the union ``seed_tasks + machine_tasks`` at its
boundary (Revision #4: the controller returns both, and seeds are INCLUDED in the
fine-tuning corpus per the Alg-8 `[NOTE]`).

Paper-literal ordering (§2.2 lines 35-45 + Figure 2 line 17): instance generation (step
3) runs BEFORE filtering (step 4). The SELF-INSTRUCT reference repo reorders to
filter-before-instance-gen to save API calls; this controller keeps the paper-literal
order -- fidelity to the paper's stated order is preserved (see plan Alg-1 boundary
note). Each generation stage's LM call follows the Table 4 hyperparameter set baked into
that stage's module (§2.2 line 311).

The controller *calls* Alg-2/3/4/5/6, which are realized in their own modules
(``instruction_generation.py``, ``classification_identification.py``,
``instance_generation.py``, ``filtering.py``); only the seed-pool loading and the 8-seed
in-context sampler logic live outside those modules (in ``seed.py``, which realizes the
Alg-1 step-2a seed-pool dependencies).
"""

import random

from .classification_identification import is_classification_task
from .data import Instance, Task
from .filtering import filter_tasks, make_rouge_scorer
from .instance_generation import (
    INPUT_FIRST_TABLE7_TEMPLATE,
    OUTPUT_FIRST_TABLE8_TEMPLATE,
    generate_instances_input_first,
    generate_instances_output_first,
)
from .instruction_generation import generate_instructions
from .seed import identification_exemplars, load_seed_tasks, sample_seed_instructions

# --- Alg-1 method hyperparameters (all paper-anchored) ------------------------
# §2.2 line 37: "we initiate the task pool with 175 tasks".
NUM_SEED_TASKS = 175
# §2.2 line 37: "we sample 8 task instructions from this pool as in-context examples".
NUM_INCONTEXT = 8
# §2.2 line 37: "6 are from the human-written tasks".
NUM_INCONTEXT_HUMAN = 6
# §2.2 line 37: "2 are from the model-generated tasks in previous steps to promote
# diversity".
NUM_INCONTEXT_MODEL = 2
# §1 line 21 ("about 52k instructions") / §3.1 line 57 (52,445 observed terminal count).
# The paper gives no explicit stopping criterion beyond "until reaching a large number
# of tasks" (§1 line 19); 52K is the observed terminal count. Exposed via the ctor as a
# configuration knob (the paper's own run terminated near 52K after enough iterations).
DEFAULT_TARGET_NUM_INSTRUCTIONS = 52_000


class SelfInstructPipeline:
    """The SELF-INSTRUCT iterative bootstrapping controller (§2 / Alg-1).

    Construct with an LM client (OpenAI Completions, bound to ``model="davinci"`` --
    §3 line 53 / §A.2 line 305) and the seed-task path, then call :meth:`run` to execute
    the loop and emit ``(seed_tasks, machine_tasks)``.

    Args:
        lm_client: An OpenAI client whose Completions surface is used as
            ``lm_client.completions.create(...)`` (bound to ``model="davinci"`` by the
            caller). Injected, so no live key is needed inside the controller.
        seed_path: Filesystem path to the released ``seed_tasks.jsonl`` (the 175
            human-written seeds, 25 classification + 150 non-classification, §A.1 line
            294).
        target_num_instructions: Terminal pool size (~52K, §1 line 21 / §3.1 line 57).
            The controller stops once the pool reaches this size.
        rng_seed: Seed for the reproducible RNG used to sample in-context instructions.
    """

    def __init__(
        self,
        lm_client,
        seed_path: str = "data/seed_tasks.jsonl",
        target_num_instructions: int = DEFAULT_TARGET_NUM_INSTRUCTIONS,
        rng_seed: int = 0,
    ) -> None:
        self.lm_client = lm_client
        self.seed_path = seed_path
        self.target_num_instructions = target_num_instructions
        self.rng = random.Random(rng_seed)
        # The 12 classification + 19 non-classification Table 6 exemplars (§2.2 line 39),
        # encoded verbatim from the reference repo's ``clf_task_template.py::template_1``
        # (loaded once; reused for every Alg-3 call).
        self._clf_exemplars, self._nonclf_exemplars = identification_exemplars()
        # The ROUGE-L scorer used by Alg-6 (built once; reused for every filter pass).
        self._scorer = make_rouge_scorer()

    def _sample_incontext_instructions(
        self, seed_tasks: list[Task], machine_task_pool: list[Task]
    ) -> list[str]:
        """Alg-1 step 2a: sample the 8 in-context instructions (§2.2 line 37).

        6 are drawn uniformly from the seed pool and 2 from the model-generated pool (to
        promote diversity). If the model-generated pool has fewer than 2 entries (e.g.
        the first iteration, before any machine tasks exist), the shortfall is
        back-filled from the seed pool so all 8 slots are always filled (§2.2 line 37:
        the 2 model-gen slots apply "in previous steps" -- the first batch has no
        model-generated predecessors, so those slots draw from seeds rather than being
        dropped). The 8 instructions are shuffled before return (matching the reference
        repo ``bootstrap_instructions.py`` line 170, which shuffles the combined
        prompt_instructions so the 6+2 origin is not positionally revealed to the model).

        Args:
            seed_tasks: The 175 hand-written seed tasks.
            machine_task_pool: The model-generated tasks accepted so far (may be empty).

        Returns:
            Exactly ``NUM_INCONTEXT`` (8) instruction strings.
        """
        # 6 human-seed slots (§2.2 line 37).
        human = sample_seed_instructions(seed_tasks, k=NUM_INCONTEXT_HUMAN, rng=self.rng)
        # 2 model-generated slots, back-filled from seeds if the machine pool is short.
        n_from_machine = min(NUM_INCONTEXT_MODEL, len(machine_task_pool))
        n_backfill = NUM_INCONTEXT_MODEL - n_from_machine
        machine_instructions = [
            t.instruction for t in self.rng.sample(
                machine_task_pool, n_from_machine
            )
        ] if n_from_machine > 0 else []
        # Back-fill the remainder from the seed pool (first-iteration case).
        backfill = sample_seed_instructions(
            seed_tasks, k=n_backfill, rng=self.rng
        ) if n_backfill > 0 else []
        incontext = human + machine_instructions + backfill
        # Shuffle so the 6+2 origin is not positionally revealed (reference repo line
        # 170).
        self.rng.shuffle(incontext)
        return incontext

    def _build_candidate_task(self, instruction: str) -> Task:
        """Alg-1 steps 2.c.i-2.c.iii: classify the instruction (Alg-3), generate its
        instances (Alg-4 input-first / Alg-5 output-first), and assemble a candidate
        ``Task``.

        The classification decision (Alg-3) selects the instance-generation path:
        classification tasks use the output-first Alg-5 path; all others use the
        input-first Alg-4 path (§2.2 line 43: "We apply the output-first approach to the
        classification tasks identified in the former step, and the input-first approach
        to the remaining non-classification tasks"). The FIXED verbatim Table 7 / Table 8
        in-context blocks are prepended to every call (the paper is silent on per-call
        sampling and the reference repo uses fixed prompt files).

        Args:
            instruction: One new instruction emitted by Alg-2.

        Returns:
            A candidate ``Task`` (tagged with ``is_classification`` and its generated
            instances) ready for the Alg-6 filter. If instance generation produced no
            valid instance, the task carries a single ``("", "")`` placeholder so the
            ``Task`` invariant (``n_t >= 1``, §2.1 line 31) holds at construction; Alg-6
            step 5 then drops it (its instance list is empty after filtering). Carries
            ``instances_input_first`` for provenance.
        """
        # Step 2.c.i: classification identification (Alg-3).
        is_clf = is_classification_task(
            self.lm_client,
            instruction,
            self._clf_exemplars,
            self._nonclf_exemplars,
        )
        # Step 2.c.ii: instance generation. Classification (is_clf) -> Alg-5 output-first
        # (Table 8); non-classification -> Alg-4 input-first (Table 7). This dispatch
        # realizes §2.2 line 43 and mirrors ``instance_generation.generate_instances``.
        if is_clf:
            instances: list[Instance] = generate_instances_output_first(
                self.lm_client, instruction, OUTPUT_FIRST_TABLE8_TEMPLATE
            )
        else:
            instances = generate_instances_input_first(
                self.lm_client, instruction, INPUT_FIRST_TABLE7_TEMPLATE
            )
        # Step 2.c.iii: assemble the candidate task. If instance generation produced no
        # valid instance, emit a single empty-instance placeholder so the Task invariant
        # (n_t >= 1) holds; Alg-6 step 5 drops it (the empty output -> filter rejects).
        if not instances:
            instances = [("", "")]
        return Task(
            id=f"machine_{abs(hash(instruction))}",
            instruction=instruction,
            instances=instances,
            is_classification=is_clf,
            instances_input_first=not is_clf,
        )

    def run(self) -> tuple[list[Task], list[Task]]:
        """Execute the SELF-INSTRUCT bootstrapping loop (§2 / Alg-1).

        Loads the seed pool, then repeatedly: sample 8 in-context instructions, generate
        new instructions (Alg-2), classify + instantiate each candidate (Alg-3 + Alg-4/5),
        filter (Alg-6), and re-add survivors, until the task pool reaches
        ``target_num_instructions``. Returns ``(seed_tasks, machine_tasks)`` (Revision #4)
        so Alg-8 assembles the full fine-tuning corpus ``seed_tasks + machine_tasks`` at
        its boundary (seeds INCLUDED per the Alg-8 `[NOTE]`).

        Returns:
            A ``(seed_tasks, machine_tasks)`` pair. ``seed_tasks`` is the 175-seed pool
            (loaded fresh inside ``run`` so Alg-8 receives the same list without
            re-loading the seed file); ``machine_tasks`` is the model-generated subset
            surviving Alg-6 filtering. The controller tracks ``machine_task_pool``
            internally for the 2 model-gen in-context slots (§2.2 line 37).
        """
        # Step 1: initialize the pool with the 175 seed tasks (§2.2 line 37 / §A.1 line
        # 294: 25 classification + 150 non-classification). Each seed's
        # ``is_classification`` is the human annotation.
        seed_tasks: list[Task] = load_seed_tasks(self.seed_path)
        task_pool: list[Task] = list(seed_tasks)
        machine_task_pool: list[Task] = []

        # Step 2: loop while the pool is below the target size (~52K, §1 line 21).
        while len(task_pool) < self.target_num_instructions:
            # Step 2a: sample 8 in-context instructions (6 seed + 2 model-gen).
            incontext = self._sample_incontext_instructions(seed_tasks, machine_task_pool)

            # Step 2b: instruction generation (Alg-2). Empty generation -> no candidates
            # this batch (Alg-2 boundary); the loop continues.
            candidate_instructions = generate_instructions(self.lm_client, incontext)
            if not candidate_instructions:
                continue

            # Step 2c: classify + instantiate each candidate (Alg-3 + Alg-4/5).
            candidate_tasks: list[Task] = []
            for instruction in candidate_instructions:
                candidate_tasks.append(self._build_candidate_task(instruction))
            if not candidate_tasks:
                continue

            # Step 2d: filtering (Alg-6). Paper-literal order: filter runs AFTER instance
            # generation (§2.2 step 4 / Figure 2 line 17). The incremental ROUGE-L dedup
            # folds each accepted candidate into the reference set, so within this batch
            # near-duplicates are caught.
            survivors = filter_tasks(candidate_tasks, task_pool, self._scorer)
            if not survivors:
                continue

            # Step 2e: re-add survivors to the pool and the machine pool (§2.2 line 35 /
            # Figure 2 line 17: "added back to the initial repository of tasks").
            task_pool.extend(survivors)
            machine_task_pool.extend(survivors)

        # Step 3: return (seed_tasks, machine_tasks). The fine-tuning corpus consumed by
        # Alg-8 is the UNION seed_tasks + machine_tasks, assembled at the Alg-8 boundary
        # (Revision #4 / Alg-8 `[NOTE]`: seeds INCLUDED).
        return seed_tasks, machine_task_pool
