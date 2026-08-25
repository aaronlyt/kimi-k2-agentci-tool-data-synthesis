"""Alg-9 — generate_tasks (ToolACE self-guided complication + rubric building).

Ported from ``k2-agentic/src/k2_agentic/stage2/generate_tasks.py`` verbatim
(seed budget, two-while band loop, hallucination filter, init-state
assembly) with ONE rebase: the ``StudentModel`` typing.Protocol retires —
the student is a :class:`~toolsynth.llm.BaseNLLErrorScorer` (the Alg-9
StudentModel is the core ``LocalCausalLMNLLScorer``, replacing the
historical ``adapters/qwen_student.QwenStudentModel``). Its ``loss`` may
return ``None`` (Eq.1 undefined on a zero-token response — the ToolACE
Step-C4 boundary the core scorer carries); the historical Qwen binding
returned ``0.0`` there. ``H_M`` treats ``None`` as UNDEFINED and the seed
is DROPPED (the too-easy→complicate loop cannot score an undefined loss)
— a deliberate rebase note, not a semantic change for any defined score.
"""

from __future__ import annotations

import random
from typing import Any, Optional, Sequence

from toolsynth.llm.local_nll import BaseNLLErrorScorer
from toolsynth.schemas.agent import Agent
from toolsynth.schemas.rubric import Rubric
from toolsynth.schemas.trajectory import Task

#: The task-generator protocol object (duck-typed):
#: ``seed_instructions`` / ``complicate`` / ``simplify`` / ``build_rubric``.
AnyTaskGenerator = Any

# ToolLLM §2.2 (ancestor paper.md line 79): *"three in-context seed
# examples {seed_1, seed_2, seed_3}"*. The seed count is ancestor-cited.
N_SEED_INSTRUCTIONS: int = 3

# [UNRESOLVED — pipeline_reconstruction.md §2.2 lines 204–209 + §7 row
# "outcome-class mixture & schedule params": the doc names the loss band
# [LOSS_LOWER, LOSS_UPPER] but does NOT give numeric thresholds. ToolACE
# §2.2.2 (paper.md lines 100–102) says the bounds come from "a small,
# prior data set that spans various levels of complexity" — i.e. they
# are calibrated PER-STUDENT-MODEL, not paper-stated constants.]
#
# These two are therefore REQUIRED parameters on generate_tasks; no
# invented defaults. The calibration procedure (run the student on the
# prior set, take the loss at "already-mastered" as LOSS_LOWER and the
# loss that stays high after fine-tuning as LOSS_UPPER) is the caller's
# responsibility — recorded here as the doc-stated source.

# Max iterations of the complicate/simplify loop before dropping the seed
# (plan §2 line 411: *"If the loss never enters [LOSS_LOWER, LOSS_UPPER]
# within a max-iteration cap, drop the seed (avoid infinite loops)"*).
MAX_LOSS_BAND_ITERS: int = 8


def H_M(student_model: BaseNLLErrorScorer, prompt: str, response: str) -> Optional[float]:
    """Return the ToolACE §2.2.2 Eq.1 student-loss difficulty ``H_M(x, y)``.

    Eq.1 (ancestor ``refs/ToolACE/paper.md`` §2.2.2 line 83), verbatim::

        H_M(x, y) = -(1/n_y) * Σ_{i=1..n_y} log p(t_i | x, t_1..t_{i-1})

    where ``x`` is the input query and ``y = [t_1, ..., t_n_y]`` is the
    response. *"A higher loss implies that the data sample (x, y) has
    been found harder to learn for the model M"* (ToolACE §2.2.2 line 86).

    Delegates to the scorer's ``loss``; returns ``None`` when the scorer
    reports the score undefined (zero-token response — the core
    ``LocalCausalLMNLLScorer`` contract; the historical Qwen binding
    returned ``0.0`` there instead).
    """
    return student_model.loss(prompt, response)


def generate_tasks(
    agent: Agent,
    n_tasks: int,
    student_model: BaseNLLErrorScorer,
    task_generator: AnyTaskGenerator,
    *,
    loss_lower: float,
    loss_upper: float,
    max_loss_band_iters: int = MAX_LOSS_BAND_ITERS,
    rng: Optional[random.Random] = None,
) -> list[Task]:
    """Return up to ``n_tasks`` rubric-paired :class:`Task` objects (Alg-9).

    Implements ``pipeline_reconstruction.md §2.2`` lines 198–214:

    1. **Seed generation** — ``task_generator.seed_instructions``
       produces ``N_SEED_INSTRUCTIONS`` (3) seed instructions per agent
       (ToolLLM §2.2 line 79). The loop continues drawing seeds until
       ``n_tasks`` tasks are accepted or the seed budget is exhausted.
    2. **Loss-band loop** (ToolACE §2.2.3): while ``H_M < loss_lower``
       (too easy) → ``task_generator.complicate``; while
       ``H_M > loss_upper`` (too hard) → ``task_generator.simplify``.
       Re-score after each rewrite. Drop the seed if it never lands in
       the band within ``max_loss_band_iters`` (plan §2 line 411).
    3. **Rubric construction** — ``task_generator.build_rubric``
       emits the ``[paper]`` triplet (success_criteria + expected_tool_use
       + checkpoints; kimi-k2.md §3.1.1 line 266).
    4. **Hallucination filter** (ToolLLM §2.2 line 87): drop the task if
       any expected tool name is not in ``agent.tools``.
    """
    if loss_lower >= loss_upper:
        raise ValueError(
            f"generate_tasks: loss_lower ({loss_lower}) must be < "
            f"loss_upper ({loss_upper}); both are [UNRESOLVED] "
            "per-student-calibrated params (ToolACE §2.2.2)."
        )
    sampler = rng if rng is not None else random.Random()
    if not agent.tools:
        return []  # No tools ⇒ no admissible task (plan §2 line 411).
    tasks: list[Task] = []
    # Keep drawing seeds until the target task count is met or the seed
    # budget is exhausted (n_tasks × N_SEED_INSTRUCTIONS gives every seed
    # a fair chance; the doc's driver §5 line 421 simply iterates seeds).
    seed_budget = max(n_tasks * N_SEED_INSTRUCTIONS, N_SEED_INSTRUCTIONS)
    while len(tasks) < n_tasks and seed_budget > 0:
        seeds = task_generator.seed_instructions(agent.tools, n=N_SEED_INSTRUCTIONS)
        seed_budget -= len(seeds)
        for inst in seeds:
            if len(tasks) >= n_tasks:
                break
            task = _complicate_or_simplify_to_band(
                inst,
                agent=agent,
                student_model=student_model,
                task_generator=task_generator,
                loss_lower=loss_lower,
                loss_upper=loss_upper,
                max_iters=max_loss_band_iters,
                rng=sampler,
            )
            if task is None:
                continue  # never entered the band (or H_M undefined) → drop the seed
            if hallucinated_tools(task.rubric, agent.tools):
                continue  # ToolLLM §2.2 hallucination filter
            tasks.append(task)
    return tasks


def _complicate_or_simplify_to_band(
    instruction: str,
    *,
    agent: Agent,
    student_model: BaseNLLErrorScorer,
    task_generator: AnyTaskGenerator,
    loss_lower: float,
    loss_upper: float,
    max_iters: int,
    rng: random.Random,
) -> Optional[Task]:
    """Drive one seed instruction into the learnable band, then build its Task.

    ToolACE §2.2.3 (ancestor paper.md lines 104–106), verbatim procedure:
    *"If the data sample is too simple … the user agent is instructed to
    generate a more complex query … Conversely, if the data sample
    exceeds the LLM's capacity, the user agent is prompted to produce a
    simpler query."* The reconstruction-doc §2.2 (lines 198–214) encodes
    this as two ``while`` loops with re-scoring.

    Returns ``None`` if the loss never enters ``[loss_lower, loss_upper]``
    within ``max_iters`` total rewrites (plan §2 line 411 boundary), or
    when ``H_M`` is undefined (the core scorer's ``None`` — Eq.1 has no
    value for a zero-token response; the seed is dropped).
    """
    inst = instruction
    response = task_generator_seed_response(task_generator, inst, rng)
    loss = H_M(student_model, inst, response)
    if loss is None:
        return None  # Eq.1 undefined (rebase note — see the module docstring)
    iters = 0
    # ToolACE §2.2.3 two-while structure (reconstruction §2.2 lines 204–209).
    while loss < loss_lower and iters < max_iters:
        inst = task_generator.complicate(inst)
        response = task_generator_seed_response(task_generator, inst, rng)
        loss = H_M(student_model, inst, response)
        if loss is None:
            return None
        iters += 1
    while loss > loss_upper and iters < max_iters:
        inst = task_generator.simplify(inst)
        response = task_generator_seed_response(task_generator, inst, rng)
        loss = H_M(student_model, inst, response)
        if loss is None:
            return None
        iters += 1
    if loss < loss_lower or loss > loss_upper:
        return None  # never entered the band → drop the seed
    rubric = task_generator.build_rubric(inst, agent.tools)
    if not isinstance(rubric, Rubric):
        raise TypeError(
            "TaskGenerator.build_rubric must return a Rubric; "
            f"got {type(rubric).__name__}"
        )
    return Task(
        instruction=inst,
        rubric=rubric,
        level=loss,
        init_vars=_rubric_init_vars(rubric),
        init_instances=_rubric_init_instances(rubric),
        domain="",
    )


def task_generator_seed_response(
    task_generator: AnyTaskGenerator,
    instruction: str,
    rng: random.Random,
) -> str:
    """Materialise a candidate response ``y`` so ``H_M(x, y)`` is computable.

    ToolACE §2.2.2 Eq.1 scores ``H_M(x, y)`` over a response ``y``. The
    reconstruction doc's pseudocode (§2.2 line 203) writes ``loss =
    H_M(student_model, inst)`` with ``y`` implicit; concretely the student
    *generates* ``y`` from ``x`` (self-evaluation, ToolACE §2.2.2 line 80:
    *"we employ the LLM to be tuned … as the evaluator"*). The
    ``TaskGenerator`` is the LLM-in-the-loop handle already on this
    dependency chain, so we ask it for a plausible response to score.
    ``rng`` makes the response choice deterministic when seeded.

    This is the ``[inf:reason]`` reading the reconstruction doc notes
    (§2.2 line 187): K2 §3.2.1's ``pass@k`` difficulty selection is the
    RL analog; the data-synthesis analog is the student's own loss on its
    own response.
    """
    # Re-use the seed-instructions LLM as the response proposer: ask it
    # for one instruction-shaped completion of the candidate. The exact
    # response text is what H_M scores, so determinism (via rng) matters.
    seeds = task_generator.seed_instructions([instruction], n=1)
    if not seeds:
        return ""
    # Pick deterministically when seeded; otherwise take the first.
    return seeds[0] if rng is None else rng.choice(seeds)


def hallucinated_tools(rubric: Rubric, agent_tools: Sequence[str]) -> bool:
    """Return True if the rubric names a tool not in ``agent_tools`` (Alg-9).

    ToolLLM §2.2 (ancestor paper.md line 87), verbatim: *"we further
    filter those with the hallucinated relevant APIs by assessing whether
    they exist in S_N^sub"*. Here ``S_N^sub`` is ``agent_tools`` and the
    hallucinated APIs are the tool names in ``rubric.expected_tool_use``.
    """
    allowed = set(agent_tools)
    for expected in rubric.expected_tool_use:
        if expected.tool_name not in allowed:
            return True
    return False


def _rubric_init_vars(rubric: Rubric) -> dict[str, object]:
    """Extract ``State.vars`` seeds from the rubric's success criteria.

    The rubric's :class:`~toolsynth.schemas.rubric.TargetState` entries
    name the instance attributes the final state must match (ACEBench EA).
    The initial values are NOT specified by the rubric (the rubric
    specifies the *target* values, not the *initial* values); we therefore
    leave ``init_vars`` empty — the pipeline / task-generator is free to
    override.
    """
    # Intentionally empty: the rubric specifies targets, not initials.
    # The reconstruction-doc §3.2 line 289 init contract reads
    # ``State(vars=task.init_vars, ...)`` — leaving init empty is the
    # faithful default (no invented initial values).
    return {}


def _rubric_init_instances(rubric: Rubric) -> dict[str, dict[str, object]]:
    """Extract ``State.instances`` seeds from the rubric's success criteria.

    Same reasoning as :func:`_rubric_init_vars`: the rubric names target
    attribute values, not the initial instance state. Return empty so the
    simulator's ``init_state`` gets a clean slate.
    """
    return {}


__all__ = [
    "N_SEED_INSTRUCTIONS",
    "MAX_LOSS_BAND_ITERS",
    "H_M",
    "generate_tasks",
    "hallucinated_tools",
]
