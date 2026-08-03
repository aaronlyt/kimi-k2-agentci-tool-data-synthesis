"""Alg-9 — generate_tasks (ToolACE self-guided complication + rubric building).

Realises ``plan.md §2`` Alg-9 and ``pipeline_reconstruction.md §2.2``
(lines 181–214). kimi-k2.md §3.1.1 (line 266) says tasks are *"paired
with an explicit rubric that specifies success criteria, expected
tool-use patterns, and evaluation checkpoints"* and *"range from simple
to complex"*. The simple→complex mechanism is ToolACE's self-guided
complication (ancestor ``refs/ToolACE/paper.md`` §2.2.2–§2.2.3):

* **Eq.1 (H_M)** — §2.2.2 line 83, verbatim::

      H_M(x, y) = -(1/n_y) * Σ_{i=1..n_y} log p(t_i | x, t_1..t_{i-1})

  *"A higher loss implies that the data sample (x, y) has been found
  harder to learn for the model M."* (line 86).

* **Self-guided complication** — §2.2.3 lines 104–106, verbatim:
  *"If the data sample is too simple for the LLM, the user agent is
  instructed to generate a more complex query — one that either requires
  additional APIs or diverges further from the API description to
  increase complexity. Conversely, if the data sample exceeds the LLM's
  capacity, the user agent is prompted to produce a simpler query."*

The hallucination filter is ToolLLM §2.2 (ancestor
``refs/2307.16789_ToolLLM/paper.md`` line 87, verbatim): *"filter those
with the hallucinated relevant APIs by assessing whether they exist in
S_N^sub"*.
"""

from __future__ import annotations

import random
from typing import Optional, Sequence

from k2_agentic.llm_client import StudentModel, TaskGenerator
from k2_agentic.schemas.agent import Agent
from k2_agentic.schemas.rubric import Rubric
from k2_agentic.schemas.trajectory import Task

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
# The doc gives no number; the cap is the faithful way to honor "avoid
# infinite loops" without inventing a numeric threshold tied to a paper
# sentence that does not exist. Recorded as a plan-stated boundary
# condition (not a hyperparameter).
MAX_LOSS_BAND_ITERS: int = 8


def H_M(student_model: StudentModel, prompt: str, response: str) -> float:
    """Return the ToolACE §2.2.2 Eq.1 student-loss difficulty ``H_M(x, y)``.

    Eq.1 (ancestor ``refs/ToolACE/paper.md`` §2.2.2 line 83), verbatim::

        H_M(x, y) = -(1/n_y) * Σ_{i=1..n_y} log p(t_i | x, t_1..t_{i-1})

    where ``x`` is the input query and ``y = [t_1, ..., t_n_y]`` is the
    response. *"A higher loss implies that the data sample (x, y) has
    been found harder to learn for the model M"* (ToolACE §2.2.2 line 86).

    The per-token mean negative log-likelihood is delegated to the
    :class:`~k2_agentic.llm_client.StudentModel` protocol's
    :meth:`~k2_agentic.llm_client.StudentModel.loss` method, which returns
    ``H_M(prompt, response)`` per its contract (llm_client.py). This
    function is the named entry point so the Alg-9 pseudocode reads as the
    doc writes it (``loss = H_M(student_model, inst)``).

    Args:
        student_model: the model-to-be-tuned, used as its own difficulty
            evaluator (ToolACE §2.2.2 line 80).
        prompt: the input query ``x``.
        response: the response ``y`` whose tokens are scored.

    Returns:
        The mean negative log-likelihood (nats/token). Higher = harder.
    """
    return student_model.loss(prompt, response)


def generate_tasks(
    agent: Agent,
    n_tasks: int,
    student_model: StudentModel,
    task_generator: TaskGenerator,
    *,
    loss_lower: float,
    loss_upper: float,
    max_loss_band_iters: int = MAX_LOSS_BAND_ITERS,
    rng: Optional[random.Random] = None,
) -> list[Task]:
    """Return up to ``n_tasks`` rubric-paired :class:`Task` objects (Alg-9).

    Implements ``pipeline_reconstruction.md §2.2`` lines 198–214:

    1. **Seed generation** — :meth:`TaskGenerator.seed_instructions`
       produces ``N_SEED_INSTRUCTIONS`` (3) seed instructions per agent
       (ToolLLM §2.2 line 79). The loop continues drawing seeds until
       ``n_tasks`` tasks are accepted or the seed budget is exhausted.
    2. **Loss-band loop** (ToolACE §2.2.3): while ``H_M < loss_lower``
       (too easy) → :meth:`TaskGenerator.complicate`; while
       ``H_M > loss_upper`` (too hard) → :meth:`TaskGenerator.simplify`.
       Re-score after each rewrite. Drop the seed if it never lands in
       the band within ``max_loss_band_iters`` (plan §2 line 411).
    3. **Rubric construction** — :meth:`TaskGenerator.build_rubric`
       emits the ``[paper]`` triplet (success_criteria + expected_tool_use
       + checkpoints; kimi-k2.md §3.1.1 line 266).
    4. **Hallucination filter** (ToolLLM §2.2 line 87): drop the task if
       any expected tool name is not in ``agent.tools``.

    Args:
        agent: the agent whose tool subset scopes admissible tasks.
        n_tasks: target task count for this agent. The doc does not fix a
            per-agent task count (``[UNRESOLVED — §7]``); required param.
        student_model: the model-to-be-tuned, used as its own difficulty
            evaluator (ToolACE §2.2.2).
        task_generator: the seed/complicate/simplify/build_rubric LLM.
        loss_lower: lower bound of the student-loss learnable band.
            ``[UNRESOLVED]`` — calibrated per-student (ToolACE §2.2.2);
            required, no invented default.
        loss_upper: upper bound of the student-loss learnable band.
            Same ``[UNRESOLVED]`` source as ``loss_lower``; required.
        max_loss_band_iters: cap on complicate/simplify rewrites before
            dropping a seed (plan §2 line 411 boundary condition).
        rng: optional :class:`random.Random`.

    Returns:
        The accepted :class:`Task` list (``level = loss`` drives the
        simple→complex distribution). Empty list is valid — the agent is
        skipped downstream.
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
                continue  # never entered the band → drop the seed
            if hallucinated_tools(task.rubric, agent.tools):
                continue  # ToolLLM §2.2 hallucination filter
            tasks.append(task)
    return tasks


def _complicate_or_simplify_to_band(
    instruction: str,
    *,
    agent: Agent,
    student_model: StudentModel,
    task_generator: TaskGenerator,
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
    within ``max_iters`` total rewrites (plan §2 line 411 boundary).
    """
    inst = instruction
    response = task_generator_seed_response(task_generator, inst, rng)
    loss = H_M(student_model, inst, response)
    iters = 0
    # ToolACE §2.2.3 two-while structure (reconstruction §2.2 lines 204–209).
    while loss < loss_lower and iters < max_iters:
        inst = task_generator.complicate(inst)
        response = task_generator_seed_response(task_generator, inst, rng)
        loss = H_M(student_model, inst, response)
        iters += 1
    while loss > loss_upper and iters < max_iters:
        inst = task_generator.simplify(inst)
        response = task_generator_seed_response(task_generator, inst, rng)
        loss = H_M(student_model, inst, response)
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
    task_generator: TaskGenerator,
    instruction: str,
    rng: random.Random,
) -> str:
    """Materialise a candidate response ``y`` so ``H_M(x, y)`` is computable.

    ToolACE §2.2.2 Eq.1 scores ``H_M(x, y)`` over a response ``y``. The
    reconstruction doc's pseudocode (§2.2 line 203) writes ``loss =
    H_M(student_model, inst)`` with ``y`` implicit; concretely the student
    *generates* ``y`` from ``x`` (self-evaluation, ToolACE §2.2.2 line 80:
    *"we employ the LLM to be tuned … as the evaluator"*). The
    :class:`TaskGenerator` protocol is the LLM-in-the-loop handle already
    on this dependency chain, so we ask it for a plausible response to
    score. ``rng`` makes the response choice deterministic when seeded.

    This is the ``[inf:reason]`` reading the reconstruction doc notes
    (§2.2 line 187): K2 §3.2.1's ``pass@k`` difficulty selection is the
    RL analog; the data-synthesis analog is the student's own loss on its
    own response.
    """
    # Re-use the seed-instructions LLM as the response proposer: ask it
    # for one instruction-shaped completion of the candidate. The
    # protocol's contract is seed-oriented; we elicit a single response
    # by prompting it with the instruction as the seed topic. The exact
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

    The rubric's :class:`~k2_agentic.schemas.rubric.TargetState` entries
    name the instance attributes the final state must match (ACEBench EA).
    The simulator (Alg-11 ``init_state``) seeds ``State.vars`` /
    ``State.instances`` from ``task.init_vars`` / ``task.init_instances``
    (reconstruction §3.2 line 289). The initial values are NOT specified
    by the rubric (the rubric specifies the *target* values, not the
    *initial* values); we therefore leave ``init_vars`` empty — the
    pipeline / task-generator is free to override. This function exists
    to give Alg-9 a single, explicit place to assemble the initial state
    rather than burying it in the constructor.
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
