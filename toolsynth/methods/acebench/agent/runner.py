"""Agent-eval runner: scenario → dialogue → grade (Alg-7 + Alg-3/4, end-to-end).

The single entry point that makes the Agent-evaluation path runnable top-to-
bottom. It wires together the three pieces that were previously disconnected:

  - :class:`src.sandbox.scenarios.ScenarioRegistry` — builds the sandbox (Alg-6)
    + the gradeable task references (Alg-3 ``ideal_process``, Alg-4 ``target``);
  - :func:`src.agent.loop.run_agent_dialogue` — runs the Alg-7 multi-agent
    dialogue (assistant under test ↔ user-simulator) against the sandbox;
  - :func:`src.eval.agent.evaluate_agent` — grades the dialogue (Process
    Accuracy Alg-3, End-to-End Accuracy Alg-4).

``run_scenario`` is the orchestrator :mod:`src.overall` (the pure-math accuracy
formulas) deliberately does NOT own — keeping the run-and-grade plumbing here
leaves ``overall.py`` a focused arithmetic module.

[UNRESOLVED — §A.1 lines 320-330 / Appendix D.3 Figures 28-29] — the task
references (question, scenario_prompt, ideal_process, target) come from
:meth:`Scenario.build_task` and are minimal stand-ins for the paper's unreleased
agent task instances; the WIRING is what becomes consistent here.
"""

from __future__ import annotations

from typing import Any


from toolsynth.methods.acebench.agent.loop import DEFAULT_MAX_TURNS
from toolsynth.methods.acebench.agent.loop import run_agent_dialogue
from toolsynth.evaluation import evaluate_agent
from toolsynth.methods.acebench.llm_compat import DEFAULT_MODEL
from toolsynth.environment.sandbox.scenarios import ScenarioRegistry


async def run_scenario(
    scenario_name: str,
    client: Any,
    *,
    assistant_model: str = DEFAULT_MODEL,
    user_sim_model: str = DEFAULT_MODEL,
    max_turns: int | None = DEFAULT_MAX_TURNS,
    max_tool_rounds: int = 20,
    user_sim_client: Any = None,
) -> dict[str, Any]:
    """Run one Agent scenario end-to-end and grade it (Alg-7 → Alg-3/4).

    Builds the scenario's sandbox + task references, runs the multi-agent
    dialogue, and grades the result. Returns a flat dict combining the
    :func:`evaluate_agent` metrics with the raw ``actual_process`` /
    ``final_instance`` (for inspection / aggregation) and the
    ``tool_rounds_exhausted`` sentinel from :func:`run_agent_dialogue`.

    Parameters
    ----------
    scenario_name:
        One of :meth:`ScenarioRegistry.names` (``financial`` / ``food_delivery``
        / ``mobile`` / ``travel``).
    client:
        The assistant's chat client — an
        :class:`toolsynth.llm.AsyncOpenAICompatLLMClient` built from the
        method config (or any object with an awaitable ``chat``).
    assistant_model:
        The model UNDER TEST (§2 / Alg-7 inputs). Forwarded to
        :func:`run_agent_dialogue`. This is the whole point of the Agent
        evaluation — Tables 2 and 4 compare assistants — so it has to be
        overridable from the orchestrator, not just from the inner loop. On
        the framework the NAME is metadata (the client carries its model);
        inject a different ``client`` to actually change it.
    user_sim_model:
        The user-simulator model (§3.2.3 line 109 pins gpt-4o; this package
        standardizes on DeepSeek, see :func:`run_agent_dialogue`).
    max_turns, max_tool_rounds:
        Forwarded to :func:`run_agent_dialogue` (outer alternation cap and
        inner tool-call cap). ``max_turns`` defaults to
        :data:`~src.agent.loop.DEFAULT_MAX_TURNS` so a simulator that never
        emits ``finish conversation`` cannot spin forever; pass ``None`` for the
        paper's literal unbounded reading.
    user_sim_client:
        Optional distinct client for the user-simulator (defaults to
        ``client``).

    Returns
    -------
    dict
        ``{"scenario", "scenario_type", "process_acc", "error_kind",
        "end_to_end_acc", "actual_process", "final_instance",
        "tool_rounds_exhausted"}``. Only ``end_to_end_acc`` feeds Overall
        Accuracy (Finding 1); ``process_acc`` is reported-only. A list of these
        is exactly what
        :func:`toolsynth.evaluation.summarize_agent_results` consumes.
    """
    task = ScenarioRegistry.build_task(scenario_name)
    sandbox = ScenarioRegistry.build_sandbox(scenario_name)
    dialogue = await run_agent_dialogue(
        task["question"],
        sandbox,
        client,
        assistant_model=assistant_model,
        user_sim_model=user_sim_model,
        scenario_type=task["scenario_type"],
        scenario_prompt=task["scenario_prompt"],
        max_turns=max_turns,
        max_tool_rounds=max_tool_rounds,
        user_sim_client=user_sim_client,
    )
    grade = evaluate_agent(
        dialogue, task["ideal_process"], task["target"])
    return {
        "scenario": scenario_name,
        # Carried so a sweep record states which assistant produced the score
        # (a Table 2 / Table 4 row is meaningless without it).
        "assistant_model": assistant_model,
        # Carried so a list of run_scenario results feeds straight into
        # src.eval.benchmark.summarize_agent_results (the Table 4 split).
        "scenario_type": task["scenario_type"],
        "process_acc": grade["process_acc"],
        "error_kind": grade["error_kind"],
        "end_to_end_acc": grade["end_to_end_acc"],
        "actual_process": dialogue.get("actual_process"),
        "final_instance": dialogue.get("final_instance"),
        "tool_rounds_exhausted": dialogue.get("tool_rounds_exhausted", False),
    }
