"""Tool-call observation (``Obs``) — the simulator/sandbox return payload.

Realizes the ``Obs`` half of **Alg-2** (``plan.md §2``), grounded in:

* StableToolBench §3.1 / Table 13 (line 333): the verbatim JSON contract the
  API Simulator emits — ``{ "error": "", "response": "Your_Response" }``;
  *"The error field should remain empty, indicating no errors in processing.
  The response field should contain the content you formulate based on the
  API's functionality and the input provided."*
* kimi-k2.md §3.1.1 (line 272) — K2's verbatim outcome trichotomy:
  *"successes, partial failures, and edge cases"*. The 3-way outcome tag is
  K2's generalisation of ZeroSearch's binary ``{useful, noisy}``
  (``pipeline_reconstruction.md §3.2 "Primitive C"`` lines 261–269).
* kimi-k2.md §3.1.1 (line 276) — the real-sandbox ground-truth reward:
  *"ground-truth feedback through objective metrics such as test suite pass
  rates."*

The ``error``/``response`` pair is the StableToolBench JSON contract;
``outcome`` is the sim-only controlled-stochasticity tag (Alg-11 step 3);
``pass_rate`` is the real-sandbox-only ground-truth reward (Alg-12
``execute_real``).
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

# K2's verbatim outcome trichotomy (kimi-k2.md §3.1.1 line 272), as the
# string literals the simulator tags each executed call with. These are the
# exact keys produced by ``outcome_dist`` (Alg-7) and consumed by
# ``WorldModelSimulator.execute`` (Alg-11 step 3 → step 4).
SUCCESS: str = "success"
PARTIAL_FAILURE: str = "partial_failure"
EDGE_CASE: str = "edge_case"
OUTCOME_TAGS: frozenset[str] = frozenset({SUCCESS, PARTIAL_FAILURE, EDGE_CASE})


class Obs(BaseModel):
    """An observation returned by ``execute`` (simulator or real sandbox).

    Attributes:
        error: empty string on success (StableToolBench Table 13 contract);
            a short tag (e.g. ``"precondition_failed"``, ``"test_failure"``)
            otherwise. Alg-11 step 1 returns ``error="precondition_failed"``
            with no state transition.
        response: the LLM-emitted (Alg-11 step 4) or sandbox-emitted
            (Alg-12) response payload.
        outcome: the controlled-stochasticity tag — one of
            :data:`OUTCOME_TAGS` — set by the world-model simulator only;
            ``None`` for real-sandbox observations (which report
            ``pass_rate`` instead).
        pass_rate: ground-truth reward, real-sandbox only
            (kimi-k2.md §3.1.1 line 276; Alg-12 ``execute_real``).
    """

    model_config = ConfigDict(extra="forbid")

    error: str = Field(default="", description='"" on success (StableToolBench Table 13).')
    response: str = Field(default="", description="The API-server / sandbox response payload.")
    outcome: Optional[str] = Field(
        default=None,
        description=(
            "Sim-only: one of OUTCOME_TAGS (success/partial_failure/edge_case). "
            "None for real-sandbox observations."
        ),
    )
    pass_rate: Optional[float] = Field(
        default=None,
        description="Real-sandbox-only ground-truth reward (test-suite pass rate).",
    )
