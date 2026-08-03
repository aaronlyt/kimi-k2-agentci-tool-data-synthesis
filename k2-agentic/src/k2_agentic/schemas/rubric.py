"""Task rubric — the ``[paper]`` triplet crossed with ACEBench EA/PA targets.

Realizes the ``Rubric`` half of **Alg-2** (``plan.md §2``), grounded in:

* kimi-k2.md §3.1.1 (line 266) — the verbatim rubric triplet: *"each paired
  with an explicit rubric that specifies success criteria, expected tool-use
  patterns, and evaluation checkpoints."*
* ``pipeline_reconstruction.md §2.2`` (lines 191–196): the reconstruction's
  concrete shape — ``success_criteria`` = ACEBench EA targets, ``expected_
  tool_use`` = ACEBench PA ideal sequence, ``checkpoints`` = mid-trajectory
  gates.
* ACEBench §3.2.3 (lines 111–113):
    - EA: *"End-to-End Accuracy is evaluated by comparing the instance
      attributes of the corresponding class with the target. If all
      attributes match exactly, the Accuracy is 1; otherwise, the Accuracy
      is 0."*
    - PA: *"Process Accuracy is determined by the consistency between the
      actual function call process and the ideal process. It is expressed as
      n/m, where m represents the ideal function call process, and n
      represents the degree of match between the actual and ideal
      processes."*

Consumed by the rejection-sampler (Alg-13): the EA scorer reads
``success_criteria``; the PA scorer reads ``expected_tool_use``; the
checkpoint gate evaluates each ``predicate`` against the state at the
recorded ``at_turn``.
"""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field

# kimi-k2.md §3.1.1 (line 266): *"tasks that range from simple to complex"*.
# The paper names the floor ("simple" and "complex") but does not enumerate
# intermediate levels (pipeline_reconstruction.md notes the list is
# open-ended). These two are the cited floor; ``Rubric.difficulty`` is a
# free-form string so intermediate labels are not invented.
DIFFICULTY_SIMPLE: str = "simple"
DIFFICULTY_COMPLEX: str = "complex"


class TargetState(BaseModel):
    """One ACEBench EA target attribute (End-to-End Accuracy scorer row).

    EA = 1 iff every target's ``expected_value`` exactly matches the
    instance attribute in the trajectory's final state (ACEBench §3.2.3,
    line 111).
    """

    model_config = ConfigDict(extra="forbid")

    instance_id: Optional[str] = Field(
        default=None,
        description=(
            "Which State.instances entry to read; None means a State.vars "
            "lookup on ``attribute``."
        ),
    )
    attribute: str
    expected_value: Any


class ExpectedCall(BaseModel):
    """One row of the ACEBench PA ``n/m`` denominator (the "ideal process").

    PA = ``n / m`` where ``m = len(rubric.expected_tool_use)`` and ``n`` =
    number of ideal calls matched (in order) by the trajectory's actual tool
    calls (ACEBench §3.2.3, line 113; Alg-13 ``process_accuracy``).
    """

    model_config = ConfigDict(extra="forbid")

    tool_name: str
    arg_match: dict[str, Any] = Field(
        default_factory=dict,
        description="ACEBench 'ideal process' entry — the args the ideal call carries.",
    )
    order: int = Field(
        ge=1,
        description="1-indexed position in the ideal sequence (drives in-order PA match).",
    )


class Checkpoint(BaseModel):
    """A mid-trajectory gate (rubric "evaluation checkpoints").

    The predicate is evaluated against the :class:`~k2_agentic.schemas.state.State`
    at turn ``at_turn`` via :func:`k2_agentic.schemas.predicates.eval_predicate`.
    """

    model_config = ConfigDict(extra="forbid")

    at_turn: int = Field(ge=0)
    predicate: str = Field(
        description=(
            "Predicate over (state, args); evaluated by "
            "predicates.eval_predicate. ``args`` is the empty dict at a "
            "checkpoint (the gate inspects state only)."
        )
    )


class Rubric(BaseModel):
    """A task rubric — the ``[paper]`` success/tool-use/checkpoints triplet.

    See module docstring for the verbatim paper anchors and the
    ACEBench-EA/PA mapping of ``success_criteria`` / ``expected_tool_use``.
    """

    model_config = ConfigDict(extra="forbid")

    success_criteria: list[TargetState] = Field(min_length=1)
    expected_tool_use: list[ExpectedCall] = Field(min_length=1)
    checkpoints: list[Checkpoint] = Field(default_factory=list)
    difficulty: str = Field(
        description=(
            "Difficulty label; the paper-cited floor is "
            f"'{DIFFICULTY_SIMPLE}'/'{DIFFICULTY_COMPLEX}'. Free-form: the "
            "doc does not enumerate intermediate levels."
        ),
    )
