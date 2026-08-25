"""Instruction-data structure for SELF-INSTRUCT.

Realizes ``§2 / Alg-7`` (paper.md §2.1 line 31): the ``Task`` dataclass carries the
instruction-data structure ``M(I_t, X_{t,i}) = Y_{t,i}``. Each task ``t`` defines a
natural-language instruction ``I_t`` and ``n_t >= 1`` input-output instances
``{(X_{t,i}, Y_{t,i})}``; a model ``M`` is expected to produce ``Y_{t,i}`` given the
instruction ``I_t`` and the corresponding input ``X_{t,i}``. An input ``X`` may be
empty for instructions that need no additional input (§2.1 line 31: "we allow such
instructions that do not require additional input (i.e., X is empty)").

This structure is consumed by every other module (``seed.py``, ``pipeline.py``, the
generation stages, ``filtering.py``, ``finetune.py``); ``finetune.py`` flattens each
``Task`` into one trl prompt-completion record per instance per Alg-8.
"""

from dataclasses import dataclass, field

# An ``(X, Y)`` instance pair: the instance input and the target output. ``X`` may be
# the empty string for instructions that require no additional input (§2.1 line 31).
Instance = tuple[str, str]


@dataclass
class Task:
    """A single instruction-following task (§2.1 line 31, §2 / Alg-7).

    Fields:
        id: Stable identifier (a seed id such as ``"seed_task_0"`` or a generated id).
        instruction: The task instruction ``I_t`` in natural language (§2.1 line 31).
        instances: The ``n_t >= 1`` input-output pairs ``[(X_{t,i}, Y_{t,i})]``.
            ``X`` may be ``""`` for instructions that need no additional input.
        is_classification: ``True`` iff the task is a classification task with a finite
            output-label space. For seed tasks this is the human annotation
            (§A.1 line 294: 25 classification + 150 non-classification seeds); for
            machine-generated tasks it is the output of the Alg-3 classification
            identifier.
        instances_input_first: Provenance flag — whether these instances were produced
            by the Alg-4 input-first path (``False`` => Alg-5 output-first path). Left
            as ``None`` for seed tasks whose instances were hand-written.
    """

    id: str
    instruction: str
    instances: list[Instance] = field(default_factory=list)
    is_classification: bool = False
    instances_input_first: bool | None = None

    def __post_init__(self) -> None:
        # §2.1 line 31: "Task t has n_t >= 1 input-output instances". Enforce the
        # invariant at construction; Alg-6 step 5 drops machine tasks with zero
        # instances before they ever reach this constructor, but seeds and any other
        # callers are guarded here.
        if len(self.instances) < 1:
            raise ValueError(
                f"Task '{self.id}' must have n_t >= 1 instance (§2.1 line 31); "
                f"got {len(self.instances)}."
            )
