"""Seed-task loading and seed-pool samplers for SELF-INSTRUCT.

Realizes ``§2 / Alg-1`` (loading the 175 hand-written seed tasks that initiate the task
pool, §2.2 line 37 / §A.1 line 294; and the 6-seed in-context sampler that the Alg-1
controller's step 2a depends on) and ``§2 / Alg-3`` (the 12 classification + 19
non-classification identification exemplars that the Alg-3 Table 6 few-shot prompt
prepends, §2.2 line 39).

Seed-data source: the 175 released seed tasks live in ``data/seed_tasks.jsonl`` in the
SELF-INSTRUCT reference repository (``yizhongw/self-instruct``), one JSON object per
line with the schema
``{id, name, instruction, instances: [{"input", "output"}], is_classification}``
(25 classification + 150 non-classification, §A.1 line 294). The loader reads that file
from a configured path (the data is RELEASED DATA, not method — it is not fabricated
here).
"""

import json
import pathlib
import random

from .data import Instance, Task

# The 12 classification + 19 non-classification identification exemplars (§2.2 line 39),
# encoded verbatim from the SELF-INSTRUCT reference repository's
# ``self_instruct/templates/clf_task_template.py::template_1`` — the authoritative
# Table 6 source (paper.md lines 333-396; the paper's Table 6 abbreviates the set with
# a "..." ellipsis, hiding 12 of these 31). Each entry is the ``Task:`` body paired with
# its Yes/No classification label. The Alg-3 prompt (Table 6) prepends these as
# ``Task: <body>\\nIs it classification? Yes|No`` demonstrations.
_IDENTIFICATION_EXEMPLARS: list[tuple[str, bool]] = [
    ("Given my personality and the job, tell me if I would be suitable.", True),
    ("Give me an example of a time when you had to use your sense of humor.", False),
    ("Replace the placeholders in the given text with appropriate named entities.", False),
    (
        "Fact checking - tell me if the statement is true, false, or unknown, "
        "based on your knowledge and common sense.",
        True,
    ),
    ("Return the SSN number for the person.", False),
    ("Detect if the Reddit thread contains hate speech.", True),
    ("Analyze the sentences below to identify biases.", False),
    (
        "Select the longest sentence in terms of the number of words in the paragraph, "
        "output the sentence index.",
        True,
    ),
    ("Find out the toxic word or phrase in the sentence.", False),
    ("Rank these countries by their population.", False),
    (
        "You are provided with a news article, and you need to identify all the "
        "categories that this article belongs to. Possible categories include: Music, "
        "Sports, Politics, Tech, Finance, Basketball, Soccer, Tennis, Entertainment, "
        "Digital Game, World News. Output its categories one by one, seperated by comma.",
        True,
    ),
    ("Given the name of an exercise, explain how to do it.", False),
    ("Select the oldest person from the list.", True),
    ("Find the four smallest perfect numbers.", False),
    (
        'Does the information in the document supports the claim? You can answer '
        '"Support" or "Unsupport".',
        True,
    ),
    ("Create a detailed budget for the given hypothetical trip.", False),
    (
        "Given a sentence, detect if there is any potential stereotype in it. If so, "
        "you should explain the stereotype. Else, output no.",
        False,
    ),
    ("Explain the following idiom to me, and try to give me some examples.", False),
    (
        "Is there anything I can eat for a breakfast that doesn't include eggs, yet "
        "includes protein, and has roughly 700-1000 calories?",
        False,
    ),
    (
        "Answer the following multiple choice question. Select A, B, C, or D for the "
        "final answer.",
        True,
    ),
    ("Decide whether the syllogism is logically sound.", True),
    ("How can individuals and organizations reduce unconscious bias?", False),
    ("What are some things you can do to de-stress?", False),
    ("Find out the largest one from a set of numbers. Output the number directly.", True),
    (
        "Replace the <mask> token in the text with proper words that are consistent "
        "with the context. You can use multiple words for each <mask> token.",
        False,
    ),
    ("Write a cover letter based on the given facts.", False),
    ("Identify the pos tag of the word in the given sentence.", True),
    ("Write a program to compute the sum of integers from k to n.", False),
    (
        "In this task, you need to compare the meaning of the two sentences and tell "
        "if they are the same. Output yes or no.",
        True,
    ),
    ("To make the pairs have the same analogy, write the fourth word.", False),
    ("Given a set of numbers, find all possible subsets that sum to a given number.", False),
]


_DEFAULT_SEED_PATH = str(pathlib.Path(__file__).resolve().parent / "data" / "seed_tasks.jsonl")


def load_seed_tasks(path: str = _DEFAULT_SEED_PATH) -> list[Task]:
    """Load the 175 hand-written seed tasks (§A.1 line 294: 25 classification + 150
    non-classification) from the released ``seed_tasks.jsonl`` file.

    Each line is a JSON object with the schema
    ``{id, name, instruction, instances: [{"input", "output"}], is_classification}``
    (verified against the reference repository's ``data/seed_tasks.jsonl``). Each
    seed task carries ``n_t >= 1`` instance (§2.1 line 31); seed tasks ship exactly one
    instance each (§2.2 line 37: "1 instruction and 1 instance for each task").

    Args:
        path: Filesystem path to ``seed_tasks.jsonl``.

    Returns:
        The seed tasks as ``Task`` objects, in file order, each tagged with its
        human-written ``is_classification`` annotation.
    """
    tasks: list[Task] = []
    with open(path, encoding="utf-8") as fin:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            instances: list[Instance] = [
                (inst["input"], inst["output"]) for inst in record["instances"]
            ]
            tasks.append(
                Task(
                    id=record["id"],
                    instruction=record["instruction"],
                    instances=instances,
                    is_classification=record["is_classification"],
                )
            )
    return tasks


def sample_seed_instructions(
    seeds: list[Task], k: int = 6, rng: random.Random | None = None
) -> list[str]:
    """Sample ``k`` instructions uniformly from the seed pool for the Alg-1 in-context
    slot (§2.2 line 37: "6 are from the human-written tasks").

    This supplies the human-seed portion of the 8 in-context instructions used to prompt
    instruction generation (Alg-1 step 2a). The remaining 2 slots come from the
    model-generated pool and are filled by the controller. ``k`` defaults to 6 per the
    paper.

    Args:
        seeds: The seed task pool.
        k: Number of seed instructions to sample (default 6, §2.2 line 37).
        rng: A ``random.Random`` instance for reproducibility; if ``None`` the module-level
            default RNG is used.

    Returns:
        ``k`` (or fewer, if the pool is smaller) sampled seed instruction strings.
    """
    sampler = rng if rng is not None else random
    instructions = [t.instruction for t in seeds]
    return sampler.sample(instructions, min(k, len(instructions)))


def identification_exemplars() -> tuple[list[str], list[str]]:
    """Return the (12 classification, 19 non-classification) identification exemplar
    instructions used by the Alg-3 Table 6 few-shot prompt (§2.2 line 39: "using 12
    classification instructions and 19 non-classification instructions").

    The exemplar set is encoded verbatim from the SELF-INSTRUCT reference repository's
    ``self_instruct/templates/clf_task_template.py::template_1`` — the authoritative
    Table 6 source (paper.md lines 333-396 abbreviates the set with a "..." ellipsis,
    hiding 12 of the 31). The reference repo materializes §2.2 line 39's "from the seed
    tasks" as this fixed template string rather than a runtime sample, and the exemplars
    are themselves seed-task instructions. The Alg-3 prompt
    (``classification_identification.py``) formats each exemplar as a
    ``Task: <body>\\nIs it classification? Yes|No`` demonstration and prepends them to
    the target instruction.

    Returns:
        A ``(clf_exemplars, nonclf_exemplars)`` pair of instruction strings, exactly
        12 + 19.
    """
    clf_exemplars = [body for body, is_clf in _IDENTIFICATION_EXEMPLARS if is_clf]
    nonclf_exemplars = [body for body, is_clf in _IDENTIFICATION_EXEMPLARS if not is_clf]
    return clf_exemplars, nonclf_exemplars
