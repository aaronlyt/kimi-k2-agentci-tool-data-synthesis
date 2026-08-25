"""Filtering and postprocessing stage of SELF-INSTRUCT.

ported from 2212.10560_SelfInstruct/src/self_instruct/filtering.py (§2 /
Alg-6, "Filtering and Postprocessing"), re-targeted onto the canonical
framework: the module is duck-typed (any object with ``.instruction`` /
``.instances`` / ``.is_classification`` works -- the :class:`Task` dataclass
in ``toolsynth/methods/self_instruct/data.py`` is the intended type, imported
here under ``TYPE_CHECKING`` ONLY so the verification package never depends on
a method package at runtime). Function semantics (gate order, strict ``<``
threshold, keyword list, word-count bounds, instance heuristics) are ported
verbatim; the only deviation is the LAZY ``rouge_score`` import so this module
imports cleanly without the optional dependency.

The fourth and final step of the four-step data-generation pipeline (§2.2 line
35): a pure-Python filter (no LM call) that drops low-quality or duplicated
candidates before they re-enter the task pool. The paper (§2.2 line 45,
verbatim) specifies:

    "a new instruction is added to the task pool only when its ROUGE-L similarity with
    any existing instruction is less than 0.7. We also exclude instructions that contain
    some specific keywords (e.g., image, picture, graph) that usually can not be
    processed by LMs. When generating new instances for each instruction, we filter out
    instances that are exactly the same or those with the same input but different
    outputs. Invalid generations are identified and filtered out based on heuristics
    (e.g., instruction is too long or too short, instance output is a repetition of the
    input)."

The two paper-silent numeric slots -- the instruction-length bounds ("too long or too
short") and the output-repetition rule ("a repetition of the input") -- are pinned from
the SELF-INSTRUCT reference repository (``yizhongw/self-instruct``):

* Length bounds -- ``self_instruct/bootstrap_instructions.py`` line 52:
  ``if len(inst.split()) <= 3 or len(inst.split()) > 150: continue``. Keep an
  instruction iff ``4 <= word_count <= 150`` (word-count, not character-count).
* Output-repeats-input -- ``self_instruct/prepare_for_finetuning.py`` line 131:
  ``if instance[1] == instance[2]: continue`` (exact equality; input == output).
* Same-input-different-output -- ``prepare_for_finetuning.py`` lines 113-119: when two
  instances share the same NON-EMPTY input but differ in output, ALL instances of that
  task are dropped (the empty-input guard ``if instances[i][1] == "": continue`` confirms
  the Revision #1 ``X != ""`` guard).
* Exact-duplicate instances -- ``prepare_for_finetuning.py`` line 124:
  ``list(set(instances))`` (tuple dedup).
* Empty-output / trailing-colon guards -- ``prepare_for_finetuning.py`` lines 134/137
  (drop instances whose ``Y`` is empty or whose ``X`` or ``Y`` ends with ``":"``).

API surface (``rouge-score``, §1): ``rouge_scorer.RougeScorer(["rougeL"],
use_stemmer=False)`` and ``scorer.score(target, prediction)["rougeL"].fmeasure``
(``Score`` namedtuple with ``.precision``, ``.recall``, ``.fmeasure`` -- verified
against the Google Research ``google-research/rouge/rouge_scorer.py`` source and the
reference repo ``bootstrap_instructions.py`` lines 152/197-198). The import is LAZY
(inside :func:`make_rouge_scorer` / :func:`_passes_rouge_gate` call path) so this
module imports without the optional ``rouge-score`` dependency installed.
"""

from __future__ import annotations

import dataclasses
import re
from typing import TYPE_CHECKING, Any, List, Sequence, Tuple

if TYPE_CHECKING:  # pragma: no cover - never executed at runtime
    from rouge_score import rouge_scorer

    from toolsynth.methods.self_instruct.data import Task

# An ``(X, Y)`` instance pair: the instance input and the target output (the
# structural contract ``_filter_instances`` unpacks; identical to the
# ``Instance`` alias in toolsynth/methods/self_instruct/data.py).
Instance = Tuple[str, str]

# §2.2 line 45: "its ROUGE-L similarity with any existing instruction is less than 0.7".
# The strict ``<`` is the paper-literal reading ("less than 0.7"); a candidate with
# exactly 0.7 similarity is REJECTED. (The reference repo ``bootstrap_instructions.py``
# line 200 uses ``if max(rouge_scores) > 0.7: continue`` -- i.e. it keeps ``<= 0.7``;
# the plan mandates the paper-literal strict ``< 0.7``, which is slightly stricter at
# exactly the boundary but agrees on every non-boundary value.)
ROUGE_L_THRESHOLD: float = 0.7

# §2.2 line 45: the paper's named keyword-exclusion examples ("e.g., image, picture,
# graph"). The paper writes "e.g.", signalling these are examples, not an exhaustive
# list; the faithful implementation uses exactly these three (no invented additions) and
# matches them as WHOLE WORDS (``\b(word)\b``, case-insensitive -- matching the reference
# repo ``bootstrap_instructions.py`` line 38 ``find_word_in_string``), so "graph" does
# not false-trigger on "paragraph"/"photograph" and "image" does not false-trigger on
# "imagine". (The reference repo line 55 uses a longer word-boundary list including
# ``image(s)/graph(s)/picture(s)/file(s)/map(s)/draw/plot/go to``; this plan uses the
# paper-named three only -- fidelity to the paper's "e.g." wording over the repo's
# expanded heuristic -- and treats the list as configurable.)
EXCLUDED_KEYWORDS: List[str] = ["image", "picture", "graph"]

# Instruction-length heuristic bounds (§2.2 line 45 "too long or too short"), resolved
# from the reference repo ``bootstrap_instructions.py`` line 52: an instruction is kept
# iff ``MIN_INSTRUCTION_WORDS < word_count <= MAX_INSTRUCTION_WORDS`` (word-count via
# ``str.split()``), i.e. reject if ``<= 3`` words ("too short") or ``> 150`` words
# ("too long").
MIN_INSTRUCTION_WORDS: int = 4  # exclusive lower bound (reject if words <= 3)
MAX_INSTRUCTION_WORDS: int = 150  # inclusive upper bound (reject if words > 150)


def make_rouge_scorer() -> "rouge_scorer.RougeScorer":
    """Build the ``rougeL`` scorer used by the Alg-6 diversity filter (§1 / rouge-score).

    Returns ``RougeScorer(["rougeL"], use_stemmer=False)`` -- ``rougeL`` is the
    sentence-level longest-common-subsequence ROUGE variant (the package default for
    sentence-pair similarity; newlines ignored), matching the SELF-INSTRUCT reference
    repo ``bootstrap_instructions.py`` line 152. ``use_stemmer=False`` is the package
    default and the reference-repo setting.

    The ``rouge_score`` import happens HERE (lazily) so the module imports
    without the optional dependency.

    Returns:
        A configured ``RougeScorer`` exposing ``.score(target, prediction)`` returning
        ``{"rougeL": Score(precision, recall, fmeasure)}``.
    """
    from rouge_score import rouge_scorer  # lazy: optional dependency

    return rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)


def _passes_rouge_gate(
    instruction: str, rouge_reference: Sequence[str], scorer: Any
) -> bool:
    """Alg-6 step 1: keep ``instruction`` iff its max ROUGE-L F-measure over the
    (growing) reference set is strictly ``< ROUGE_L_THRESHOLD`` (§2.2 line 45: "less
    than 0.7").

    The comparison is instruction-to-instruction (§2.2 line 45: "its ROUGE-L similarity
    with any existing instruction") using the sentence-level ``rougeL`` F-measure. An
    empty reference set passes trivially (no existing instruction to duplicate).

    Args:
        instruction: The candidate instruction string.
        rouge_reference: The current reference set (existing-pool instructions + any
            earlier-accepted same-batch candidates -- the caller folds each accepted
            candidate in before the next call, so two near-duplicate candidates from the
            same batch do not both pass).
        scorer: The ``RougeScorer`` from :func:`make_rouge_scorer` (duck-typed: any
            object with ``.score(target, prediction)``).

    Returns:
        ``True`` if the candidate passes the ROUGE-L diversity gate.
    """
    max_sim = -1.0
    for ref_instr in rouge_reference:
        # score(target, prediction); the ROUGE-L F-measure is the similarity the paper
        # names. ``target`` = the existing-pool instruction, ``prediction`` = the
        # candidate (matching the plan's Alg-6 step 1a convention).
        sim = scorer.score(ref_instr, instruction)["rougeL"].fmeasure
        if sim > max_sim:
            max_sim = sim
    # Strict ``<`` per "less than 0.7" (§2.2 line 45); exactly 0.7 rejects.
    return max_sim < ROUGE_L_THRESHOLD


def _contains_excluded_keyword(instruction: str) -> bool:
    """Alg-6 step 2: word-boundary match against ``EXCLUDED_KEYWORDS`` (§2.2 line 45:
    "exclude instructions that contain some specific keywords (e.g., image, picture,
    graph)").

    Uses ``\\b(word)\\b`` case-insensitive matching (matching the reference repo
    ``bootstrap_instructions.py`` line 38 ``find_word_in_string``), so that the keyword
    ``"graph"`` does NOT false-trigger on ``"paragraph"`` / ``"photograph"`` and
    ``"image"`` does NOT false-trigger on ``"imagine"``. A plain substring match would
    over-reject; the word-boundary match is the reference-repo behaviour.
    """
    return any(
        re.search(re.compile(r"\b(" + re.escape(keyword) + r")\b", re.IGNORECASE), instruction)
        for keyword in EXCLUDED_KEYWORDS
    )


def _has_valid_instruction_length(instruction: str) -> bool:
    """Alg-6 step 4a: instruction word-count bounds (§2.2 line 45 "too long or too
    short"), pinned from the reference repo ``bootstrap_instructions.py`` line 52. Keep
    iff ``MIN_INSTRUCTION_WORDS <= word_count <= MAX_INSTRUCTION_WORDS`` (reject if
    ``<= 3`` words or ``> 150`` words)."""
    word_count = len(instruction.split())
    return MIN_INSTRUCTION_WORDS <= word_count <= MAX_INSTRUCTION_WORDS


def _filter_instances(instances: List[Instance]) -> List[Instance]:
    """Alg-6 steps 3-4 (instance-level): drop exact-duplicate instances, drop ALL
    instances if any two share the same non-empty input but differ in output, then drop
    individual instances that repeat their input or are otherwise malformed.

    Mirrors the reference repo ``prepare_for_finetuning.py``
    ``filter_duplicate_instances`` (lines 110-125) + ``filter_invalid_instances`` (lines
    127-140), applied in the same order.

    Args:
        instances: The candidate task's ``(X, Y)`` pairs (X may be ``""`` for
            instructions that need no additional input, §2.1 line 31 -- empty input is
            NOT filtered by the same-input-different-output rule).

    Returns:
        The surviving instances (possibly empty -- an instruction with no surviving
        instance is dropped by ``filter_tasks`` step 5).
    """
    # --- Step 3b: same-input-different-output (reference repo lines 113-119) --------
    # If two instances share the same NON-EMPTY input but have different outputs, the
    # task is ambiguous -- the reference repo drops ALL of its instances. The empty-input
    # guard (X != "") is the Revision #1 correctness fix: empty-input instances share
    # input trivially but are a legitimate format (§2.1 line 31), so they must NOT
    # trigger this rule.
    for i in range(1, len(instances)):
        for j in range(i):
            x_i, y_i = instances[i]
            x_j, y_j = instances[j]
            if x_i == "":
                continue
            if x_i == x_j and y_i != y_j:
                return []

    # --- Step 3a: exact-duplicate instance removal (reference repo line 124) --------
    # ``list(set(instances))`` drops byte-identical (X, Y) tuples. Preserve first-seen
    # order for determinism (the reference's ``set`` is unordered; order-preserving dedup
    # is a faithful, deterministic equivalent).
    seen: set = set()
    deduped: List[Instance] = []
    for instance in instances:
        if instance in seen:
            continue
        seen.add(instance)
        deduped.append(instance)

    # --- Step 4b: per-instance validity (reference repo lines 127-140) --------------
    # Drop an instance if (i) the output repeats the input (exact equality, line 131),
    # (ii) the output is empty (line 134), or (iii) the input or output ends with ":"
    # (line 137 -- an incomplete generation).
    valid: List[Instance] = []
    for x, y in deduped:
        if y == x:
            continue
        if y == "":
            continue
        if x.strip().endswith(":") or y.strip().endswith(":"):
            continue
        valid.append((x, y))
    return valid


def _with_instances(task: Any, instances: List[Instance]) -> Any:
    """Rebuild ``task`` with its (filtered) ``instances``.

    Duck-typed re-targeting of the legacy explicit ``Task(...)`` reconstruction:
    a dataclass task is rebuilt with :func:`dataclasses.replace` (semantically
    identical to the legacy constructor call for
    ``toolsynth.methods.self_instruct.data.Task`` -- same fields, and
    ``__post_init__``'s ``n_t >= 1`` invariant re-checked against the
    non-empty surviving list); a non-dataclass duck type falls back to its
    constructor with the canonical field set.
    """
    if dataclasses.is_dataclass(task) and not isinstance(task, type):
        return dataclasses.replace(task, instances=list(instances))
    return type(task)(
        id=getattr(task, "id", ""),
        instruction=task.instruction,
        instances=list(instances),
        is_classification=getattr(task, "is_classification", False),
        instances_input_first=getattr(task, "instances_input_first", None),
    )


def filter_tasks(
    candidate_tasks: List["Task"],
    task_pool: List["Task"],
    scorer: "rouge_scorer.RougeScorer",
) -> List["Task"]:
    """Apply the §2.2 line 45 filtering rules and return the accepted subset (§2 / Alg-6).

    Implements the INCREMENTAL intra-batch ROUGE-L dedup (Revision #1): candidate tasks
    are iterated in generation order, and each ACCEPTED candidate's instruction is FOLDED
    into the ROUGE-L reference set before the next candidate is evaluated -- so two
    near-duplicate candidates emitted in the SAME generation batch cannot both pass
    (without the fold-in, neither would yet be in the static pool snapshot). The
    reference set starts as the existing-pool instructions (seeds + earlier-accepted
    machine tasks).

    Pipeline (paper-literal order, §2.2 step 4 / Figure 2 line 17 -- filtering runs AFTER
    instance generation):

    1. ROUGE-L diversity gate (incremental, strict ``< 0.7``).
    2. Keyword exclusion (``image`` / ``picture`` / ``graph``).
    3. Instruction word-count bounds (``4..150`` words, reference repo).
    4. Instance-level filtering: same-input-different-output (drop all; guarded on
       ``X != ""``), exact-duplicate tuples, output-repeats-input (exact equality),
       empty-output, trailing-colon.
    5. Drop any task whose instance list is empty after step 4.

    Args:
        candidate_tasks: Tasks produced by Alg-1 step 2.c (each already carrying its
            ``instruction``, ``instances``, and ``is_classification``), in generation
            order. Duck-typed (see the module docstring); the intended type is
            ``toolsynth.methods.self_instruct.data.Task``.
        task_pool: The current pool (seeds + previously accepted machine tasks) -- the
            initial ROUGE-L reference set.
        scorer: A ``RougeScorer(["rougeL"])`` from :func:`make_rouge_scorer`
            (duck-typed: any object with ``.score(target, prediction)``).

    Returns:
        The accepted tasks, in generation order. Each accepted task carries its surviving
        (filtered) ``instances``; the caller adds these to both ``task_pool`` and
        ``machine_task_pool`` (Alg-1 step 2e).
    """
    # The ROUGE-L reference set is the existing-pool instructions. It grows as candidates
    # are accepted, so later candidates are compared against the pool AND earlier-accepted
    # same-batch candidates (Revision #1 incremental semantics).
    rouge_reference: List[str] = [t.instruction for t in task_pool]

    accepted: List[Any] = []
    for cand in candidate_tasks:
        # Step 1: ROUGE-L diversity gate (strict < 0.7).
        if not _passes_rouge_gate(cand.instruction, rouge_reference, scorer):
            continue
        # Fold this accepted candidate's instruction into the reference set BEFORE the
        # next candidate is evaluated (Revision #1 incremental fold-in).
        rouge_reference.append(cand.instruction)

        # Step 2: keyword exclusion (§2.2 line 45: "image, picture, graph").
        if _contains_excluded_keyword(cand.instruction):
            continue
        # Step 4a: instruction word-count heuristic (§2.2 line 45 "too long or too
        # short", reference repo ``bootstrap_instructions.py`` line 52).
        if not _has_valid_instruction_length(cand.instruction):
            continue

        # Steps 3 & 4b: instance-level filtering. Apply on a copy so the candidate's
        # original instance list is not mutated.
        filtered_instances = _filter_instances(list(cand.instances))

        # Step 5: drop tasks with no surviving instance (§2.1 line 31: n_t >= 1; a task
        # with zero instances is not a usable task).
        if not filtered_instances:
            continue

        accepted.append(_with_instances(cand, filtered_instances))
    return accepted


__all__ = [
    "EXCLUDED_KEYWORDS",
    "MAX_INSTRUCTION_WORDS",
    "MIN_INSTRUCTION_WORDS",
    "ROUGE_L_THRESHOLD",
    "filter_tasks",
    "make_rouge_scorer",
]
