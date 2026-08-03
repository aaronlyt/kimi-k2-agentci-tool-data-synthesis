"""Instruction generation stage of SELF-INSTRUCT.

Realizes ``§2 / Alg-2`` (paper.md §2.2 line 37, "Instruction Generation"). The first
step of the four-step data-generation pipeline (§2.2 line 35): prompt ``davinci`` with
the Table 5 template (paper.md lines 319-330) filled by exactly 8 in-context
instructions (6 human-written seeds + 2 model-generated, sampled by the Alg-1
controller), and return the model's newly-generated task instructions. The query
hyperparameters come from Table 4 row "Generating instructions" (paper.md line 311).

Prompt shape (Table 5, paper.md lines 319-330) -- the paper's verbatim ``Task N:``
format (NOT the reference repo's ``{idx}.`` variant; the paper's Table 5 is the
authoritative template and the plan's Alg-2 step 1 mandates it)::

    Come up with a series of tasks:
    Task 1: {incontext_instructions[0]}
    Task 2: {incontext_instructions[1]}
    ...
    Task 8: {incontext_instructions[7]}
    Task 9:

The model continues from ``Task 9:`` and is allowed to generate instructions for new
tasks "until it stops its generation, reaches its length limit or generates 'Task 16'
tokens" (Table 5 caption, paper.md line 331). The stop set enforces the upper bound.

API surface: the OpenAI legacy Completions endpoint via the modern v1+ SDK
(``client.completions.create(...) -> Completion`` with ``response.choices[0].text`` --
verified against context7 ``/openai/openai-python`` and the SELF-INSTRUCT reference
repo ``gpt3_api.py``). The model queried is the paper's ``davinci`` (§3 line 53,
§A.2 line 305); the ``lm_client`` (bound to ``model="davinci"``) is injected by the
caller, so no live key is needed here.
"""

import re

# Table 4 row "Generating instructions" (paper.md line 311). ``model = "davinci"``
# (§3 line 53 / §A.2 line 305). The stop list is the typo-reconciled reading of the
# paper's ``"\\n\\n", "\\n16", "16.", "16."`` (the paper prints ``"16."`` twice -- a
# typo): the intent, per the Table 5 caption ("generates 'Task 16' tokens",
# paper.md line 331), is to stop when the model reaches the 16th generated task. The
# faithful stop set covers the ways the model might emit the ``Task 16`` marker
# (plan Alg-2 ``Method hyperparameters`` note).
INSTRUCTION_GEN_PARAMS: dict = {
    "model": "davinci",
    "temperature": 0.7,
    "top_p": 0.5,
    "frequency_penalty": 0,
    "presence_penalty": 2,
    "max_tokens": 1024,
    "stop": ["\n\n", "\n16", "16.", "16 "],
}

# The verbatim Table 5 prompt skeleton (paper.md lines 319-330). The 8 in-context
# instructions are substituted into the ``Task 1``..``Task 8`` slots; the prompt ends
# with the ``Task 9:`` continuation marker exactly as in Table 5. The skeleton carries
# the fixed header line and the trailing marker; ``str.format`` fills the 8 slots.
INSTRUCTION_GEN_TABLE5_TEMPLATE: str = (
    "Come up with a series of tasks:\n"
    "Task 1: {0}\n"
    "Task 2: {1}\n"
    "Task 3: {2}\n"
    "Task 4: {3}\n"
    "Task 5: {4}\n"
    "Task 6: {5}\n"
    "Task 7: {6}\n"
    "Task 8: {7}\n"
    "Task 9:"
)

# Number of in-context instructions the Table 5 template expects (the 8 ``Task 1``..
# ``Task 8`` slots, §2.2 line 37: "we sample 8 task instructions from this pool as
# in-context examples").
_NUM_INCONTEXT = 8

# Parser for the continuation: the model emits ``Task 9: <body>``, ``Task 10: <body>``,
# ... (it picks up from the ``Task 9:`` marker at the end of the prompt). A task marker
# is ``Task`` + whitespace + an integer, optionally followed by ``:`` or ``.``. The
# reference repo's own parser keys off ``\n\d+\s?\.`` because the repo uses the
# ``{idx}.`` template; here the template is the paper's ``Task N:`` form, so the marker
# is ``Task N``.
_TASK_MARKER_RE = re.compile(r"Task\s*\d+\s*[:.\)]?\s*")


def _build_prompt(incontext_instructions: list[str]) -> str:
    """Fill the Table 5 template with the 8 in-context instructions (Alg-2 step 1).

    Args:
        incontext_instructions: Exactly 8 instruction strings (6 seed + 2
            model-generated), sampled by the Alg-1 controller (§2.2 line 37).

    Returns:
        The Table 5 prompt, ending at the ``Task 9:`` continuation marker.
    """
    if len(incontext_instructions) != _NUM_INCONTEXT:
        raise ValueError(
            f"Table 5 requires exactly {_NUM_INCONTEXT} in-context instructions "
            f"(§2.2 line 37); got {len(incontext_instructions)}."
        )
    # Normalize each instruction to a single collapsed, stripped line -- the Table 5
    # slots are one task per line.
    slots = [re.sub(r"\s+", " ", instr).strip() for instr in incontext_instructions]
    return INSTRUCTION_GEN_TABLE5_TEMPLATE.format(*slots)


def _parse_instructions(continuation: str) -> list[str]:
    """Parse the model's continuation into a list of new instruction strings
    (Alg-2 step 4).

    The continuation begins with the body of ``Task 9`` (the prompt ended at
    ``Task 9:``). Subsequent tasks are introduced by ``Task N:``, ``Task N.``, or a
    bare ``N.`` marker. Each non-empty body is one new instruction; leading/trailing
    whitespace is stripped. An empty generation (nothing before a stop) yields ``[]``.

    Args:
        continuation: ``response.choices[0].text`` from the Completions call.

    Returns:
        The parsed instruction strings, in generation order.
    """
    if not continuation:
        return []
    # Split on any task marker: ``Task 9:``, ``Task 10.``, ``Task 11)``, and also the
    # bare ``10.`` / ``11.`` form the model sometimes emits. The split keeps the body
    # after each marker.
    pieces = re.split(r"(?:Task\s*)?\d+\s*[:.\)]\s*", continuation)
    instructions: list[str] = []
    for piece in pieces:
        instr = re.sub(r"\s+", " ", piece).strip()
        if instr:
            instructions.append(instr)
    return instructions


def generate_instructions(lm_client, incontext_instructions: list[str]) -> list[str]:
    """Generate new task instructions from ``davinci`` (§2 / Alg-2).

    Fills the Table 5 template (paper.md lines 319-330) with the 8 in-context
    instructions, queries the model under the Table 4 "Generating instructions"
    hyperparameter set (paper.md line 311), and parses the continuation into a list of
    new instruction strings.

    Args:
        lm_client: An OpenAI client whose Completions surface is used as
            ``lm_client.completions.create(...)`` (bound to ``model="davinci"`` by the
            caller).
        incontext_instructions: Exactly 8 instruction strings (6 human-written seed +
            2 model-generated), sampled by the Alg-1 controller (§2.2 line 37).

    Returns:
        The model's newly-generated task instructions (1..15 of them; the stop set
        caps at the ``Task 16`` marker). An empty list if the model emitted nothing
        before a stop (Alg-2 boundary: "the model emits nothing before a stop").
    """
    prompt = _build_prompt(incontext_instructions)
    response = lm_client.completions.create(prompt=prompt, **INSTRUCTION_GEN_PARAMS)
    continuation = response.choices[0].text
    return _parse_instructions(continuation)
