"""Classification-task identification stage of SELF-INSTRUCT.

Realizes ``§2 / Alg-3`` (paper.md §2.2 line 39, "Classification Task Identification").
The second step of the four-step data-generation pipeline (§2.2 line 35): a few-shot
Yes/No gate that decides whether a candidate instruction (produced by Alg-2) is a
classification task with finite output labels. The decision is purely a router -- it
selects the Alg-5 output-first instance-generation path (classification) vs the Alg-4
input-first path (non-classification) at Alg-1 step 2.c.ii (§2.2 line 43).

Prompt shape (Table 6, paper.md lines 333-396)::

    Can the following task be regarded as a classification task with finite output labels?

    Task: <exemplar body 1>
    Is it classification? Yes
    ...
    Task: <exemplar body 31>
    Is it classification? No
    Task: {target_instruction}
    Is it classification?

The 12 classification + 19 non-classification seed exemplars (§2.2 line 39) are
supplied by ``seed.identification_exemplars()`` (Phase 1), encoded verbatim from the
reference repository's ``self_instruct/templates/clf_task_template.py::template_1``.
Each exemplar is rendered as a ``Task: <body>\\nIs it classification? Yes|No`` pair,
then the target instruction is appended as ``Task: {target}\\nIs it classification?``
and the model completes with ``Yes`` or ``No``. (The trailing ``Is it classification?``
IS appended before the call -- it is the continuation the 31 demonstrations prime; this
matches the reference repo ``identify_clf_or_not.py``, which builds
``prefix + " " + instruction.strip() + "\\n" + "Is it classification?"``. The plan's
Alg-3 was corrected to reflect this.)

Query hyperparameters come from Table 4 row "Identifying clf. tasks" (paper.md line
311): a deterministic decode (``temperature=0``, ``top_p=0``) with a 3-token budget
(just enough for ``Yes``/``No`` + a newline) and ``["\\n", "Task:"]`` stops to prevent
bleed into a phantom next exemplar.

API surface: ``client.completions.create(...) -> Completion`` with
``response.choices[0].text`` (context7 ``/openai/openai-python``; SELF-INSTRUCT
reference repo ``gpt3_api.py``). The model is the paper's ``davinci`` (§3 line 53);
the ``lm_client`` is injected by the caller, so no live key is needed here.
"""

# Table 4 row "Identifying clf. tasks" (paper.md line 311). ``model = "davinci"``
# (§3 line 53). Deterministic decode (temp 0, top_p 0); 3-token budget for the
# Yes/No answer; ``\n`` and ``Task:`` stops prevent the answer from bleeding into a
# phantom next exemplar.
CLF_IDENT_PARAMS: dict = {
    "model": "davinci",
    "temperature": 0,
    "top_p": 0,
    "frequency_penalty": 0,
    "presence_penalty": 0,
    "max_tokens": 3,
    "stop": ["\n", "Task:"],
}

# The Table 6 header line (paper.md line 334), verbatim.
_CLF_IDENT_HEADER: str = (
    "Can the following task be regarded as a classification task with finite output labels?"
)


def _format_exemplar_pair(body: str, is_clf: bool) -> str:
    """Render one Table 6 demonstration pair (``Task: <body>\\nIs it classification? Yes|No``)."""
    label = "Yes" if is_clf else "No"
    return f"Task: {body}\nIs it classification? {label}"


def _build_clf_prompt(
    target_instruction: str,
    clf_exemplars: list[str],
    nonclf_exemplars: list[str],
) -> str:
    """Assemble the Table 6 few-shot prompt (Alg-3 step 1).

    Layout: the Table 6 header, the 31 exemplar pairs (each
    ``Task: <body>\\nIs it classification? Yes|No``), and the trailing target
    ``Task: {target}\\nIs it classification?`` whose answer the model completes.

    The 12 classification + 19 non-classification exemplars (§2.2 line 39) are the
    verbatim Table 6 set (Phase 1 ``seed.identification_exemplars()``, sourced from
    the reference repo ``clf_task_template.py::template_1``). They are rendered here
    grouped as the 12 ``Yes`` pairs followed by the 19 ``No`` pairs -- a faithful
    rendering of the same 31 demonstrations with their correct labels (the few-shot
    signal is unchanged by within-block ordering).

    Args:
        target_instruction: The candidate instruction (from Alg-2) to classify.
        clf_exemplars: The 12 classification exemplar bodies (label ``Yes``).
        nonclf_exemplars: The 19 non-classification exemplar bodies (label ``No``).

    Returns:
        The full Table 6 prompt, ending at ``Task: {target}\\nIs it classification?``.
    """
    pairs = [_format_exemplar_pair(body, True) for body in clf_exemplars]
    pairs += [_format_exemplar_pair(body, False) for body in nonclf_exemplars]
    demonstration_block = "\n\n".join(pairs)
    target_block = f"Task: {target_instruction.strip()}\nIs it classification?"
    # The header is separated from the demonstration block by a blank line (Table 6,
    # paper.md line 335); each pair is separated by a blank line (Table 6 layout);
    # the trailing target follows the last pair after a blank line.
    return f"{_CLF_IDENT_HEADER}\n\n{demonstration_block}\n\n{target_block}"


def is_classification_task(
    lm_client,
    target_instruction: str,
    clf_exemplars: list[str],
    nonclf_exemplars: list[str],
) -> bool:
    """Decide whether ``target_instruction`` is a classification task (§2 / Alg-3).

    Queries ``davinci`` with the Table 6 few-shot prompt and parses the Yes/No reply.

    Args:
        lm_client: An OpenAI client whose Completions surface is used as
            ``lm_client.completions.create(...)`` (bound to ``model="davinci"`` by the
            caller).
        target_instruction: The candidate instruction (from Alg-2) to classify.
        clf_exemplars: The 12 classification exemplar bodies (§2.2 line 39), supplied
            by ``seed.identification_exemplars()``.
        nonclf_exemplars: The 19 non-classification exemplar bodies (§2.2 line 39),
            supplied by ``seed.identification_exemplars()``.

    Returns:
        ``True`` if the model replies ``Yes``, ``False`` if ``No``. An unparseable
        reply (neither yes nor no within the 3-token budget) is treated as ``False``
        (non-classification) -- the conservative choice, since the input-first path is
        the default (§2.2 line 43: "We apply the output-first approach to the
        classification tasks ... and the input-first approach to the remaining
        non-classification tasks").
    """
    prompt = _build_clf_prompt(target_instruction, clf_exemplars, nonclf_exemplars)
    response = lm_client.completions.create(prompt=prompt, **CLF_IDENT_PARAMS)
    text = response.choices[0].text.strip().lower()
    # The few-shot template primes ``Is it classification? Yes/No``, so the 3-token
    # budget covers the answer. Prefix-match tolerates trailing punctuation/whitespace.
    if text.startswith("yes"):
        return True
    if text.startswith("no"):
        return False
    # Unparseable reply: paper gives no explicit fallback; conservative -> non-clf.
    return False
