"""Finetuning and inference for SELF-INSTRUCT.

Realizes ``§2 / Alg-8`` (paper.md §2.3 lines 47-49): the supervised instruction-tuning
step that turns the vanilla LM into ``GPT3_SELF-INST``. The fine-tuning *corpus* is the
union of the seed tasks and the machine-generated tasks (Alg-8 `[NOTE — seeds-in-
finetuning convention]`; each ``Task`` (``§2 / Alg-7``) is flattened into one
prompt-completion record per instance: the prompt concatenates the instruction ``I_t``
and the instance input ``X_{t,i}`` and the completion is the target output ``Y_{t,i}``
(§2.3 line 47: "we concatenate the instruction and instance input as a prompt and train
the model to generate the instance output in a standard supervised way").

The paper fine-tunes the closed ``davinci`` (GPT-3 175B) via the OpenAI finetuning API
(§3 line 53, §A.3 line 309). ``davinci`` is not open-weights and that legacy surface is
deprecated; per the user directive "finetune use trl package", this step is re-implemented
on HuggingFace ``trl`` (``SFTTrainer`` + ``SFTConfig``) with a configurable open-weights HF
causal-LM base. The METHOD is preserved exactly:

* ``SFTConfig(completion_only_loss=True)`` realizes the paper's ``prompt_loss_weight=0``
  (§4.1 line 92, §A.3 line 309) — trl masks prompt tokens from the loss (labels set to
  ``ignore_index=-100``), so only completion tokens contribute (Source: context7
  ``/huggingface/trl`` ``docs/source/sft_trainer.md`` "Train on Completion Only with
  SFTTrainer"; ``True`` is the default for prompt-completion datasets).
* ``SFTConfig(num_train_epochs=2)`` realizes the paper's 2-epoch schedule (§4.1 line 92,
  §A.3 line 309: "every finetuning experiment is trained for two epochs to avoid
  overfitting the training tasks").
* The remaining finetune hyperparameters (LR / optimizer / batch size / scheduler) are
  left at the ``trl``/``transformers`` ``SFTConfig`` defaults per the paper's own "default
  hyperparameters of this API" stance (§A.3 line 309); the optimizer details "are not
  currently available" there, so no values are invented — see the plan Alg-8
  ``[UNRESOLVED]`` marker.
* Multi-template encoding (§2.3 line 49: "we use multiple templates to encode the
  instruction and instance input together … the instruction can be prefixed with 'Task:'
  or not, the input can be prefixed with 'Input:' or not, 'Output:' can be appended at the
  end of the prompt or not, and different numbers of break lines can be put in the middle")
  is realized by :func:`encode_prompt`, parameterized over exactly those four axes.
* Inference uses greedy decoding (``model.generate(do_sample=False)``), the §4.3 line 106
  equivalent ("we use the deterministic generation mode (temperature as 0 and no nucleus
  sampling)"). Source: context7 ``/huggingface/transformers`` ``docs/source/en/llm_tutorial.md``
  "Generate Text with Greedy Search Decoding".

API surface (verified via context7 ``/huggingface/trl``, ``/huggingface/transformers``,
and ``datasets``):

* ``trl.SFTTrainer(model, args, train_dataset, processing_class)`` — the modern arg is
  ``processing_class`` (the legacy ``tokenizer=`` argument was fully removed, not a
  deprecation shim). Source: ``trl/trainer/sft_trainer.py``.
* ``trl.SFTConfig(output_dir, num_train_epochs, completion_only_loss, …)``.
* ``datasets.Dataset.from_list(records)`` builds the prompt-completion dataset from a
  Python list of ``{"prompt": <str>, "completion": <str>}`` records (the standard format
  per ``docs/source/dataset_formats.md``).
* ``transformers.AutoModelForCausalLM.from_pretrained`` / ``AutoTokenizer.from_pretrained``.
* ``model.generate(**inputs, do_sample=False, max_new_tokens=...)`` returns the generated
  token ids (prompt included); ``tokenizer.batch_decode(outputs, skip_special_tokens=True)``
  decodes them.

[NOTE — base-model deviation, METHOD preserved] The paper's base is the closed ``davinci``
(175B, §3 line 53 / §A.3 line 309). This implementation takes a configurable open-weights
HF causal-LM id (``base_model``) instead — ``trl``/``transformers`` require a HF causal-LM
base. The tuning procedure (completion-only loss, 2 epochs, multi-template prompts,
greedy inference) is faithful.
"""

from __future__ import annotations

import datasets
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

from .data import Task

# --- §2.3 line 49 multi-template family ---------------------------------------
# The paper (§2.3 line 49) names four axes of template variation: the ``Task:`` prefix
# on/off, the ``Input:`` prefix on/off, the ``Output:`` suffix appended or not, and
# "different numbers of break lines … in the middle". It does NOT fix a template count or
# a sampling distribution — only "multiple templates". These names are the four axes'
# parameter names for the :func:`encode_prompt` ``template`` dict.
USE_TASK_PREFIX = "use_task_prefix"
USE_INPUT_PREFIX = "use_input_prefix"
USE_OUTPUT_SUFFIX = "use_output_suffix"
NUM_BREAK_LINES = "num_break_lines"

# A representative, fixed subset of template variants covering all four §2.3 axes. The
# paper says "multiple templates" without fixing a count/distribution; this set spans the
# ``Task:`` / ``Input:`` / ``Output:`` prefix toggles and 1-2 break-line counts and is
# round-robin-applied to instances in :func:`build_finetune_dataset` (no invented sampling
# distribution). Empty-input instances omit the input block regardless of template
# (§2.1 line 31: X may be empty; §2.3 line 49).
DEFAULT_TEMPLATES: list[dict] = [
    {
        USE_TASK_PREFIX: True,
        USE_INPUT_PREFIX: True,
        USE_OUTPUT_SUFFIX: True,
        NUM_BREAK_LINES: 2,
    },
    {
        USE_TASK_PREFIX: False,
        USE_INPUT_PREFIX: True,
        USE_OUTPUT_SUFFIX: False,
        NUM_BREAK_LINES: 1,
    },
    {
        USE_TASK_PREFIX: True,
        USE_INPUT_PREFIX: False,
        USE_OUTPUT_SUFFIX: True,
        NUM_BREAK_LINES: 2,
    },
    {
        USE_TASK_PREFIX: False,
        USE_INPUT_PREFIX: False,
        USE_OUTPUT_SUFFIX: True,
        NUM_BREAK_LINES: 1,
    },
]


def encode_prompt(instruction: str, instance_input: str, template: dict) -> str:
    """Encode an instruction + instance input into a prompt (§2.3 line 49).

    Concatenate the instruction ``I_t`` and the instance input ``X`` into a single prompt
    string, applying the §2.3 line 49 multi-template toggles carried by ``template``:

    * ``use_task_prefix`` — prefix the instruction with ``"Task: "`` or not ("the
      instruction can be prefixed with 'Task:' or not").
    * ``use_input_prefix`` — prefix the input block with ``"Input: "`` or not ("the input
      can be prefixed with 'Input:' or not").
    * ``use_output_suffix`` — append ``"Output:"`` at the end of the prompt or not
      ("Output: can be appended at the end of the prompt or not").
    * ``num_break_lines`` — the number of blank lines between the instruction block and
      the input block ("different numbers of break lines can be put in the middle").

    When ``instance_input`` is empty (``X == ""``, §2.1 line 31: "we allow such
    instructions that do not require additional input (i.e., X is empty)"), the input
    block is omitted entirely — there is nothing to prefix, and the prompt is just the
    instruction block.

    Args:
        instruction: The task instruction ``I_t`` (§2.1 line 31).
        instance_input: The instance input ``X_{t,i}`` (may be ``""``).
        template: A dict with the four §2.3 axes (``use_task_prefix``,
            ``use_input_prefix``, ``use_output_suffix``, ``num_break_lines``).

    Returns:
        The encoded prompt string (the training-time prompt, and the inference-time
        input to ``tokenizer(...)``).
    """
    # Instruction block (§2.3 line 49): optionally prefixed with "Task:".
    if template[USE_TASK_PREFIX]:
        instruction_block = f"Task: {instruction}"
    else:
        instruction_block = instruction

    # The blank-line separator between the instruction block and the input block
    # (§2.3 line 49: "different numbers of break lines … in the middle").
    break_lines = "\n" * template[NUM_BREAK_LINES]

    if instance_input:
        # Input block (§2.3 line 49): optionally prefixed with "Input:".
        if template[USE_INPUT_PREFIX]:
            input_block = f"Input: {instance_input}"
        else:
            input_block = instance_input
        prompt = f"{instruction_block}{break_lines}{input_block}"
    else:
        # Empty input (§2.1 line 31): omit the input block entirely.
        prompt = instruction_block

    # §2.3 line 49: "Output: can be appended at the end of the prompt or not". The
    # "Output:" marker cues the completion; it is part of the prompt, not the completion.
    if template[USE_OUTPUT_SUFFIX]:
        prompt = f"{prompt}\nOutput:"

    return prompt


def build_finetune_dataset(
    tasks: list[Task], templates: list[dict] | None = None
) -> datasets.Dataset:
    """Build the trl-consumable prompt-completion dataset (§2.3 lines 47-49).

    For each ``Task t`` in ``tasks``, for each instance ``(X_{t,i}, Y_{t,i})``, emit one
    ``{"prompt": <encoded I_t + X_{t,i}>, "completion": <Y_{t,i}>}`` record (§2.3 line 47:
    "concatenate the instruction and instance input as a prompt and train the model to
    generate the instance output"). The template applied to each instance is chosen
    round-robin from ``templates`` (the paper says "multiple templates" without fixing a
    sampling distribution — round-robin is a fixed, deterministic, distribution-free
    choice that spans the §2.3 axes). Empty-input instances omit the input block
    regardless of the chosen template (§2.1 line 31).

    The caller (``finetune_self_instruct``) passes the UNION ``seed_tasks +
    machine_tasks`` (Alg-8 `[NOTE — seeds-in-finetuning convention]`: seeds INCLUDED).

    Args:
        tasks: The fine-tuning corpus (seeds + machine tasks, per the Alg-8 `[NOTE]`).
        templates: The §2.3 template variants to round-robin across instances. Defaults to
            :data:`DEFAULT_TEMPLATES`.

    Returns:
        A ``datasets.Dataset`` of ``{"prompt": str, "completion": str}`` records in the
        standard prompt-completion format (one per instance), consumed directly by
        ``trl.SFTTrainer`` (``completion_only_loss=True`` applies by default for this
        format, Source: context7 ``/huggingface/trl`` ``docs/source/dataset_formats.md``).
    """
    if templates is None:
        templates = DEFAULT_TEMPLATES

    records: list[dict[str, str]] = []
    # Round-robin template index across ALL instances in the corpus (a deterministic,
    # distribution-free realization of §2.3 line 49's "multiple templates").
    template_idx = 0
    for task in tasks:
        for instance_input, instance_output in task.instances:
            template = templates[template_idx % len(templates)]
            template_idx += 1
            records.append(
                {
                    "prompt": encode_prompt(task.instruction, instance_input, template),
                    "completion": instance_output,
                }
            )

    # Source: context7 /huggingface/trl docs/source/dataset_formats.md (standard
    # prompt-completion format) + datasets.Dataset.from_list.
    return datasets.Dataset.from_list(records)


def finetune_self_instruct(
    seed_tasks: list[Task],
    machine_tasks: list[Task],
    base_model: str,
    output_dir: str,
    templates: list[dict] | None = None,
    completion_only_loss: bool = True,
    num_train_epochs: int = 2,
) -> str:
    """Finetune a configurable HF causal-LM base on the SELF-INSTRUCT corpus (§2 / Alg-8).

    Assembles the corpus ``seed_tasks + machine_tasks`` (Alg-8 `[NOTE — seeds-in-
    finetuning convention]`: seeds INCLUDED; §2.3 line 49: the "large-scale instruction
    data" used to fine-tune), builds the multi-template prompt-completion dataset, and
    fine-tunes ``base_model`` via ``trl.SFTTrainer`` with completion-only loss and 2
    epochs.

    The two finetune knobs the paper DOES name are wired faithfully:

    * ``completion_only_loss=True`` (§4.1 line 92, §A.3 line 309: ``prompt_loss_weight=0``
      → trl masks prompt tokens from the loss). This is the trl default for
      prompt-completion datasets; it is passed explicitly for fidelity and clarity.
    * ``num_train_epochs=2`` (§4.1 line 92, §A.3 line 309: "trained for two epochs to
      avoid overfitting the training tasks").

    All other finetune hyperparameters (LR / optimizer / batch size / scheduler) are left
    at the ``trl``/``transformers`` ``SFTConfig`` defaults per the paper's "default
    hyperparameters of this API" stance (§A.3 line 309 — the optimizer details "are not
    currently available"; see the plan Alg-8 ``[UNRESOLVED]`` marker; no values invented).

    [NOTE — base-model deviation] ``base_model`` is a configurable open-weights HF
    causal-LM id, replacing the paper's closed ``davinci`` (175B, §3 line 53 / §A.3 line
    309). The tuning procedure is faithful.

    Args:
        seed_tasks: The 175 hand-written seed tasks (§A.1 line 294), INCLUDED in the
            fine-tuning corpus per the Alg-8 `[NOTE]`.
        machine_tasks: The synthetic corpus from Alg-1 (machine-generated tasks surviving
            filtering).
        base_model: A HF causal-LM id (e.g. ``"gpt2"`` / ``"gpt2-medium"`` / other open
            causal LM), replacing the paper's closed ``davinci`` (documented deviation).
        output_dir: Where ``SFTTrainer`` saves the fine-tuned checkpoint.
        templates: The §2.3 template variants. Defaults to :data:`DEFAULT_TEMPLATES`.
        completion_only_loss: The ``prompt_loss_weight=0`` equivalent (default ``True``).
        num_train_epochs: The paper's 2-epoch schedule (default ``2``).

    Returns:
        ``output_dir`` — the saved-checkpoint directory path (the fine-tuned
        ``GPT3_SELF-INST`` analogue), consumable by :func:`predict`.
    """
    # Alg-8 step 1: build the multi-template prompt-completion dataset over the UNION
    # corpus seed_tasks + machine_tasks (seeds INCLUDED per the Alg-8 `[NOTE]`).
    corpus = list(seed_tasks) + list(machine_tasks)
    dataset = build_finetune_dataset(corpus, templates=templates)

    # Alg-8 step 2: load the HF base tokenizer (the model is loaded by SFTTrainer from the
    # base_model id below). Source: context7 /huggingface/transformers
    # (AutoTokenizer.from_pretrained).
    tokenizer = AutoTokenizer.from_pretrained(base_model)

    # Alg-8 step 3: construct the SFTConfig. completion_only_loss=True is the
    # prompt_loss_weight=0 equivalent (§4.1 line 92 / §A.3 line 309); num_train_epochs=2
    # realizes the paper's 2-epoch schedule (§4.1 line 92 / §A.3 line 309). All other
    # hyperparameters are left at the trl/transformers SFTConfig defaults per §A.3 line
    # 309's "default hyperparameters" stance — no values invented. Source: context7
    # /huggingface/trl docs/source/sft_trainer.md.
    config = SFTConfig(
        output_dir=output_dir,
        num_train_epochs=num_train_epochs,
        completion_only_loss=completion_only_loss,
    )

    # Alg-8 step 4: construct + run the trainer. The modern trl arg is ``processing_class``
    # (the legacy ``tokenizer=`` argument was fully removed, not a deprecation shim —
    # Source: context7 /huggingface/trl trl/trainer/sft_trainer.py). ``trainer.train()``
    # saves the fine-tuned checkpoint under ``output_dir``.
    trainer = SFTTrainer(
        model=base_model,
        args=config,
        train_dataset=dataset,
        processing_class=tokenizer,
    )
    trainer.train()
    # Save the final fine-tuned checkpoint to output_dir (consumable by predict below).
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    # Alg-8 step 5: return the saved-checkpoint directory path.
    return output_dir


def predict(
    checkpoint_path: str,
    instruction: str,
    instance_input: str,
    template: dict | None = None,
    max_new_tokens: int = 1024,
) -> str:
    """Greedy-decode the fine-tuned model's output for ``M(I_t, X)`` (§4.3 line 106).

    Loads the fine-tuned HF model + tokenizer from the saved checkpoint directory (the
    paper's snapshot was an OpenAI-hosted ``fine_tuned_model`` id; under the trl/HF
    surface it is a local checkpoint directory — documented deviation), encodes the prompt
    with the §2.3 multi-template encoder (the same ``encode_prompt`` as training), and
    decodes greedily via ``model.generate(do_sample=False)`` (the §4.3 line 106
    "temperature as 0 and no nucleus sampling" equivalent — greedy is the default when
    ``do_sample=False``; Source: context7 ``/huggingface/transformers``
    ``docs/source/en/llm_tutorial.md`` "Generate Text with Greedy Search Decoding").

    The generated text includes the input prompt (HF ``.generate()`` echoes it); this
    function strips the prompt prefix to recover just the completion ``Ŷ`` (the model's
    predicted output for ``M(I_t, X)``), per Alg-8 inference step 5.

    The default ``max_new_tokens=1024`` reflects the "Evaluating models" row of Table 4
    (paper.md line 311: ``max_length = 1024``); exposed as a parameter so the caller can
    bound the decode length per task.

    Args:
        checkpoint_path: The fine-tuned checkpoint directory returned by
            :func:`finetune_self_instruct`.
        instruction: The task instruction ``I_t``.
        instance_input: The instance input ``X`` (may be ``""``).
        template: The §2.3 template to use for the prompt. Defaults to the first entry of
            :data:`DEFAULT_TEMPLATES`.
        max_new_tokens: Maximum number of new tokens to generate (default ``1024``,
            Table 4 "Evaluating models" row).

    Returns:
        The prompt-stripped generated ``Ŷ`` for ``M(I_t, X)``.
    """
    if template is None:
        template = DEFAULT_TEMPLATES[0]

    # Alg-8 inference step 1: artifact load (Source: context7 /huggingface/transformers
    # AutoModelForCausalLM.from_pretrained / AutoTokenizer.from_pretrained).
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_path)
    model = AutoModelForCausalLM.from_pretrained(checkpoint_path)

    # Alg-8 inference step 2: pre-inference transformation — encode the prompt with the
    # §2.3 multi-template encoder (§2.3 line 49) and tokenize (return_tensors="pt" per
    # the trl/transformers generate examples).
    prompt = encode_prompt(instruction, instance_input, template)
    inputs = tokenizer(prompt, return_tensors="pt")

    # Alg-8 inference step 3 + 4: runtime configuration + forward/decoding call. Greedy /
    # deterministic decoding (§4.3 line 106) is ``do_sample=False`` (greedy is the default
    # when do_sample=False; Source: context7 /huggingface/transformers
    # docs/source/en/llm_tutorial.md).
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=max_new_tokens,
        )

    # Alg-8 inference step 5: post-processing. batch_decode(..., skip_special_tokens=True)
    # yields the full text (prompt + generation); strip the prompt prefix to recover just
    # the completion Ŷ.
    generated_text = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0]
    if generated_text.startswith(prompt):
        return generated_text[len(prompt):]
    return generated_text
