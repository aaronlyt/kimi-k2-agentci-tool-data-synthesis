# Plan — `2212.10560_SelfInstruct` (method-code)

This plan implements the paper's **method** — the SELF-INSTRUCT data-generation pipeline and the supervised instruction-tuning procedure — exactly as defined in §2 of `paper.md` (with implementation details deferred to Appendix A). Everything in §3 (statistics / diversity / quality characterization), §4 (experiments, baselines, benchmarks, human eval), and Appendix B (human-evaluation setup) is **out of scope** and intentionally absent.

> **Scope-decision note on the outer loop.** The paper's §2.2 describes the pipeline as "an iterative bootstrapping algorithm" (Figure 2): seed pool → sample → generate → filter → re-add to pool → repeat, until ~52K instructions, then fine-tune. The four numbered pipeline steps (instruction generation, classification identification, instance generation, filtering) are each a discrete method component with its own prompt template and query hyperparameters; they are enumerated as Alg-2..Alg-7 below. The outer loop that sequences and repeats them, plus the §2.3 fine-tuning step, is captured as Alg-1 (the bootstrapping controller) and Alg-8 (the fine-tuning procedure). This decomposition matches the paper's own structure (§2.2 lists "four steps"; §2.1 defines the data; §2.3 defines fine-tuning; Figure 2 ties them together) and avoids duplicating per-step logic.

> **Implementation-surface note (Alg-8 / §1).** The paper fine-tunes the closed `davinci` (GPT-3 175B) via the legacy OpenAI `/v1/fine-tunes` API. `davinci` is not open-weights and that legacy surface is deprecated. Per the user directive **"finetune use trl package"**, Alg-8 is re-implemented on HuggingFace **`trl`** (`SFTTrainer` + `SFTConfig`) with a configurable open-weights HF causal-LM base. The **METHOD is preserved exactly** (§2.3 supervised instruction tuning on multi-template data, completion-only loss = the `prompt_loss_weight=0` equivalent, 2 epochs); only the **base model** (necessarily a HF causal LM rather than closed `davinci`) and the **training surface** (local `trl` trainer rather than the closed OpenAI API) change. This is flagged with `[NOTE]` in Alg-8 and the §1 entries; see Alg-8 for the citation. The generation/querying stages (Alg-2/3/4/5) still query `davinci` via the OpenAI Completions API — only the fine-tuning surface moved to `trl`.

---

## §1 — Packages

### `openai` — `openai>=1.0.0` (Completions API ONLY; generation/querying-only)

- **Version pin** — `openai>=1.0.0`. The modern v1+ SDK exposes the Completions surface the generation stages depend on: `client.completions.create(...)` (the `/v1/completions` endpoint used to query `davinci`).
- **Usage in paper** — **Generation / querying ONLY** (§2.2 steps 1–3, §A.2 Table 4): the frozen `davinci` GPT-3 model is queried via the Completions API to (a) generate new instructions (Table 5), (b) classify each as a classification task or not (Table 6), and (c) generate instances via input-first (Table 7) / output-first (Table 8) prompts. Per-stage temperature / top_p / frequency_penalty / presence_penalty / max_tokens / stop come from Table 4 (paper.md lines 311–313). `[NOTE: openai is now generation/querying-only. The legacy `openai.File`/`openai.FineTune` (`/v1/files`, `/v1/fine-tunes`) finetune surfaces are NO LONGER used by this plan — finetuning moved to `trl` (Alg-8). They are intentionally not wired here.]`
- **API usage summary**:
  - `client.completions.create(model="davinci", prompt: str | list[str], temperature: float, top_p: float, frequency_penalty: float, presence_penalty: float, max_tokens: int, stop: str | list[str] | None) -> Completion` — returns `Completion.choices[*].text` (str). Used for all three generation stages; per-stage params from Table 4.
- **Paper / addendum citation** — §2.2 lines 37–45 (generation steps + templates); §3 line 53 (GPT3 access via OpenAI API); §A.2 lines 303–305 (query hyperparameters, Table 4).
- **Source** — context7 `/openai/openai-python` (`client.completions.create` signature; `temperature` range 0–2).

### `rouge-score` — `rouge-score>=0.1.2`

- **Version pin** — `rouge-score>=0.1.2` (Google Research `google-research/rouge`).
- **Usage in paper** — Used **inside the generation pipeline** as a *similarity filter* (§2.2 "Filtering and Postprocessing", paper.md line 45): a new instruction is added to the pool only when its ROUGE-L similarity to **every** existing instruction is `< 0.7`, evaluated **incrementally** against the pool AND earlier-accepted candidates from the same batch (see Alg-6 step 1 for the incremental semantics). (ROUGE-L as an *evaluation metric* in §4 is out of scope and not wired here.)
- **API usage summary**:
  - `from rouge_score import rouge_scorer`
  - `scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)` — `rougeL` is the **sentence-level LCS** ROUGE variant (the package default for sentence-pair similarity; newlines ignored).
  - `score = scorer.score(target: str, prediction: str) -> dict[str, Score]` — returns a `Score` namedtuple with `.precision`, `.recall`, `.fmeasure`. The filter uses `.fmeasure` (paper says "ROUGE-L similarity", which the package exposes as the F-measure).
  - For the diversity filter, call `scorer.score(existing_instruction, new_instruction)["rougeL"].fmeasure`; keep the new instruction iff the max over the reference set is `< 0.7`.
- **Paper / addendum citation** — §2.2 line 45 (ROUGE-L < 0.7 dedup rule, with the "added to the task pool only when … less than 0.7" incremental-add-one-at-a-time semantics).
- **Source** — PyPI https://pypi.org/project/rouge-score/ and GitHub https://github.com/google-research/google-research/blob/master/rouge/rouge_scorer.py (web search verified): `RougeScorer(rouge_types, use_stemmer)`, `scorer.score(target, prediction)` returning `{rouge_type: Score(precision, recall, fmeasure)}`; `rougeL` = sentence-level LCS, `rougeLsum` = summary-level. Paper says "ROUGE-L" → use `rougeL` (sentence-level), matching the SELF-INSTRUCT reference implementation which uses the package default.

### `trl` — `trl>=0.20.0` (finetuning library — HuggingFace SFTTrainer)

- **Version pin** — `trl>=0.20.0`. Versions ≥0.20 expose the modern `SFTConfig(completion_only_loss=...)` / `SFTTrainer(model, args, train_dataset, processing_class)` API and have retired the deprecated `DataCollatorForCompletionOnlyLM` (removed in 0.20.0, per the trl deprecation warning: "This class is deprecated and will be removed in version 0.20.0. To train on completion only, please use the parameter `completion_only_loss` of `SFTConfig` instead.").
- **Usage in paper** — **Finetuning ONLY** (§2.3, §A.3): realizes the supervised instruction-tuning step that turns the vanilla LM into `GPT3_SELF-INST`. The paper's `prompt_loss_weight=0` (train only on completion tokens, §4.1 line 92, §A.3 line 309) maps onto `SFTConfig(completion_only_loss=True)` — the trl-native completion-only loss mechanism for prompt-completion datasets, which masks the prompt tokens from the loss (sets their labels to `ignore_index=-100`). The paper's `n_epochs=2` maps onto `SFTConfig(num_train_epochs=2)`. The paper's "multiple templates to encode the instruction and instance input together" (§2.3 line 49) is realized by building a `datasets.Dataset` of `{"prompt": <encoded I_t + X>, "completion": <Y>}` records across the §2.3 template family. `[NOTE: the METHOD is preserved exactly — supervised instruction tuning, multi-template prompts, completion-only loss, 2 epochs. Only the BASE MODEL necessarily changes from closed davinci to a configurable open-weights HF causal LM; see Alg-8 [NOTE].]`
- **API usage summary**:
  - `from trl import SFTConfig, SFTTrainer`
  - `SFTConfig(output_dir: str, num_train_epochs: int = 2, completion_only_loss: bool = True, per_device_train_batch_size: int | None = None, learning_rate: float | None = None, optim: str | None = None, max_length: int | None = None, ...) -> SFTConfig` — the training config. `completion_only_loss=True` is the default for prompt-completion datasets and is the `prompt_loss_weight=0` equivalent (loss computed on completion tokens only; prompt-token labels masked to `-100`). `num_train_epochs=2` realizes the paper's 2-epoch schedule (§4.1 line 92, §A.3 line 309).
  - `SFTTrainer(model: str | PreTrainedModel, args: SFTConfig, train_dataset: datasets.Dataset, processing_class: PreTrainedTokenizerBase | None = None) -> SFTTrainer` — the trainer. `[NOTE: current trl uses `processing_class` for the tokenizer/processor; the legacy `tokenizer=` argument was fully removed (not a deprecation shim) — verified in trl source `trl/trainer/sft_trainer.py`.]` Call `trainer.train()`; the fine-tuned checkpoint is saved under `args.output_dir`.
  - Prompt-completion dataset format consumed by SFTTrainer (per trl docs `docs/source/sft_trainer.md` "Dataset Format"): each record is `{"prompt": <str>, "completion": <str>}`; when this format is detected, `completion_only_loss` defaults to `True` and the trainer concatenates prompt+completion before tokenizing, masking prompt tokens from the loss.
- **Paper / addendum citation** — §2.3 lines 47–49 (finetuning procedure + multi-template encoding); §4.1 line 92 (`prompt_loss_weight=0`, 2 epochs); §A.3 lines 307–309 (finetuning API, `prompt_loss_weight=0`, 2 epochs, "default hyperparameters"); §3 line 53 / §A.3 line 309 (the paper's `davinci` usage that the HF-base deviation stems from).
- **Source** — context7 `/huggingface/trl` (docs/source/sft_trainer.md: "Train on Completion Only with SFTTrainer", "Dataset Format Examples"; `trl/trainer/sft_trainer.py`: `SFTTrainer.__init__` uses `processing_class`; `trl/trainer/utils.py`: `DataCollatorForCompletionOnlyLM` deprecation/removal pointing to `SFTConfig(completion_only_loss=...)`). Cross-checked against https://huggingface.co/docs/trl/sft_trainer.

### `transformers` — `transformers>=4.46.0` (base-model load + inference `.generate()`)

- **Version pin** — `transformers>=4.46.0` (compatible with `trl>=0.20.0`).
- **Usage in paper** — Two roles in Alg-8: (1) **load the base causal LM** (`AutoModelForCausalLM.from_pretrained`) and its tokenizer (`AutoTokenizer.from_pretrained`) for the HF base model that replaces closed `davinci`; (2) **inference** — the fine-tuned checkpoint is loaded from disk and queried via `model.generate(...)` with greedy/deterministic decoding, the §4.3 line 106 "temperature 0, no nucleus sampling" equivalent.
- **API usage summary**:
  - `from transformers import AutoModelForCausalLM, AutoTokenizer`
  - `AutoTokenizer.from_pretrained(<hf_model_id>) -> PreTrainedTokenizerBase`
  - `AutoModelForCausalLM.from_pretrained(<hf_model_id>, dtype=..., device_map=...) -> PreTrainedModel`
  - `model.generate(input_ids: torch.LongTensor, attention_mask=..., do_sample: bool = False, max_new_tokens: int = ...) -> torch.LongTensor` — greedy decoding is the default when `do_sample=False` (the §4.3 line 106 deterministic-mode equivalent). Returns generated token ids including the prompt; `tokenizer.batch_decode(outputs, skip_special_tokens=True)` yields the text.
- **Paper / addendum citation** — §3 line 53 / §A.3 line 309 (the paper's `davinci` base that the HF causal-LM base replaces — documented deviation); §4.3 line 106 (deterministic decoding: "temperature as 0 and no nucleus sampling").
- **Source** — context7 `/huggingface/transformers` (docs/source/en/llm_tutorial.md: "Generate Text with Greedy Search Decoding" — `model.generate(**model_inputs)` defaults to greedy; docs/source/en/tasks/language_modeling.md: `AutoModelForCausalLM.from_pretrained` + `model.generate(inputs, max_new_tokens=..., do_sample=...)`).

### `datasets` — `datasets>=2.20.0` (build the trl-consumable training dataset)

- **Version pin** — `datasets>=2.20.0`.
- **Usage in paper** — Alg-8 builds the multi-template training corpus as an in-memory `datasets.Dataset` of `{"prompt", "completion"}` records (one per `Task` instance, across the §2.3 template family), which `trl.SFTTrainer` consumes directly. `[NOTE: `jsonlines` is no longer used — the trl path consumes a `datasets.Dataset` directly instead of a JSONL training file (the OpenAI legacy finetune API's JSONL-file contract is gone with that surface). `jsonlines` is therefore removed from this plan.]`
- **API usage summary**:
  - `from datasets import Dataset`
  - `Dataset.from_list(records: list[dict]) -> Dataset` — build the prompt-completion dataset from a Python list of `{"prompt": <str>, "completion": <str>}` records.
- **Paper / addendum citation** — §2.3 line 49 (the multi-template instruction+input → output records); §A.3 line 309 (the finetuning data contract).
- **Source** — context7 `/huggingface/trl` (`docs/source/sft_trainer.md` "Dataset Format Examples" shows the `{"prompt": ..., "completion": ...}` record consumed directly from a `datasets.Dataset`).

### `torch` — `torch>=2.4.0` (tensor backend for transformers/trl)

- **Version pin** — `torch>=2.4.0` (the tensor backend required by `transformers`/`trl` for model forward/generate).
- **Usage in paper** — Implicit compute backend for Alg-8: `model.generate(...)` returns `torch.LongTensor` token ids; the tokenizer call `tokenizer(..., return_tensors="pt")` yields torch tensors fed to `.generate(...)`. No direct torch API is load-bearing for the paper's method — it is a transitive dependency of `transformers`/`trl`.
- **API usage summary**:
  - `tokenizer(prompt, return_tensors="pt") -> BatchEncoding` (with `input_ids: torch.LongTensor`).
  - `model.generate(...)` consumes and returns `torch.LongTensor`.
- **Paper / addendum citation** — §A.3 line 309 (finetuning compute — torch is the backend, not a paper-named dependency).
- **Source** — context7 `/huggingface/transformers` (generate examples use `return_tensors="pt"` and `torch.LongTensor` outputs).

---

## §2 — Algorithms

### Algorithm 1 — Iterative bootstrapping controller (SELF-INSTRUCT outer loop)

- **File / function** — `→ §5 / src/self_instruct/pipeline.py::SelfInstructPipeline.run`.
- **Implemented in** — `src/self_instruct/pipeline.py` (the controller) and `src/self_instruct/seed.py` (realizes the seed-pool loading and the 6-seed in-context sampler that step 2a depends on). The controller *calls* `instruction_generation.py` (Alg-2), `classification_identification.py` (Alg-3), `instance_generation.py` (Alg-4 + Alg-5), `filtering.py` (Alg-6); those algorithms are realized in their own files (not here). Fine-tuning (Alg-8) is launched after the loop in `finetune.py`, which RECEIVES the seed tasks + machine tasks (see step 3).
- **Paper citation** — §2.2 lines 33–45 (the four-step pipeline); §1 lines 19 (iterative bootstrapping algorithm); Figure 2 caption (paper.md line 17).
- **Method hyperparameters**:
  - `num_seed_tasks = 175` — §2.2 line 37 ("we initiate the task pool with 175 tasks"); §1 line 19.
  - `instances_per_seed_task = 1` — §2.2 line 37 ("1 instruction and 1 instance for each task").
  - `num_incontext = 8` — §2.2 line 37 ("we sample 8 task instructions from this pool as in-context examples").
  - `num_incontext_human = 6` — §2.2 line 37 ("6 are from the human-written tasks").
  - `num_incontext_model = 2` — §2.2 line 37 ("2 are from the model-generated tasks in previous steps to promote diversity").
  - `num_seed_classification = 25` — §A.1 line 294 ("25 classification tasks").
  - `num_seed_non_classification = 150` — §A.1 line 294 ("150 non-classification tasks").
  - `target_num_instructions ≈ 52K` — §1 line 21 ("about 52k instructions"); §3.1 line 57. `[NOTE: the paper does not state an explicit stopping criterion beyond "until reaching a large number of tasks" (§1 line 19); 52K is the observed terminal count, not a hard threshold. The controller should expose the target as a configuration; the paper's own run terminated near 52K after enough iterations.]`
  - `num_identification_clf_seeds = 12` — §2.2 line 39 ("12 classification instructions").
  - `num_identification_nonclf_seeds = 19` — §2.2 line 39 ("19 non-classification instructions").
- **Implementation-ready pseudocode**:

  Inputs:
  - `seed_tasks: list[Task]` — the 175 hand-written seed tasks loaded from `seed_tasks.jsonl` (each `Task = {id, instruction, instances: list[(X, Y)], is_classification: bool}`; §2.1, §A.1 line 294).
  - `lm_client` — OpenAI Completions client bound to `model = "davinci"` (§3 line 53, §A.2).
  - `target_num_instructions: int` — terminal pool size (~52K).

  Outputs:
  - `machine_tasks: list[Task]` — model-generated tasks surviving filtering. (The fine-tuning corpus is the UNION of `seed_tasks` and `machine_tasks`; Alg-8 receives both — see step 3 and Alg-8 Inputs.)

  State:
  - `task_pool: list[Task]` — initialized to `seed_tasks` (the 175 seeds); grows each iteration.
  - `machine_task_pool: list[Task]` — subset of `task_pool` that is model-generated (used for the 2 model-gen in-context slots); starts empty.

  Steps:
  1. Initialize: `task_pool ← seed_tasks` (175 tasks); `machine_task_pool ← []`. Seed each task's `is_classification` from the seed annotation (§A.1 line 294: 25 clf + 150 non-clf).
  2. Loop while `len(task_pool) < target_num_instructions`:
     a. **Sample 8 in-context instructions** from `task_pool`: 6 uniformly from `seed_tasks`, 2 uniformly from `machine_task_pool` (§2.2 line 37). If `machine_task_pool` has fewer than 2 entries, fall back to sampling the remainder from `seed_tasks` so the 8 slots are always filled.
     b. **Instruction generation** (→ Alg-2): prompt `davinci` with the Table 5 template filled by the 8 in-context instructions; collect the LM's emitted new-task instructions (split on the `Task N:` markers; stop at the `"Task 16"` token / length limit / `\n\n`, per Table 5 caption line 331 and Table 4 row 1). Yield `candidate_instructions: list[str]`.
     c. For each `instr` in `candidate_instructions`:
        i. **Classification identification** (→ Alg-3): query `davinci` with the Table 6 template (12 clf + 19 non-clf seed exemplars prepended); parse the Yes/No reply → `is_clf: bool`.
        ii. **Instance generation** (→ Alg-4 if `not is_clf`, → Alg-5 if `is_clf`): produce `instances: list[(X, Y)]` for this instruction.
        iii. Assemble `candidate_task = Task(instruction=instr, instances=instances, is_classification=is_clf)`.
     d. **Filtering** (→ Alg-6): apply ROUGE-L < 0.7 **incremental** dedup against `task_pool` (folding each accepted candidate into the reference set before evaluating the next — see Alg-6 step 1), keyword exclusion, instance exact-dup / same-input-diff-output removal, and heuristic validity checks; drop invalid candidates.
     e. **Re-add survivors**: `task_pool ← task_pool + survivors`; `machine_task_pool ← machine_task_pool + survivors`.
  3. Return `machine_tasks = machine_task_pool`. The fine-tuning corpus consumed by Alg-8 is the UNION `seed_tasks + machine_tasks` (see Alg-8 Inputs and the `[NOTE]` there for the convention choice).

  Boundary / special states:
  - Step 2a: when `machine_task_pool` is empty (first iteration), all 8 in-context slots draw from `seed_tasks` — the paper's "2 from model-generated" rule applies "in previous steps" (§2.2 line 37), so the first batch has no model-generated predecessors; the 2 slots are back-filled from seeds rather than dropped.
  - Step 2 loop: paper gives no explicit convergence test other than reaching a large count; the controller stops when the pool reaches `target_num_instructions` (the paper's run reached ~52,445, §3.1 line 57).
  - Empty-input instructions (§2.1 line 31): an instruction may legitimately have `X = ""` (e.g., "write an essay about school safety"); the controller must not reject empty `X`. 35,878 of 82,439 final instances had empty input (Table 1, line 59) — this is expected, not an error.
  - `[NOTE: paper-literal filtering order. §2.2 (lines 35–45) lists filtering as step 4 — AFTER instance generation (step 3); Figure 2 (line 17) likewise shows "generate … instances, followed by filtering." This controller follows the PAPER-LITERAL order (generate instances first, then filter), which spends API calls on instructions that filtering later discards. The SELF-INSTRUCT reference repo optimizes by filtering instructions (ROUGE-L) BEFORE generating instances to save API calls; this plan does NOT reorder — fidelity to the paper's stated order is preserved. Cites §2.2 lines 35–45 + Figure 2 line 17.]`
- **Inference / prediction procedure** — N/A at test time (this is the data-construction controller; it produces the training corpus consumed by Alg-8). The "inference" of this component is the loop itself: load seed pool → repeatedly (sample → generate instructions → classify → generate instances → filter → re-add) until the pool reaches the target size → emit the machine-generated task list (the fine-tuning corpus = seeds + machine tasks). Each stage's LM call follows the Table 4 hyperparameter set for that stage (paper.md line 311).
- **Appendix cross-check** — §2.2 (main body) and §A.1–§A.2 (appendix: seed counts, query hyperparameters) agree. No conflict. Figure 2 (paper.md line 17) is the visual statement of this controller.

---

### Algorithm 2 — Instruction Generation (pipeline step 1)

- **File / function** — `→ §5 / src/self_instruct/instruction_generation.py::generate_instructions`.
- **Implemented in** — `src/self_instruct/instruction_generation.py`; consumed by `src/self_instruct/pipeline.py` (Alg-1 step 2b).
- **Paper citation** — §2.2 lines 37 (definition) + line 35 (step-1 of the four steps); Table 5 (paper.md lines 319–331, the verbatim prompt template) + its caption (line 331); Table 4 row "Generating instructions" (paper.md line 311).
- **Method hyperparameters** (this stage's query hyperparameters, from Table 4 row 1):
  - `temperature = 0.7` — Table 4 line 311, "Generating instructions" row.
  - `top_p = 0.5` — Table 4 line 311.
  - `frequency_penalty = 0` — Table 4 line 311.
  - `presence_penalty = 2` — Table 4 line 311.
  - `beam_size = 1` — Table 4 line 311 (greedy/single-beam sampling; the Completions API has no explicit beam param — `beam_size = 1` means a single sampled completion, i.e. `n=1`).
  - `max_tokens = 1024` — Table 4 line 311.
  - `stop = ["\n\n", "\n16", "16.", "16 "]` — Table 4 line 311. `[NOTE: the paper's Table 4 prints the stop list with a typo (`"\n16", "16.", "16."` duplicated); the intent, from the Table 5 caption ("generates 'Task 16' tokens", line 331), is to stop when the model reaches the 16th generated task. The faithful stop set is `["\n\n", "\n16", "16.", "16 "]` covering the ways the model might emit the Task 16 marker.]`
  - `model = "davinci"` — §3 line 53, §A.2 line 305.
  - `num_incontext = 8` (6 human + 2 model-gen) — §2.2 line 37 (owned by Alg-1, restated here because the Table 5 template has exactly 8 in-context slots).
- **Implementation-ready pseudocode**:

  Inputs:
  - `incontext_instructions: list[str]` — exactly 8 instructions (6 seed + 2 model-generated), sampled by Alg-1.
  - `lm_client` bound to `model = "davinci"`.

  Outputs:
  - `new_instructions: list[str]` — the LM's generated task instructions (1..15 of them; the stop set caps at "Task 16").

  Steps:
  1. Build the prompt by filling the Table 5 template (paper.md lines 319–330) verbatim:
     ```
     Come up with a series of tasks:
     Task 1: {incontext_instructions[0]}
     Task 2: {incontext_instructions[1]}
     ...
     Task 8: {incontext_instructions[7]}
     Task 9:
     ```
     (8 existing + the `Task 9:` continuation marker exactly as in Table 5.)
  2. Call `lm_client.completions.create(model="davinci", prompt=<built prompt>, temperature=0.7, top_p=0.5, frequency_penalty=0, presence_penalty=2, max_tokens=1024, stop=["\n\n", "\n16", "16.", "16 "])`.
  3. Take `response.choices[0].text`.
  4. Parse: split the raw text on the `Task N:` markers (`Task 9:`, `Task 10:`, …); each non-empty body is one new instruction (strip leading/trailing whitespace).
  5. Return the parsed list. Per Table 5 caption (line 331) the model is "allowed to generate instructions for new tasks, until it stops its generation, reaches its length limit or generates 'Task 16' tokens" — the stop set in step 2 enforces the upper bound.

  Boundary / special states:
  - Empty generations (the model emits nothing before a stop) → return `[]`; Alg-1 simply gets no candidates this batch.
  - Malformed markers (model emits `Task 9.` or `9.` instead of `Task 9:`) → the parser should tolerate the `Task <N>` prefix and optional `:`/`.` separator; only the textual body is kept.
- **Inference / prediction procedure** — This component is itself a generation call, so its "inference" is the call in step 2. End-to-end: (a) [state load] receive the 8 in-context instructions from Alg-1; (b) [pre-call transform] format the Table 5 template with the 8 strings in slots 1–8 and append `Task 9:`; (c) [runtime config] set Completions params per Table 4 row 1 (`temp 0.7, top_p 0.5, freq 0, presence 2, max_tokens 1024, stop [...]`); (d) [forward / decoding call] `client.completions.create(...)` on `davinci`, take `choices[0].text`; (e) [post-processing] split on `Task N:` markers, strip whitespace, return the list of new instruction strings. Each stage cites the paper sentence it follows (Table 5 + Table 4 row 1 + Table 5 caption).
- **Appendix cross-check** — §2.2 line 37 and Table 5 (§A.4) agree. No conflict.

---

### Algorithm 3 — Classification Task Identification (pipeline step 2)

- **File / function** — `→ §5 / src/self_instruct/classification_identification.py::is_classification_task`.
- **Implemented in** — `src/self_instruct/classification_identification.py` (the LM-call + Yes/No parse) and `src/self_instruct/seed.py` (`identification_exemplars()` supplies the 12 classification + 19 non-classification exemplars as the fixed Table 6 set, verbatim from the reference repo's `clf_task_template.py::template_1`, §2.2 line 39). Consumed by `src/self_instruct/pipeline.py` (Alg-1 step 2.c.i).
- **Paper citation** — §2.2 line 39 (definition); Table 6 (paper.md lines 333–398, the verbatim few-shot prompt); Table 4 row "Identifying clf. tasks" (paper.md line 311).
- **Method hyperparameters** (from Table 4 row 2):
  - `temperature = 0` — Table 4 line 311 (deterministic decode).
  - `top_p = 0` — Table 4 line 311.
  - `frequency_penalty = 0` — Table 4 line 311.
  - `presence_penalty = 0` — Table 4 line 311.
  - `beam_size = 1` — Table 4 line 311.
  - `max_tokens = 3` — Table 4 line 311 (just enough for "Yes"/"No" + a newline).
  - `stop = ["\n", "Task:"]` — Table 4 line 311.
  - `model = "davinci"` — §3 line 53.
  - `num_clf_exemplars = 12` — §2.2 line 39.
  - `num_nonclf_exemplars = 19` — §2.2 line 39.
- **Implementation-ready pseudocode**:

  Inputs:
  - `target_instruction: str` — the candidate instruction to classify (produced by Alg-2).
  - `seed_exemplars` — the 31 seed examples (12 classification + 19 non-classification) drawn from the seed pool, formatted exactly as in Table 6 (paper.md lines 333–396). The Table 6 template shows each exemplar as a `Task: <instruction>\nIs it classification? Yes|No` pair; the template ends with the bare `Task:` marker. The caller appends ` {instruction for the target task}\nIs it classification?` and the model completes with `Yes` or `No` (verified against the reference repo `identify_clf_or_not.py`, which explicitly appends `"\nIs it classification?"` after the target instruction — the few-shot demonstrations prime this exact continuation).
  - `lm_client` bound to `model = "davinci"`.

  Outputs:
  - `is_clf: bool` — `True` if the model replies "Yes", `False` if "No".

  Steps:
  1. Build the prompt by concatenating the Table 6 header line ("Can the following task be regarded as a classification task with finite output labels?" — paper.md line 334), the 31 exemplar pairs in their Table 6 order, and finally `Task: {target_instruction}\nIs it classification?` (the bare `Task:` marker at the end of the Table 6 template — paper.md line 395 — receives the target instruction and the `Is it classification?` continuation prompt that the few-shot demonstrations prime; the model completes with `Yes`/`No`). This matches the reference repo `identify_clf_or_not.py`, which builds `prefix + " " + instruction.strip() + "\n" + "Is it classification?"`.
  2. Call `lm_client.completions.create(model="davinci", prompt=<built prompt>, temperature=0, top_p=0, frequency_penalty=0, presence_penalty=0, max_tokens=3, stop=["\n", "Task:"])`.
  3. Take `response.choices[0].text`, strip and lowercase.
  4. Parse: if the text starts with `"yes"` → `True`; if it starts with `"no"` → `False`. (The few-shot template primes `Is it classification? Yes/No`, so the 3-token budget covers the answer; the `\n`/`Task:` stops prevent bleed into the next exemplar.)
  5. Return `is_clf`.

  Boundary / special states:
  - Unparseable reply (neither yes nor no within 3 tokens) → the paper gives no explicit fallback. Treat as `False` (non-classification) and let downstream instance generation use the input-first path, but log the anomaly; this is the conservative choice because the input-first path is the default ("We apply the output-first approach to the classification tasks … and the input-first approach to the remaining non-classification tasks", §2.2 line 43).
  - The decision is **purely a router** — it produces no data of its own; its sole consumer is Alg-1 step 2.c.ii which selects Alg-4 vs Alg-5.
- **Inference / prediction procedure** — (a) [state load] receive `target_instruction` + the 31 Table-6 exemplars; (b) [pre-call transform] assemble the Table 6 prompt ending at `Task: {target_instruction}\nIs it classification?`; (c) [runtime config] Completions params per Table 4 row 2 (`temp 0, top_p 0, freq 0, presence 0, max_tokens 3, stop ["\n","Task:"]`); (d) [decoding call] `client.completions.create(...)` on `davinci`, deterministic; (e) [post-processing] lowercase + prefix-match to `yes`/`no` → bool. Cites Table 6 + Table 4 row 2.
- **Appendix cross-check** — §2.2 line 39 and Table 6 (§A.4) agree on the 12+19 exemplar split. No conflict.

---

### Algorithm 4 — Instance Generation, Input-first Approach (pipeline step 3, non-classification)

- **File / function** — `→ §5 / src/self_instruct/instance_generation.py::generate_instances_input_first`.
- **Implemented in** — `src/self_instruct/instance_generation.py`; consumed by `src/self_instruct/pipeline.py` (Alg-1 step 2.c.ii when `is_clf == False`).
- **Paper citation** — §2.2 lines 41 (definition: "Input first Approach, where we can ask an LM to come up with the input fields first based on the instruction, and then produce the corresponding output") + line 43 (applied to non-classification tasks); Table 7 (paper.md lines 400–447, the verbatim prompt template) + its caption (line 447); Table 4 row "Generating instances" (paper.md line 311).
- **Method hyperparameters** (from Table 4 row 3 — shared with Alg-5):
  - `temperature = 0` — Table 4 line 311.
  - `top_p = 0` — Table 4 line 311.
  - `frequency_penalty = 0` — Table 4 line 311.
  - `presence_penalty = 1.5` — Table 4 line 311.
  - `beam_size = 1` — Table 4 line 311.
  - `max_tokens = 300` — Table 4 line 311.
  - `stop = ["Task:"]` — Table 4 line 311.
  - `model = "davinci"` — §3 line 53.
- **Implementation-ready pseudocode**:

  Inputs:
  - `target_instruction: str` — the non-classification instruction to instantiate.
  - `incontext_examples` — a **FIXED verbatim in-context demonstration block** (the in-context `Task: ... / Output: ...` and `Task: ... / Example 1 / Input ... / Output ...` blocks shown verbatim in Table 7, paper.md lines 404–444). This is NOT sampled per call: the paper is silent on how the in-context examples are chosen for instance generation, and the SELF-INSTRUCT reference repo uses a fixed prompt file; the faithful implementation loads the Table 7 in-context body once and prepends it to every call. The template ends with `Task: {Instruction for the target task}` (line 445) and lets the model generate the rest.
  - `lm_client` bound to `model = "davinci"`.

  Outputs:
  - `instances: list[(X: str, Y: str)]` — input/output pairs for `target_instruction`. `X` may be `""` for instructions that need no additional input (§2.1 line 31; Table 7 caption line 447: "For instructions that don't require additional input, the output is allowed to be generated directly").

  Steps:
  1. Build the prompt from the Table 7 template (paper.md lines 400–445): the two-line header ("Come up with examples for the following tasks. Try to generate multiple examples when possible. / If the task doesn't require additional input, you can generate the output directly."), the FIXED in-context example block (Table 7 lines 404–444, verbatim), and finally `Task: {target_instruction}` (line 445).
  2. Call `lm_client.completions.create(model="davinci", prompt=<built prompt>, temperature=0, top_p=0, frequency_penalty=0, presence_penalty=1.5, max_tokens=300, stop=["Task:"])`.
  3. Take `response.choices[0].text` — the model's continuation, which is the instance block for the target task.
  4. Parse the continuation into `(X, Y)` pairs:
     - If the block starts with `Output:` (no input field) → one pair `(X="", Y=<text after Output:>)`. This covers instructions with no additional input (Table 7 first in-context example, lines 404–410; §2.1 line 31).
     - If the block contains `Example N` / `Input N - ...` / `Output: ...` markers (Table 7 lines 412–434), split on `Example N`, extract the `Input`/`List`/`Sentence`/... field as `X` and the `Output:` field as `Y`, yielding multiple pairs.
     - A robust parser keys off the `Output:` marker to bound each `Y` and treats everything between the example header and `Output:` as `X` (defaulting to `""` when there is no input field).
  5. Return the parsed list.

  Boundary / special states:
  - No `Output:` marker in the continuation → discard the block (it is not a valid instance; Alg-6 will also catch this).
  - Multiple `Example N` blocks → all parsed, all returned; Alg-6 dedups exact-duplicate instances and same-input-different-output pairs.
  - Empty input is valid (§2.1 line 31) — do not filter `X == ""` here.
- **Inference / prediction procedure** — (a) [state load] receive `target_instruction` + the FIXED Table-7 in-context block; (b) [pre-call transform] assemble the Table 7 prompt ending at `Task: {target_instruction}`; (c) [runtime config] Completions params per Table 4 row 3 (`temp 0, top_p 0, freq 0, presence 1.5, max_tokens 300, stop ["Task:"]`); (d) [decoding call] `client.completions.create(...)` on `davinci`, deterministic; (e) [post-processing] parse the continuation into `(X, Y)` pairs keyed off `Output:` / `Example N` markers; `X` defaults to `""`. Cites Table 7 + Table 4 row 3 + Table 7 caption.
- **Appendix cross-check** — §2.2 lines 41–43 (main body) and Table 7 (§A.4) agree on the input-first ordering. No conflict.

---

### Algorithm 5 — Instance Generation, Output-first Approach (pipeline step 3, classification)

- **File / function** — `→ §5 / src/self_instruct/instance_generation.py::generate_instances_output_first`.
- **Implemented in** — `src/self_instruct/instance_generation.py` (same module as Alg-4); consumed by `src/self_instruct/pipeline.py` (Alg-1 step 2.c.ii when `is_clf == True`).
- **Paper citation** — §2.2 line 43 (definition: "we additionally propose an Output-first Approach for classification tasks, where we first generate the possible class labels, and then condition the input generation on each class label") + the rationale ("this approach can generate inputs biased toward one label … for grammar error detection, it usually generates grammatical input", §2.2 line 43); Table 8 (paper.md lines 449–503, the verbatim prompt template) + its caption (line 503); Table 4 row "Generating instances" (paper.md line 311).
- **Method hyperparameters** — identical to Alg-4 (same Table 4 row 3, paper.md line 311):
  - `temperature = 0`, `top_p = 0`, `frequency_penalty = 0`, `presence_penalty = 1.5`, `beam_size = 1`, `max_tokens = 300`, `stop = ["Task:"]`, `model = "davinci"`.
- **Implementation-ready pseudocode**:

  Inputs:
  - `target_instruction: str` — the classification instruction to instantiate.
  - `incontext_examples` — a **FIXED verbatim in-context demonstration block** (the classification-task examples shown verbatim in Table 8, paper.md lines 452–500: blocks of the form `Task: <clf instruction>\nClass label: <label>\n<input field>: <text conditioned on that label>\nClass label: <other label>\n<input field>: <text>`). This is NOT sampled per call — same convention as Alg-4 (paper silent; reference repo uses a fixed prompt file). The template ends with `Task: {instruction for the target task}` (line 501).
  - `lm_client` bound to `model = "davinci"`.

  Outputs:
  - `instances: list[(X: str, Y: str)]` — for classification tasks, `Y` is the class label and `X` is the input conditioned on that label. For tasks with no input field, `X = ""` and `Y` is the correct class label (Table 8 header, line 450: "If the task doesn't require input, just generate the correct class label").

  Steps:
  1. Build the prompt from the Table 8 template (paper.md lines 449–501): the header line ("Given the classification task definition and the class labels, generate an input that corresponds to each of the class labels. If the task doesn't require input, just generate the correct class label.", line 450), the FIXED in-context classification example block (Table 8 lines 452–500, verbatim), and finally `Task: {target_instruction}` (line 501).
  2. Call `lm_client.completions.create(model="davinci", prompt=<built prompt>, temperature=0, top_p=0, frequency_penalty=0, presence_penalty=1.5, max_tokens=300, stop=["Task:"])`.
  3. Take `response.choices[0].text` — the continuation, which contains the class-label-first generations for the target task.
  4. Parse the continuation into `(X, Y)` pairs:
     - The output-first ordering means each block is `Class label: <Y>\n<input field name>: <X>` (Table 8 lines 453–454, 462–463, etc.). Iterate: read a `Class label:` line → that is `Y`; the subsequent `<field>:` block until the next `Class label:` (or end) is `X`.
     - If no input field follows a `Class label:` line (header condition, line 450), then `X = ""` and `Y = <the label>` — a label-only instance.
  5. Return the parsed list.

  Boundary / special states:
  - The label-first design is precisely to avoid label-biased inputs (§2.2 line 43); the parser must preserve the pairing `<label Y> → <input X conditioned on Y>`, never re-pair.
  - Empty input is valid for label-only classification tasks (header, line 450).
  - If the model emits no `Class label:` marker → discard the block (Alg-6 also catches it).
- **Inference / prediction procedure** — (a) [state load] receive `target_instruction` + the FIXED Table-8 in-context block; (b) [pre-call transform] assemble the Table 8 prompt ending at `Task: {target_instruction}`; (c) [runtime config] Completions params per Table 4 row 3 (same as Alg-4); (d) [decoding call] `client.completions.create(...)` on `davinci`, deterministic; (e) [post-processing] parse label-first: each `Class label:` opens a new pair with `Y=<label>`, the following field block is `X` (or `""` if none). Cites Table 8 + Table 4 row 3 + Table 8 caption + §2.2 line 43 rationale.
- **Appendix cross-check** — §2.2 line 43 (main body) and Table 8 (§A.4) agree on the label-first ordering and the "generate input conditioned on each class label" rule. No conflict.

---

### Algorithm 6 — Filtering and Postprocessing (pipeline step 4)

- **File / function** — `→ §5 / src/self_instruct/filtering.py::filter_tasks`.
- **Implemented in** — `src/self_instruct/filtering.py`; consumed by `src/self_instruct/pipeline.py` (Alg-1 step 2d).
- **Paper citation** — §2.2 line 45 (the entire step, verbatim: "a new instruction is added to the task pool only when its ROUGE-L similarity with any existing instruction is less than 0.7. We also exclude instructions that contain some specific keywords (e.g., image, picture, graph) … we filter out instances that are exactly the same or those with the same input but different outputs. Invalid generations are identified and filtered out based on heuristics (e.g., instruction is too long or too short, instance output is a repetition of the input)").
- **Method hyperparameters**:
  - `rouge_l_threshold = 0.7` — §2.2 line 45 ("less than 0.7"). The filter keeps a new instruction iff `max over the (growing) reference set of ROUGE-L(new, ref) < 0.7`, evaluated **incrementally** (see step 1).
  - `excluded_keywords = ["image", "picture", "graph"]` — §2.2 line 45 (the paper's named examples "e.g., image, picture, graph"). `[NOTE: the paper writes "e.g.", signalling these are examples, not an exhaustive list; the faithful implementation uses exactly these three to avoid inventing additions, and treats the list as configurable.]`
  - Instruction-length heuristic bounds: **word-count** bounds, resolved from the SELF-INSTRUCT reference repo (`yizhongw/self-instruct`, `self_instruct/bootstrap_instructions.py` line 52: `if len(inst.split()) <= 3 or len(inst.split()) > 150: continue`). Keep an instruction iff `4 <= word_count <= 150` (i.e. `MIN_INSTRUCTION_WORDS = 4`, `MAX_INSTRUCTION_WORDS = 150`); reject if `<= 3` words ("too short") or `> 150` words ("too long"). §2.2 line 45 says only "too long or too short" — the paper gives no numeric thresholds, so the reference repo's word-count bounds are the authoritative pin. (The repo also applies, in the same `post_process_gpt3_response` function, a `capitalize()` normalization and rejects instructions starting with punctuation or a non-ASCII character and those starting with `"Write a program"`; these are reference-repo cleaning rules layered on §2.2 line 45's heuristics — captured here for completeness, but the §2/Alg-6 gate implements the length + keyword-exclusion + instance-level rules the paper names.)
  - Output-repeats-input heuristic: **exact string equality** `Y == X` — §2.2 line 45 ("instance output is a repetition of the input"). RESOLVED against the reference repo (`yizhongw/self-instruct`, `self_instruct/prepare_for_finetuning.py` line 131: `if instance[1] == instance[2]: continue`, where `[1]`=input, `[2]`=output). The reference uses exact equality, NOT a fuzzy/substring check — the conservative faithful reading in the plan is confirmed; no plan change needed beyond the citation.
- **Implementation-ready pseudocode**:

  Inputs:
  - `candidate_tasks: list[Task]` — tasks produced by Alg-1 step 2.c (each with `instruction`, `instances`, `is_classification`), in generation order.
  - `task_pool: list[Task]` — the current pool (seeds + previously accepted machine tasks), the initial ROUGE-L reference set.
  - `rouge_scorer` — a `rouge_score.rouge_scorer.RougeScorer(["rougeL"])` instance (§1 / rouge-score).

  Outputs:
  - `accepted: list[Task]` — tasks passing all filters, to be added to the pool.

  Steps:
  1. **Per-instruction ROUGE-L dedup, INCREMENTAL** (§2.2 line 45: "a new instruction is added to the task pool only when its ROUGE-L similarity with any existing instruction is less than 0.7" — add-one-at-a-time semantics). Initialize `rouge_reference ← [t.instruction for t in task_pool]` (the existing-pool instructions). Iterate `candidate_tasks` in order; maintain `accepted_so_far ← []`. For each `cand`:
     a. Compute `max_sim = max over ref_instr in rouge_reference of rouge_scorer.score(ref_instr, cand.instruction)["rougeL"].fmeasure` (with `max_sim = -inf` if `rouge_reference` is empty).
     b. If `max_sim < 0.7` (strict `<`, per "less than 0.7") → `cand` PASSES the ROUGE-L gate: append `cand.instruction` to `rouge_reference` AND append `cand` to `accepted_so_far` (so the next candidate is compared against the pool AND the earlier-accepted candidates from this same batch). `[NOTE: this incremental fold-in is the correctness fix — without it, two near-duplicate candidates from the same generation batch would both pass because neither is in the static pool snapshot yet. §2.2 line 45's "added to the task pool only when …" implies add-one-at-a-time semantics, so each accepted candidate joins the reference set before the next is evaluated.]`
     c. Else (`max_sim >= 0.7`) → `cand` is REJECTED by the ROUGE-L gate (do not add to `rouge_reference`).
     The output of this step is the ROUGE-L-survivor list `accepted_so_far` (a candidate is compared against the pool + all earlier-accepted same-batch candidates).
  2. **Keyword exclusion** (§2.2 line 45): for each `cand` in `accepted_so_far`, drop `cand` if `cand.instruction` contains any of `excluded_keywords` as a whole word (`\b(word)\b` case-insensitive, matching the reference repo `bootstrap_instructions.py` line 38 `find_word_in_string` -- so "graph" does not false-trigger on "paragraph"/"photograph" and "image" does not on "imagine").
  3. **Instance-level filtering** (§2.2 line 45), for each surviving `cand`:
     a. **Exact-duplicate instance removal**: drop any instance `(X, Y)` that is byte-identical to another instance already in `cand.instances` ("instances that are exactly the same").
     b. **Same-input-different-output removal**: if two instances in `cand.instances` share the same `X` but have different `Y`, drop both ("those with the same input but different outputs").
  4. **Heuristic validity** (§2.2 line 45):
     a. Drop `cand` if its instruction word count is "too long or too short" — bounds resolved from the reference repo (`bootstrap_instructions.py` line 52): reject if `len(instruction.split()) <= 3` or `> 150` (keep iff `4 <= words <= 150`).
     b. Drop any instance `(X, Y)` where `Y` is a repetition of `X` — exact equality `Y == X` (reference repo `prepare_for_finetuning.py` line 131: `if instance[1] == instance[2]: continue`). Also drop any instance whose `Y` is empty or whose `X` or `Y` ends with `":"` (reference repo lines 134/137 — incomplete-generation guard).
  5. Drop any `cand` whose `instances` list is empty after steps 3–4 (an instruction with no valid instances is not a usable task).
  6. Return `accepted` (the survivors of steps 2–5 over the ROUGE-L-survivor list).

  Boundary / special states:
  - Empty-input instances (`X == ""`) are NOT filtered by step 3b (they share input trivially, but the paper treats empty input as a legitimate format, §2.1 line 31; Table 1 reports 35,878 empty-input instances, line 59). Step 3b should only fire when `X != ""`.
  - The ROUGE-L comparison in step 1 is **instruction-to-instruction**, not instance-to-instruction (§2.2 line 45: "its ROUGE-L similarity with any existing instruction"). It is also **sentence-level `rougeL`** (the rouge-score package default for sentence-pair similarity), not summary-level `rougeLsum`.
  - Step 1's `< 0.7` is strict against the GROWING reference set; a similarity of exactly 0.7 rejects, and a candidate near-duplicate of an earlier-accepted same-batch candidate is correctly caught because that earlier candidate was folded into `rouge_reference`.
  - `[NOTE: paper-literal filtering order. This filter runs as §2.2 step 4, AFTER instance generation (§2.2 step 3 / Figure 2 line 17). The reference repo reorders to filter-before-instance-gen to save API calls; this plan keeps the paper-literal order. See Alg-1 boundary note.]`
- **Inference / prediction procedure** — This is a pure-Python filter (no LM call). Its "inference" is the filter pass: (a) [state load] receive `candidate_tasks` (in order) + `task_pool` + the `RougeScorer`; (b) [transform] walk candidates in order with an incrementally-growing `rouge_reference` (pool + earlier-accepted), apply the strict `< 0.7` ROUGE-L gate, fold each accepted candidate into the reference, then apply keyword exclusion, instance dedup/same-input-diff-output rules, length + output-repeats-input heuristics; (c) [output] return the accepted subset. Cites §2.2 line 45 (each sub-rule) + the rouge-score API (§1).
- **Appendix cross-check** — §2.2 line 45 is the sole statement of this step; no appendix restates it. The two paper-silent slots (instruction-length bounds, output-repetition rule) are RESOLVED against the SELF-INSTRUCT reference repo: length = word-count bounds `4..150` (`bootstrap_instructions.py` line 52); output-repeats-input = exact equality `Y == X` (`prepare_for_finetuning.py` line 131). See `Method hyperparameters` above for the citations.

---

### Algorithm 7 — Instruction-data structure (data model: Task, Instance, M(I,X)=Y)

- **File / function** — `→ §5 / src/self_instruct/data.py::Task` (+ `Instance` alias for `(X, Y)`).
- **Implemented in** — `src/self_instruct/data.py` (the `Task` dataclass) and `src/self_instruct/finetune.py` (which encodes each `Task` into the trl training record per Alg-8). Consumed by every other module (`seed.py`, `pipeline.py`, `instruction_generation.py`, `classification_identification.py`, `instance_generation.py`, `filtering.py`).
- **Paper citation** — §2.1 lines 31 (verbatim: "The instruction data we want to generate contains a set of instructions `{I_t}`, each of which defines a task t in natural language. Task t has `n_t ≥ 1` input-output instances `{(X_{t,i}, Y_{t,i})}_{i=1}^{n_t}`. A model M is expected to produce the output, given the task instruction and the corresponding input: `M(I_t, X_{t,i}) = Y_{t,i}`, for `i ∈ {1, ..., n_t}`" + "we allow such instructions that do not require additional input (i.e., X is empty)").
- **Method hyperparameters**:
  - `n_t ≥ 1` — §2.1 line 31 (each task has at least one instance).
  - `X` may be empty (`""`) — §2.1 line 31 ("i.e., X is empty"). This is a structural permission, not a filter.
- **Implementation-ready pseudocode** (data-class definition, not a numerical algorithm):

  ```
  @dataclass
  class Task:
      id: str                  # stable identifier (seed id or generated id)
      instruction: str         # I_t  (§2.1 line 31)
      instances: list[tuple[str, str]]  # [(X_{t,i}, Y_{t,i})]; n_t = len >= 1
      is_classification: bool  # set by Alg-3 for machine tasks; by seed annotation for seeds (§A.1 line 294)
      instances_input_first: bool | None = None  # which Alg-4/5 path produced these (provenance)
  ```

  Invariants (enforced at construction / after Alg-6 filtering):
  - `len(instances) >= 1` (§2.1 line 31: `n_t ≥ 1`; Alg-6 step 5 drops tasks with zero instances).
  - `is_classification == True` ⇒ instances were produced by Alg-5 (output-first); `False` ⇒ Alg-4 (input-first). This pairing is the load-bearing routing decision of §2.2 line 43.
  - `instruction` is a non-empty string after `.strip()` (Alg-6 step 4a enforces the "too short" lower bound).

  Boundary / special states:
  - `X == ""` is a legal instance (§2.1 line 31) — not an error, not filtered.
  - The relation `M(I_t, X_{t,i}) = Y_{t,i}` is the **training target** for Alg-8: given `I_t` and `X_{t,i}` as the prompt, the model must generate `Y_{t,i}`. The data model exists to carry this triple into the fine-tuning dataset.
- **Inference / prediction procedure** — N/A (pure data structure). The structure's "inference" use is in Alg-8: each `Task` is flattened into one trl prompt-completion record per instance, `{"prompt": <encoded I_t + X_{t,i}>, "completion": <Y_{t,i}>}`, following the §2.3 prompt-concatenation rule.
- **Appendix cross-check** — §2.1 is the sole definition; no appendix restates it. No conflict.

---

### Algorithm 8 — Finetuning the LM to follow instructions (§2.3) — via `trl`

- **File / function** — `→ §5 / src/self_instruct/finetune.py::finetune_self_instruct`.
- **Implemented in** — `src/self_instruct/finetune.py` (the `trl` training driver, the multi-template `encode_prompt`, the `build_finetune_dataset` builder, and the `.generate()`-based `predict`) and `src/self_instruct/seed.py` (supplies the `seed_tasks` that Alg-8 includes in the finetuning corpus per the seeds-in-finetuning `[NOTE]` below). Consumes the synthetic corpus produced by Alg-1 (which carries Alg-7 `Task` records) UNION the seed tasks (see Inputs). The prompt-template encoding lives in `finetune.py::encode_prompt` (the multi-template logic of §2.3); the trl dataset construction lives in `finetune.py::build_finetune_dataset`; inference lives in `finetune.py::predict`.
- **Paper citation** — §2.3 lines 47–49 (verbatim: "we concatenate the instruction and instance input as a prompt and train the model to generate the instance output in a standard supervised way. To make the model robust to different formats, we use multiple templates to encode the instruction and instance input together. For example, the instruction can be prefixed with 'Task:' or not, the input can be prefixed with 'Input:' or not, 'Output:' can be appended at the end of the prompt or not, and different numbers of break lines can be put in the middle, etc."); §4.1 line 92 ("We use the default hyper-parameters, except that we set the prompt loss weight to 0, and we train the model for 2 epochs"); §A.3 lines 307–309 ("We conduct this finetuning via OpenAI's finetuning API … we tune all our models with the default hyperparameters of this API … We only set the 'prompt_loss_weight' to 0 … every finetuning experiment is trained for two epochs"); §3 line 53 / §A.3 line 309 (the paper's `davinci` base); §4.3 line 106 (deterministic decoding).
- **[NOTE — implementation-surface deviation, METHOD preserved]** — The paper fine-tunes the closed `davinci` (GPT-3 175B) via the OpenAI finetuning API (§3 line 53, §A.3 line 309). `davinci` is not open-weights and that legacy surface is deprecated. Per the user directive **"finetune use trl package"**, this step is re-implemented on HuggingFace **`trl`** (`SFTTrainer` + `SFTConfig`) with a configurable open-weights HF causal-LM base (§1 / trl). **The METHOD is preserved exactly**: (a) supervised instruction tuning on multi-template prompt data (§2.3 line 49); (b) **completion-only loss** — the paper's `prompt_loss_weight=0` (§4.1 line 92, §A.3 line 309) maps onto `SFTConfig(completion_only_loss=True)`, the trl-native mechanism that masks prompt tokens from the loss (labels set to `ignore_index=-100`); (c) **2 epochs** — `n_epochs=2` maps onto `SFTConfig(num_train_epochs=2)` (§4.1 line 92, §A.3 line 309). **The BASE MODEL necessarily changes** from closed `davinci` to a configurable HF causal LM (e.g. a GPT-2-class or other open causal LM) — `trl`/`transformers` require a HF causal-LM base. This is a base-model substitution only; the tuning procedure is faithful. Cites §3 line 53 / §A.3 line 309 for the paper's `davinci` usage.
- **[NOTE — seeds-in-finetuning convention]** — The paper is **silent** on whether the 175 seed tasks are included in the finetuning data. §2.3 line 49 says "we use it to finetune the original LM" on the "large-scale instruction data" produced by the pipeline (§2.2 line 37); the natural reading is that the full pool (seeds + machine tasks) is the finetuning corpus. **Chosen convention: seeds INCLUDED** — Alg-8 RECEIVES `seed_tasks + machine_tasks` as the finetuning corpus, consistent with §2.3 line 49's "large-scale instruction data" = the full task pool. Alg-1 returns `machine_tasks` only (the machine-generated subset, for the 2 model-gen in-context slots); the corpus union is assembled at the Alg-8 boundary. Cites §2.3 line 49 + §2.2 line 37.
- **Method hyperparameters**:
  - `base_model = <HF causal-LM id>` — `[NOTE — documented deviation]` configurable open-weights HF causal LM (e.g. a GPT-2-class or other open causal LM), replacing the paper's closed `davinci` (175B, §3 line 53, §A.3 line 309). The METHOD is preserved; only the base changes (see `[NOTE]` above).
  - `completion_only_loss = True` — the trl-native `prompt_loss_weight=0` equivalent (§4.1 line 92, §A.3 line 309). For prompt-completion datasets, `SFTConfig(completion_only_loss=True)` is the trl default and masks prompt tokens from the loss. Source: context7 `/huggingface/trl` (`docs/source/sft_trainer.md` "Train on Completion Only with SFTTrainer").
  - `num_train_epochs = 2` — §4.1 line 92, §A.3 line 309 ("trained for two epochs to avoid overfitting the training tasks"). Maps directly from the paper's `n_epochs=2` to the trl/transformers `SFTConfig(num_train_epochs=2)` argument.
  - All other finetune hyperparameters (LR / optimizer / batch size / scheduler) = `trl`/`transformers` `SFTConfig` defaults — §A.3 line 309 ("the default hyperparameters of this API"). `[UNRESOLVED — search target: §A.3 line 309 explicitly says the optimizer / which-params-updated details "are not currently available"; the paper does not name a learning rate, batch size, or optimizer. Do NOT invent values — use the trl/transformers `SFTConfig` defaults (the authoritative source is context7 `/huggingface/trl` `SFTConfig` + the transformers `TrainingArguments` defaults), which is the local-trainer analogue of the paper's "default hyperparameters of this API" stance.]`
  - Multi-template encoding (method choice, §2.3 line 49): `Task:` prefix present/absent × `Input:` prefix present/absent × `Output:` suffix present/absent × "different numbers of break lines" between fields. The paper does not fix an exact template count or a sampling distribution — it says "multiple templates" and lists the axes of variation.
- **Implementation-ready pseudocode**:

  Inputs:
  - `seed_tasks: list[Task]` — the 175 hand-written seed tasks (§A.1 line 294).
  - `machine_tasks: list[Task]` — the synthetic corpus from Alg-1 (machine-generated tasks surviving filtering).
  - `base_model: str` — a HF causal-LM id (e.g. `"gpt2"` / `"gpt2-medium"` / other open causal LM) replacing closed `davinci` (documented deviation, see `[NOTE]`).
  - `completion_only_loss = True`, `num_train_epochs = 2`.
  - `output_dir: str` — where `SFTTrainer` saves the fine-tuned checkpoint.

  Outputs:
  - `checkpoint_path: str` — the filesystem path to the saved HF checkpoint directory (the fine-tuned `GPT3_SELF-INST` analogue), consumable by `predict(...)`.

  Steps:
  1. **Build the multi-template prompt-completion `datasets.Dataset`** (§2.3 line 49: "concatenate the instruction and instance input as a prompt and train the model to generate the instance output"), one record per instance, over the UNION corpus `seed_tasks + machine_tasks`:
     For each `Task t` in `seed_tasks + machine_tasks`, for each `(X_{t,i}, Y_{t,i})` in `t.instances`:
       a. Pick a **template variant** from the §2.3 family (random or round-robin; the paper says "multiple templates" without fixing a distribution). A template is parameterized by:
          - `use_task_prefix ∈ {True, False}` → `"Task: {I_t}"` vs `{I_t}`.
          - `use_input_prefix ∈ {True, False}` → `"Input: {X}"` vs `{X}` (omit the input block entirely if `X == ""`).
          - `use_output_suffix ∈ {True, False}` → append `"Output:"` to the prompt or not.
          - `num_break_lines ∈ {1, 2, ...}` between the instruction block and the input block ("different numbers of break lines").
       b. Assemble `prompt = encode_prompt(I_t, X_{t,i}, template)` and `completion = Y_{t,i}`.
       c. Emit `{"prompt": prompt, "completion": completion}` as one record.
     Collect all records into `dataset = datasets.Dataset.from_list(records)` (§1 / datasets).
  2. **Load the HF base model + tokenizer** (§1 / transformers): `tokenizer = AutoTokenizer.from_pretrained(base_model)`; the model is loaded by `SFTTrainer` from the `model=base_model` id.
  3. **Construct the `SFTConfig`** (§1 / trl): `config = SFTConfig(output_dir=output_dir, num_train_epochs=2, completion_only_loss=True)` — `completion_only_loss=True` is the `prompt_loss_weight=0` equivalent (prompt tokens masked from loss); `num_train_epochs=2` realizes the paper's 2-epoch schedule. Leave all other hyperparameters (LR / optimizer / batch size / scheduler) at trl/transformers defaults per the `[UNRESOLVED]` marker above — do NOT invent values.
  4. **Construct + run the trainer**: `trainer = SFTTrainer(model=base_model, args=config, train_dataset=dataset, processing_class=tokenizer)` (current trl uses `processing_class`, NOT the removed `tokenizer=` arg — verified in trl source). Call `trainer.train()`. The fine-tuned checkpoint is saved under `output_dir`.
  5. Return `checkpoint_path = output_dir` (the saved-checkpoint directory, consumable by `predict(...)`).

  Boundary / special states:
  - Empty-input instances (`X == ""`): the input block is omitted and the prompt is just the (optionally `Task:`-prefixed) instruction (§2.1 line 31 + §2.3 line 49). This is consistent with the input-first Table 7 template which "allows the output to be generated directly" (Table 7 caption, line 447).
  - `completion_only_loss=True` requires a prompt-completion dataset (records with `prompt` and `completion` fields); step 1 emits exactly this format, so the trl default applies (no need to set it explicitly, but it is set for clarity and fidelity to `prompt_loss_weight=0`).
  - The paper does not specify the exact template-count or sampling scheme; the implementation should use a representative subset covering the four axes the paper names, and treat the choice as configurable rather than fixed.
- **Inference / prediction procedure** (loading + querying the fine-tuned artifact — the §4.1 / §4.3 decoding procedure, captured here as the method's prediction flow, NOT the §4.3 evaluation sweep which is out of scope):
  1. **Artifact load**: load the fine-tuned HF model + tokenizer from the saved checkpoint directory — `model = AutoModelForCausalLM.from_pretrained(checkpoint_path)`; `tokenizer = AutoTokenizer.from_pretrained(checkpoint_path)` (§1 / transformers). (The paper's snapshot was an OpenAI-hosted `fine_tuned_model` id; under the trl/HF surface it is a local checkpoint directory — documented deviation.)
  2. **Pre-inference transformation**: encode the prompt — `prompt = encode_prompt(I_t, X, template)` (the §2.3 multi-template encoder, same `encode_prompt` as training); `inputs = tokenizer(prompt, return_tensors="pt")` (§1 / transformers).
  3. **Runtime configuration**: greedy / deterministic decoding — the §4.3 line 106 equivalent ("we use the deterministic generation mode (temperature as 0 and no nucleus sampling)"). On the HF `.generate()` surface this is `do_sample=False` (greedy is the default when `do_sample=False`); set `max_new_tokens` per task (the "Evaluating models" row of Table 4, line 311, gives `max_length = 1024`, but that row is evaluation-config and out of scope for the *method* — captured here only as the default decode length). Cites §4.3 line 106.
  4. **Forward / decoding call**: `outputs = model.generate(**inputs, do_sample=False, max_new_tokens=...)` (§1 / transformers; greedy decoding per context7 `/huggingface/transformers` llm_tutorial.md). Take the generated token ids.
  5. **Post-processing**: `Ŷ = tokenizer.batch_decode(outputs, skip_special_tokens=True)[0]` — strip the prompt prefix (the HF `.generate()` output includes the input prompt) to recover just the completion `Ŷ`, the model's predicted output for `M(I_t, X)`. The paper applies no special post-processing to the fine-tuned model's outputs at inference time (the §4.3 ROUGE-L scoring is evaluation, out of scope). The raw `Ŷ` (prompt-stripped) is the prediction.
  - Each stage cites its paper sentence + the verified library API: artifact = §4.1 line 92 + §A.3 line 309 + trl/transformers `from_pretrained`; pre-inference = §2.3 line 49 + `encode_prompt`; deterministic decode = §4.3 line 106 + `model.generate(do_sample=False)` (context7 `/huggingface/transformers`); post-processing = `tokenizer.batch_decode(..., skip_special_tokens=True)`.
- **Appendix cross-check** — §2.3 (main body) and §A.3 (appendix) agree on `prompt_loss_weight=0` (→ `completion_only_loss=True`) and 2 epochs (→ `num_train_epochs=2`). §4.1 line 92 restates the same two knobs. The trl surface replaces the paper's OpenAI finetuning API (documented deviation, `[NOTE]` above); the two finetune knobs that the paper DOES name (`prompt_loss_weight=0`, `n_epochs=2`) are faithfully mapped, and the rest are left at trl/transformers defaults per the paper's own "default hyperparameters" stance. The `[UNRESOLVED]` slot (the rest of the finetune hyperparameters) is genuinely paper-silent (§A.3 line 309 explicitly says the optimizer details "are not currently available").

---

## §5 — Implementation order

Files are listed in build order across 4 phases. Phase 1 = data model + seeds (no LM calls, no deps). Phase 2 = the three generation stages (Alg-2/3/4/5), each a thin LM-call module. Phase 3 = filtering (Alg-6) + the controller (Alg-1) that sequences them. Phase 4 = fine-tuning (Alg-8, via `trl`) + the inference helper. Within each phase, dependencies run top to bottom.

#### Phase 1 — Data model and seed pool

`src/self_instruct/data.py`
- **Purpose** — Define the `Task` dataclass (Algorithm 7) that carries the instruction-data structure `M(I_t, X_{t,i}) = Y_{t,i}` (§2.1 line 31). Holds the `instruction`, the `instances: list[(X, Y)]`, the `is_classification` flag, and provenance. Enforces the `n_t ≥ 1` and `X may be empty` invariants.
- **Public interface** —
  - `@dataclass Task(id: str, instruction: str, instances: list[tuple[str, str]], is_classification: bool, instances_input_first: bool | None = None)`
  - `Instance = tuple[str, str]` (type alias for `(X, Y)`).
- **Depends on** — none.
- **Consumed by** — `seed.py`, `instruction_generation.py`, `classification_identification.py`, `instance_generation.py`, `filtering.py`, `pipeline.py`, `finetune.py`.
- **Plan references** — `§2 / Alg-7`.

`src/self_instruct/seed.py`
- **Purpose** — Load the 175 hand-written seed tasks (`seed_tasks.jsonl`, 25 classification + 150 non-classification, §A.1 line 294) into `list[Task]`; tag each with `is_classification` from the seed annotation; provide a sampler for the 6-seed in-context slot (Alg-1 step 2a) and for the 12+19 identification exemplars (Alg-3, §2.2 line 39).
- **Public interface** —
  - `load_seed_tasks(path: str = "data/seed_tasks.jsonl") -> list[Task]` — reads the released `seed_tasks.jsonl` (schema `{id, name, instruction, instances:[{input, output}], is_classification}`, one JSON object per line; verified against `yizhongw/self-instruct` repo) into `Task` objects. Stdlib `json` suffices — `jsonlines` is NOT pulled in (dead dependency); the file is one JSON object per line.
  - `sample_seed_instructions(seeds: list[Task], k: int = 6, rng: random.Random | None = None) -> list[str]` — samples `k` instructions uniformly from the seed pool for the Alg-1 step-2a human-seed in-context slot (§2.2 line 37: "6 are from the human-written tasks"; the other 2 in-context slots come from the model-generated pool and are filled by the controller).
  - `identification_exemplars() -> tuple[list[str], list[str]]` — returns `(clf_exemplars, nonclf_exemplars)`, exactly 12 + 19. The exemplar set is the **fixed Table 6 set** encoded verbatim from the reference repo's `self_instruct/templates/clf_task_template.py::template_1` (the authoritative Table 6 source — paper.md lines 333–396 abbreviates the set with a `...` ellipsis, hiding 12 of the 31). The Alg-3 prompt formats each exemplar as `Task: <body>\nIs it classification? Yes|No`. `[NOTE: the §2.2 line 39 phrase "from the seed tasks" is materialized in the reference repo as a fixed template string, not sampled at runtime; the exemplars ARE seed-task instructions, hardcoded as the Table 6 demonstration. This function therefore takes no `seeds` argument — the exemplars are the verbatim Table 6 set, not derived from a loaded pool. Plan signature updated from `identification_exemplars(seeds)` to `identification_exemplars()` to avoid an unused parameter.]`
- **Depends on** — `data.py`.
- **Consumed by** — `pipeline.py`, `classification_identification.py`, `finetune.py` (Alg-8 receives `seed_tasks` to include in the finetuning corpus).
- **Plan references** — `§2 / Alg-1; §2 / Alg-3; §2 / Alg-8`.

#### Phase 2 — Generation stages (each a thin LM-call module)

`src/self_instruct/instruction_generation.py`
- **Purpose** — Algorithm 2: prompt `davinci` with the Table 5 template (8 in-context instructions) and return the model's new-task instructions, using the Table 4 "Generating instructions" hyperparameter set.
- **Public interface** —
  - `generate_instructions(lm_client, incontext_instructions: list[str]) -> list[str]`
  - `INSTRUCTION_GEN_TABLE5_TEMPLATE: str` — the verbatim Table 5 prompt (paper.md lines 319–330).
  - `INSTRUCTION_GEN_PARAMS: dict` — `{"model": "davinci", "temperature": 0.7, "top_p": 0.5, "frequency_penalty": 0, "presence_penalty": 2, "max_tokens": 1024, "stop": ["\n\n", "\n16", "16.", "16 "]}` (Table 4 row 1).
- **Depends on** — `openai` (§1, Completions-only); no internal deps (takes `lm_client` + plain strings).
- **Consumed by** — `pipeline.py`.
- **Plan references** — `§1 / openai; §2 / Alg-2`.

`src/self_instruct/classification_identification.py`
- **Purpose** — Algorithm 3: few-shot Yes/No gate (Table 6, 12 clf + 19 non-clf exemplars) returning `is_classification` for a candidate instruction, using the Table 4 "Identifying clf. tasks" hyperparameter set.
- **Public interface** —
  - `is_classification_task(lm_client, target_instruction: str, clf_exemplars: list[str], nonclf_exemplars: list[str]) -> bool`
  - `CLF_IDENT_TABLE6_TEMPLATE: str` — the verbatim Table 6 prompt skeleton (paper.md lines 333–396) ending at the bare `Task:` marker; the caller appends ` {target_instruction}\nIs it classification?` (per the reference repo `identify_clf_or_not.py`).
  - `CLF_IDENT_PARAMS: dict` — `{"model": "davinci", "temperature": 0, "top_p": 0, "frequency_penalty": 0, "presence_penalty": 0, "max_tokens": 3, "stop": ["\n", "Task:"]}` (Table 4 row 2).
- **Depends on** — `openai` (§1, Completions-only); `seed.py` (for the exemplar lists).
- **Consumed by** — `pipeline.py`.
- **Plan references** — `§1 / openai; §2 / Alg-3`.

`src/self_instruct/instance_generation.py`
- **Purpose** — Algorithms 4 + 5: generate `(X, Y)` instances for a tagged instruction, using the input-first Table 7 template for non-classification tasks and the output-first Table 8 template for classification tasks, both under the Table 4 "Generating instances" hyperparameter set.
- **Public interface** —
  - `generate_instances_input_first(lm_client, target_instruction: str, incontext_examples: str | list) -> list[tuple[str, str]]` — `incontext_examples` is the **FIXED verbatim Table 7 in-context demonstration block** (paper.md lines 404–444), loaded once and prepended to every call; NOT sampled per call.
  - `generate_instances_output_first(lm_client, target_instruction: str, incontext_examples: str | list) -> list[tuple[str, str]]` — `incontext_examples` is the **FIXED verbatim Table 8 in-context demonstration block** (paper.md lines 452–500), loaded once; NOT sampled per call.
  - `generate_instances(lm_client, task: Task, incontext_examples_input_first, incontext_examples_output_first) -> list[tuple[str, str]]` — dispatches on `task.is_classification`.
  - `INPUT_FIRST_TABLE7_TEMPLATE: str` (paper.md lines 400–445); `OUTPUT_FIRST_TABLE8_TEMPLATE: str` (paper.md lines 449–501).
  - `INSTANCE_GEN_PARAMS: dict` — `{"model": "davinci", "temperature": 0, "top_p": 0, "frequency_penalty": 0, "presence_penalty": 1.5, "max_tokens": 300, "stop": ["Task:"]}` (Table 4 row 3).
  - `parse_input_first_block(text: str) -> list[tuple[str, str]]` and `parse_output_first_block(text: str) -> list[tuple[str, str]]` — the continuation parsers (Alg-4 step 4 / Alg-5 step 4).
- **Depends on** — `openai` (§1, Completions-only); `data.py`.
- **Consumed by** — `pipeline.py`.
- **Plan references** — `§1 / openai; §2 / Alg-4; §2 / Alg-5`.

#### Phase 3 — Filtering and controller

`src/self_instruct/filtering.py`
- **Purpose** — Algorithm 6: apply ROUGE-L < 0.7 **incremental** instruction dedup (each accepted candidate is folded into the reference set before the next is evaluated, so same-batch near-duplicates are caught), keyword exclusion (`image/picture/graph`), instance exact-dup / same-input-diff-output removal, and the length + output-repeats-input heuristics. Returns the accepted subset.
- **Public interface** —
  - `filter_tasks(candidate_tasks: list[Task], task_pool: list[Task], scorer: rouge_scorer.RougeScorer) -> list[Task]` — iterates `candidate_tasks` in order with an incrementally-growing `rouge_reference` (pool instructions + earlier-accepted candidates); each candidate passes the strict `< 0.7` ROUGE-L gate against the growing set, and on acceptance its instruction is appended to `rouge_reference`.
  - `make_rouge_scorer() -> rouge_scorer.RougeScorer` — returns `RougeScorer(["rougeL"])` (§1 / rouge-score).
  - `ROUGE_L_THRESHOLD: float = 0.7`; `EXCLUDED_KEYWORDS: list[str] = ["image", "picture", "graph"]`.
- **Depends on** — `rouge-score` (§1); `data.py`.
- **Consumed by** — `pipeline.py`.
- **Plan references** — `§1 / rouge-score; §2 / Alg-6`.

`src/self_instruct/pipeline.py`
- **Purpose** — Algorithm 1: the iterative bootstrapping controller. Loads the seed pool, then loops (sample 8 → Alg-2 generate → Alg-3 classify → Alg-4/5 instantiate → Alg-6 filter → re-add) until the pool reaches the target size (~52K), and emits the machine-generated corpus for fine-tuning (the finetuning corpus = seeds + machine tasks is assembled at the Alg-8 boundary).
- **Public interface** —
  - `class SelfInstructPipeline.__init__(self, lm_client, seed_path: str = "data/seed_tasks.jsonl", target_num_instructions: int = 52_000, rng_seed: int = 0)`
  - `SelfInstructPipeline.run(self) -> tuple[list[Task], list[Task]]` — returns `(seed_tasks, machine_tasks)` so Alg-8 can assemble the full finetuning corpus (seeds INCLUDED per Alg-8 `[NOTE]`). `[NOTE: returning both lets Alg-8 receive the union without re-loading the seed file; the controller still tracks `machine_task_pool` internally for the 2 model-gen in-context slots.]`
- **Depends on** — `data.py`, `seed.py`, `instruction_generation.py`, `classification_identification.py`, `instance_generation.py`, `filtering.py`; `openai` (§1, Completions-only) via the injected `lm_client`.
- **Consumed by** — the top-level entry script (out of scope: experiment runner) and `finetune.py` (consumes the emitted `(seed_tasks, machine_tasks)` corpus).
- **Plan references** — `§1 / openai; §2 / Alg-1` (the controller realizes Alg-1; it *calls* Alg-2/3/4/5/6, which are realized in their own files and named there, not here).

#### Phase 4 — Finetuning (via `trl`) and inference

`src/self_instruct/finetune.py`
- **Purpose** — Algorithm 8: build the multi-template prompt-completion `datasets.Dataset` (one `{"prompt", "completion"}` record per instance over `seed_tasks + machine_tasks`, §2.3 line 49) and fine-tune a configurable HF causal-LM base via `trl.SFTTrainer` with completion-only loss (`completion_only_loss=True`, the `prompt_loss_weight=0` equivalent) and `num_train_epochs=2`. Also exposes the fine-tuned-model inference call (greedy `.generate()`, §4.3 line 106).
- **Public interface** —
  - `encode_prompt(instruction: str, instance_input: str, template: dict) -> str` — the §2.3 multi-template encoder (`Task:`/`Input:`/`Output:` prefix toggles + break-line count). Shared between training and inference.
  - `build_finetune_dataset(tasks: list[Task], templates: list[dict]) -> datasets.Dataset` — returns a `datasets.Dataset` of `{"prompt": <encoded I_t + X>, "completion": <Y>}` records (one per instance), the trl-consumable prompt-completion dataset.
  - `finetune_self_instruct(seed_tasks: list[Task], machine_tasks: list[Task], base_model: str, output_dir: str, templates: list[dict], completion_only_loss: bool = True, num_train_epochs: int = 2) -> str` — assembles the corpus `seed_tasks + machine_tasks` (seeds INCLUDED per the Alg-8 `[NOTE]`), builds the dataset, loads the HF base via `SFTTrainer(model=base_model, args=SFTConfig(output_dir=output_dir, num_train_epochs=num_train_epochs, completion_only_loss=completion_only_loss), train_dataset=..., processing_class=tokenizer)`, calls `trainer.train()`, returns the saved-checkpoint directory path. (Replaces the legacy OpenAI `FineTune` flow.)
  - `predict(checkpoint_path: str, instruction: str, instance_input: str, template: dict, max_new_tokens: int = 1024) -> str` — loads `AutoModelForCausalLM.from_pretrained(checkpoint_path)` + `AutoTokenizer.from_pretrained(checkpoint_path)`, encodes the prompt, calls `model.generate(**inputs, do_sample=False, max_new_tokens=...)` (greedy, §4.3 line 106 deterministic equivalent), strips the prompt prefix via `tokenizer.batch_decode(..., skip_special_tokens=True)`, returns `Ŷ` for `M(I_t, X)`.
- **Depends on** — `trl` (§1), `transformers` (§1), `datasets` (§1), `torch` (§1); `data.py`.
- **Consumed by** — the top-level entry script (out of scope).
- **Plan references** — `§1 / trl; §1 / transformers; §1 / datasets; §1 / torch; §2 / Alg-7; §2 / Alg-8`.
