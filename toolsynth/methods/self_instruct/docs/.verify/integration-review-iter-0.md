# Integration Review Log — `2212.10560_SelfInstruct` — iteration 0

Fresh full re-audit of the implemented method (`./papers/2212.10560_SelfInstruct/src/self_instruct/`, 8 files) against the paper ground truth (`./papers/2212.10560_SelfInstruct/paper.md` main body + Appendices A.1–A.4; no `addendum.md`). `plan.md` is used as a navigation aid only; verdicts are decided by code vs paper. Evaluation metrics, baselines, and results (§3, §4, Appendix B) are out of scope and not audited.

**Self-verify counters (Step 4)**: expected walk-list count = 11 (8 algorithms Alg-1..Alg-8 + Alg-7 data structure counted as a walk item = 8 algorithm anchors + 3 shared utilities). Re-enumerated below: Alg-1, Alg-2, Alg-3, Alg-4, Alg-5, Alg-6, Alg-7 (data structure), Alg-8 = 8 algorithm anchors; shared utilities = OpenAI Completions call, ROUGE-L scorer, multi-template prompt encoder = 3. Walk-list total = 11. `####` mini-section count below = 11. OK.

---

## Integration audit — algorithm & formula fidelity

**Expected algorithm count** (re-enumerated from main body §2.1–§2.3 + Appendix A.1–A.4): 8 — the bootstrapping controller (Alg-1, §1 line 19 / §2.2 lines 35–45 / Figure 2 line 17); instruction generation (Alg-2, §2.2 line 37 + Table 5 lines 319–331); classification identification (Alg-3, §2.2 line 39 + Table 6 lines 333–398); instance generation input-first (Alg-4, §2.2 line 41 + Table 7 lines 400–447); instance generation output-first (Alg-5, §2.2 line 43 + Table 8 lines 449–503); filtering & postprocessing (Alg-6, §2.2 line 45); the instruction-data structure (Alg-7, §2.1 line 31); finetuning (Alg-8, §2.3 lines 47–49 + §A.3 line 309). Appendix-only Table 4 (query hyperparameters, line 311) and Tables 5–8 prompt templates are consumed by Alg-2/3/4/5/8 and audited inside those anchors.
**Expected shared-utility count**: 3 — the OpenAI Completions call (consumed by Alg-2/3/4/5); the ROUGE-L scorer (consumed by Alg-6); the multi-template prompt encoder (consumed by Alg-8 training + Alg-8 inference).

**Walk list (11 items)**: Alg-1 → Alg-2 → Alg-3 → Alg-4 → Alg-5 → Alg-6 → Alg-7 → Alg-8 → Shared utility (OpenAI Completions) → Shared utility (ROUGE-L scorer) → Shared utility (multi-template prompt encoder).

### Enumeration completeness — common-miss list (MANDATORY scan)

Algorithm anchors scan:
- Numbered method steps in §Method (§2.2 line 35 lists the "four steps"): instruction generation / classification identification / instance generation / filtering — all enumerated (Alg-2/3/4-5/6). OK.
- Sampling / decoding procedures that are part of the method: Table 4 query hyperparameters (line 311) govern every generation call — folded into Alg-2/3/4/5 call-site checks; the deterministic inference decode (§4.3 line 106, "temperature as 0 and no nucleus sampling") — folded into Alg-8 inference. OK.
- Prompting templates (Tables 5–8): audited inside Alg-2/3/4/5. OK.
- Training-loop / loss recipe (§2.3 lines 47–49 + §A.3 line 309: concat instruction+input as prompt, train to generate output, prompt_loss_weight=0, 2 epochs, multiple templates) — Alg-8. OK.
- Appendix A.1 seed-task description (175 = 25 clf + 150 non-clf, line 294) — folded into Alg-1 (seed pool init) and the Alg-3 exemplar set. OK.
- Appendix A.2 / A.3 (query + finetune hyperparameters) — folded into Alg-2/3/4/5/8 call sites. OK.

Formula anchors scan: no numbered display equations in the §2 method (the only equation is the data-structure relation `M(I_t, X_{t,i}) = Y_{t,i}`, §2.1 line 31 — covered as Alg-7). The ROUGE-L `< 0.7` threshold (§2.2 line 45) is covered as Alg-6. OK.

Cross-walk the plan: every `plan.md §2 / Algorithm N` entry (Alg-1..Alg-8) has a corresponding walk-list item. Plan §1 packages (`openai`, `rouge-score`, `trl`, `transformers`, `datasets`, `torch`) map onto the 3 shared utilities + the Alg-8 trl surface; no plan anchor is unaccounted for. No `plan-extra` Orphan.

---

### Walkthrough — one mini-section per paper anchor

#### Paper anchor — Algorithm 1 — Iterative bootstrapping controller (SELF-INSTRUCT outer loop)

##### Paper evidence

§1 line 19: "The overall process is an iterative bootstrapping algorithm … which starts off with a limited (e.g., 175 in our study) seed set of manually-written tasks that are used to guide the overall generation." §2.2 line 35: "Our pipeline for data generation consists of four steps: 1) generating task instructions, 2) determining if the instruction represents a classification task, 3) instance generation with either an input-first or output-first approach, and 4) filtering low-quality data." §2.2 line 37: "We initiate the task pool with 175 tasks (1 instruction and 1 instance for each task). For every step, we sample 8 task instructions from this pool as in-context examples. Of the 8 instructions, 6 are from the human-written tasks, and 2 are from the model-generated tasks in previous steps to promote diversity." Figure 2 caption (line 17): "The process starts with a small seed set of tasks as the task pool. Random tasks are sampled from the task pool, and used to prompt an off-the-shelf LM to generate both new instructions and corresponding instances, followed by filtering low-quality or similar generations, and then added back to the initial repository of tasks." §1 line 21: "about 52k instructions" terminal size; §3.1 line 57: 52,445. §A.1 line 294: 25 classification + 150 non-classification = 175 seed tasks. The four-step delegation order is instruction-gen → classification-id → instance-gen → filtering (paper-literal; the reference repo reorders to filter-before-instance-gen, but the paper's §2.2 + Figure 2 order is instance-gen before filtering).

##### Plan navigation aid

`plan.md §2 / Algorithm 1, lines 82–130` (controller structure, step 2a 6+2 sampling with first-batch backfill note, step 2b–2e four-step delegation in paper order, step 3 return signature).

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/self_instruct/pipeline.py:59–251` | `SelfInstructPipeline` controller (the loop, the 8-incontext sampler, the per-candidate build, the return signature). |
| `src/self_instruct/pipeline.py:42–56` | Alg-1 method hyperparameters (`NUM_SEED_TASKS=175`, `NUM_INCONTEXT=8`, `NUM_INCONTEXT_HUMAN=6`, `NUM_INCONTEXT_MODEL=2`, `DEFAULT_TARGET_NUM_INSTRUCTIONS=52_000`). |
| `src/self_instruct/pipeline.py:96–136` | `_sample_incontext_instructions` (6 human + 2 model-gen with first-batch seed backfill + shuffle). |
| `src/self_instruct/pipeline.py:193–251` | `run()` (load 175 seeds → loop while pool < target → sample → generate → classify+instantiate → filter → re-add → return `(seed_tasks, machine_task_pool)`). |
| `src/self_instruct/seed.py:103–163` | `load_seed_tasks` + `sample_seed_instructions` (the 6-seed human-slot sampler). |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| Seed pool of 175 tasks (§2.2 line 37 / §A.1 line 294) | `pipeline.py:44,213–214` | `NUM_SEED_TASKS=175`; `task_pool = list(seed_tasks)` where `seed_tasks = load_seed_tasks(...)` reads all 175 records | `NUM_SEED_TASKS=175` and `load_seed_tasks` reads the released 175-task file → the pool is initialised with the paper's 175 seeds → match |
| Sample 8 in-context instructions = 6 human + 2 model-gen (§2.2 line 37) | `pipeline.py:46–51,96–136` | `NUM_INCONTEXT=8`, `NUM_INCONTEXT_HUMAN=6`, `NUM_INCONTEXT_MODEL=2`; `human = sample_seed_instructions(seed_tasks, k=6)`; `n_from_machine = min(2, len(machine_task_pool))`; shortfall back-filled from seeds; combined list shuffled | Code draws exactly 6 from seeds + min(2, machine pool) from machine, back-filling the first-batch shortfall from seeds so all 8 slots are filled, matching §2.2 line 37's "6 … and 2 … in previous steps" (first batch has no predecessors → backfill is a faithful reading of the paper's intent that 8 slots are always filled) → match |
| Four-step delegation in paper order: instruction-gen → classification-id → instance-gen → filtering (§2.2 line 35; Figure 2 line 17) | `pipeline.py:218–246` | Loop body: (2a) sample incontext → (2b) `generate_instructions` → (2c) for each candidate `_build_candidate_task` which calls `is_classification_task` then `generate_instances_*` → (2d) `filter_tasks` → (2e) `task_pool.extend(survivors)` | The loop realises the paper's four-step order exactly: instructions first (step 1), classification-id (step 2), instance generation (step 3), filtering (step 4) — paper-literal ordering preserved (code comment at pipeline.py:235–237 explicitly notes the reference repo reorders but this controller keeps the paper order) → match |
| Re-add survivors to the pool (Figure 2 line 17; §1 line 19) | `pipeline.py:245–246` | `task_pool.extend(survivors); machine_task_pool.extend(survivors)` | Accepted candidates are extended into both the master pool (drives the `len(task_pool) < target` stop) and the machine pool (drives the 2 model-gen in-context slots) → match |
| Stop when pool reaches a large number (~52K, §1 line 21 / §3.1 line 57) | `pipeline.py:218` | `while len(task_pool) < self.target_num_instructions:` with `DEFAULT_TARGET_NUM_INSTRUCTIONS = 52_000` | The loop terminates once the pool reaches the paper's observed terminal count (~52K); 52,445 (§3.1) ≈ 52,000 target → match |
| Output: the generated task pool consumed downstream for finetuning (§2.3 line 47) | `pipeline.py:251` | `return seed_tasks, machine_task_pool` | Returns the (seed, machine) pair so Alg-8 can assemble the union corpus `seed_tasks + machine_tasks` — the union is the "large-scale instruction data" of §2.3 line 49 (seeds-in-finetuning convention is a paper-silent slot; the code's `[NOTE]` documents the chosen reading; judged under Alg-8) → match |
| Pseudocode integrity — controller delegates Alg-2/3/4/5/6 rather than reimplementing them | `pipeline.py:30–40,162–179,224,239` | Imports + calls `generate_instructions`, `is_classification_task`, `generate_instances_output_first`/`generate_instances_input_first`, `filter_tasks` | Each stage is a single delegation to its own module with the correct dispatch (is_clf → output-first, else input-first) realising §2.2 line 43 → match |

**Status**: OK

---

#### Paper anchor — Algorithm 2 — Instruction Generation (pipeline step 1)

##### Paper evidence

§2.2 line 37: "Instruction Generation. At the first step, SELF-INSTRUCT generates new instructions from a small set of seed human-written instructions in a bootstrapping fashion." Table 5 (lines 319–330) gives the verbatim prompt skeleton:

```
Come up with a series of tasks:
Task 1: {instruction for existing task 1}
...
Task 8: {instruction for existing task 8}
Task 9:
```

Table 5 caption (line 331): "8 existing instructions are randomly sampled from the task pool for in-context demonstration. The model is allowed to generate instructions for new tasks, until it stops its generation, reaches its length limit or generates 'Task 16' tokens." Table 4 row "Generating instructions" (line 311): Temp 0.7, Top_P 0.5, Freq Penalty 0, Presence Penalty 2, Beam Size 1, Max Length 1024, Stop Sequences `"\n\n", "\n16", "16.", "16."` (the printed `"16."` twice is a paper typo). §3 line 53: model is `davinci`.

##### Plan navigation aid

`plan.md §2 / Algorithm 2, lines 135–181` (Table 5 template, Table 4 row 1 hyperparameters, `Task N:` parser, stop-set reconciliation note).

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/self_instruct/instruction_generation.py:42–50` | `INSTRUCTION_GEN_PARAMS` — the Table 4 row 1 hyperparameter dict. |
| `src/self_instruct/instruction_generation.py:56–67` | `INSTRUCTION_GEN_TABLE5_TEMPLATE` — verbatim Table 5 skeleton. |
| `src/self_instruct/instruction_generation.py:133–156` | `generate_instructions` — the call + parse. |
| `src/self_instruct/instruction_generation.py:83–101` | `_build_prompt` — fills the 8 slots, ends at `Task 9:`. |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| Prompt = Table 5 verbatim skeleton ending at `Task 9:` (lines 319–330) | `instruction_generation.py:56–67` | Template is `"Come up with a series of tasks:\nTask 1: {0}\n...\nTask 8: {7}\nTask 9:"` | The code's template matches Table 5 line-for-line (header, 8 numbered `Task N:` slots, trailing `Task 9:` continuation marker) → match |
| 8 in-context instructions (Table 5 caption line 331; §2.2 line 37) | `instruction_generation.py:72,93–97` | `_NUM_INCONTEXT=8`; `_build_prompt` raises `ValueError` if `len != 8` | Exactly 8 slots enforced at the template boundary → match |
| Table 4 row 1: temperature 0.7 | `instruction_generation.py:44` | `"temperature": 0.7` | matches paper 0.7 → match |
| Table 4 row 1: top_p 0.5 | `instruction_generation.py:45` | `"top_p": 0.5` | matches paper 0.5 → match |
| Table 4 row 1: frequency_penalty 0 | `instruction_generation.py:46` | `"frequency_penalty": 0` | matches paper 0 → match |
| Table 4 row 1: presence_penalty 2 | `instruction_generation.py:47` | `"presence_penalty": 2` | matches paper 2 → match |
| Table 4 row 1: max_tokens 1024 | `instruction_generation.py:48` | `"max_tokens": 1024` | matches paper 1024 → match |
| Table 4 row 1: stop set, paper prints `"\n\n", "\n16", "16.", "16."` (the duplicate `"16."` is a paper typo; Table 5 caption line 331 intent = stop at "Task 16") | `instruction_generation.py:49` | `"stop": ["\n\n", "\n16", "16.", "16 "]` | The code keeps `\n\n`, `\n16`, `16.` (deduped from the paper's duplicated print) and substitutes `16 ` (space) for the second `"16."` — a reasonable typo-reconciliation of the paper's duplicated entry toward the Table 5 caption intent ("stop at the 16th task"); the set covers the `\n\n` stop-sequence, the `\n16` task-marker, and the `16.` / `16 ` task-index forms the model may emit. The paper's printed list is internally inconsistent (duplicate `16.`), so no single literal reading exists; the code's reading is faithful to the caption intent → match |
| model = `davinci` (§3 line 53 / §A.2 line 305) | `instruction_generation.py:43` | `"model": "davinci"` in the params dict | matches → match |
| Parse continuation into new instructions split on `Task N:` markers (Table 5 caption line 331) | `instruction_generation.py:104–130,154–156` | `response.choices[0].text` split on `Task\s*\d+\s*[:.\)]?` / bare `\d+\s*[:.\)]`, each non-empty body returned | The parser keys off the `Task N:` / `N.` marker family the Table 5 template primes, recovering the 1–15 new instructions before the `Task 16` stop → match |
| Pseudocode integrity — generation call uses Completions surface + `choices[0].text` | `instruction_generation.py:154–155` | `lm_client.completions.create(prompt=prompt, **INSTRUCTION_GEN_PARAMS)` → `response.choices[0].text` | matches the OpenAI Completions contract (audited as a shared utility below) → match |

**Status**: OK

---

#### Paper anchor — Algorithm 3 — Classification Task Identification (pipeline step 2)

##### Paper evidence

§2.2 line 39: "Classification Task Identification. Because we need two different approaches for classification and non-classification tasks, we next identify whether the generated instruction represents a classification task or not. We prompt the LM in a few-shot way to determine this, using 12 classification instructions and 19 non-classification instructions from the seed tasks. The prompting template is shown in Table 6." Table 6 (lines 333–396) prints the verbatim prompt:

```
Can the following task be regarded as a classification task with finite output labels?

Task: Given my personality and the job, tell me if I would be suitable.
Is it classification? Yes
...
Task: {instruction for the target task}
```

The printed Table 6 ENDS at `Task: {instruction for the target task}` (line 395) — the paper does NOT print a trailing `Is it classification?` after the target task. HOWEVER, Table 4 row 2 "Identifying clf. tasks" (line 311): Temp 0, Top_P 0, Freq 0, Presence 0, Beam 1, Max Length **3**, Stop `"\n", "Task:"`. The `max_tokens=3` budget is only large enough for the model to emit `Yes` or `No` (1–2 tokens) plus a newline — it does NOT fit the model generating both the question line and the answer. This implies the prompt the model actually sees ends with `Is it classification?` (the continuation the 31 demonstrations prime), so the model only needs to complete the single-word answer; otherwise the 3-token budget could not yield the Yes/No decision the pipeline requires. The 31 demonstrations each end `Is it classification? Yes|No`, priming that continuation.

##### Plan navigation aid

`plan.md §2 / Algorithm 3, lines 183–222` (Table 6 template, 12+19 exemplar sourcing from `seed.identification_exemplars()`, Table 4 row 2 hyperparameters, Yes/No parse, plan Alg-3 corrected to append the trailing `Is it classification?`).

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/self_instruct/classification_identification.py:48–56` | `CLF_IDENT_PARAMS` — Table 4 row 2 dict. |
| `src/self_instruct/classification_identification.py:59–103` | Header + `_build_clf_prompt` — Table 6 prompt assembly. |
| `src/self_instruct/classification_identification.py:106–144` | `is_classification_task` — call + Yes/No parse. |
| `src/self_instruct/seed.py:30–100,166–187` | The 31 identification exemplars + `identification_exemplars()` (12 clf + 19 non-clf). |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| Header = "Can the following task be regarded as a classification task with finite output labels?" (Table 6 line 334) | `classification_identification.py:59–61` | `_CLF_IDENT_HEADER` is that exact string | matches verbatim → match |
| 12 classification + 19 non-classification seed exemplars (§2.2 line 39) | `seed.py:30–100,185–187` | `_IDENTIFICATION_EXEMPLARS` has 31 entries; `identification_exemplars()` splits into `[body for … if is_clf]` (12) + `[body for … if not is_clf]` (19) | The exemplar set is exactly 12 + 19 = 31, sourced from the reference repo's `clf_task_template.py::template_1` which is the authoritative full Table 6 source (paper Table 6 abbreviates 12 of the 31 with a `...` ellipsis) → match |
| Each demonstration pair rendered `Task: <body>\nIs it classification? Yes|No` (Table 6 layout) | `classification_identification.py:64–67,96–98` | `_format_exemplar_pair` returns `f"Task: {body}\nIs it classification? {label}"`; pairs joined by `\n\n` | Each of the 31 demonstrations matches the Table 6 per-pair layout and the blank-line separation → match |
| Prompt ends with the target `Task: {instruction}` (Table 6 line 395) | `classification_identification.py:99` | `target_block = f"Task: {target_instruction.strip()}\nIs it classification?"` | The paper's Table 6 AS PRINTED ends at `Task: {instruction for the target task}` with no trailing question; the code APPENDS `\nIs it classification?`. Weighing the printed Table 6 against Table 4 row 2's `max_tokens=3` (which only fits a bare `Yes`/`No` completion, not the model generating the question line AND the answer), the appended trailing question is the only reading consistent with the 3-token budget — the model completes the single-word answer primed by the 31 demonstrations. The printed Table 6 is the prompt-template source but is internally inconsistent with the 3-token budget unless the trailing `Is it classification?` is present; the code resolves this inconsistency correctly → match |
| Table 4 row 2: temperature 0 | `classification_identification.py:50` | `"temperature": 0` | matches → match |
| Table 4 row 2: top_p 0 | `classification_identification.py:51` | `"top_p": 0` | matches → match |
| Table 4 row 2: frequency_penalty 0 | `classification_identification.py:52` | `"frequency_penalty": 0` | matches → match |
| Table 4 row 2: presence_penalty 0 | `classification_identification.py:53` | `"presence_penalty": 0` | matches → match |
| Table 4 row 2: max_tokens 3 | `classification_identification.py:54` | `"max_tokens": 3` | matches; this 3-token budget is the dispositive evidence that the prompt must end with `Is it classification?` (only then does 3 tokens suffice for `Yes`/`No`) → match |
| Table 4 row 2: stop `"\n", "Task:"` | `classification_identification.py:55` | `"stop": ["\n", "Task:"]` | matches; stops prevent the answer bleeding into a phantom next exemplar → match |
| model = `davinci` | `classification_identification.py:49` | `"model": "davinci"` | matches → match |
| Yes/No decision (§2.2 line 39 — the gate is a Yes/No classification) | `classification_identification.py:136–144` | `.strip().lower()`; `startswith("yes")` → True; `startswith("no")` → False; unparseable → False (conservative default to the input-first path per §2.2 line 43) | The Yes/No parse realises the gate; the conservative fallback for unparseable replies is a paper-silent slot and the chosen default (non-classification → input-first, §2.2 line 43's "remaining non-classification tasks") is a reasonable reading → match |
| Decision is purely a router selecting Alg-4 vs Alg-5 (§2.2 line 43) | `pipeline.py:163–179` | `is_clf` returned by `is_classification_task` selects `generate_instances_output_first` (clf) vs `generate_instances_input_first` (non-clf) | matches → match |

**Status**: OK

---

#### Paper anchor — Algorithm 4 — Instance Generation, Input-first Approach (pipeline step 3, non-classification)

##### Paper evidence

§2.2 line 41: "Instance Generation. … A natural way to do this is the Input first Approach, where we can ask an LM to come up with the input fields first based on the instruction, and then produce the corresponding output. … The prompting template is shown in Table 7." Table 7 (lines 400–446) prints the verbatim prompt: header "Come up with examples for the following tasks. Try to generate multiple examples when possible. If the task doesn't require additional input, you can generate the output directly.", followed by demonstration tasks each ending with `Output: <Y>`, and the closing line `Task: {Instruction for the target task}` (line 445). Table 7 caption (line 447): "For instructions that don't require additional input, the output is allowed to be generated directly." Table 4 row "Generating instances" (line 311): Temp 0, Top_P 0, Freq 0, Presence Penalty **1.5**, Beam 1, Max Length **300**, Stop `"Task:"`.

##### Plan navigation aid

`plan.md §2 / Algorithm 4, lines 224–262` (Table 7 verbatim in-context block, Table 4 row 3 hyperparameters shared with Alg-5, `Output:`/`Example N` parser, `X=""` for input-less tasks).

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/self_instruct/instance_generation.py:45–53` | `INSTANCE_GEN_PARAMS` — Table 4 row 3 dict (shared with Alg-5). |
| `src/self_instruct/instance_generation.py:61–155` | `INPUT_FIRST_TABLE7_TEMPLATE` — verbatim Table 7 block. |
| `src/self_instruct/instance_generation.py:304–319` | `_build_instance_prompt` — append ` ` + target + `\n` to the `Task:`-terminated template. |
| `src/self_instruct/instance_generation.py:334–404` | `parse_input_first_block` + `_parse_one_input_output` — Alg-4 step 4 parser. |
| `src/self_instruct/instance_generation.py:463–487` | `generate_instances_input_first` — the call + parse. |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| Prompt = Table 7 verbatim block ending at `Task:` with the target appended as the next task body (Table 7 lines 400–445) | `instance_generation.py:61–155,304–319` | `INPUT_FIRST_TABLE7_TEMPLATE` is the verbatim Table 7 demonstration block (header + the shown tasks each with `Output:` blocks, ending at the bare `Task:` marker); `_build_instance_prompt` returns `template + " " + target.strip() + "\n"` | The code's template reproduces Table 7's header, the shown demonstration tasks, and the trailing bare `Task:` marker; the target instruction is appended exactly as Table 7's closing `Task: {Instruction for the target task}` prescribes → match |
| Input-first: generate input fields, then output (§2.2 line 41) | `instance_generation.py:375–404` | `_parse_one_input_output` splits each chunk on `Output:` → text before = X (with leading `Input:` prefix stripped), text after = Y | The parser preserves the input-then-output pairing of the input-first design → match |
| X may be empty for input-less tasks (§2.1 line 31; Table 7 caption line 447) | `instance_generation.py:353–372,401–404` | A bare `Output: <Y>` chunk yields `raw_x=""` (kept, not filtered); `_parse_one_input_output` returns `("", raw_y)` when there is no text before `Output:` | Empty input is preserved as `("", Y)`, matching the Table 7 caption's "output is allowed to be generated directly" for input-less tasks → match |
| Table 4 row 3: temperature 0 | `instance_generation.py:47` | `"temperature": 0` | matches → match |
| Table 4 row 3: top_p 0 | `instance_generation.py:48` | `"top_p": 0` | matches → match |
| Table 4 row 3: frequency_penalty 0 | `instance_generation.py:49` | `"frequency_penalty": 0` | matches → match |
| Table 4 row 3: presence_penalty 1.5 | `instance_generation.py:50` | `"presence_penalty": 1.5` | matches → match |
| Table 4 row 3: max_tokens 300 | `instance_generation.py:51` | `"max_tokens": 300` | matches → match |
| Table 4 row 3: stop `"Task:"` | `instance_generation.py:52` | `"stop": ["Task:"]` | matches → match |
| model = `davinci` | `instance_generation.py:46` | `"model": "davinci"` | matches → match |
| Pseudocode integrity — call uses Completions + `choices[0].text`; no `Output:` → discard (boundary) | `instance_generation.py:485–487,390–391` | `response.choices[0].text` → `parse_input_first_block`; `_parse_one_input_output` returns `None` for chunks with no `Output:` marker | matches the contract; empty generations yield `[]` → match |

**Status**: OK

---

#### Paper anchor — Algorithm 5 — Instance Generation, Output-first Approach (pipeline step 3, classification)

##### Paper evidence

§2.2 line 43: "Therefore, we additionally propose an Output-first Approach for classification tasks, where we first generate the possible class labels, and then condition the input generation on each class label. The prompting template is shown in Table 8. We apply the output-first approach to the classification tasks identified in the former step, and the input-first approach to the remaining non-classification tasks." Table 8 (lines 449–502) prints the verbatim prompt: header "Given the classification task definition and the class labels, generate an input that corresponds to each of the class labels. If the task doesn't require input, just generate the correct class label.", followed by label-first demonstration blocks (`Class label: <Y>` then the conditioned `<input field>: <X>`), closing line `Task: {instruction for the target task}` (line 501). Table 8 caption (line 503): "The model is prompted to generate the class label first, and then generate the corresponding input. This prompt is used for generating the instances for classification tasks." Shares Table 4 row 3 with Alg-4 (Temp 0, Top_P 0, Freq 0, Presence 1.5, Max Length 300, Stop `"Task:"`).

##### Plan navigation aid

`plan.md §2 / Algorithm 5, lines 267–300` (Table 8 verbatim block, same Table 4 row 3 hyperparameters, label-first `Class label:` parser, `X=""` for label-only tasks).

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/self_instruct/instance_generation.py:45–53` | `INSTANCE_GEN_PARAMS` — Table 4 row 3 (shared). |
| `src/self_instruct/instance_generation.py:161–301` | `OUTPUT_FIRST_TABLE8_TEMPLATE` — verbatim Table 8 block. |
| `src/self_instruct/instance_generation.py:418–459` | `parse_output_first_block` — label-first parser. |
| `src/self_instruct/instance_generation.py:490–516` | `generate_instances_output_first` — the call + parse. |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| Prompt = Table 8 verbatim block ending at `Task:` with target appended (Table 8 lines 449–501) | `instance_generation.py:161–301,304–319` | `OUTPUT_FIRST_TABLE8_TEMPLATE` is the verbatim Table 8 demonstration block ending at the bare `Task:` marker; `_build_instance_prompt` appends ` ` + target + `\n` | The code reproduces Table 8's label-first demonstration structure and appends the target instruction as the closing `Task: {instruction for the target task}` → match |
| Header wording: Table 8 line 450 prints "If the task doesn't require input, just generate the correct class label." | `instance_generation.py:161` | Template header reads "If the task doesn't require input, just generate possible class labels." | The code's header says "just generate **possible** class labels" where the paper's Table 8 prints "just generate the **correct** class label" — a single-word divergence (`possible` vs `correct`) in the verbatim in-context demonstration block header. Semantically the difference is minor (both permit label-only generation for input-less tasks, which is the load-bearing behaviour), but the printed Table 8 header is the authoritative template source and the code deviates from it verbatim. This is a verbatim-prompt divergence in the fixed demonstration block → mismatch (gap #1) |
| Label-first: each `Class label:` opens a new pair, Y=label, X=conditioned input (Table 8 caption line 503; §2.2 line 43) | `instance_generation.py:440–458` | Split on `Class label:`; for each block, split on first newline → first line = class_label (Y), rest = input_text (X); single-line block → `X=""`; pair emitted as `(input_text, class_label)` | The label-first pairing `<Y=label> → <X conditioned on Y>` is preserved exactly, including the label-only `X=""` case for input-less tasks (Table 8 header line 450) → match |
| Dispatch: classification → output-first (§2.2 line 43) | `pipeline.py:172–175` | `if is_clf: generate_instances_output_first(...)` | matches → match |
| Table 4 row 3 hyperparameters (shared with Alg-4) | `instance_generation.py:46–52` | Same `INSTANCE_GEN_PARAMS` dict | temp 0, top_p 0, freq 0, presence 1.5, max_tokens 300, stop `Task:`, model `davinci` — all match Table 4 row 3 → match |
| No `Class label:` in continuation → discard (boundary) | `instance_generation.py:440–441` | `if "Class label:" not in text: return []` | matches → match |

**Status**: FAIL (one verbatim-prompt divergence: gap #1)

---

#### Paper anchor — Algorithm 6 — Filtering and Postprocessing (pipeline step 4)

##### Paper evidence

§2.2 line 45 (verbatim): "Filtering and Postprocessing. To encourage diversity, a new instruction is added to the task pool only when its ROUGE-L similarity with any existing instruction is less than 0.7. We also exclude instructions that contain some specific keywords (e.g., image, picture, graph) that usually can not be processed by LMs. When generating new instances for each instruction, we filter out instances that are exactly the same or those with the same input but different outputs. Invalid generations are identified and filtered out based on heuristics (e.g., instruction is too long or too short, instance output is a repetition of the input)."

Resolved paper-silent slots (paper says only "too long or too short" / "a repetition of the input" / "the same input but different outputs" without numeric thresholds or exact-equality wording; the reference repo `yizhongw/self-instruct` pins them):
- ROUGE-L strict `< 0.7` ("less than 0.7" — strict, paper-literal).
- Length bounds: word-count, keep iff `4 <= words <= 150` (reference repo `bootstrap_instructions.py` line 52: `if len(inst.split()) <= 3 or len(inst.split()) > 150: continue`).
- Output-repeats-input: exact equality `instance[1] == instance[2]` (reference repo `prepare_for_finetuning.py` line 131).
- Same-input-different-output: when two instances share the same NON-EMPTY input but differ in output, drop ALL instances (reference repo lines 113–119; empty-input guard `if instances[i][1] == "": continue`).
- Exact-duplicate instances: `list(set(instances))` tuple dedup (reference repo line 124).
- Incremental intra-batch ROUGE-L dedup: the reference set grows as candidates are accepted so two near-duplicates in the same batch cannot both pass.

##### Plan navigation aid

`plan.md §2 / Algorithm 6, lines 302–346` (ROUGE-L `< 0.7` strict + incremental fold-in, keyword exclusion, word-count bounds 4–150 resolved from reference repo, instance-level rules, paper-literal filter-after-instance-gen order).

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/self_instruct/filtering.py:54` | `ROUGE_L_THRESHOLD = 0.7`. |
| `src/self_instruct/filtering.py:66` | `EXCLUDED_KEYWORDS = ["image", "picture", "graph"]`. |
| `src/self_instruct/filtering.py:73–74` | `MIN_INSTRUCTION_WORDS = 4`, `MAX_INSTRUCTION_WORDS = 150`. |
| `src/self_instruct/filtering.py:93–124` | `_passes_rouge_gate` — strict `<`, max over reference set. |
| `src/self_instruct/filtering.py:127–141` | `_contains_excluded_keyword` — `\b(word)\b` case-insensitive. |
| `src/self_instruct/filtering.py:144–150` | `_has_valid_instruction_length` — `4 <= words <= 150`. |
| `src/self_instruct/filtering.py:153–211` | `_filter_instances` — same-input-diff-output (drop all, X!="" guard), exact-dup dedup, output-repeats-input, empty-output, trailing-colon. |
| `src/self_instruct/filtering.py:214–293` | `filter_tasks` — incremental fold-in + pipeline order. |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| ROUGE-L similarity with any existing instruction < 0.7 (strict; §2.2 line 45 "less than 0.7") | `filtering.py:115–124` | `max_sim` over the reference set; `return max_sim < ROUGE_L_THRESHOLD` (strict `<`) | The strict `<` realises the paper's literal "less than 0.7" — a candidate at exactly 0.7 is rejected (the reference repo uses `> 0.7` i.e. keeps `<= 0.7`, slightly looser at the boundary; the code's strict `<` is the paper-literal reading) → match |
| Incremental intra-batch dedup (reference set grows as candidates accepted) | `filtering.py:256–265` | `rouge_reference = [t.instruction for t in task_pool]`; inside the loop, AFTER the gate passes, `rouge_reference.append(cand.instruction)` BEFORE the next candidate is evaluated | Each accepted candidate is folded into the reference set before the next candidate's gate check, so two near-duplicate same-batch candidates cannot both pass — the incremental semantics the §2.2 line 45 "any existing instruction" reading requires once "existing" is interpreted to include same-batch acceptances → match |
| Instruction-to-instruction ROUGE-L (§2.2 line 45 "its ROUGE-L similarity with any existing instruction") | `filtering.py:120,256` | `scorer.score(ref_instr, instruction)["rougeL"].fmeasure`; reference set is `[t.instruction for t in task_pool]` | The comparison is instruction-to-instruction using the `rougeL` F-measure, exactly as §2.2 line 45 specifies → match |
| Exclude instructions containing keywords image/picture/graph (§2.2 line 45 "contain some specific keywords (e.g., image, picture, graph)") | `filtering.py:66,127–141` | `EXCLUDED_KEYWORDS = ["image","picture","graph"]`; `_contains_excluded_keyword` uses `re.search(r"\b(word)\b", re.IGNORECASE)` | The paper says "contain some specific keywords" and names image/picture/graph as examples ("e.g."). The code uses exactly those three (no invented additions) — faithful to the "e.g." wording. The match mode is WORD-BOUNDARY (`\b`) rather than plain substring "contain". The paper's word "contain" most literally means substring match; the code's `\b` word-boundary match would NOT trigger on `paragraph`/`photograph`/`imagine` (which a plain substring match for `graph`/`picture`/`image` WOULD trigger on). However, the paper's intent is clearly to exclude instructions that reference visual artifacts LMs cannot process — `photograph`/`imagine` are not such references, so word-boundary matching is a more precise realisation of the paper's stated purpose ("keywords … that usually can not be processed by LMs") than a naive substring. The word-boundary choice is a reasonable, intent-preserving interpretation of "contain"; it is not a divergence that mis-implements the filter's purpose. (If read hyper-literally, "contain" = substring and the code's `\b` is marginally narrower, but the paper's `e.g.` + stated rationale support the code's reading.) → match |
| Length heuristic "too long or too short" (§2.2 line 45), resolved as word-count 4–150 | `filtering.py:73–74,144–150` | `MIN_INSTRUCTION_WORDS=4`, `MAX_INSTRUCTION_WORDS=150`; `_has_valid_instruction_length` returns `4 <= len(instruction.split()) <= 150` | The paper says only "too long or too short" with no numeric thresholds; the code pins word-count bounds 4–150 from the reference repo `bootstrap_instructions.py` line 52. This is a reasonable, reference-repo-sourced reading of a paper-silent slot (the paper provides no numeric alternative) → match |
| Output-repeats-input "a repetition of the input" (§2.2 line 45), resolved as exact equality | `filtering.py:204–205` | `if y == x: continue` (exact equality of the instance's output string to its input string) | The paper says "instance output is a repetition of the input"; the code uses exact string equality `y == x`, pinned from the reference repo `prepare_for_finetuning.py` line 131 (`instance[1] == instance[2]`). Exact equality is a faithful, conservative reading of "repetition" (it catches exact repeats; near-repeats are not what "a repetition" most directly names) → match |
| "instances that are exactly the same" (§2.2 line 45) | `filtering.py:190–196` | Order-preserving tuple dedup (`seen: set`, skip if `instance in seen`) | Realises §2.2 line 45's "exactly the same" via byte-identical (X,Y) tuple dedup → match |
| "the same input but different outputs" (§2.2 line 45) | `filtering.py:177–184` | For each pair, if `x_i == x_j and y_i != y_j` and `x_i != ""`: `return []` (drop ALL instances) | Realises §2.2 line 45's "same input but different outputs" — the empty-input guard (`x_i != ""`) correctly exempts the legitimate empty-input format (§2.1 line 31), so two input-less instances with different outputs are not wrongly treated as ambiguous → match |
| Paper-literal order: filtering runs AFTER instance generation (§2.2 step 4; Figure 2 line 17) | `pipeline.py:224–239` | Loop calls `generate_instructions` (2b) → `_build_candidate_task`/instance-gen (2c) → `filter_tasks` (2d) | The filter runs after instance generation in the controller, matching the paper's step-4 position (the reference repo reorders; the code keeps the paper order) → match |
| Drop tasks with no surviving instance (§2.1 line 31: `n_t >= 1`) | `filtering.py:281–282` | `if not filtered_instances: continue` (task not appended to `accepted`) | A task whose every instance was filtered out is dropped — preserves the `n_t >= 1` invariant → match |

**Status**: OK

---

#### Paper anchor — Algorithm 7 — Instruction-data structure (§2.1 `M(I_t, X_{t,i}) = Y_{t,i}`)

##### Paper evidence

§2.1 line 31 (verbatim): "The instruction data we want to generate contains a set of instructions `{I_t}`, each of which defines a task t in natural language. Task t has `n_t >= 1` input-output instances `{(X_{t,i}, Y_{t,i})}_{i=1}^{n_t}`. A model M is expected to produce the output, given the task instruction and the corresponding input: `M(I_t, X_{t,i}) = Y_{t,i}`, for `i in {1, ..., n_t}`. Note that the instruction and instance input does not have a strict boundary in many cases. … To encourage the diversity of the data format, we allow such instructions that do not require additional input (i.e., X is empty)."

##### Plan navigation aid

`plan.md §2 / Algorithm 7, lines 348–377` (Task dataclass, `n_t >= 1` invariant, `is_classification` routing flag, `instances_input_first` provenance).

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/self_instruct/data.py:20` | `Instance = tuple[str, str]` (the `(X, Y)` pair). |
| `src/self_instruct/data.py:23–57` | `Task` dataclass (`id`, `instruction`, `instances`, `is_classification`, `instances_input_first`) + `__post_init__` invariant. |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| Task has instruction `I_t` and `n_t >= 1` instances `{(X, Y)}` (§2.1 line 31) | `data.py:23–57` | `Task` carries `instruction: str` and `instances: list[Instance]`; `__post_init__` raises `ValueError` if `len(self.instances) < 1` | The dataclass realises the (instruction, n_t>=1 instances) structure and enforces `n_t >= 1` at construction → match |
| `M(I_t, X_{t,i}) = Y_{t,i}` relation (§2.1 line 31) — the training target for Alg-8 | `finetune.py:211–220` | Each `(instance_input, instance_output)` is emitted as `{"prompt": encode_prompt(instruction, instance_input, template), "completion": instance_output}` | The relation is the training target: prompt = `I_t + X`, completion = `Y` (audited in detail under Alg-8) → match |
| X may be empty (§2.1 line 31 "X is empty") | `data.py:20,44` | `Instance = tuple[str, str]`; no constraint forbidding `X=""`; empty-input instances flow through generation, filtering (X!="" guard exempts them), and finetune encoding (input block omitted) | Empty X is a first-class format throughout the pipeline → match |
| is_classification routing flag (§2.2 line 43 — clf→output-first, non-clf→input-first) | `data.py:45` | `is_classification: bool = False` field; set by Alg-3 for machine tasks, by seed annotation for seeds | The routing flag is carried on the Task and consumed by the Alg-1 dispatch → match |

**Status**: OK

---

#### Paper anchor — Algorithm 8 — Finetuning the LM to follow instructions (§2.3)

##### Paper evidence

§2.3 lines 47–49 (verbatim): "After creating large-scale instruction data, we use it to finetune the original LM (i.e., SELF-INSTRUCT). To do this, we concatenate the instruction and instance input as a prompt and train the model to generate the instance output in a standard supervised way. To make the model robust to different formats, we use multiple templates to encode the instruction and instance input together. For example, the instruction can be prefixed with 'Task:' or not, the input can be prefixed with 'Input:' or not, 'Output:' can be appended at the end of the prompt or not, and different numbers of break lines can be put in the middle, etc." §4.1 line 92: "we use the default hyper-parameters, except that we set the prompt loss weight to 0, and we train the model for 2 epochs." §A.3 line 309: "we tune all our models with the default hyperparameters of this API … We only set the 'prompt_loss_weight' to 0 … and every finetuning experiment is trained for two epochs to avoid overfitting the training tasks." §4.3 line 106: "we use the deterministic generation mode (temperature as 0 and no nucleus sampling) without specific stop sequences."

Deviation note: the paper fine-tunes the closed `davinci` (175B) via OpenAI's legacy finetune API; per the user directive "finetune use trl package", Alg-8 is re-implemented on HuggingFace `trl` (`SFTTrainer`/`SFTConfig`) with a configurable open-weights HF causal-LM base. The METHOD (concat prompt, train to generate output, multiple templates, completion-only loss = `prompt_loss_weight=0`, 2 epochs, greedy inference) is to be preserved.

##### Plan navigation aid

`plan.md §2 / Algorithm 8, lines 381–435` (trl surface, `SFTConfig(completion_only_loss=True)` = `prompt_loss_weight=0`, `num_train_epochs=2`, multi-template `encode_prompt`, seeds-in-finetuning `[NOTE]`, greedy `model.generate(do_sample=False)` inference, `[NOTE — base-model deviation]`).

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/self_instruct/finetune.py:89–114` | `DEFAULT_TEMPLATES` — the 4-axis multi-template family. |
| `src/self_instruct/finetune.py:117–173` | `encode_prompt` — multi-template prompt encoder. |
| `src/self_instruct/finetune.py:176–224` | `build_finetune_dataset` — flatten Tasks → `{prompt, completion}` records. |
| `src/self_instruct/finetune.py:227–315` | `finetune_self_instruct` — trl training driver. |
| `src/self_instruct/finetune.py:318–388` | `predict` — greedy inference. |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| Concatenate instruction + instance input as prompt; train to generate output (§2.3 line 47) | `finetune.py:211–220` | For each `(instance_input, instance_output)`: `{"prompt": encode_prompt(instruction, instance_input, template), "completion": instance_output}` | The prompt-completion record realises §2.3 line 47: prompt = `I_t + X`, completion = `Y`, one record per instance → match |
| prompt_loss_weight = 0 (§4.1 line 92 / §A.3 line 309) — loss only on completion tokens | `finetune.py:233,293–297` | `completion_only_loss: bool = True` default; passed to `SFTConfig(completion_only_loss=completion_only_loss)` | `SFTConfig(completion_only_loss=True)` masks prompt tokens from the loss (labels set to `ignore_index=-100`), so only completion tokens contribute — this is the trl-native realisation of the paper's `prompt_loss_weight=0` (the paper's OpenAI-API knob and trl's knob have identical semantics: zero loss weight on the prompt). The METHOD (train only on the completion) is preserved → match |
| 2 epochs (§4.1 line 92 / §A.3 line 309 "trained for two epochs") | `finetune.py:234,295` | `num_train_epochs: int = 2` default; `SFTConfig(num_train_epochs=num_train_epochs)` | matches the paper's 2-epoch schedule → match |
| Default hyperparameters for the rest (§A.3 line 309 "default hyperparameters of this API") | `finetune.py:293–297` | `SFTConfig` constructed with only `output_dir`, `num_train_epochs`, `completion_only_loss` — LR/optimizer/batch/scheduler all left at trl/transformers defaults | The code does not invent any hyperparameter values the paper leaves at "default", matching §A.3 line 309's stance (and the paper's own acknowledgement that optimizer details "are not currently available") → match |
| Multiple templates: Task: prefix on/off, Input: prefix on/off, Output: suffix on/off, varying break lines (§2.3 line 49) | `finetune.py:78–114,117–173` | Four axes `USE_TASK_PREFIX`/`USE_INPUT_PREFIX`/`USE_OUTPUT_SUFFIX`/`NUM_BREAK_LINES`; `DEFAULT_TEMPLATES` is a 4-variant set spanning all four axes; `encode_prompt` applies each axis | The four named axes of §2.3 line 49 are each realised as a template parameter; the 4-variant default set spans the on/off toggles for Task:/Input:/Output: and 1–2 break lines — a faithful "multiple templates" realisation (the paper fixes no count/distribution) → match |
| Empty input omits the input block (§2.1 line 31 + §2.3 line 49) | `finetune.py:157–166` | `if instance_input: … else: prompt = instruction_block` | Empty-X instances produce a prompt with no input block, matching §2.1 line 31's "X is empty" format → match |
| Base model = the original LM (§2.3 line 47 "finetune the original LM"; §3 line 53 `davinci`) | `finetune.py:230,303–304` | `base_model: str` configurable HF causal-LM id passed to `SFTTrainer(model=base_model, ...)` | The paper's base is the closed `davinci`; the code takes a configurable open-weights HF causal LM (documented `[NOTE — base-model deviation]`). The deviation is forced (davinci is not open-weights, trl requires an HF causal LM) and the METHOD (supervised instruction tuning) is preserved on the substitute base. This is a documented, method-preserving substitution, not a method divergence → match |
| Inference: deterministic generation (temperature 0, no nucleus sampling), §4.3 line 106 | `finetune.py:375–380` | `model.generate(**inputs, do_sample=False, max_new_tokens=...)` inside `torch.no_grad()` | `do_sample=False` is greedy/deterministic decoding, the §4.3 line 106 "temperature as 0 and no nucleus sampling" equivalent under the HF surface → match |
| Inference prompt uses the same multi-template encoder (§2.3 line 49 applies at inference too) | `finetune.py:368–369` | `prompt = encode_prompt(instruction, instance_input, template)`; same `encode_prompt` as training | Train/inference prompt encoding is identical → match |
| Pseudocode integrity — `processing_class=tokenizer` (modern trl arg) | `finetune.py:303–308` | `SFTTrainer(model=base_model, args=config, train_dataset=dataset, processing_class=tokenizer)` | Uses the modern `processing_class` arg (the legacy `tokenizer=` was removed in current trl) → match |
| Inference post-processing: strip the echoed prompt from `.generate()` output | `finetune.py:385–388` | `generated_text = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0]`; if it `startswith(prompt)` return the suffix, else return full | HF `.generate()` echoes the prompt; stripping it recovers `Ŷ` — correct post-processing → match |
| Inference max_new_tokens default 1024 (Table 4 "Evaluating models" row, line 311) | `finetune.py:324,379` | `max_new_tokens: int = 1024` default; passed to `.generate()` | The default reflects Table 4's evaluating-models `max_length=1024` (the only paper-stated inference length bound) → match |

**Status**: OK

---

#### Paper anchor — Shared utility — OpenAI Completions call

##### Paper evidence

§3 line 53: "We use the largest GPT3 LM ('davinci' engine) accessed through the OpenAI API." §A.2 line 305: "We use different sets of hyperparameters when querying GPT3 API for different purposes." Tables 5–8 all show prompt templates that are sent to this API. The paper does not name the SDK surface, but the SELF-INSTRUCT reference repo (`yizhongw/self-instruct`, `gpt3_api.py`) uses the legacy Completions endpoint `client.completions.create(...)` returning `response.choices[0].text`.

##### Plan navigation aid

`plan.md §1 / openai, lines 13–20` (Completions API only, generation/querying only; per-stage Table 4 params). `plan.md §2 / Algorithm 2–5` each cite the call site.

##### Code sites

- **Definition / call pattern**: the call `lm_client.completions.create(prompt=..., **<stage_params>)` with `response.choices[0].text` extraction — there is no single definition site; the pattern is inlined at every call site.
- **Call sites**:

| Call site (file:line) | Calling algorithm / context |
|---|---|
| `src/self_instruct/instruction_generation.py:154–155` | Alg-2 (instruction generation, Table 4 row 1) |
| `src/self_instruct/classification_identification.py:135–136` | Alg-3 (classification identification, Table 4 row 2) |
| `src/self_instruct/instance_generation.py:485–486` | Alg-4 (input-first instance generation, Table 4 row 3) |
| `src/self_instruct/instance_generation.py:514–515` | Alg-5 (output-first instance generation, Table 4 row 3) |

##### Match check

| Paper says | Caller | Call site | Code does | Check (with reason) |
|---|---|---|---|---|
| Query the `davinci` engine via the OpenAI API (§3 line 53 / §A.2 line 305) | Alg-2 | `instruction_generation.py:154–155` | `lm_client.completions.create(prompt=prompt, **INSTRUCTION_GEN_PARAMS)` → `response.choices[0].text`; params carry `"model": "davinci"` | Uses the Completions surface with `model="davinci"` and extracts `choices[0].text` → match |
| Query `davinci` via the OpenAI API | Alg-3 | `classification_identification.py:135–136` | same pattern, `**CLF_IDENT_PARAMS` with `"model": "davinci"` | matches → match |
| Query `davinci` via the OpenAI API | Alg-4 | `instance_generation.py:485–486` | same pattern, `**INSTANCE_GEN_PARAMS` with `"model": "davinci"` | matches → match |
| Query `davinci` via the OpenAI API | Alg-5 | `instance_generation.py:514–515` | same pattern, `**INSTANCE_GEN_PARAMS` with `"model": "davinci"` | matches → match |
| Definition integrity — Completions contract `client.completions.create` + `choices[0].text` | Definition | all 4 call sites | every site uses `lm_client.completions.create(...)` and reads `.choices[0].text` | The OpenAI Completions contract is applied uniformly; the injected `lm_client` is bound to `model="davinci"` by the caller (no live key needed inside the modules) → match |
| Suspect silent framework defaults — `n` (num samples) / `logprobs` / `echo` | Definition | all 4 call sites | params dicts set only `model`/`temperature`/`top_p`/`frequency_penalty`/`presence_penalty`/`max_tokens`/`stop`; no `n`, no `logprobs`, no `echo` | The Completions defaults (`n=1`, no echo, no logprobs) match the paper's single-sample generation intent (Table 4 lists no `n`/echo) → match |

**Status**: OK

---

#### Paper anchor — Shared utility — ROUGE-L scorer

##### Paper evidence

§2.2 line 45: "its ROUGE-L similarity with any existing instruction". The paper names ROUGE-L (the longest-common-subsequence variant) as the similarity measure for the diversity filter. The paper does not specify the scorer implementation; the SELF-INSTRUCT reference repo (`bootstrap_instructions.py` line 152) uses `rouge_score.rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)` and reads `["rougeL"].fmeasure`.

##### Plan navigation aid

`plan.md §1 / rouge-score, lines 22–30` (`RougeScorer(["rougeL"])`, `.fmeasure`, incremental semantics in Alg-6).

##### Code sites

- **Definition site**: `src/self_instruct/filtering.py:77–90` — `make_rouge_scorer()` returns `rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)`.
- **Call site**: `src/self_instruct/filtering.py:120` (inside `_passes_rouge_gate`, called by `filter_tasks`). The scorer is constructed once in `pipeline.py:94` (`self._scorer = make_rouge_scorer()`) and reused for every filter pass.

##### Match check

| Paper says | Caller | Call site | Code does | Check (with reason) |
|---|---|---|---|---|
| ROUGE-L similarity (§2.2 line 45) | Alg-6 | `filtering.py:90,120` | `RougeScorer(["rougeL"], use_stemmer=False)`; `scorer.score(ref_instr, instruction)["rougeL"].fmeasure` | The scorer is configured for the `rougeL` variant (LCS-based) and reads the `.fmeasure` — exactly the ROUGE-L similarity §2.2 line 45 names → match |
| Definition integrity — `rougeL` variant, F-measure, no stemmer | Definition | `filtering.py:90` | `RougeScorer(["rougeL"], use_stemmer=False)` | `use_stemmer=False` is the package default and the reference-repo setting; the paper does not specify stemming, so the default is a faithful choice → match |
| Suspect silent framework defaults — `use_stemmer` / `split_ngrams` / scoring function choice | Definition | `filtering.py:90` | `use_stemmer=False` (explicit); no other scorer options set | The only scorer option that could diverge is `use_stemmer`; it is set to the package default `False`, matching the reference repo and the paper's unspecified stemming → match |

**Status**: OK

---

#### Paper anchor — Shared utility — Multi-template prompt encoder

##### Paper evidence

§2.3 line 49 (verbatim): "we use multiple templates to encode the instruction and instance input together. For example, the instruction can be prefixed with 'Task:' or not, the input can be prefixed with 'Input:' or not, 'Output:' can be appended at the end of the prompt or not, and different numbers of break lines can be put in the middle, etc." This encoder is consumed by Alg-8 training (`build_finetune_dataset`) and Alg-8 inference (`predict`).

##### Plan navigation aid

`plan.md §2 / Algorithm 8, lines 381–435` (multi-template `encode_prompt`, four axes).

##### Code sites

- **Definition site**: `src/self_instruct/finetune.py:117–173` — `encode_prompt(instruction, instance_input, template)`.
- **Call sites**:

| Call site (file:line) | Calling algorithm / context |
|---|---|
| `src/self_instruct/finetune.py:217` | Alg-8 training (`build_finetune_dataset`, round-robin over `DEFAULT_TEMPLATES`) |
| `src/self_instruct/finetune.py:368` | Alg-8 inference (`predict`, default template) |

##### Match check

| Paper says | Caller | Call site | Code does | Check (with reason) |
|---|---|---|---|---|
| Instruction optionally prefixed with "Task:" (§2.3 line 49) | Definition | `finetune.py:148–151` | `if template[USE_TASK_PREFIX]: instruction_block = f"Task: {instruction}" else: instruction_block = instruction` | The Task: prefix toggle realises §2.3 line 49's "the instruction can be prefixed with 'Task:' or not" → match |
| Input optionally prefixed with "Input:" (§2.3 line 49) | Definition | `finetune.py:159–162` | `if template[USE_INPUT_PREFIX]: input_block = f"Input: {instance_input}" else: input_block = instance_input` | The Input: prefix toggle realises "the input can be prefixed with 'Input:' or not" → match |
| "Output:" appended at end of prompt or not (§2.3 line 49) | Definition | `finetune.py:170–171` | `if template[USE_OUTPUT_SUFFIX]: prompt = f"{prompt}\nOutput:"` | The Output: suffix toggle realises "'Output:' can be appended at the end of the prompt or not" → match |
| Different numbers of break lines in the middle (§2.3 line 49) | Definition | `finetune.py:155,163` | `break_lines = "\n" * template[NUM_BREAK_LINES]`; `prompt = f"{instruction_block}{break_lines}{input_block}"` | The break-line count is a template parameter inserted between the instruction and input blocks, realising "different numbers of break lines … in the middle" → match |
| Definition integrity — train/inference use the same encoder | Definition | `finetune.py:217,368` | both call `encode_prompt(instruction, instance_input, template)` | The same encoder is used at both call sites → match |
| Round-robin template application across instances (Alg-8 training) | Alg-8 training | `finetune.py:210–214` | `template = templates[template_idx % len(templates)]; template_idx += 1` per instance | The paper fixes no sampling distribution for the templates ("multiple templates" only); round-robin is a deterministic, distribution-free realisation that spans the §2.3 axes — a faithful choice → match |

**Status**: OK

---

### Blocker summary

Every `mismatch (gap #N)` / `missing-in-code (gap #N)` Match-check row becomes one row here. Each row carries the `Plan position` field.

| # | Category | Type | Plan position | Code site | Paper cite | Description |
|---|---|---|---|---|---|---|
| 1 | [ALGORITHM] | correctness | `plan.md §2 / Algorithm 5, lines 267–300` — "Table 8 verbatim in-context demonstration block" | `src/self_instruct/instance_generation.py:161` | §2.2 line 43 + Table 8 line 450 — "If the task doesn't require input, just generate the correct class label." | The fixed Table 8 in-context demonstration block's header line reads "just generate **possible** class labels" in the code, where the paper's Table 8 (line 450) prints "just generate the **correct** class label". A single-word verbatim divergence in the authoritative prompt-template source (`possible` substituted for `correct`). Semantically minor (both permit label-only generation for input-less tasks, which is the load-bearing behaviour and is correctly implemented in the parser), but the printed Table 8 header is the verbatim template source and the code deviates from it. Fix: change `OUTPUT_FIRST_TABLE8_TEMPLATE` header word `possible` → `the correct`. |

**Orphan findings** (no code-site row — recorded but do not block):

| Code site | Description |
|---|---|
| `src/self_instruct/instance_generation.py:519–546` (`generate_instances` dispatcher) | The `generate_instances` dispatcher is a convenience wrapper not used by the controller (the controller calls `generate_instances_input_first` / `generate_instances_output_first` directly at `pipeline.py:172–179`). It is faithful to §2.2 line 43 (dispatches on `task.is_classification`) but unreached from the Alg-1 entry; recorded as unreached, not a blocker. |

**Blocker count**: 1

---

VERDICT: FAIL — 1 blocker
