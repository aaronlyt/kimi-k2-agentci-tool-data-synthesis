# Integration audit — algorithm & formula fidelity — `2212.10560_SelfInstruct`

Fresh full re-audit (iteration 1, self-discovered: `integration-review-iter-0.md` exists → iteration = 1). Ground-truth-first: every Paper-evidence subsection below was written from `paper.md` (main body §2 + §A.1–A.4) BEFORE the corresponding code site was opened. Code-vs-paper; `plan.md` is cited as a navigation aid only and never decides a verdict.

**Expected algorithm count** (re-enumerated from the full in-scope paper source — main body §2 + §A.1–A.4): **8** (Alg-1 iterative bootstrapping controller §1/§2.2/Fig.2; Alg-2 Instruction Generation §2.2 + Table 5; Alg-3 Classification Task Identification §2.2 + Table 6; Alg-4 Instance Generation Input-first §2.2 + Table 7; Alg-5 Instance Generation Output-first §2.2 + Table 8; Alg-6 Filtering & Postprocessing §2.2; Alg-7 Instruction-data structure §2.1; Alg-8 Finetuning §2.3 + §A.3 + Table 4).
**Expected shared-utility count**: **3** (OpenAI Completions call — consumed by Alg-2/3/4/5; ROUGE-L scorer — consumed by Alg-6; multi-template prompt encoder — consumed by Alg-8 train + inference).

**Walk list (11 items)**: Alg-1 → Alg-2 → Alg-3 → Alg-4 → Alg-5 → Alg-6 → Alg-7 → Alg-8 → Shared utility (OpenAI Completions call) → Shared utility (ROUGE-L scorer) → Shared utility (multi-template prompt encoder).

### Enumeration completeness — common-miss list (MANDATORY scan)

Algorithm anchors — scanned for: Algorithm/Procedure boxes (none — this paper has no numbered algorithm box; the method is prose + figure + prompt tables); numbered method steps in §2.2 (the four-step pipeline — hits: instruction generation, classification identification, instance generation input-first, instance generation output-first, filtering); the iterative bootstrapping loop in §1/Fig.2 (hit: Alg-1 controller); §2.1 instruction-data structure (hit: Alg-7 data model); §2.3 finetuning recipe (hit: Alg-8); §A.3 finetuning hyperparameters (`prompt_loss_weight=0`, 2 epochs — folded into Alg-8); Table 4 query hyperparameters (folded into Alg-2/3/4/5 respectively, and Alg-8's deterministic-decode inference); Tables 5–8 prompt templates (folded into Alg-2/3/4/5 respectively, verbatim); §A.1 seed-task counts (175 = 25 clf + 150 non-clf, folded into Alg-1; 12 clf + 19 non-clf identification exemplars folded into Alg-3); borrowed algorithms (none — the paper does not attribute any component to a cited prior-work definition that the method depends on). No appendix-only algorithm box exists.

Formula anchors — scanned for: the §2.1 relation `M(I_t, X_{t,i}) = Y_{t,i}` (hit: Alg-7, the load-bearing training/inference target); the `n_t ≥ 1` instance count invariant (Alg-7); the ROUGE-L `< 0.7` threshold (Alg-6); Table 4 numeric hyperparameters (folded into each Alg). No loss-decomposition equation (single supervised LM loss, §2.3). No equations in figure/table captions beyond those already captured.

Cross-walk the plan (`plan.md §2`): every plan Algorithm entry (Alg-1..Alg-8) has a walk-list item. The plan cites no formula the paper does not state. The plan's three shared utilities (OpenAI Completions, rouge-score, trl SFTTrainer) map to the three walk-list shared utilities; `trl`/`transformers`/`datasets`/`torch` are implementation-surface packages, not paper-stated algorithms, and the only paper-stated *method* knob they realize (completion-only loss + 2 epochs) is captured under Alg-8. No `plan-extra` Orphan.

---

### Walkthrough — one mini-section per paper anchor

#### Paper anchor — Algorithm 1 — Iterative bootstrapping controller (SELF-INSTRUCT outer loop)

##### Paper evidence

§1 line 19: "The overall process is an iterative bootstrapping algorithm (see Figure 2), which starts off with a limited (e.g., 175 in our study) seed set of manually-written tasks that are used to guide the overall generation." Figure 2 caption (line 17): "The process starts with a small seed set of tasks as the task pool. Random tasks are sampled from the task pool, and used to prompt an off-the-shelf LM to generate both new instructions and corresponding instances, followed by filtering low-quality or similar generations, and then added back to the initial repository of tasks." §2.2 line 35 lists the four steps: "1) generating task instructions, 2) determining if the instruction represents a classification task, 3) instance generation with either an input-first or output-first approach, and 4) filtering low-quality data." §2.2 line 37: "We initiate the task pool with 175 tasks (1 instruction and 1 instance for each task). For every step, we sample 8 task instructions from this pool as in-context examples. Of the 8 instructions, 6 are from the human-written tasks, and 2 are from the model-generated tasks in previous steps to promote diversity." §A.1 line 294: "25 classification tasks and 150 non-classification tasks" (the seed composition). §2.2 line 43: "We apply the output-first approach to the classification tasks identified in the former step, and the input-first approach to the remaining non-classification tasks." §1 line 21 / §3.1 line 57: the paper's run terminated near 52K instructions (52,445). The paper gives no explicit stopping criterion beyond §1 line 19's "until reaching a large number of tasks." Paper-literal ordering: §2.2 line 35 lists filtering as step 4 (AFTER instance generation); Figure 2 line 17 shows "generate … instances, followed by filtering."

##### Plan navigation aid

`plan.md §2 / Algorithm 1, lines 82–131` — "Iterative bootstrapping controller (SELF-INSTRUCT outer loop)". Matches paper; the paper-literal (filter-after-instance-gen) ordering and the first-iteration back-fill are documented as boundary notes.

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/self_instruct/pipeline.py:59–251` (`SelfInstructPipeline` class + `run`) | primary implementing path |
| `src/self_instruct/pipeline.py:96–136` (`_sample_incontext_instructions`) | Alg-1 step 2a (8-seed sampler: 6 human + 2 model-gen, back-filled, shuffled) |
| `src/self_instruct/pipeline.py:138–191` (`_build_candidate_task`) | Alg-1 steps 2.c.i–iii (classify → instantiate → assemble) |
| `src/self_instruct/seed.py:103–138` (`load_seed_tasks`) + `seed.py:141–163` (`sample_seed_instructions`) | seed-pool load + 6-seed sampler (Alg-1 step-2a dependencies) |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| §2.2 line 37 "initiate the task pool with 175 tasks" | `pipeline.py:213–214` | `seed_tasks = load_seed_tasks(self.seed_path); task_pool = list(seed_tasks)` | Code initializes `task_pool` to the loaded seed tasks (175, per §A.1); the 175 count is the released `seed_tasks.jsonl` size, not hardcoded → match |
| §2.2 line 37 "1 instruction and 1 instance for each task" | `seed.py:127–137` | reads each seed's `instances` list verbatim from `seed_tasks.jsonl` | Code carries whatever instance count the released seed file ships (1 each); the §A.1 count is realized by the released data, not fabricated → match |
| §2.2 line 37 "sample 8 task instructions … 6 from human-written, 2 from model-generated" | `pipeline.py:118–136` | `human = sample_seed_instructions(seed_tasks, k=6, ...)`; `n_from_machine = min(2, len(machine_task_pool))`; `n_backfill = 2 - n_from_machine`; `incontext = human + machine_instructions + backfill`; `self.rng.shuffle(incontext)` | Code samples exactly 6 from seeds + 2 from the machine pool, back-fills the 2 machine slots from seeds when the machine pool is short (first iteration), and shuffles the combined 8 → match |
| §2.2 line 35 four-step pipeline order (instr-gen → classify → instance-gen → filter); Fig.2 line 17 "instances, followed by filtering" | `pipeline.py:218–246` | loop body: `generate_instructions` (2b) → `_build_candidate_task` (2c: classify + instantiate) → `filter_tasks` (2d) → `task_pool.extend(survivors)` (2e) | Code runs the four stages in the paper-literal order (filter AFTER instance generation), not the reference repo's reorder → match |
| §2.2 line 43 routing: clf → output-first, non-clf → input-first | `pipeline.py:172–179` | `if is_clf: generate_instances_output_first(..., OUTPUT_FIRST_TABLE8_TEMPLATE) else: generate_instances_input_first(..., INPUT_FIRST_TABLE7_TEMPLATE)` | Code dispatches on the Alg-3 `is_clf` flag exactly as §2.2 line 43 specifies → match |
| §1 line 19 / §3.1 line 57 terminal count ~52K; §1 line 19 "until reaching a large number of tasks" | `pipeline.py:218` | `while len(task_pool) < self.target_num_instructions:` (default `DEFAULT_TARGET_NUM_INSTRUCTIONS = 52_000`, `pipeline.py:56`) | Code stops when the pool reaches the configurable target (default 52K = the paper's observed terminal count); the paper gives no explicit stopping criterion, so exposing it as a configuration is the faithful reading → match |
| §1 line 19 "added back to the initial repository of tasks" (re-add survivors) | `pipeline.py:245–246` | `task_pool.extend(survivors); machine_task_pool.extend(survivors)` | Code re-adds survivors to both the full pool and the machine pool (the latter feeds the 2 model-gen slots) → match |
| Pseudocode integrity — every paper formula implemented verbatim; boundary conditions handled | `pipeline.py:138–191` | `_build_candidate_task` builds a candidate with `instances = [("", "")]` placeholder when instance-gen returns nothing, so the `Task` `n_t ≥ 1` invariant (§2.1 line 31) holds at construction; Alg-6 step 5 then drops it | Code preserves the §2.1 `n_t ≥ 1` invariant via a placeholder that Alg-6 filters out → match |
| Train-vs-eval divergence | `pipeline.py` (all) | N/A — this controller is a data-construction loop, not a trainable model; no train/eval flag applies | No train-vs-eval dimension for this anchor → match (N/A) |
| Inference / prediction procedure — every stage the loop needs | `pipeline.py:218–251` | loop = load seeds → sample → generate → classify → instantiate → filter → re-add → emit | All five controller stages present in paper-literal order → match |
| Method-hyperparameter resolution — 175 seeds, 8 in-context (6+2), ~52K target | `pipeline.py:44–56` | `NUM_SEED_TASKS=175`, `NUM_INCONTEXT=8`, `NUM_INCONTEXT_HUMAN=6`, `NUM_INCONTEXT_MODEL=2`, `DEFAULT_TARGET_NUM_INSTRUCTIONS=52_000` | Every paper-named Alg-1 hyperparameter resolves to the §2.2 line 37 / §1 line 21 value → match |

**Status**: OK

---

#### Paper anchor — Algorithm 2 — Instruction Generation (pipeline step 1)

##### Paper evidence

§2.2 line 37: "Instruction Generation. At the first step, SELF-INSTRUCT generates new instructions from a small set of seed human-written instructions in a bootstrapping fashion." Table 5 (lines 319–330) is the verbatim prompt template:
```
Come up with a series of tasks:
Task 1: {instruction for existing task 1}
...
Task 8: {instruction for existing task 8}
Task 9:
```
Table 5 caption (line 331): "8 existing instructions are randomly sampled from the task pool for in-context demonstration. The model is allowed to generate instructions for new tasks, until it stops its generation, reaches its length limit or generates 'Task 16' tokens." Table 4 row "Generating instructions" (line 311): Temp 0.7, Top_P 0.5, Freq Penalty 0, Presence Penalty 2, Beam Size 1, Max Length 1024, Stop Sequences `"\n\n", "\n16", "16.", "16."` (the paper prints `"16."` twice — a typo; the intent per the caption is to stop at the "Task 16" marker). §3 line 53 / §A.2 line 305: model = `davinci`.

##### Plan navigation aid

`plan.md §2 / Algorithm 2, lines 135–180` — "Instruction Generation (pipeline step 1)". Matches paper; the stop-list typo reconciliation (`["\n\n", "\n16", "16.", "16 "]`) is documented.

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/self_instruct/instruction_generation.py:42–50` (`INSTRUCTION_GEN_PARAMS`) | Table 4 row 1 hyperparameters |
| `src/self_instruct/instruction_generation.py:56–67` (`INSTRUCTION_GEN_TABLE5_TEMPLATE`) | Table 5 verbatim skeleton |
| `src/self_instruct/instruction_generation.py:83–101` (`_build_prompt`) | fills the 8 slots |
| `src/self_instruct/instruction_generation.py:104–130` (`_parse_instructions`) | continuation parser |
| `src/self_instruct/instruction_generation.py:133–156` (`generate_instructions`) | public entry point |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| Table 5 verbatim (lines 319–330) | `instruction_generation.py:56–67` | skeleton = `"Come up with a series of tasks:\nTask 1: {0}\n...\nTask 8: {7}\nTask 9:"` | Code's skeleton is the verbatim Table 5 (header + Task 1..Task 8 slots + `Task 9:` continuation marker) → match |
| Table 4 row 1: temp 0.7, top_p 0.5, freq 0, presence 2, max_tokens 1024, beam 1 | `instruction_generation.py:42–50` | `{"model":"davinci","temperature":0.7,"top_p":0.5,"frequency_penalty":0,"presence_penalty":2,"max_tokens":1024,"stop":[...]}` | Every Table 4 row 1 numeric hyperparameter matches the paper verbatim (verified by execution); `beam_size=1` = single completion (Completions API has no beam param, `n=1` default) → match |
| Table 4 row 1 stop sequences (typo-reconciled) | `instruction_generation.py:49` | `"stop": ["\n\n", "\n16", "16.", "16 "]` | Code uses the typo-reconciled reading of the paper's `"\n\n", "\n16", "16.", "16."` (the duplicated `"16."` is a paper typo); the set covers the ways the model emits the Task 16 marker per the caption → match |
| §3 line 53 / §A.2 line 305 model = davinci | `instruction_generation.py:44` | `"model": "davinci"` | Code queries the paper's `davinci` engine → match |
| Table 5 caption line 331 "until … generates 'Task 16' tokens" | `instruction_generation.py:104–130` | `_parse_instructions` splits on `Task N:`/`N.` markers and returns each non-empty body; the stop set caps generation at Task 16 | Code parses the continuation into a list of new instructions and the stop set enforces the Task 16 upper bound → match |
| Pseudocode integrity | `instruction_generation.py:133–156` | `generate_instructions`: build prompt → `lm_client.completions.create(prompt=prompt, **INSTRUCTION_GEN_PARAMS)` → `response.choices[0].text` → parse | Code implements Alg-2 steps 1–5 verbatim → match |
| Train-vs-eval divergence | `instruction_generation.py` (all) | N/A — stateless generation call, no train/eval flag | No train-vs-eval dimension → match (N/A) |
| Inference / prediction procedure (state load → pre-call transform → config → call → post-process) | `instruction_generation.py:133–156` | receive 8 in-context (state load) → fill Table 5 (transform) → Table 4 row 1 params (config) → `completions.create` (call) → split on Task N (post-process) | All five Alg-2 inference stages present → match |
| Method-hyperparameter resolution | `instruction_generation.py:42–50, 72` | all Table 4 row 1 values + `num_incontext = 8` resolved | Every paper-named Alg-2 hyperparameter resolves to its Table 4 / Table 5 value → match |

**Status**: OK

---

#### Paper anchor — Algorithm 3 — Classification Task Identification (pipeline step 2)

##### Paper evidence

§2.2 line 39: "Classification Task Identification. Because we need two different approaches for classification and non-classification tasks, we next identify whether the generated instruction represents a classification task or not. We prompt the LM in a few-shot way to determine this, using 12 classification instructions and 19 non-classification instructions from the seed tasks. The prompting template is shown in Table 6." Table 6 (lines 333–396): header "Can the following task be regarded as a classification task with finite output labels?" followed by 31 `Task: <body>\nIs it classification? Yes|No` demonstration pairs, ending with the bare `Task:` marker for the target. (The paper's Table 6 abbreviates the set with a `...` ellipsis, hiding 12 of the 31.) Table 4 row "Identifying clf. tasks" (line 311): Temp 0, Top_P 0, Freq Penalty 0, Presence Penalty 0, Beam Size 1, Max Length 3, Stop Sequences `"\n", "Task:"`.

##### Plan navigation aid

`plan.md §2 / Algorithm 3, lines 183–221` — "Classification Task Identification (pipeline step 2)". Matches paper; the 12+19 exemplar counts and the Table 6 trailing continuation are documented.

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/self_instruct/classification_identification.py:48–56` (`CLF_IDENT_PARAMS`) | Table 4 row 2 hyperparameters |
| `src/self_instruct/classification_identification.py:59–61` (`_CLF_IDENT_HEADER`) | Table 6 header verbatim |
| `src/self_instruct/classification_identification.py:64–103` (`_format_exemplar_pair`, `_build_clf_prompt`) | prompt assembly |
| `src/self_instruct/classification_identification.py:106–144` (`is_classification_task`) | public entry point |
| `src/self_instruct/seed.py:30–100, 166–187` (`_IDENTIFICATION_EXEMPLARS`, `identification_exemplars`) | the 12+19 Table 6 exemplar set |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| §2.2 line 39 "12 classification instructions and 19 non-classification instructions" | `seed.py:30–100, 185–187` | `_IDENTIFICATION_EXEMPLARS` has 31 entries; `identification_exemplars()` returns `(clf_exemplars, nonclf_exemplars)` = (12, 19) | Code's exemplar set is exactly 12 classification + 19 non-classification = 31 (verified by execution: `clf count: 12, nonclf count: 19, total: 31`) → match |
| Table 6 header (line 334) | `classification_identification.py:59–61` | `_CLF_IDENT_HEADER = "Can the following task be regarded as a classification task with finite output labels?"` | Code's header is the verbatim Table 6 line 334 → match |
| Table 6 layout: `Task: <body>\nIs it classification? Yes|No` pairs | `classification_identification.py:64–67` | `_format_exemplar_pair` returns `f"Task: {body}\nIs it classification? {label}"` where label ∈ {Yes, No} | Code renders each exemplar in the exact Table 6 `Task: <body>\nIs it classification? Yes|No` form → match |
| Table 6 ends with bare `Task:` marker receiving the target instruction + `Is it classification?` continuation | `classification_identification.py:96–103` | `pairs = [Yes-pairs] + [No-pairs]; demonstration_block = "\n\n".join(pairs); target_block = f"Task: {target_instruction.strip()}\nIs it classification?"; return f"{header}\n\n{demonstration_block}\n\n{target_block}"` | Code appends the target as `Task: {target}\nIs it classification?` — the continuation the 31 demonstrations prime (matches reference repo `identify_clf_or_not.py`); verified by execution that the assembled prompt ends with `Task: TARGET INSTRUCTION HERE\nIs it classification?` → match |
| Table 4 row 2: temp 0, top_p 0, freq 0, presence 0, max_tokens 3, stop `["\n","Task:"]` | `classification_identification.py:48–56` | `{"model":"davinci","temperature":0,"top_p":0,"frequency_penalty":0,"presence_penalty":0,"max_tokens":3,"stop":["\n","Task:"]}` | Every Table 4 row 2 numeric hyperparameter matches the paper verbatim (verified by execution) → match |
| §2.2 line 39 "prompt the LM in a few-shot way to determine this" (Yes/No parse) | `classification_identification.py:134–144` | `text = response.choices[0].text.strip().lower(); if text.startswith("yes"): return True; if text.startswith("no"): return False; return False` | Code parses the Yes/No reply (prefix-match, case-insensitive); unparseable → False (conservative, input-first is the default per §2.2 line 43) → match |
| Pseudocode integrity | `classification_identification.py:106–144` | `is_classification_task`: build prompt → `completions.create(prompt=prompt, **CLF_IDENT_PARAMS)` → `choices[0].text` → lowercase prefix-match | Code implements Alg-3 steps 1–5 verbatim → match |
| Train-vs-eval divergence | `classification_identification.py` (all) | N/A — stateless generation call | No train-vs-eval dimension → match (N/A) |
| Inference / prediction procedure | `classification_identification.py:106–144` | receive target + 31 exemplars → assemble Table 6 prompt → Table 4 row 2 config → `completions.create` → Yes/No parse | All five Alg-3 inference stages present → match |
| Method-hyperparameter resolution | `classification_identification.py:48–56`; `seed.py:30–100` | all Table 4 row 2 values + 12/19 exemplar counts resolved | Every paper-named Alg-3 hyperparameter resolves to its Table 4 / §2.2 value → match |

**Status**: OK

---

#### Paper anchor — Algorithm 4 — Instance Generation, Input-first Approach (pipeline step 3, non-classification)

##### Paper evidence

§2.2 line 41: "Instance Generation. … A natural way to do this is the Input first Approach, where we can ask an LM to come up with the input fields first based on the instruction, and then produce the corresponding output. This generation order is similar to how models are used to respond to instruction and input, but here with in-context examples from other tasks. The prompting template is shown in Table 7." §2.2 line 43: "We apply … the input-first approach to the remaining non-classification tasks." Table 7 (lines 400–445): header "Come up with examples for the following tasks. Try to generate multiple examples when possible. If the task doesn't require additional input, you can generate the output directly." followed by a FIXED in-context demonstration block of `Task: ... / Output: ...` and `Task: ... / Example N / Input ... / Output ...` blocks, ending with `Task: {Instruction for the target task}`. Table 7 caption (line 447): "The model is prompted to generate the instance first, and then generate the corresponding output. For instructions that don't require additional input, the output is allowed to be generated directly." Table 4 row "Generating instances" (line 311): Temp 0, Top_P 0, Freq Penalty 0, Presence Penalty 1.5, Beam Size 1, Max Length 300, Stop Sequences `"Task:"`. §2.1 line 31: input `X` may be empty (`""`).

##### Plan navigation aid

`plan.md §2 / Algorithm 4, lines 224–264` — "Instance Generation, Input-first Approach (pipeline step 3, non-classification)". Matches paper; the FIXED verbatim in-context block convention and the `X=""` default are documented.

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/self_instruct/instance_generation.py:45–53` (`INSTANCE_GEN_PARAMS`) | Table 4 row 3 hyperparameters (shared with Alg-5) |
| `src/self_instruct/instance_generation.py:61–155` (`INPUT_FIRST_TABLE7_TEMPLATE`) | Table 7 verbatim in-context block |
| `src/self_instruct/instance_generation.py:304–319` (`_build_instance_prompt`) | appends target instruction |
| `src/self_instruct/instance_generation.py:334–404` (`parse_input_first_block`, `_parse_one_input_output`) | Alg-4 step 4 parser |
| `src/self_instruct/instance_generation.py:463–487` (`generate_instances_input_first`) | public entry point |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| Table 7 header (line 401–402) | `instance_generation.py:61` | first line of `INPUT_FIRST_TABLE7_TEMPLATE` = `"Come up with examples for the following tasks. Try to generate multiple examples when possible. If the task doesn't require additional input, you can generate the output directly."` | Code's Table 7 header is the verbatim paper line 401–402 (verified by execution) → match |
| Table 7 template ends with `Task: {Instruction for the target task}` (line 445) | `instance_generation.py:155, 304–319` | template ends with bare `Task:`; `_build_instance_prompt` returns `template + " " + target_instruction.strip() + "\n"` | Code appends the target instruction to the bare `Task:` marker exactly as Table 7 line 445 specifies (matches reference repo `generate_instances.py`); verified the template ends with `'Task:'` → match |
| Table 4 row 3: temp 0, top_p 0, freq 0, presence 1.5, max_tokens 300, stop `["Task:"]` | `instance_generation.py:45–53` | `{"model":"davinci","temperature":0,"top_p":0,"frequency_penalty":0,"presence_penalty":1.5,"max_tokens":300,"stop":["Task:"]}` | Every Table 4 row 3 numeric hyperparameter matches the paper verbatim → match |
| §2.2 line 41 "input fields first … then the output" (parse into (X, Y)) | `instance_generation.py:334–404` | `parse_input_first_block` splits on `Example N` markers (or treats whole as one block), then `_parse_one_input_output` splits each chunk on `Output:` → text before = X (Input: prefix stripped), text after = Y | Code parses input-first into (X, Y) pairs keyed off the `Output:` marker with `X` defaulting to `""` when no input field exists (verified by execution: `[('', 'hello world')]` for a bare `Output:` block) → match |
| Table 7 caption line 447 "For instructions that don't require additional input, the output is allowed to be generated directly" + §2.1 line 31 `X` may be empty | `instance_generation.py:401–404` | `_parse_one_input_output` returns `(raw_x, raw_y)` where `raw_x` may be `""` after stripping the `Input:` prefix; empty X preserved, not filtered | Code preserves `X=""` as a legal instance (empty input is not rejected here) → match |
| Pseudocode integrity | `instance_generation.py:463–487` | `generate_instances_input_first`: coerce template → build prompt → `completions.create(prompt=prompt, **INSTANCE_GEN_PARAMS)` → `choices[0].text` → `parse_input_first_block` | Code implements Alg-4 steps 1–5 verbatim → match |
| Train-vs-eval divergence | `instance_generation.py` (all) | N/A — stateless generation call | No train-vs-eval dimension → match (N/A) |
| Inference / prediction procedure | `instance_generation.py:463–487` | receive instruction + Table 7 block → assemble prompt → Table 4 row 3 config → `completions.create` → parse continuation into (X,Y) | All five Alg-4 inference stages present → match |
| Method-hyperparameter resolution | `instance_generation.py:45–53` | all Table 4 row 3 values resolved | Every paper-named Alg-4 hyperparameter resolves to its Table 4 value → match |

**Status**: OK

---

#### Paper anchor — Algorithm 5 — Instance Generation, Output-first Approach (pipeline step 3, classification)

##### Paper evidence

§2.2 line 43: "we additionally propose an Output-first Approach for classification tasks, where we first generate the possible class labels, and then condition the input generation on each class label. The prompting template is shown in Table 8." Rationale (line 43): "this approach can generate inputs biased toward one label, especially for classification tasks (e.g., for grammar error detection, it usually generates grammatical input)." §2.2 line 43: "We apply the output-first approach to the classification tasks identified in the former step." Table 8 (lines 449–501): header "Given the classification task definition and the class labels, generate an input that corresponds to each of the class labels. If the task doesn't require input, just generate the correct class label." followed by a FIXED in-context block of `Task: <clf instruction>\nClass label: <label>\n<input field>: <text>` blocks, ending with `Task: {instruction for the target task}`. Table 8 caption (line 503): "The model is prompted to generate the class label first, and then generate the corresponding input. This prompt is used for generating the instances for classification tasks." Same Table 4 row "Generating instances" hyperparameters as Alg-4.

##### Plan navigation aid

`plan.md §2 / Algorithm 5, lines 267–299` — "Instance Generation, Output-first Approach (pipeline step 3, classification)". Matches paper; label-first ordering and the no-input label-only case are documented.

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/self_instruct/instance_generation.py:45–53` (`INSTANCE_GEN_PARAMS`) | Table 4 row 3 (shared with Alg-4) |
| `src/self_instruct/instance_generation.py:161–301` (`OUTPUT_FIRST_TABLE8_TEMPLATE`) | Table 8 verbatim in-context block |
| `src/self_instruct/instance_generation.py:304–319` (`_build_instance_prompt`) | appends target instruction |
| `src/self_instruct/instance_generation.py:418–459` (`parse_output_first_block`) | Alg-5 step 4 parser |
| `src/self_instruct/instance_generation.py:490–516` (`generate_instances_output_first`) | public entry point |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| Table 8 header (line 450) | `instance_generation.py:161` | first line of `OUTPUT_FIRST_TABLE8_TEMPLATE` = `"Given the classification task definition and the class labels, generate an input that corresponds to each of the class labels. If the task doesn't require input, just generate the correct class label."` | Code's Table 8 header is the verbatim paper line 450 (verified by execution) — the prior-iteration one-word header divergence is confirmed corrected → match |
| Table 8 template ends with `Task: {instruction for the target task}` (line 501) | `instance_generation.py:301, 304–319` | template ends with bare `Task:`; `_build_instance_prompt` returns `template + " " + target_instruction.strip() + "\n"` | Code appends the target instruction to the bare `Task:` marker exactly as Table 8 line 501 specifies; verified the template ends with `'Task:'` → match |
| Table 4 row 3 (same as Alg-4): temp 0, top_p 0, freq 0, presence 1.5, max_tokens 300, stop `["Task:"]` | `instance_generation.py:45–53` | same `INSTANCE_GEN_PARAMS` dict shared with Alg-4 | Every Table 4 row 3 hyperparameter matches the paper verbatim and is shared between Alg-4/Alg-5 as the paper's single "Generating instances" row requires → match |
| §2.2 line 43 "first generate the possible class labels, and then condition the input generation on each class label" (label-first parse) | `instance_generation.py:418–459` | `parse_output_first_block`: requires `"Class label:" in text` else returns `[]`; for each block in `text.split("Class label:")[1:]` → split on first newline → first line = `Y` (class label), rest = `X` (label-conditioned input); appends `(input_text, class_label)` | Code parses label-first preserving the `<label Y> → <input X conditioned on Y>` pairing (never re-pairs); verified by execution that `Class label: Positive\nSentence: I am happy.` → `[('Sentence: I am happy.', 'Positive')]` → match |
| Table 8 header line 450 "If the task doesn't require input, just generate the correct class label" (label-only → X="") | `instance_generation.py:454–458` | single-line block (no newline after label) → `class_label = fields[0].strip(); input_text = ""` → appends `("", class_label)` | Code emits `X=""` for label-only tasks per Table 8 line 450; verified by execution: `Class label: (e)\nClass label: (a)` → `[('', '(e)'), ('', '(a)')]` → match |
| Pseudocode integrity | `instance_generation.py:490–516` | `generate_instances_output_first`: coerce template → build prompt → `completions.create(prompt=prompt, **INSTANCE_GEN_PARAMS)` → `choices[0].text` → `parse_output_first_block` | Code implements Alg-5 steps 1–5 verbatim → match |
| Train-vs-eval divergence | `instance_generation.py` (all) | N/A — stateless generation call | No train-vs-eval dimension → match (N/A) |
| Inference / prediction procedure | `instance_generation.py:490–516` | receive instruction + Table 8 block → assemble prompt → Table 4 row 3 config → `completions.create` → parse continuation label-first into (X,Y) | All five Alg-5 inference stages present → match |
| Method-hyperparameter resolution | `instance_generation.py:45–53` | all Table 4 row 3 values resolved | Every paper-named Alg-5 hyperparameter resolves to its Table 4 value → match |

**Status**: OK

---

#### Paper anchor — Algorithm 6 — Filtering and Postprocessing (pipeline step 4)

##### Paper evidence

§2.2 line 45 (verbatim): "Filtering and Postprocessing. To encourage diversity, a new instruction is added to the task pool only when its ROUGE-L similarity with any existing instruction is less than 0.7. We also exclude instructions that contain some specific keywords (e.g., image, picture, graph) that usually can not be processed by LMs. When generating new instances for each instruction, we filter out instances that are exactly the same or those with the same input but different outputs. Invalid generations are identified and filtered out based on heuristics (e.g., instruction is too long or too short, instance output is a repetition of the input)." The paper is silent on the exact numeric length bounds and the exact repetition rule; the SELF-INSTRUCT reference repo pins them (length = word-count `4..150` via `bootstrap_instructions.py` line 52 `if len(inst.split()) <= 3 or len(inst.split()) > 150: continue`; output-repeats-input = exact equality `Y == X` via `prepare_for_finetuning.py` line 131 `if instance[1] == instance[2]: continue`).

##### Plan navigation aid

`plan.md §2 / Algorithm 6, lines 302–344` — "Filtering and Postprocessing (pipeline step 4)". Matches paper; the two paper-silent numeric slots are resolved against the reference repo and the incremental ROUGE-L fold-in is documented.

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/self_instruct/filtering.py:54` (`ROUGE_L_THRESHOLD = 0.7`) | §2.2 line 45 threshold |
| `src/self_instruct/filtering.py:66` (`EXCLUDED_KEYWORDS = ["image","picture","graph"]`) | §2.2 line 45 keywords |
| `src/self_instruct/filtering.py:73–74` (`MIN_INSTRUCTION_WORDS = 4`, `MAX_INSTRUCTION_WORDS = 150`) | length bounds (reference repo) |
| `src/self_instruct/filtering.py:93–124` (`_passes_rouge_gate`) | ROUGE-L diversity gate |
| `src/self_instruct/filtering.py:127–141` (`_contains_excluded_keyword`) | keyword exclusion |
| `src/self_instruct/filtering.py:144–150` (`_has_valid_instruction_length`) | length heuristic |
| `src/self_instruct/filtering.py:153–211` (`_filter_instances`) | instance-level rules |
| `src/self_instruct/filtering.py:214–293` (`filter_tasks`) | public entry point |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| §2.2 line 45 "ROUGE-L similarity with any existing instruction is less than 0.7" (strict <) | `filtering.py:54, 93–124` | `ROUGE_L_THRESHOLD = 0.7`; `_passes_rouge_gate` computes `max_sim = max over rouge_reference of scorer.score(ref_instr, instruction)["rougeL"].fmeasure`; returns `max_sim < ROUGE_L_THRESHOLD` | Code keeps a candidate iff its max ROUGE-L F-measure over the reference set is strictly `< 0.7` (exactly 0.7 rejects); verified by execution that an identical instruction (sim 1.0) is rejected and an empty reference passes → match |
| §2.2 line 45 "added to the task pool only when …" (incremental add-one-at-a-time) | `filtering.py:256–265` | `rouge_reference = [t.instruction for t in task_pool]`; for each `cand`: if passes, `rouge_reference.append(cand.instruction)` BEFORE the next candidate is evaluated | Code folds each accepted candidate into the growing reference set before the next candidate, so same-batch near-duplicates cannot both pass (incremental semantics) → match |
| §2.2 line 45 "any existing instruction" (instruction-to-instruction, sentence-level rougeL) | `filtering.py:120, 90` | `make_rouge_scorer` returns `RougeScorer(["rougeL"], use_stemmer=False)`; comparison is `scorer.score(ref_instr, instruction)` | Code uses sentence-level `rougeL` F-measure on instruction-to-instruction pairs (not rougeLsum, not instance-level); verified `scorer.rouge_types == ['rougeL']` → match |
| §2.2 line 45 "exclude instructions that contain some specific keywords (e.g., image, picture, graph)" | `filtering.py:66, 127–141` | `EXCLUDED_KEYWORDS = ["image","picture","graph"]`; `_contains_excluded_keyword` uses `\b(word)\b` case-insensitive regex | Code uses exactly the three paper-named keywords (no invented additions) matched as whole words; verified by execution that "graph" matches but "paragraph"/"photograph"/"imagine" do not false-trigger → match |
| §2.2 line 45 "instances that are exactly the same" (exact-duplicate removal) | `filtering.py:190–196` | order-preserving dedup via `seen: set[Instance]` | Code drops byte-identical (X,Y) tuples → match |
| §2.2 line 45 "same input but different outputs" | `filtering.py:177–184` | for each pair `(i,j)`: `if x_i == "": continue; if x_i == x_j and y_i != y_j: return []` (drops ALL instances) | Code drops all instances when two share the same non-empty input but differ in output; the `X != ""` guard preserves empty-input instances (§2.1 line 31) → match |
| §2.2 line 45 "instruction is too long or too short" (reference-repo bounds) | `filtering.py:73–74, 144–150` | `MIN_INSTRUCTION_WORDS = 4`, `MAX_INSTRUCTION_WORDS = 150`; `_has_valid_instruction_length` returns `4 <= len(instruction.split()) <= 150` | Code keeps iff 4..150 words (reject ≤3 or >150); verified by execution: 3 words rejected, 4 kept, 150 kept, 151 rejected — matches the reference repo `bootstrap_instructions.py` line 52 → match |
| §2.2 line 45 "instance output is a repetition of the input" (reference-repo exact equality) | `filtering.py:204` | `if y == x: continue` (exact string equality) | Code drops instances where output exactly equals input, matching the reference repo `prepare_for_finetuning.py` line 131 `if instance[1] == instance[2]: continue` → match |
| §2.1 line 31 empty-input preservation | `filtering.py:181–182` | the same-input-different-output rule is guarded by `if x_i == "": continue` | Code does not filter empty-input instances via the same-input rule (empty X is a legitimate format) → match |
| §2.1 line 31 `n_t ≥ 1` (drop tasks with zero surviving instances) | `filtering.py:281–282` | `if not filtered_instances: continue` | Code drops any candidate whose instance list is empty after filtering → match |
| Pseudocode integrity (paper-literal order: ROUGE-L → keyword → length → instance-level → zero-instance drop) | `filtering.py:259–292` | loop: ROUGE gate → fold-in → keyword check → length check → `_filter_instances` → zero-instance drop → append | Code applies the six filter stages in the paper-literal order → match |
| Train-vs-eval divergence | `filtering.py` (all) | N/A — pure-Python filter, no LM call, no train/eval flag | No train-vs-eval dimension → match (N/A) |
| Inference / prediction procedure (state load → transform → output) | `filtering.py:214–293` | receive candidates + pool + scorer → walk candidates with incremental ROUGE reference, apply all rules → return accepted | All filter stages present → match |
| Method-hyperparameter resolution | `filtering.py:54, 66, 73–74` | threshold 0.7, keywords [image,picture,graph], length 4..150 | Every paper-named + reference-repo-pinned Alg-6 value resolves → match |

**Status**: OK

---

#### Paper anchor — Algorithm 7 — Instruction-data structure (data model: Task, Instance, M(I,X)=Y)

##### Paper evidence

§2.1 line 31 (verbatim): "The instruction data we want to generate contains a set of instructions `{I_t}`, each of which defines a task t in natural language. Task t has `n_t ≥ 1` input-output instances `{(X_{t,i}, Y_{t,i})}_{i=1}^{n_t}`. A model M is expected to produce the output, given the task instruction and the corresponding input: `M(I_t, X_{t,i}) = Y_{t,i}`, for `i ∈ {1, ..., n_t}`." + "we allow such instructions that do not require additional input (i.e., X is empty)." §A.1 line 294: the seed tasks split into 25 classification + 150 non-classification.

##### Plan navigation aid

`plan.md §2 / Algorithm 7, lines 348–377` — "Instruction-data structure (data model: Task, Instance, M(I,X)=Y)". Matches paper.

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/self_instruct/data.py:20` (`Instance = tuple[str, str]`) | the (X, Y) alias |
| `src/self_instruct/data.py:23–57` (`@dataclass Task`, `__post_init__`) | the Task dataclass + `n_t ≥ 1` invariant |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| §2.1 line 31 `Task t has n_t ≥ 1 input-output instances {(X_{t,i}, Y_{t,i})}` | `data.py:44, 48–57` | `instances: list[Instance] = field(default_factory=list)`; `__post_init__` raises `ValueError` if `len(self.instances) < 1` | Code's `Task` carries `instances: list[(X,Y)]` and enforces `n_t ≥ 1` at construction → match |
| §2.1 line 31 `M(I_t, X_{t,i}) = Y_{t,i}` (the data model carries the I/X/Y triple) | `data.py:42–46` | fields `instruction: str` (I_t), `instances: list[(X, Y)]` | Code's `Task` carries the instruction and the (X, Y) pairs that realize the §2.1 triple → match |
| §2.1 line 31 "X is empty" (X may be `""`) | `data.py:20, 44` | `Instance = tuple[str, str]`; no constraint rejecting empty X | Code permits `X = ""` (the type allows it; Alg-4/5 parsers emit it; Alg-6 preserves it) → match |
| §A.1 line 294 classification annotation (25 clf + 150 non-clf seeds) | `data.py:45` | `is_classification: bool = False` field | Code carries the `is_classification` flag that holds the §A.1 seed annotation (set by `load_seed_tasks` from the seed file) → match |
| Pseudocode integrity (data-class definition) | `data.py:23–57` | `@dataclass Task(id, instruction, instances, is_classification, instances_input_first)` | Code's dataclass fields realize the §2.1 structure → match |
| Train-vs-eval divergence | `data.py` (all) | N/A — pure data structure | No train-vs-eval dimension → match (N/A) |
| Inference / prediction procedure | `data.py` (all) | N/A — pure data structure consumed by Alg-8 | The structure's inference use is in Alg-8 (flattened to prompt-completion) → match (N/A) |
| Method-hyperparameter resolution | `data.py:44–46` | `n_t ≥ 1` enforced; `X=""` permitted | Every §2.1 invariant realized → match |

**Status**: OK

---

#### Paper anchor — Algorithm 8 — Finetuning the LM to follow instructions (§2.3)

##### Paper evidence

§2.3 lines 47–49 (verbatim): "After creating large-scale instruction data, we use it to finetune the original LM (i.e., SELF-INSTRUCT). To do this, we concatenate the instruction and instance input as a prompt and train the model to generate the instance output in a standard supervised way. To make the model robust to different formats, we use multiple templates to encode the instruction and instance input together. For example, the instruction can be prefixed with 'Task:' or not, the input can be prefixed with 'Input:' or not, 'Output:' can be appended at the end of the prompt or not, and different numbers of break lines can be put in the middle, etc." §4.1 line 92: "We use the default hyper-parameters, except that we set the prompt loss weight to 0, and we train the model for 2 epochs." §A.3 lines 307–309: "we tune all our models with the default hyperparameters of this API … We only set the 'prompt_loss_weight' to 0 … every finetuning experiment is trained for two epochs to avoid overfitting the training tasks." §3 line 53 / §A.3 line 309: base model = `davinci` (175B). §4.3 line 106: "we use the deterministic generation mode (temperature as 0 and no nucleus sampling)".

##### Plan navigation aid

`plan.md §2 / Algorithm 8, lines 381–433` — "Finetuning the LM to follow instructions (§2.3) — via `trl`". Matches paper; the base-model substitution (closed `davinci` → configurable open HF causal LM, METHOD preserved), the `prompt_loss_weight=0 → completion_only_loss=True` mapping, the 2-epoch schedule, and the seeds-included corpus convention are documented.

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/self_instruct/finetune.py:89–114` (`DEFAULT_TEMPLATES`) | the §2.3 multi-template family |
| `src/self_instruct/finetune.py:117–173` (`encode_prompt`) | the §2.3 multi-template encoder |
| `src/self_instruct/finetune.py:176–224` (`build_finetune_dataset`) | builds the prompt-completion dataset |
| `src/self_instruct/finetune.py:227–315` (`finetune_self_instruct`) | the trl SFTTrainer driver |
| `src/self_instruct/finetune.py:318–388` (`predict`) | greedy-decode inference helper |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| §2.3 line 47 "concatenate the instruction and instance input as a prompt and train the model to generate the instance output" | `finetune.py:207–224` | for each task, for each (X, Y): `records.append({"prompt": encode_prompt(task.instruction, instance_input, template), "completion": instance_output})`; `datasets.Dataset.from_list(records)` | Code emits one `{"prompt": <I_t + X>, "completion": <Y>}` record per instance — the §2.3 prompt-concatenation rule → match |
| §2.3 line 49 "multiple templates" over the four named axes (Task: prefix, Input: prefix, Output: suffix, break-lines count) | `finetune.py:89–114, 117–173` | `DEFAULT_TEMPLATES` = 4 variants spanning all four axes (Task T/F × Input T/F × Output T/F × break-lines 1/2); `encode_prompt` applies `use_task_prefix`, `use_input_prefix`, `use_output_suffix`, `num_break_lines` | Code realizes all four §2.3 axes (verified by execution: each axis takes both values across the family); the paper does not fix a count/distribution, so a 4-variant round-robin family is a faithful realization → match |
| §2.3 line 49 "different numbers of break lines … in the middle" | `finetune.py:155` | `break_lines = "\n" * template[NUM_BREAK_LINES]` placed between instruction block and input block | Code inserts the configurable number of break lines between the instruction and input blocks → match |
| §2.1 line 31 / §2.3 line 49 empty-input handling | `finetune.py:157–166` | `if instance_input: ... else: prompt = instruction_block` (input block omitted) | Code omits the input block entirely when `X=""` (verified by execution: empty X → prompt is just the instruction block + optional Output:) → match |
| §4.1 line 92 / §A.3 line 309 "prompt loss weight to 0" | `finetune.py:233, 293–297` | `completion_only_loss: bool = True` default; `SFTConfig(output_dir=..., num_train_epochs=..., completion_only_loss=completion_only_loss)` | Code sets `completion_only_loss=True`, the trl-native `prompt_loss_weight=0` equivalent (prompt tokens masked from loss); the paper's closed-API knob maps faithfully onto the trl surface → match |
| §4.1 line 92 / §A.3 line 309 "train the model for 2 epochs" | `finetune.py:234, 293–297` | `num_train_epochs: int = 2` default; `SFTConfig(num_train_epochs=num_train_epochs)` | Code sets `num_train_epochs=2`, realizing the paper's 2-epoch schedule → match |
| §A.3 line 309 "default hyperparameters of this API" (LR/optimizer/batch size = defaults) | `finetune.py:293–297` | `SFTConfig` constructed with only `output_dir`, `num_train_epochs`, `completion_only_loss` — all other knobs left at trl/transformers defaults | Code invents no finetune hyperparameter values the paper does not name (the paper explicitly says the optimizer details "are not currently available") → match |
| §2.3 line 49 finetuning corpus = "large-scale instruction data" (seeds + machine tasks) | `finetune.py:279–280` | `corpus = list(seed_tasks) + list(machine_tasks); dataset = build_finetune_dataset(corpus, ...)` | Code fine-tunes on the UNION of seeds + machine tasks (the paper is silent on seed inclusion; the "large-scale instruction data" reading supports the union) → match |
| §3 line 53 / §A.3 line 309 base = `davinci` (175B) | `finetune.py:230, 257–260, 304` | `base_model: str` parameter (configurable open HF causal-LM id), documented deviation | Code substitutes a configurable open-weights HF causal LM for the closed `davinci`; the METHOD (completion-only loss + 2 epochs + multi-template + supervised instruction tuning) is preserved — documented base-model deviation, not a method divergence → match |
| §4.3 line 106 "deterministic generation mode (temperature as 0 and no nucleus sampling)" | `finetune.py:375–380` | `with torch.no_grad(): output_ids = model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens)` | Code uses greedy decoding (`do_sample=False` is the deterministic default), the §4.3 line 106 equivalent → match |
| Pseudocode integrity | `finetune.py:227–315` | `finetune_self_instruct`: build corpus → build dataset → load tokenizer → `SFTConfig(...)` → `SFTTrainer(model=base_model, args=config, train_dataset=dataset, processing_class=tokenizer)` → `trainer.train()` → `trainer.save_model(output_dir)` | Code implements Alg-8 steps 1–5 (the modern `processing_class` arg is used, not the removed `tokenizer=`) → match |
| Train-vs-eval divergence | `finetune.py:318–388` (`predict`) | inference loads the saved checkpoint via `AutoModelForCausalLM.from_pretrained` / `AutoTokenizer.from_pretrained` (eval/inference mode), distinct from training | Code's `predict` loads the fine-tuned artifact for inference; `torch.no_grad()` is used; no train/eval mode divergence applies beyond the load → match |
| Inference / prediction procedure (artifact load → pre-inference transform → config → forward → post-process) | `finetune.py:357–388` | load checkpoint → `encode_prompt` + tokenize → `do_sample=False` + `max_new_tokens` → `model.generate` → `batch_decode(..., skip_special_tokens=True)` + strip prompt prefix | All five Alg-8 inference stages present → match |
| Method-hyperparameter resolution | `finetune.py:233–234` | `completion_only_loss=True`, `num_train_epochs=2` | The two paper-named finetune knobs resolve to their §4.1/§A.3 values; all others at trl defaults → match |

**Status**: OK

---

#### Paper anchor — Shared utility — OpenAI Completions call

##### Paper evidence

§3 line 53: "We use the largest GPT3 LM ('davinci' engine) accessed through the OpenAI API." §A.2 line 305: "We use different sets of hyperparameters when querying GPT3 API for different purposes." Table 4 (line 311) gives the per-stage hyperparameter sets. The paper's LM-call surface is the OpenAI Completions API on `davinci`. Consumed by Alg-2 (instruction generation), Alg-3 (classification identification), Alg-4 (input-first instance generation), Alg-5 (output-first instance generation).

##### Plan navigation aid

`plan.md §1 / openai, lines 13–20` (package) + each Alg's "API surface" note. Matches paper.

##### Code sites

- **Definition site**: each consuming module builds its own `completions.create` call with its own `*_PARAMS` dict (the shared utility is the call pattern + the `davinci` model binding, not a single shared function). The `lm_client` is injected by the caller (`pipeline.py`).
- **Call sites** — one row per call site:

| Call site (file:line) | Calling algorithm / context |
|---|---|
| `src/self_instruct/instruction_generation.py:154` | Alg-2 (instruction generation, Table 4 row 1) |
| `src/self_instruct/classification_identification.py:135` | Alg-3 (classification identification, Table 4 row 2) |
| `src/self_instruct/instance_generation.py:485` | Alg-4 (input-first instance generation, Table 4 row 3) |
| `src/self_instruct/instance_generation.py:514` | Alg-5 (output-first instance generation, Table 4 row 3) |

##### Match check

| Paper says | Caller | Call site | Code does | Check (with reason) |
|---|---|---|---|---|
| §3 line 53 model = `davinci` (shared across all four stages) | Caller: all | `instruction_generation.py:44`; `classification_identification.py:49`; `instance_generation.py:47` | every `*_PARAMS` dict has `"model": "davinci"` | All four LM-call sites bind `model="davinci"` as §3 line 53 / §A.2 line 305 require → match |
| §A.2 line 305 + Table 4 (per-stage hyperparameter sets) | Alg-2 | `instruction_generation.py:154` | `lm_client.completions.create(prompt=prompt, **INSTRUCTION_GEN_PARAMS)` | Alg-2 call uses Table 4 row 1 params → match |
| §A.2 line 305 + Table 4 | Alg-3 | `classification_identification.py:135` | `lm_client.completions.create(prompt=prompt, **CLF_IDENT_PARAMS)` | Alg-3 call uses Table 4 row 2 params → match |
| §A.2 line 305 + Table 4 | Alg-4 | `instance_generation.py:485` | `lm_client.completions.create(prompt=prompt, **INSTANCE_GEN_PARAMS)` | Alg-4 call uses Table 4 row 3 params → match |
| §A.2 line 305 + Table 4 | Alg-5 | `instance_generation.py:514` | `lm_client.completions.create(prompt=prompt, **INSTANCE_GEN_PARAMS)` | Alg-5 call uses Table 4 row 3 params (shared dict with Alg-4, as the paper's single "Generating instances" row requires) → match |
| Definition integrity — `response.choices[0].text` extraction | Caller: all | `instruction_generation.py:155`; `classification_identification.py:136`; `instance_generation.py:486, 515` | each call site takes `response.choices[0].text` | All four sites extract the continuation via the Completions `choices[0].text` surface (the legacy Completions endpoint, not Chat) → match |
| Suspect silent framework defaults (temperature/top_p/etc.) | Caller: all | the four `*_PARAMS` dicts | every Table 4 numeric is explicit in the dicts (no reliance on SDK defaults for the paper-named knobs) | No silent default overrides any Table 4 value → match |

**Status**: OK

---

#### Paper anchor — Shared utility — ROUGE-L scorer

##### Paper evidence

§2.2 line 45: "a new instruction is added to the task pool only when its ROUGE-L similarity with any existing instruction is less than 0.7." The paper names the ROUGE-L similarity (the F-measure of the longest-common-subsequence match) as the diversity metric. §3.2 line 67 and Figure 4 also use ROUGE-L (diversity analysis — out of scope for the metric itself, but confirm ROUGE-L is the chosen scorer). Consumed by Alg-6 (the diversity filter).

##### Plan navigation aid

`plan.md §1 / rouge-score, lines 22–32` (package) + `plan.md §2 / Algorithm 6, lines 302–344`. Matches paper.

##### Code sites

- **Definition site**: `src/self_instruct/filtering.py:77–90` (`make_rouge_scorer`) — returns `rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)`.
- **Call sites** — one row per call site:

| Call site (file:line) | Calling algorithm / context |
|---|---|
| `src/self_instruct/pipeline.py:94` | Alg-1 controller ctor — builds the scorer once (`self._scorer = make_rouge_scorer()`), reused for every Alg-6 filter pass |
| `src/self_instruct/filtering.py:120` (inside `_passes_rouge_gate`, called from `filter_tasks:261`) | Alg-6 (the actual `scorer.score(ref_instr, instruction)["rougeL"].fmeasure` invocation) |

##### Match check

| Paper says | Caller | Call site | Code does | Check (with reason) |
|---|---|---|---|---|
| §2.2 line 45 "ROUGE-L similarity" (sentence-level rougeL F-measure) | Definition | `filtering.py:77–90` | `make_rouge_scorer` returns `RougeScorer(["rougeL"], use_stemmer=False)` | Code uses the sentence-level `rougeL` variant (the package default for sentence-pair similarity), not `rougeLsum`; verified `scorer.rouge_types == ['rougeL']` → match |
| §2.2 line 45 "similarity with any existing instruction" (instruction-to-instruction) | Alg-6 | `filtering.py:120` | `scorer.score(ref_instr, instruction)["rougeL"].fmeasure` where both args are instruction strings | Code computes ROUGE-L on instruction-to-instruction pairs (not instance-to-instruction) → match |
| Suspect silent framework defaults (`use_stemmer`) | Definition | `filtering.py:90` | `use_stemmer=False` (the package default) | The `use_stemmer=False` default matches the reference repo and does not contradict the paper (the paper does not mention stemming) → match |

**Status**: OK

---

#### Paper anchor — Shared utility — Multi-template prompt encoder

##### Paper evidence

§2.3 line 49 (verbatim): "we use multiple templates to encode the instruction and instance input together. For example, the instruction can be prefixed with 'Task:' or not, the input can be prefixed with 'Input:' or not, 'Output:' can be appended at the end of the prompt or not, and different numbers of break lines can be put in the middle, etc." The paper does not fix an exact template count or sampling distribution — only "multiple templates" over those four axes. Consumed by Alg-8 training (the prompt side of each prompt-completion record) and Alg-8 inference (`predict` encodes the prompt the same way).

##### Plan navigation aid

`plan.md §2 / Algorithm 8, lines 381–433` (the multi-template `encode_prompt`). Matches paper.

##### Code sites

- **Definition site**: `src/self_instruct/finetune.py:117–173` (`encode_prompt`) + `finetune.py:89–114` (`DEFAULT_TEMPLATES`).
- **Call sites** — one row per call site:

| Call site (file:line) | Calling algorithm / context |
|---|---|
| `src/self_instruct/finetune.py:217` (inside `build_finetune_dataset`) | Alg-8 training — encodes the prompt side of each prompt-completion record |
| `src/self_instruct/finetune.py:368` (inside `predict`) | Alg-8 inference — encodes the prompt before `model.generate` |

##### Match check

| Paper says | Caller | Call site | Code does | Check (with reason) |
|---|---|---|---|---|
| §2.3 line 49 "instruction can be prefixed with 'Task:' or not" | Definition | `finetune.py:148–151` | `if template[USE_TASK_PREFIX]: instruction_block = f"Task: {instruction}" else: instruction_block = instruction` | Code realizes the Task-prefix toggle → match |
| §2.3 line 49 "input can be prefixed with 'Input:' or not" | Definition | `finetune.py:159–162` | `if template[USE_INPUT_PREFIX]: input_block = f"Input: {instance_input}" else: input_block = instance_input` | Code realizes the Input-prefix toggle → match |
| §2.3 line 49 "'Output:' can be appended at the end of the prompt or not" | Definition | `finetune.py:170–171` | `if template[USE_OUTPUT_SUFFIX]: prompt = f"{prompt}\nOutput:"` | Code realizes the Output-suffix toggle (Output: is part of the prompt, cueing the completion) → match |
| §2.3 line 49 "different numbers of break lines … in the middle" | Definition | `finetune.py:155, 163` | `break_lines = "\n" * template[NUM_BREAK_LINES]; prompt = f"{instruction_block}{break_lines}{input_block}"` | Code realizes the break-lines-count axis between the instruction and input blocks → match |
| §2.3 line 49 "multiple templates" (no fixed count/distribution) | Alg-8 train | `finetune.py:207–214, 89–114` | `DEFAULT_TEMPLATES` = 4 variants; `template = templates[template_idx % len(templates)]` (round-robin) | Code spans all four §2.3 axes with a 4-variant round-robin family; the paper fixes no count/distribution, so this is a faithful realization (no invented distribution) → match |
| §2.3 line 49 same encoder at training and inference | Alg-8 inference | `finetune.py:368` | `prompt = encode_prompt(instruction, instance_input, template)` — the same `encode_prompt` as training | Code uses the identical encoder at the inference call site → match |
| §2.1 line 31 empty-input handling (X="" omits input block) | Caller: all | `finetune.py:157–166` | `if instance_input: ... else: prompt = instruction_block` | Both call sites preserve the empty-input omission rule → match |
| Suspect silent framework defaults | Definition | `finetune.py:117–173` | the encoder is pure Python string formatting (no framework defaults involved) | No silent default can contradict the paper for this pure-string encoder → match |

**Status**: OK

---

### Blocker summary

Every Match-check row across all 11 walk-list items resolved to `match`. There are no `mismatch (gap #N)` rows and no `missing-in-code (gap #N)` rows.

| # | Category | Type | Plan position | Code site | Paper cite | Description |
|---|---|---|---|---|---|---|
| — | — | — | — | — | — | (no blockers) |

**Orphan findings** (no code-site row — recorded but do not block):

| Code site | Description |
|---|---|
| (none) | No dead/unreached code paths were found among the implemented method components. |

Self-verification (Step 4):
1. `####` count = 11 (Alg-1..Alg-8 + 3 shared utilities) = walk-list count (8 algorithms + 3 shared utilities). No collapse. ✓
2. First mini-section (Alg-1) and last mini-section (multi-template prompt encoder) each have all four `#####` subsections (Paper evidence / Plan navigation aid / Code sites / Match check). ✓
3. No blocker rows exist, so the `Plan position` field requirement is vacuously satisfied (the blocker table is empty). ✓

**Blocker count**: 0

---

VERDICT: PASS — no blockers found; the implemented method is faithful to the paper
