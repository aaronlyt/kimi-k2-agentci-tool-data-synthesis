# Plan-verify audit — `2212.10560_SelfInstruct` — iteration 0

Fresh audit of `plan.md` against `paper.md` (method scope only). No prior-iteration files were read. Evaluation metrics, baselines, and experiment results (§3 statistics/diversity/quality characterization beyond what the pipeline needs, §4 experiments, Appendix B human-eval setup) are out of scope per the task directive.

## Plan-verify audit — algorithm & method-component fidelity

**Expected algorithm count** (re-enumerated from the full method — §2.1 data structure; §2.2 four-step pipeline incl. each step's prompt template + Table 4 query hyperparameter row; §2.3 finetuning): 8
**§2 algorithm count in plan**: 8 (Alg-1 outer controller, Alg-2 instruction generation, Alg-3 classification identification, Alg-4 input-first instance generation, Alg-5 output-first instance generation, Alg-6 filtering, Alg-7 data structure, Alg-8 finetuning)

> **Scope note.** The paper's §2.2 prompt templates (Tables 5–8) and query-hyperparameter table (Table 4) are appendix-resident (§A.4, §A.2) but are explicit method building blocks — they carry the exact prompt strings and per-stage decoding knobs the pipeline depends on. They are audited in scope, attached to the step that uses each one. §3/§4/Appendix-B evaluation material is out of scope.

**Walk list (8 items)**: `Paper anchor — Instruction-data structure (§2.1)` · `Paper anchor — Iterative bootstrapping controller / outer loop (§2.2 + Figure 2)` · `Paper anchor — Instruction Generation (§2.2 step 1, Table 5, Table 4 row 1)` · `Paper anchor — Classification Task Identification (§2.2 step 2, Table 6, Table 4 row 2)` · `Paper anchor — Instance Generation, Input-first (§2.2 step 3, Table 7, Table 4 row 3)` · `Paper anchor — Instance Generation, Output-first (§2.2 step 3, Table 8, Table 4 row 3)` · `Paper anchor — Filtering and Postprocessing (§2.2 step 4)` · `Paper anchor — Finetuning the LM (§2.3, §A.3, §4.1)` · `§5 — Algorithm-implementing files`

---

### Walkthrough — one mini-section per paper algorithm anchor, then the §5 aggregate

#### Paper anchor — Instruction-data structure (§2.1)

##### Paper evidence

§2.1 (paper.md line 31), verbatim:

> "The instruction data we want to generate contains a set of instructions `{I_t}`, each of which defines a task t in natural language. Task t has `n_t ≥ 1` input-output instances `{(X_{t,i}, Y_{t,i})}_{i=1}^{n_t}`. A model M is expected to produce the output, given the task instruction and the corresponding input: `M(I_t, X_{t,i}) = Y_{t,i}`, for `i ∈ {1, ..., n_t}`."

And the empty-input permission: "we allow such instructions that do not require additional input (i.e., X is empty)".

Structural invariants stated: (a) each task has ≥1 instance; (b) the model relation `M(I_t, X_{t,i}) = Y_{t,i}` is the training target; (c) `X` may legitimately be empty. The instruction-vs-instance-input boundary is soft (the paper's "write an essay about school safety" example can be split either way), so the data model must not force an input field.

##### Plan entry

`plan.md §2 / Algorithm 7 — Instruction-data structure (data model: Task, Instance, M(I,X)=Y)`, lines 312–341. Implemented in `src/self_instruct/data.py::Task` (+ `Instance` alias), per `§5 / Phase 1 / data.py` (lines 401–408).

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| `{I_t}` instruction set; each task has `n_t ≥ 1` instances `{(X_{t,i}, Y_{t,i})}` (§2.1 line 31) | `Task(id, instruction, instances: list[tuple[str,str]], is_classification, instances_input_first)`; invariant `len(instances) >= 1` (plan lines 324–333) | Plan field `instruction` carries `I_t`, `instances` carries the `(X,Y)` list, and the `n_t ≥ 1` invariant is enforced (Alg-7 line 333 + Alg-6 step 5) → match |
| `M(I_t, X_{t,i}) = Y_{t,i}` is the model target (§2.1 line 31) | "The relation `M(I_t, X_{t,i}) = Y_{t,i}` is the **training target** for Alg-8 … each `Task` is flattened into one JSONL line per instance, `{"prompt": <encoded I_t + X>, "completion": Y}`" (plan lines 339–340) | Plan carries the `M(I,X)=Y` relation as the (prompt, completion) split in Alg-8, faithful to the paper's target definition → match |
| `X` may be empty (§2.1 line 31) | "`X == ""` is a legal instance — not an error, not filtered" (plan line 338); Alg-6 step 3b guards `X != ""` (plan line 304) | Plan preserves the empty-input permission and explicitly keeps it out of the same-input-diff-output filter → match |
| Instruction/instance-input boundary is soft (§2.1 example) | No structural field forces `X`; `instances` is `list[tuple[str,str]]` allowing `X=""` (plan line 327) | Plan's data model does not force a non-empty input field, consistent with the paper's soft boundary → match |
| Pseudocode integrity — formulas copied verbatim, no prose-paraphrasing of math | The `M(I_t, X_{t,i}) = Y_{t,i}` and `n_t ≥ 1` symbols are reproduced verbatim from §2.1 (plan lines 316, 318, 333) | Symbols preserved verbatim, not paraphrased → match |
| Cross-refs resolve: `File / function` → §5 entry; `Implemented in` symmetric with §5 `Plan references` | `File/function → §5 / src/self_instruct/data.py::Task`; §5 `data.py` lists `Plan references: §2 / Alg-7` (plan lines 314, 408) | §5 `data.py` names `§2 / Alg-7` back → symmetry holds → match |

**Status**: OK

---

#### Paper anchor — Iterative bootstrapping controller / outer loop (§2.2 + Figure 2)

##### Paper evidence

§2.2 opening (paper.md line 35): "Our pipeline for data generation consists of four steps: 1) generating task instructions, 2) determining if the instruction represents a classification task, 3) instance generation with either an input-first or output-first approach, and 4) filtering low-quality data."

§1 (paper.md line 19): "The overall process is an iterative bootstrapping algorithm (see Figure 2), which starts off with a limited (e.g., 175 in our study) seed set … This process can be repeated for many iterations until reaching a large number of tasks."

Instruction Generation specifics (paper.md line 37): "We initiate the task pool with 175 tasks (1 instruction and 1 instance for each task). For every step, we sample 8 task instructions from this pool as in-context examples. Of the 8 instructions, 6 are from the human-written tasks, and 2 are from the model-generated tasks in previous steps to promote diversity."

Figure 2 caption (paper.md line 17): "The process starts with a small seed set of tasks as the task pool. Random tasks are sampled from the task pool, and used to prompt an off-the-shelf LM to generate both new instructions and corresponding instances, followed by filtering low-quality or similar generations, and then added back to the initial repository of tasks."

Seed composition (§A.1, paper.md line 294): "In total, there are 25 classification tasks and 150 non-classification tasks."

Termination: the paper gives no explicit convergence test beyond "until reaching a large number of tasks" (§1 line 19); the observed terminal count is ~52K instructions (§3.1 line 57, Table 1).

Paper-silent slot: the first-iteration behavior when the "2 model-generated" pool is empty is not stated — the paper says the 2 slots are drawn from "model-generated tasks in previous steps" (§2.2 line 37), so on iteration 0 there are no such predecessors.

##### Plan entry

`plan.md §2 / Algorithm 1 — Iterative bootstrapping controller (SELF-INSTRUCT outer loop)`, lines 52–100. Implemented in `src/self_instruct/pipeline.py::SelfInstructPipeline.run` (+ `seed.py` for the sampler), per `§5 / Phase 3 / pipeline.py` (lines 467–474).

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Four-step pipeline (§2.2 line 35) | Alg-1 step 2b calls Alg-2 (instruction gen), 2.c.i calls Alg-3 (classify), 2.c.ii calls Alg-4/5 (instance gen), 2d calls Alg-6 (filter) — the four steps enumerated (plan lines 86–91) | Plan realizes all four pipeline steps in their stated order → match |
| Iterative bootstrapping, repeat until large count (§1 line 19) | "Loop while `len(task_pool) < target_num_instructions`" (plan line 84); re-adds survivors each iteration (plan line 92) | Plan encodes the repeat-until-large-count loop faithfully → match |
| 175 seed tasks, 1 instruction + 1 instance each (§2.2 line 37) | `num_seed_tasks = 175` (plan line 58); `instances_per_seed_task = 1` (plan line 59) | Both seed-pool constants captured verbatim → match |
| Sample 8 instructions: 6 human + 2 model-generated (§2.2 line 37) | `num_incontext = 8`, `num_incontext_human = 6`, `num_incontext_model = 2` (plan lines 60–62); step 2a draws "6 uniformly from seed_tasks, 2 uniformly from machine_task_pool" (plan line 85) | 8=6+2 split reproduced exactly with the human/model sources correct → match |
| 25 clf + 150 non-clf seeds (§A.1 line 294) | `num_seed_classification = 25`, `num_seed_non_classification = 150` (plan lines 63–64) | Seed class split captured verbatim → match |
| 12 clf + 19 non-clf identification exemplars (§2.2 line 39) | `num_identification_clf_seeds = 12`, `num_identification_nonclf_seeds = 19` (plan lines 66–67) | Identification exemplar counts captured verbatim → match |
| Termination: "until reaching a large number of tasks" (§1 line 19); observed ~52K (§3.1 line 57) | `target_num_instructions ≈ 52K` with explicit `[NOTE]` that 52K is the observed terminal count, not a hard threshold, and the controller should expose it as configuration (plan line 65) | Plan correctly flags the paper's lack of an explicit stopping criterion and does not invent a false-hard threshold → match |
| First-iteration behavior (paper-silent: 2 model-gen slots have no predecessors on iteration 0) | Boundary clause: "when `machine_task_pool` is empty (first iteration), all 8 in-context slots draw from `seed_tasks` … the 2 slots are back-filled from seeds rather than dropped" (plan lines 96) | Plan correctly identifies the paper-silent slot and picks a conservative, paper-consistent fallback (the paper's rule is scoped "in previous steps"), with no invented value → match |
| Empty-input instructions are legitimate (§2.1 line 31; Table 1 reports 35,878/82,439) | Boundary clause: "an instruction may legitimately have `X = ""` … the controller must not reject empty `X`" (plan line 98) | Controller correctly forwards the empty-input permission rather than treating it as an error → match |
| Inference / prediction procedure (controller produces training corpus, consumed by finetuning) | "N/A at test time … The 'inference' of this component is the loop itself: load seed pool → repeatedly (sample → generate → classify → generate instances → filter → re-add) → emit the synthetic task list" (plan line 99) | Controller's role as data-producer (not a predictor) is correctly stated; each stage's LM call cites its Table 4 row → match |
| Cross-refs resolve: controller `Implemented in` lists all called files; §5 symmetry | `Implemented in` lists `pipeline.py` (controller) + `seed.py`; notes it *calls* `instruction_generation.py` (Alg-2), `classification_identification.py` (Alg-3), `instance_generation.py` (Alg-4/5), `filtering.py` (Alg-6) realized in their own files; §5 `pipeline.py` lists `Plan references: §2 / Alg-1` (plan lines 55, 474) | Each called algorithm is realized in a distinct §5 file that names its own `§2 / Alg-X` back; §5 `pipeline.py` names `§2 / Alg-1` → symmetry holds → match |

**Status**: OK

---

#### Paper anchor — Instruction Generation (§2.2 step 1, Table 5, Table 4 row 1)

##### Paper evidence

§2.2 (paper.md line 37): "At the first step, SELF-INSTRUCT generates new instructions from a small set of seed human-written instructions in a bootstrapping fashion … The prompting template is shown in Table 5."

Table 5 (paper.md lines 319–330), verbatim prompt:
```
Come up with a series of tasks:
Task 1: {instruction for existing task 1}
Task 2: {instruction for existing task 2}
...
Task 8: {instruction for existing task 8}
Task 9:
```
Table 5 caption (paper.md line 331): "8 existing instructions are randomly sampled from the task pool for in-context demonstration. The model is allowed to generate instructions for new tasks, until it stops its generation, reaches its length limit or generates 'Task 16' tokens."

Table 4 row "Generating instructions" (paper.md line 311): Temp 0.7 · Top_P 0.5 · Freq. Penalty 0 · Presence Penalty 2 · Beam Size 1 · Max Length 1024 · Stop Sequences `"\n\n", "\n16", "16.", "16."`.

Note: Table 4 prints the stop list with a duplicated entry (`"16."` appears twice); Table 5's caption makes the intent clear (stop at the "Task 16" marker). The paper-silent detail is which exact surface forms of the Task-16 marker to match.

##### Plan entry

`plan.md §2 / Algorithm 2 — Instruction Generation`, lines 104–148. Implemented in `src/self_instruct/instruction_generation.py::generate_instructions`, per `§5 / Phase 2 / instruction_generation.py` (lines 422–430).

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Prompt = Table 5 verbatim, 8 in-context + `Task 9:` continuation (Table 5 lines 319–330) | Pseudocode step 1 reproduces the Table 5 template exactly (`Come up with a series of tasks:` / `Task 1..8` / `Task 9:`) (plan lines 130–138); §5 exposes `INSTRUCTION_GEN_TABLE5_TEMPLATE` as the verbatim Table 5 string (plan line 426) | Template copied verbatim, not paraphrased → match |
| 8 in-context instructions, sampled from the pool (Table 5 caption line 331) | `num_incontext = 8` restated here with the 6-human/2-model split owned by Alg-1 (plan line 118); input `incontext_instructions: list[str]` — exactly 8 (plan line 122) | 8-slot count and source owned by Alg-1, correctly restated → match |
| Stop at "Task 16" / length limit / model self-stop (Table 5 caption line 331) | `stop = ["\n\n", "\n16", "16.", "16 "]` with `[NOTE]` explaining the Table 4 typo duplication and the Table-5-caption intent (plan line 116) | Plan correctly resolves the duplicated-typo stop list against the caption intent and uses `<` strict marker forms; faithful reading of the ambiguous paper stop set → match |
| Temp 0.7 (Table 4 row 1) | `temperature = 0.7` (plan line 110) → match |
| Top_P 0.5 (Table 4 row 1) | `top_p = 0.5` (plan line 111) → match |
| Freq. Penalty 0 (Table 4 row 1) | `frequency_penalty = 0` (plan line 112) → match |
| Presence Penalty 2 (Table 4 row 1) | `presence_penalty = 2` (plan line 113) → match |
| Beam Size 1 (Table 4 row 1) | `beam_size = 1` with `[NOTE]` that the Completions API has no beam param; `n=1` single sampled completion is the faithful mapping (plan line 114) | Plan correctly maps the paper's beam-size-1 onto the Completions-API equivalent rather than silently dropping it → match |
| Max Length 1024 (Table 4 row 1) | `max_tokens = 1024` (plan line 115) → match |
| model = GPT3 "davinci" (§3 line 53, §A.2) | `model = "davinci"` (plan line 117) → match |
| Post-processing: split on `Task N:` markers, each body is one instruction (implied by Table 5 structure) | Steps 3–5: take `choices[0].text`, split on `Task N:` markers, strip whitespace, return list (plan lines 140–142); boundary clause tolerates `Task N.`/`N.` malformed markers (plan line 146) | Parser is faithful to the Table 5 output structure; marker-tolerance is a reasonable paper-consistent robustness addition, not an invented rule → match |
| Pseudocode integrity | Table 5 template copied verbatim in the pseudocode block (plan lines 130–138); all Table 4 row-1 knobs reproduced as named hyperparameters | No paraphrasing of the prompt or substitution of numeric knobs → match |
| Inference / prediction procedure (this component is itself a generation call) | Five-stage inference laid out: state load (8 in-context instrs) → pre-call transform (fill Table 5) → runtime config (Table 4 row 1) → decoding call (`completions.create` on davinci) → post-processing (split on `Task N:`, return list) (plan line 147); each stage cites Table 5 / Table 4 row 1 / Table 5 caption | Ordered, covers every stage the call needs, each cites its paper anchor → match |
| Cross-refs: `File/function` → §5; `Implemented in` symmetric | `→ §5 / instruction_generation.py::generate_instructions`; consumed by `pipeline.py` (Alg-1 step 2b); §5 file lists `Plan references: §1 / openai; §2 / Alg-2` (plan lines 106–107, 430) | Symmetric back-reference from §5 → match |

**Status**: OK

---

#### Paper anchor — Classification Task Identification (§2.2 step 2, Table 6, Table 4 row 2)

##### Paper evidence

§2.2 (paper.md line 39): "Because we need two different approaches for classification and non-classification tasks, we next identify whether the generated instruction represents a classification task or not. We prompt the LM in a few-shot way to determine this, using 12 classification instructions and 19 non-classification instructions from the seed tasks. The prompting template is shown in Table 6."

Table 6 (paper.md lines 333–396): a few-shot prompt with header "Can the following task be regarded as a classification task with finite output labels?" followed by 31 `Task: <instruction>\nIs it classification? Yes|No` pairs (12 Yes, 19 No, drawn from seed tasks), ending with `Task: {instruction for the target task}` — the model completes the `Is it classification? ...` line.

Table 4 row "Identifying clf. tasks" (paper.md line 311): Temp 0 · Top_P 0 · Freq. Penalty 0 · Presence Penalty 0 · Beam Size 1 · Max Length 3 · Stop Sequences `"\n", "Task:"`.

Paper-silent: the paper does not state an explicit fallback when the reply is unparseable (neither yes nor no within 3 tokens).

##### Plan entry

`plan.md §2 / Algorithm 3 — Classification Task Identification`, lines 152–189. Implemented in `src/self_instruct/classification_identification.py::is_classification_task` (+ `seed.py` for the 12+19 exemplars), per `§5 / Phase 2 / classification_identification.py` (lines 432–440).

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Few-shot Yes/No gate using 12 clf + 19 non-clf seed exemplars (§2.2 line 39) | `num_clf_exemplars = 12`, `num_nonclf_exemplars = 19` (plan lines 166–167); `seed.py::identification_exemplars` returns exactly `(12 clf, 19 non-clf)` formatted as Table 6 pairs (plan line 415) | Exemplar counts and source (seed pool) captured verbatim → match |
| Table 6 prompt: header + 31 pairs + trailing `Task: {target}`, model completes `Is it classification?` (Table 6 lines 333–396) | Pseudocode step 1 assembles the Table 6 header ("Can the following task be regarded as a classification task with finite output labels?", line 334), the 31 exemplar pairs in order, then `Task: {target_instruction}`; explicitly notes "do **not** append `Is it classification?` — the model generates it" (plan lines 179) | Table 6 structure reproduced verbatim and the template-ends-at-`Task:` detail (so the model generates the answer) is correctly captured → match |
| Temp 0 (Table 4 row 2) | `temperature = 0` (plan line 158) → match |
| Top_P 0 (Table 4 row 2) | `top_p = 0` (plan line 159) → match |
| Freq. Penalty 0 (Table 4 row 2) | `frequency_penalty = 0` (plan line 160) → match |
| Presence Penalty 0 (Table 4 row 2) | `presence_penalty = 0` (plan line 161) → match |
| Beam Size 1 (Table 4 row 2) | `beam_size = 1` (plan line 162) → match |
| Max Length 3 (Table 4 row 2) | `max_tokens = 3` with note "just enough for 'Yes'/'No' + a newline" (plan line 163) → match |
| Stop Sequences `"\n", "Task:"` (Table 4 row 2) | `stop = ["\n", "Task:"]` (plan line 164) → match |
| model = davinci (§3 line 53) | `model = "davinci"` (plan line 165) → match |
| Post-processing: parse Yes/No reply (implied) | Steps 3–4: strip + lowercase, prefix-match `yes`→True / `no`→False (plan lines 182–183) | Parser faithful to the primed Yes/No answer format → match |
| Unparseable-reply fallback (paper-silent) | Boundary clause: treat as `False` (non-classification), log anomaly, with citation to §2.2 line 43 that input-first is the default path (plan line 186) | Plan correctly identifies the paper-silent slot and picks the conservative default aligned with the paper's stated default routing; no invented value → match |
| This step is a pure router, produces no data (§2.2 line 39 context) | "The decision is **purely a router** — it produces no data of its own; its sole consumer is Alg-1 step 2.c.ii which selects Alg-4 vs Alg-5" (plan line 187) | Correctly captures the step's role as a router whose only output is the routing tag → match |
| Pseudocode integrity | Table 6 header quoted verbatim; Table 4 row-2 knobs reproduced as named hyperparameters; the "do not append `Is it classification?`" detail preserves the template boundary | No paraphrasing → match |
| Inference / prediction procedure | Five-stage inference: state load (target + 31 exemplars) → pre-call transform (assemble Table 6 prompt ending at `Task: {target}`) → runtime config (Table 4 row 2) → deterministic decoding call → post-processing (lowercase + prefix-match → bool) (plan line 188) | Ordered, complete, each cites Table 6 / Table 4 row 2 → match |
| Cross-refs: `File/function` → §5; symmetry | `→ §5 / classification_identification.py::is_classification_task`; consumed by `pipeline.py` (Alg-1 step 2.c.i); §5 file lists `Plan references: §1 / openai; §2 / Alg-3` (plan lines 154–155, 440) | Symmetric back-reference → match |

**Status**: OK

---

#### Paper anchor — Instance Generation, Input-first (§2.2 step 3, Table 7, Table 4 row 3)

##### Paper evidence

§2.2 (paper.md line 41): "A natural way to do this is the Input first Approach, where we can ask an LM to come up with the input fields first based on the instruction, and then produce the corresponding output. This generation order is similar to how models are used to respond to instruction and input, but here with in-context examples from other tasks. The prompting template is shown in Table 7."

§2.2 (paper.md line 43): "We apply the output-first approach to the classification tasks identified in the former step, and the input-first approach to the remaining non-classification tasks."

Table 7 (paper.md lines 400–446): two-line header ("Come up with examples for the following tasks. Try to generate multiple examples when possible. / If the task doesn't require additional input, you can generate the output directly."), then in-context blocks mixing `Task:/Output:` (no input) and `Task:/Example N/Input.../Output...` forms, ending with `Task: {Instruction for the target task}`.

Table 7 caption (paper.md line 447): "The model is prompted to generate the instance first, and then generate the corresponding output. For instructions that don't require additional input, the output is allowed to be generated directly."

Table 4 row "Generating instances" (paper.md line 311): Temp 0 · Top_P 0 · Freq. Penalty 0 · Presence Penalty 1.5 · Beam Size 1 · Max Length 300 · Stop Sequences `"Task:"`.

##### Plan entry

`plan.md §2 / Algorithm 4 — Instance Generation, Input-first Approach`, lines 193–232. Implemented in `src/self_instruct/instance_generation.py::generate_instances_input_first`, per `§5 / Phase 2 / instance_generation.py` (lines 442–453).

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Input-first = generate input first, then output (§2.2 line 41) | "instance sub-mode for non-classification: generate input then output" (plan §2 Alg-4 title + line 197 citation) | Ordering captured correctly → match |
| Applied to non-classification tasks (§2.2 line 43) | Consumed by Alg-1 step 2.c.ii "when `is_clf == False`" (plan line 196) | Routing condition matches the paper → match |
| Table 7 prompt: 2-line header + in-context blocks + `Task: {target}` (Table 7 lines 400–446) | Pseudocode step 1 assembles the Table 7 header (both lines quoted), the in-context example blocks in order, then `Task: {target_instruction}` (plan lines 218); §5 exposes `INPUT_FIRST_TABLE7_TEMPLATE` as the verbatim Table 7 string (plan line 448) | Template copied verbatim, not paraphrased → match |
| Empty-input allowed: "output is allowed to be generated directly" (Table 7 caption line 447) | Output `instances: list[(X:str,Y:str)]` notes "`X` may be `""`" (plan line 215); parser step 4 handles `Output:` with no input field as `(X="", Y=<text>)` (plan line 222) | Empty-input permission captured and parsed correctly → match |
| Temp 0 (Table 4 row 3) | `temperature = 0` (plan line 199) → match |
| Top_P 0 (Table 4 row 3) | `top_p = 0` (plan line 200) → match |
| Freq. Penalty 0 (Table 4 row 3) | `frequency_penalty = 0` (plan line 201) → match |
| Presence Penalty 1.5 (Table 4 row 3) | `presence_penalty = 1.5` (plan line 202) → match |
| Beam Size 1 (Table 4 row 3) | `beam_size = 1` (plan line 203) → match |
| Max Length 300 (Table 4 row 3) | `max_tokens = 300` (plan line 204) → match |
| Stop Sequences `"Task:"` (Table 4 row 3) | `stop = ["Task:"]` (plan line 205) → match |
| model = davinci | `model = "davinci"` (plan line 206) → match |
| Post-processing: parse continuation into `(X,Y)` pairs (implied by Table 7 structure) | Parser step 4 keys off `Output:` to bound `Y`, treats text before as `X` (default `""`); handles both no-input and `Example N`/`Input` multi-pair forms (plan lines 221–224) | Parser faithful to both Table 7 in-context forms → match |
| Pseudocode integrity | Table 7 header quoted verbatim in step 1; all Table 4 row-3 knobs reproduced | No paraphrasing → match |
| Inference / prediction procedure | Five-stage inference: state load (target + Table-7 blocks) → pre-call transform (assemble Table 7 prompt) → runtime config (Table 4 row 3) → deterministic decoding call → post-processing (parse `(X,Y)` pairs keyed off `Output:`/`Example N`) (plan line 231) | Ordered, complete, each cites Table 7 / Table 4 row 3 / Table 7 caption → match |
| Cross-refs: `File/function` → §5; symmetry | `→ §5 / instance_generation.py::generate_instances_input_first`; consumed by `pipeline.py` (Alg-1 step 2.c.ii when `is_clf==False`); §5 file lists `Plan references: §1 / openai; §2 / Alg-4; §2 / Alg-5` (plan lines 195–196, 453) | Symmetric back-reference; §5 file covers both Alg-4 and Alg-5 since they share a module → match |

**Status**: OK

---

#### Paper anchor — Instance Generation, Output-first (§2.2 step 3, Table 8, Table 4 row 3)

##### Paper evidence

§2.2 (paper.md line 43): "we additionally propose an Output-first Approach for classification tasks, where we first generate the possible class labels, and then condition the input generation on each class label. The prompting template is shown in Table 8." With the rationale: "this approach can generate inputs biased toward one label, especially for classification tasks (e.g., for grammar error detection, it usually generates grammatical input)."

Table 8 (paper.md lines 449–502): header "Given the classification task definition and the class labels, generate an input that corresponds to each of the class labels. If the task doesn't require input, just generate the correct class label.", then in-context blocks of the form `Task: <clf instruction>\nClass label: <label>\n<input field>: <text>\nClass label: <other label>\n<input field>: <text>`, ending with `Task: {instruction for the target task}`.

Table 8 caption (paper.md line 503): "The model is prompted to generate the class label first, and then generate the corresponding input. This prompt is used for generating the instances for classification tasks."

Table 4 row "Generating instances" (paper.md line 311): same row as Alg-4 — Temp 0 · Top_P 0 · Freq. Penalty 0 · Presence Penalty 1.5 · Beam Size 1 · Max Length 300 · Stop `"Task:"`.

##### Plan entry

`plan.md §2 / Algorithm 5 — Instance Generation, Output-first Approach`, lines 236–267. Implemented in `src/self_instruct/instance_generation.py::generate_instances_output_first`, per `§5 / Phase 2 / instance_generation.py` (lines 442–453).

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Output-first = generate class label first, then condition input on each label (§2.2 line 43) | "instance sub-mode for classification: generate class label first, then condition input on it" (plan §2 Alg-5 title + line 240 citation of the verbatim definition) | Label-first ordering captured verbatim → match |
| Rationale: avoid label-biased inputs (e.g. grammar-error tasks generate only grammatical input) (§2.2 line 43) | Cited verbatim in Alg-5 paper citation (plan line 240) and reinforced in boundary clause "The label-first design is precisely to avoid label-biased inputs" (plan line 263) | Rationale preserved, not dropped → match |
| Applied to classification tasks (§2.2 line 43) | Consumed by Alg-1 step 2.c.ii "when `is_clf == True`" (plan line 239) | Routing condition matches → match |
| Table 8 prompt: header + label-first in-context blocks + `Task: {target}` (Table 8 lines 449–502) | Pseudocode step 1 assembles the Table 8 header (quoted verbatim), the in-context classification blocks in order, then `Task: {target_instruction}` (plan lines 254); §5 exposes `OUTPUT_FIRST_TABLE8_TEMPLATE` as the verbatim Table 8 string (plan line 448) | Template copied verbatim → match |
| Label-only permitted: "If the task doesn't require input, just generate the correct class label" (Table 8 header line 450) | "For tasks with no input field, `X = ""` and `Y` is the correct class label (Table 8 header, line 450: …)" (plan line 251); parser step 4 handles label-only as `(X="", Y=<label>)` (plan line 259) | Label-only case captured and parsed correctly → match |
| Table 4 row 3 query hyperparameters (shared with Alg-4) | "identical to Alg-4 (same Table 4 row 3)": temp 0, top_p 0, freq 0, presence 1.5, beam 1, max_tokens 300, stop `["Task:"]`, model davinci (plan lines 241–242) | All row-3 knobs reproduced identically to Alg-4 → match |
| Post-processing: parse label-first `Class label:` → `Y`, following field → `X` (Table 8 structure) | Parser step 4: read `Class label:` line → `Y`; subsequent `<field>:` block until next `Class label:` → `X`; "never re-pair" (plan lines 258–259, 263) | Parser faithful to the label-first pairing, preserving the bias-avoidance rationale → match |
| Pseudocode integrity | Table 8 header quoted verbatim; Table 4 row-3 knobs reproduced; label-first ordering preserved in the parser | No paraphrasing or re-ordering → match |
| Inference / prediction procedure | Five-stage inference: state load (target + Table-8 blocks) → pre-call transform (assemble Table 8 prompt) → runtime config (Table 4 row 3) → deterministic decoding call → post-processing (label-first parse) (plan line 266) | Ordered, complete, each cites Table 8 / Table 4 row 3 / Table 8 caption / §2.2 rationale → match |
| Cross-refs: `File/function` → §5; symmetry | `→ §5 / instance_generation.py::generate_instances_output_first`; consumed by `pipeline.py` (Alg-1 step 2.c.ii when `is_clf==True`); §5 file lists `Plan references: §1 / openai; §2 / Alg-4; §2 / Alg-5` (plan lines 238–239, 453) | Symmetric back-reference; shared module correctly lists both Alg-4 and Alg-5 → match |

**Status**: OK

---

#### Paper anchor — Filtering and Postprocessing (§2.2 step 4)

##### Paper evidence

§2.2 (paper.md line 45), verbatim:

> "To encourage diversity, a new instruction is added to the task pool only when its ROUGE-L similarity with any existing instruction is less than 0.7. We also exclude instructions that contain some specific keywords (e.g., image, picture, graph) that usually can not be processed by LMs. When generating new instances for each instruction, we filter out instances that are exactly the same or those with the same input but different outputs. Invalid generations are identified and filtered out based on heuristics (e.g., instruction is too long or too short, instance output is a repetition of the input)."

Sub-rules: (a) ROUGE-L < 0.7 strict, instruction-to-instruction vs the pool; (b) keyword exclusion (`image`, `picture`, `graph` given as examples via "e.g."); (c) instance exact-duplicate removal; (d) same-input-different-output removal; (e) heuristic validity — instruction too-long/too-short, output-repeats-input.

Paper-silent slots: (i) numeric bounds for "too long or too short"; (ii) the similarity cutoff (if any) for "output is a repetition of the input". The paper gives neither.

##### Plan entry

`plan.md §2 / Algorithm 6 — Filtering and Postprocessing`, lines 271–308. Implemented in `src/self_instruct/filtering.py::filter_tasks`, per `§5 / Phase 3 / filtering.py` (lines 457–465).

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| ROUGE-L < 0.7, instruction-to-instruction vs any existing (§2.2 line 45) | `rouge_l_threshold = 0.7`; step 1 computes `max over t in task_pool of rouge_scorer.score(t.instruction, cand.instruction)["rougeL"].fmeasure`, keeps iff `< 0.7` strict (plan lines 277, 292); boundary clause "strict; a similarity of exactly 0.7 rejects" (plan line 306); "ROUGE-L comparison … is instruction-to-instruction, not instance-to-instruction" (plan line 305) | Strict `< 0.7` and instruction-level scope captured exactly as the paper states → match |
| Keyword exclusion: image/picture/graph (given as examples, §2.2 line 45) | `excluded_keywords = ["image", "picture", "graph"]` with `[NOTE]` that the paper's "e.g." signals examples-not-exhaustive and the faithful reading uses exactly these three, configurable (plan line 278); step 2 case-insensitive substring match (plan line 293) | Plan correctly treats the list as the paper's named examples without inventing additions, and flags the non-exhaustiveness → match |
| Instance exact-duplicate removal (§2.2 line 45) | Step 3a drops byte-identical instances within `cand.instances` (plan line 295) → match |
| Same-input-different-output removal (§2.2 line 45) | Step 3b drops both instances when two share `X` but differ in `Y` (plan line 296); guarded by `X != ""` so empty-input instances are not caught (plan line 304) | Rule captured, with the empty-input guard consistent with §2.1 → match |
| Heuristic: instruction too-long/too-short (§2.2 line 45) | Step 4a drops on length bounds `[UNRESOLVED — search target: §2.2 line 45 says only 'too long or too short'; SELF-INSTRUCT reference repo (yueqis/Self-Instruct, self_instruct/inference_utils.py cleaning heuristics) is the authoritative source]` (plan lines 279, 298) | Paper-silent numeric bounds correctly flagged `[UNRESOLVED]` with a concrete search target (the reference repo); no invented default → acknowledged (advisory #1) |
| Heuristic: output is a repetition of input (§2.2 line 45) | Step 4b drops when `Y == X` exact equality, with `[NOTE]` that the paper defines no similarity cutoff and the reference repo is authoritative for any fuzzy variant (plan lines 280, 299) | Conservative faithful reading (exact equality) with the paper-silent cutoff flagged and a reference-repo search target named; no invented fuzzy threshold → acknowledged (advisory #2) |
| Empty-input instances are legitimate (§2.1 line 31; 35,878/82,439 in Table 1) | Boundary clause: "Empty-input instances (`X == ""`) are NOT filtered by step 3b … Step 3b should only fire when `X != ""`" (plan line 304) | Filter correctly respects the empty-input permission → match |
| Pseudocode integrity | Each sub-rule of the §2.2 line 45 sentence is reproduced as a numbered step with its verbatim paper quote in the citation | No paraphrasing of the rules; paper-silent numeric slots marked `[UNRESOLVED]` not silently filled → match |
| Inference / prediction procedure (pure-Python filter, no LM call) | "Its 'inference' is the filter pass: state load → transform (per-candidate ROUGE-L + keyword + instance dedup + heuristics) → output (accepted subset)" (plan line 307); cites §2.2 line 45 per sub-rule + the rouge-score API | Correctly characterized as a non-LM filter with its stages enumerated → match |
| Method hyperparameters resolve (every symbol named in §2 pseudocode has a value or `[UNRESOLVED]`) | `rouge_l_threshold = 0.7` (resolved); `excluded_keywords = [...]` (resolved); instruction-length bounds → `[UNRESOLVED]` with search target; output-repetition cutoff → exact-equality default + reference-repo search target | Every symbol either resolves or is explicitly `[UNRESOLVED]` with a named search target; no unresolved-without-marker symbol → match |
| Cross-refs: `File/function` → §5; symmetry | `→ §5 / filtering.py::filter_tasks`; consumed by `pipeline.py` (Alg-1 step 2d); §5 file lists `Plan references: §1 / rouge-score; §2 / Alg-6` (plan lines 273–274, 465) | Symmetric back-reference → match |

**Status**: OK

---

#### Paper anchor — Finetuning the LM (§2.3, §A.3, §4.1)

##### Paper evidence

§2.3 (paper.md lines 47–49), verbatim:

> "After creating large-scale instruction data, we use it to finetune the original LM (i.e., SELF-INSTRUCT). To do this, we concatenate the instruction and instance input as a prompt and train the model to generate the instance output in a standard supervised way. To make the model robust to different formats, we use multiple templates to encode the instruction and instance input together. For example, the instruction can be prefixed with 'Task:' or not, the input can be prefixed with 'Input:' or not, 'Output:' can be appended at the end of the prompt or not, and different numbers of break lines can be put in the middle, etc."

§4.1 (paper.md line 92): "This finetuning is done through the OpenAI finetuning API. We use the default hyper-parameters, except that we set the prompt loss weight to 0, and we train the model for 2 epochs."

§A.3 (paper.md lines 307–309): "We conduct this finetuning via OpenAI's finetuning API. While the details of how the model is finetuned with this API are not currently available (e.g., which parameters are updated, or what the optimizer is), we tune all our models with the default hyperparameters of this API so that the results are comparable. We only set the 'prompt_loss_weight' to 0 since we find this works better in our case, and every finetuning experiment is trained for two epochs to avoid overfitting the training tasks."

Multi-template axes (§2.3 line 49): `Task:` prefix on/off; `Input:` prefix on/off; `Output:` suffix on/off; "different numbers of break lines".

Inference decoding (§4.3 line 106, method-relevant as the fine-tuned model's prediction flow): "we use the deterministic generation mode (temperature as 0 and no nucleus sampling) without specific stop sequences".

Paper-silent: the paper does not name an exact template count, sampling distribution, learning rate, batch size, or optimizer (§A.3 line 309 explicitly says these "are not currently available").

##### Plan entry

`plan.md §2 / Algorithm 8 — Finetuning the LM to follow instructions`, lines 345–391. Implemented in `src/self_instruct/finetune.py::finetune_self_instruct` (+ `encode_prompt` for the multi-template logic), per `§5 / Phase 4 / finetune.py` (lines 478–487).

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Concatenate instruction + instance input as prompt, train to generate output (§2.3 line 49) | Step 1 flattens each `Task`/instance into `{"prompt": encode(I_t, X), "completion": Y}` (plan lines 366–374) | Prompt/completion split matches the `M(I,X)=Y` training target → match |
| Multi-template encoding across 4 axes (§2.3 line 49) | Template variant parameterized by `use_task_prefix`, `use_input_prefix`, `use_output_suffix`, `num_break_lines` (plan lines 369–372) — exactly the four axes the paper names | All four template axes captured, no axis invented or dropped → match |
| `Task:`/`Input:`/`Output:` prefix toggles + "different numbers of break lines" (§2.3 line 49) | Each toggle maps to a boolean field; `num_break_lines ∈ {1,2,...}` (plan lines 369–372) | Verbatim mapping of the paper's example toggles → match |
| Exact template count / sampling distribution (paper-silent) | "the paper does not fix an exact template count or a sampling distribution … use a representative subset … treat the choice as configurable rather than fixed" (plan lines 355, 383) | Plan correctly flags the paper-silent slot and does not invent a specific count/distribution → match |
| base_model = davinci (§3 line 53, §A.3) | `base_model = "davinci"` (175B) (plan line 351) → match |
| `prompt_loss_weight = 0` (§4.1 line 92, §A.3 line 309) | `prompt_loss_weight = 0` (plan line 352), passed to `openai.FineTune.create(...)` (plan line 376) → match |
| 2 epochs (§4.1 line 92, §A.3 line 309) | `n_epochs = 2` (plan line 353), passed to `openai.FineTune.create(...)` (plan line 376) → match |
| All other finetune hyperparameters = OpenAI defaults (§A.3 line 309) | `[UNRESOLVED — search target: §A.3 line 309 explicitly says the optimizer/which-params-updated details 'are not currently available' … use the legacy OpenAI /v1/fine-tunes defaults … do not invent values]` (plan line 354) | Paper-silent finetune hyperparameters correctly flagged `[UNRESOLVED]` with the OpenAI legacy-finetune-docs search target; no invented LR/batch/optimizer → acknowledged (advisory #3) |
| Finetuning via OpenAI finetuning API (§4.1 line 92, §A.3 line 309) | Steps 2–4: upload JSONL via legacy `openai.File.create`, `openai.FineTune.create(...)`, poll `openai.FineTune.retrieve` (plan lines 375–377); §1/openai flags that the modern `client.fine_tuning.jobs.create` flow does NOT accept `prompt_loss_weight` and cannot fine-tune `davinci`, so the legacy `/v1/fine-tunes` surface is the faithful target (plan lines 13, 21, 382) | Plan correctly identifies that the paper's `prompt_loss_weight` + `davinci` knobs map onto the legacy (not modern) finetune surface, with the substitution flagged not silent → match |
| Deterministic decode for the fine-tuned model (§4.3 line 106: temp 0, no nucleus sampling, no stop sequences) | Inference step 3–4: `temperature=0`, `top_p=1` (or API deterministic equivalent), `predict(...)` returns `Ŷ` for `M(I_t,X)` (plan lines 387–388); notes the Table 4 "Evaluating models" row (max_length 1024) is evaluation-config captured only as default decode length | Method-relevant inference flow captured with the §4.3 deterministic-decode citation; evaluation sweep correctly scoped out → match |
| Empty-input instances at finetune (§2.1 line 31 + §2.3 line 49) | Boundary clause: "the input block is omitted and the prompt is just the (optionally `Task:`-prefixed) instruction" (plan line 381) | Empty-input handling at finetune consistent with §2.1/§2.3 → match |
| Pseudocode integrity | §2.3 sentence quoted verbatim in the paper citation (plan line 349); template axes and finetune knobs reproduced without paraphrasing | No paraphrasing → match |
| Inference / prediction procedure | Five-stage inference laid out: artifact load (fine_tuned_model id, queried by name) → pre-inference transform (none, snapshot used as-is) → runtime config (deterministic decode) → forward/decoding call (`completions.create` on the snapshot) → post-processing (raw Ŷ, no special processing) (plan lines 385–390); each stage cites §4.1/§A.3/§4.3 | Ordered, complete, covers every stage the method needs; §4.3 evaluation-scoped items correctly excluded → match |
| Method hyperparameters resolve | `base_model`, `prompt_loss_weight`, `n_epochs` resolved; other finetune hyperparams → `[UNRESOLVED]` with OpenAI-legacy-docs search target; template count/distribution → flagged paper-silent, configurable | Every symbol resolves or is `[UNRESOLVED]` with a concrete search target → match |
| Cross-refs: `File/function` → §5; symmetry | `→ §5 / finetune.py::finetune_self_instruct`; §5 file lists `Plan references: §1 / openai; §1 / jsonlines; §2 / Alg-7; §2 / Alg-8` (plan lines 347, 487) | Symmetric back-reference; correctly notes it consumes Alg-7 `Task` records → match |

**Status**: OK

---

#### §5 — Algorithm-implementing files

##### Paper evidence

The paper does not name files directly; what it names is the set of method components (re-enumerated above) that need an implementing site. The reference set here is the union of algorithms → `File / function` declarations recorded in their plan §2 entries: `data.py` (Alg-7), `seed.py` (Alg-1/Alg-3 sampler), `instruction_generation.py` (Alg-2), `classification_identification.py` (Alg-3), `instance_generation.py` (Alg-4/5), `filtering.py` (Alg-6), `pipeline.py` (Alg-1), `finetune.py` (Alg-8).

##### Plan entry

§5 lists 8 files across 4 build phases (plan lines 399–487): `data.py`, `seed.py`, `instruction_generation.py`, `classification_identification.py`, `instance_generation.py`, `filtering.py`, `pipeline.py`, `finetune.py`.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Alg-7 data structure needs a file | §5 `data.py` exists with `Plan references: §2 / Alg-7` (plan lines 401–408) → match |
| Alg-2 instruction generation needs a file | §5 `instruction_generation.py` exists with `Plan references: §1 / openai; §2 / Alg-2` (plan lines 422–430) → match |
| Alg-3 classification identification needs a file | §5 `classification_identification.py` exists with `Plan references: §1 / openai; §2 / Alg-3` (plan lines 432–440) → match |
| Alg-4/5 instance generation needs a file | §5 `instance_generation.py` exists with `Plan references: §1 / openai; §2 / Alg-4; §2 / Alg-5` (plan lines 442–453) → match |
| Alg-6 filtering needs a file | §5 `filtering.py` exists with `Plan references: §1 / rouge-score; §2 / Alg-6` (plan lines 457–465) → match |
| Alg-1 controller needs a file | §5 `pipeline.py` exists with `Plan references: §1 / openai; §2 / Alg-1` (plan lines 467–474) → match |
| Alg-8 finetuning needs a file | §5 `finetune.py` exists with `Plan references: §1 / openai; §1 / jsonlines; §2 / Alg-7; §2 / Alg-8` (plan lines 478–487) → match |
| Per-file integrity: `Purpose`, `Public interface`, `Depends on`, `Consumed by`, `Plan references` filled; `Depends on` entries appear earlier (DAG holds); `Public interface` consistent with `Consumed by` | All 8 §5 entries fill every required field; Phase ordering is data→seed→gen-stages→filter→controller→finetune, matching the dependency DAG (e.g. `pipeline.py` Depends on `data/seed/instruction_generation/classification_identification/instance_generation/filtering`, all Phase 1–3 → Phase 3 controller; `finetune.py` Depends on `data.py` + openai + jsonlines) (plan lines 399–487) | DAG holds top-to-bottom within and across phases; public interfaces (e.g. `generate_instructions`, `is_classification_task`, `filter_tasks`, `SelfInstructPipeline.run`, `finetune_self_instruct`, `predict`) match the `Consumed by` callers named in each file → match |
| Aggregate resolution: every §2 algorithm's `File/function` resolves to a §5 entry; every §2 algorithm named inside another's pseudocode exists in §2; every §5 file's `§2 / Alg-X` pointer resolves to an existing §2 algorithm (symmetry) | Alg-1 calls Alg-2/3/4/5/6 (all exist in §2 and are realized in §5 files that name them back); Alg-8 consumes Alg-7 `Task` (Alg-7 exists); every §5 file's `Plan references` resolves to an existing §2 algorithm; no §5 file names a non-existent algorithm | Full symmetry between §2 `Implemented in` / `File/function` and §5 `Plan references`; no orphan, no broken pointer → match |

**Status**: OK

---

### Blocker summary

No `mismatch`, `missing-in-plan`, or `unverifiable` verdicts were recorded. The only non-`match` verdicts are three `acknowledged` advisories on paper-silent slots, each carrying a concrete search target and an `[UNRESOLVED]` marker — these do not trigger FAIL.

| # | Plan location | Paper § + lines | Gap type | Description |
|---|---|---|---|---|
| 1 | §2 / Algorithm 6 / step 4a (instruction-length heuristic bounds) | §2.2, line 45 | acknowledged | `[UNRESOLVED — search target: §2.2 line 45 says only 'too long or too short'; SELF-INSTRUCT reference repo (yueqis/Self-Instruct, self_instruct/inference_utils.py cleaning heuristics) is the authoritative source for the concrete bounds]` — paper-silent numeric threshold, flagged with reference-repo search target, no invented default. |
| 2 | §2 / Algorithm 6 / step 4b (output-repeats-input similarity cutoff) | §2.2, line 45 | acknowledged | `[UNRESOLVED — paper defines no cutoff for 'repetition'; exact-equality `Y==X` is the conservative faithful reading, reference repo authoritative for any fuzzy variant]` — paper-silent cutoff, conservative default + reference-repo search target, no invented fuzzy threshold. |
| 3 | §2 / Algorithm 8 / Method hyperparameters (non-default finetune hyperparameters) | §A.3, line 309 | acknowledged | `[UNRESOLVED — search target: §A.3 line 309 explicitly says optimizer/which-params-updated details 'are not currently available'; use legacy OpenAI /v1/fine-tunes defaults, do not invent LR/batch/optimizer]` — paper-silent finetune internals, flagged with OpenAI-legacy-docs search target, no invented values. |

Gap types: `missing` · `incorrect` · `unverifiable` (all **blockers**) · `acknowledged` (**advisory**, does NOT trigger FAIL).

**Blockers**: 0 · **Advisories**: 3

---

VERDICT: PASS — plan covers every paper-stated method component (§2.1 instruction-data structure; the §2.2 four-step generation pipeline incl. Tables 5–8 prompt templates and Table 4 per-stage query hyperparameters; §2.2 filtering; §2.3 finetuning incl. §A.3/§4.1 knobs) with paper-faithful detail; the three paper-silent numeric slots are flagged `[UNRESOLVED]` with concrete search targets and conservative defaults, not silently filled.
