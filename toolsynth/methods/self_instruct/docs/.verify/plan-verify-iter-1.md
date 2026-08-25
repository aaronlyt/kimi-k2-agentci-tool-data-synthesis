# Plan-verify audit — algorithm & method-component fidelity — `2212.10560_SelfInstruct`

Fresh full re-audit (iteration self-discovered: `plan-verify-iter-0.md` exists → iteration 1). No prior-iteration file was opened. Ground truth = `paper.md` only (no `addendum.md`). Scope = §2 method only (§2.1 data structure; §2.2 four-step pipeline incl. Tables 5–8 + Table 4 query hyperparameters; filtering incl. ROUGE-L < 0.7 dedup; §2.3 finetuning). §3/§4/Appendix B evaluation material is out of scope.

**Expected algorithm count** (re-enumerated from the full paper §2 + its appendix building blocks Tables 4–8): 8 — (1) §2.1 instruction-data structure; (2) §2.2 outer bootstrapping controller (Figure 2); (3) §2.2 step-1 Instruction Generation + Table 5 + Table 4 row 1; (4) §2.2 step-2 Classification Identification + Table 6 + Table 4 row 2; (5) §2.2 step-3 Instance Generation Input-first + Table 7 + Table 4 row 3; (6) §2.2 step-3 Instance Generation Output-first + Table 8 + Table 4 row 3; (7) §2.2 step-4 Filtering & Postprocessing (ROUGE-L < 0.7 dedup + keyword + instance + heuristic rules); (8) §2.3 Finetuning (multi-template prompt, generate output, prompt_loss_weight=0, 2 epochs per §4.1/§A.3).
**§2 algorithm count in plan**: 8 (Alg-1 controller, Alg-2 instr-gen, Alg-3 clf-id, Alg-4 input-first, Alg-5 output-first, Alg-6 filter, Alg-7 data-model, Alg-8 finetune). 1:1 mapping with the paper anchors; the data model is split out as Alg-7 (faithful — it is the §2.1 structure).

> **Scope note.** Method-only audit. Tables 5–8 prompts and Table 4 hyperparameters are in scope as method building blocks (they *are* the §2.2 pipeline). Evaluation rows of Table 4 ("Evaluating models") and all of §3/§4/Appendix B are out of scope and their absence is not flagged.

**Walk list (8 items + §5 aggregate)**: `Alg-1 controller` · `Alg-2 instruction generation` · `Alg-3 classification identification` · `Alg-4 instance generation input-first` · `Alg-5 instance generation output-first` · `Alg-6 filtering & postprocessing` · `Alg-7 instruction-data structure` · `Alg-8 finetuning` · `§5 — Algorithm-implementing files`.

---

### Walkthrough

#### Paper anchor — §2.1 Instruction-data structure → plan Alg-7

##### Paper evidence

§2.1 (paper.md line 31, verbatim): "The instruction data we want to generate contains a set of instructions `{I_t}`, each of which defines a task t in natural language. Task t has `n_t ≥ 1` input-output instances `{(X_{t,i}, Y_{t,i})}_{i=1}^{n_t}`. A model M is expected to produce the output, given the task instruction and the corresponding input: `M(I_t, X_{t,i}) = Y_{t,i}`, for `i ∈ {1, ..., n_t}`." Plus: "we allow such instructions that do not require additional input (i.e., X is empty)" — `X` may legitimately be `""`. Structural invariants: `n_t ≥ 1`; `X` may be empty. The triple `(I_t, X, Y)` is the unit consumed downstream by finetuning (§2.3).

##### Plan entry

`plan.md §2 / Algorithm 7`, lines 348–377 (`Task` dataclass + invariants). `§5 / src/self_instruct/data.py::Task`.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| `{I_t}` set of instructions, each defines a task t (§2.1 line 31) | Alg-7 `Task.instruction: str` (line 362) carries `I_t`; dataclass field comment cites §2.1 line 31 → faithful field | plan names `instruction = I_t` with the paper citation (line 362) → match |
| `n_t ≥ 1` instances `{(X_{t,i}, Y_{t,i})}` (§2.1 line 31) | `Task.instances: list[tuple[str, str]]` = `[(X_{t,i}, Y_{t,i})]`; invariant `len(instances) >= 1` enforced (lines 363, 369) → faithful | plan models the instance list as `(X,Y)` tuples with the `n_t ≥ 1` invariant (lines 363, 369) → match |
| `M(I_t, X_{t,i}) = Y_{t,i}` (§2.1 line 31) | Alg-7 boundary note: "The relation `M(I_t, X_{t,i}) = Y_{t,i}` is the training target for Alg-8" (line 375) and flattens to `{"prompt": <I_t + X>, "completion": <Y>}` (line 376) → faithful mapping | plan states the `M(I,X)=Y` relation verbatim and routes it to the Alg-8 prompt-completion record (lines 375–376) → match |
| `X` may be empty `""` (§2.1 line 31) | `instances_input_first` invariant + boundary note "`X == ""` is a legal instance — not an error, not filtered" (lines 355, 374) → faithful | plan carries the `X`-may-be-empty permission as an explicit invariant (lines 355, 374) → match |
| Pseudocode integrity — data-class definition with the paper's symbols | `@dataclass Task(id, instruction, instances, is_classification, instances_input_first)` (lines 358–366) maps every paper symbol; invariants enumerated (lines 368–371) | data structure is paper-faithful, symbols verbatim, invariants enforced → match |
| Inference / prediction procedure — N/A for a pure data structure | Alg-7 "Inference … N/A (pure data structure)" (line 376); states the structure's inference use is the Alg-8 flatten → faithful | plan correctly marks this anchor as not having its own inference stage and points to Alg-8 (line 376) → match |
| Method hyperparameters — `n_t ≥ 1`; `X` may be empty | Alg-7 Method hyperparameters field lists both (lines 354–355) → faithful | both structural hyperparameters named in §2.1 are present with paper citations (lines 354–355) → match |
| Cross-refs resolve: `File / function` → §5 entry; `Implemented in` symmetry | Alg-7 `File / function → §5 / src/self_instruct/data.py::Task` (line 350); `data.py` §5 entry lists `Plan references — §2 / Alg-7` (line 450) → symmetric | `data.py` Plan-references names Alg-7 and Alg-7 names `data.py` (lines 350, 450) → match |

**Status**: OK

---

#### Paper anchor — §2.2 outer bootstrapping controller (Figure 2) → plan Alg-1

##### Paper evidence

§2.2 (paper.md line 35): the pipeline "consists of four steps: 1) generating task instructions, 2) determining if the instruction represents a classification task, 3) instance generation with either an input-first or output-first approach, and 4) filtering low-quality data." §1 (line 19): "The overall process is an iterative bootstrapping algorithm … which starts off with a limited (e.g., 175 in our study) seed set … This process can be repeated for many iterations until reaching a large number of tasks." Figure 2 caption (line 17): "The process starts with a small seed set of tasks as the task pool. Random tasks are sampled from the task pool, and used to prompt an off-the-shelf LM to generate both new instructions and corresponding instances, followed by filtering low-quality or similar generations, and then added back to the initial repository of tasks." Seed pool: 175 tasks, "1 instruction and 1 instance for each task" (§2.2 line 37). In-context sampling: "we sample 8 task instructions from this pool as in-context examples. Of the 8 instructions, 6 are from the human-written tasks, and 2 are from the model-generated tasks in previous steps to promote diversity" (§2.2 line 37). Terminal size: "about 52k instructions" (§1 line 21, §3.1 line 57). §A.1 line 294: "25 classification tasks and 150 non-classification tasks" among the seeds.

##### Plan entry

`plan.md §2 / Algorithm 1`, lines 82–131 (`SelfInstructPipeline.run`). `§5 / src/self_instruct/pipeline.py`.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Four-step pipeline: instr-gen → clf-id → instance-gen → filter (§2.2 line 35) | Alg-1 step 2b (→Alg-2), 2.c.i (→Alg-3), 2.c.ii (→Alg-4/5), 2d (→Alg-6) (lines 116–121) → faithful ordering | plan sequences the four steps in the paper's order with explicit Alg-2/3/4/5/6 delegation (lines 116–121) → match |
| Iterative bootstrapping, repeat until a large count (§1 line 19, Fig 2 line 17) | Alg-1 step 2 loops `while len(task_pool) < target_num_instructions` (line 114); re-adds survivors (line 122) → faithful | plan captures the loop + re-add semantics (lines 114, 122) → match |
| Seed pool = 175 tasks, 1 instr + 1 instance each (§2.2 line 37) | `num_seed_tasks = 175`, `instances_per_seed_task = 1` (lines 88–89); `task_pool ← seed_tasks` init (line 113) → faithful | plan pins both numbers with paper citations (lines 88–89) → match |
| Sample 8 in-context; 6 human + 2 model-gen from previous steps (§2.2 line 37) | `num_incontext = 8`, `num_incontext_human = 6`, `num_incontext_model = 2` (lines 90–92); step 2a samples 6 from seeds + 2 from `machine_task_pool` (line 115) → faithful | plan states the 8/6/2 split verbatim and realizes the 6-seed/2-model sampling (lines 90–92, 115) → match |
| First-batch back-fill (paper silent on empty model pool; "2 from model-generated … in previous steps" §2.2 line 37 implies no predecessors in batch 1) | Alg-1 boundary note: when `machine_task_pool` empty, all 8 slots draw from seeds (line 126) — paper-silent slot filled with a faithful reading, documented | plan documents the first-batch back-fill with a `[NOTE]` grounded in §2.2 line 37's "in previous steps" wording (line 126) → match |
| Terminal size ~52K (§1 line 21, §3.1 line 57); paper gives no explicit stopping test beyond "until reaching a large number" (§1 line 19) | `target_num_instructions ≈ 52K` (line 95) with `[NOTE]` that the paper states no hard threshold and the controller should expose it as config (line 95) → faithful, paper-silence documented | plan marks 52K as observed terminal count and flags paper-silence on the stopping criterion (line 95) → match |
| Seed split 25 clf + 150 non-clf (§A.1 line 294) | `num_seed_classification = 25`, `num_seed_non_classification = 150` (lines 93–94) → faithful | plan pins both seed-split numbers with §A.1 citation (lines 93–94) → match |
| Paper-literal filtering order: filter is step 4, AFTER instance gen (§2.2 lines 35–45, Fig 2 line 17) | Alg-1 boundary `[NOTE]` documents the paper-literal order (generate instances, then filter) and explicitly declines the reference-repo's filter-before-instance-gen reorder (line 129) → faithful, deviation-from-reference documented | plan preserves the paper's stated order and documents why it diverges from the reference repo (line 129) → match |
| Pseudocode integrity — Inputs/Outputs/State/Steps declared; control flow explicit | Alg-1 Inputs/Outputs/State/Steps blocks (lines 100–123) with explicit loop, delegation, and re-add → faithful | plan pseudocode is implementation-ready with declared IO and explicit control flow (lines 100–123) → match |
| Inference / prediction procedure — the loop itself is the "inference" of the controller | Alg-1 "Inference … N/A at test time … the 'inference' of this component is the loop itself" (line 130) with the stage trace → faithful | plan correctly frames the controller's pipeline as its procedure and traces each stage's Table 4 hyperparameter set (line 130) → match |
| Method hyperparameters — every symbol resolves | `num_seed_tasks`, `instances_per_seed_task`, `num_incontext`, `num_incontext_human`, `num_incontext_model`, `num_seed_classification`, `num_seed_non_classification`, `target_num_instructions`, `num_identification_clf_seeds=12`, `num_identification_nonclf_seeds=19` all resolved with paper citations (lines 87–97) → faithful | every controller hyperparameter resolves to a paper-cited value (lines 87–97) → match |
| Cross-refs resolve: `File / function` → §5; `Implemented in` symmetry; `Paper citation` present | Alg-1 `File / function → §5 / pipeline.py::SelfInstructPipeline.run` (line 84); `pipeline.py` §5 lists `Plan references — §2 / Alg-1` (line 516); Paper citation §2.2 lines 33–45 + §1 line 19 + Fig 2 (line 86) → symmetric | `pipeline.py` names Alg-1 and Alg-1 names `pipeline.py`; §2/§1/Fig-2 citations present (lines 84, 86, 516) → match |

**Status**: OK

---

#### Paper anchor — §2.2 step-1 Instruction Generation + Table 5 + Table 4 row 1 → plan Alg-2

##### Paper evidence

§2.2 (paper.md line 37): "At the first step, SELF-INSTRUCT generates new instructions from a small set of seed human-written instructions in a bootstrapping fashion … For every step, we sample 8 task instructions from this pool as in-context examples." Table 5 (paper.md lines 319–330) is the verbatim prompt: header "Come up with a series of tasks:", 8 `Task N: {instruction}` lines, then `Task 9:` as the continuation marker. Table 5 caption (line 331): "8 existing instructions are randomly sampled from the task pool … The model is allowed to generate instructions for new tasks, until it stops its generation, reaches its length limit or generates 'Task 16' tokens." Table 4 row "Generating instructions" (line 311): Temp 0.7, Top_P 0.5, Freq Penalty 0, Presence Penalty 2, Beam Size 1, Max Length 1024, Stop Sequences `"\n\n", "\n16", "16.", "16."`.

##### Plan entry

`plan.md §2 / Algorithm 2`, lines 135–179 (`generate_instructions`). `§5 / src/self_instruct/instruction_generation.py`.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Generate new instructions from seed instructions, 8 in-context (§2.2 line 37) | Alg-2 Input `incontext_instructions: list[str]` of exactly 8 (line 153); step 1 fills the Table 5 template (lines 160–169) → faithful | plan takes 8 in-context instructions and fills the Table 5 template verbatim (lines 153, 160–169) → match |
| Table 5 template verbatim (lines 319–330): header + 8 Task lines + `Task 9:` | Alg-2 step 1 reproduces the template byte-for-byte (lines 161–168) → faithful | plan's template block is verbatim Table 5 including the `Task 9:` continuation marker (lines 161–168) → match |
| Table 5 caption: stop at "Task 16" / length limit / natural stop (line 331) | Alg-2 step 5 cites the caption; stop set enforces the "Task 16" upper bound (line 173) → faithful | plan cites the caption and enforces the Task-16 stop (line 173) → match |
| Table 4 row 1: temp 0.7, top_p 0.5, freq 0, presence 2, beam 1, max 1024, stop `["\n\n","\n16","16.","16 "]` (line 311) | Alg-2 Method hyperparameters pin all seven values (lines 141–147); call in step 2 passes them verbatim (line 170) → faithful, including the `[NOTE]` on the paper's duplicated `"16."` typo and the faithful stop set | plan pins every Table 4 row 1 value with the paper citation and documents the typo → match |
| `model = "davinci"` (§3 line 53, §A.2 line 305) | Alg-2 `model = "davinci"` (line 148); `lm_client` bound to davinci (line 154) → faithful | plan binds the Completions client to `davinci` (lines 148, 154) → match |
| Pseudocode integrity — call params verbatim, parse rule explicit | Alg-2 steps 1–5 (lines 160–173) with the exact `completions.create(...)` call and the `Task N:` split parser → faithful | plan pseudocode passes every Table 4 param verbatim and defines the parser (lines 170–174) → match |
| Inference / prediction procedure — the generation call | Alg-2 "Inference" traces (a) state load, (b) pre-call transform, (c) runtime config from Table 4 row 1, (d) `completions.create` on davinci, (e) post-processing (line 178) → faithful, each stage cites its paper sentence | plan's inference trace covers every stage and cites Table 5 + Table 4 row 1 + the caption (line 178) → match |
| Method hyperparameters — every symbol resolves | temp/top_p/freq/presence/beam/max_tokens/stop/model/num_incontext all resolved (lines 141–149) → faithful | every Alg-2 hyperparameter resolves to a Table 4 / §2.2 cited value (lines 141–149) → match |
| Cross-refs resolve: §5 entry; symmetry; citation | Alg-2 `File / function → §5 / instruction_generation.py::generate_instructions` (line 137); `instruction_generation.py` §5 lists `Plan references — §1 / openai; §2 / Alg-2` (line 472); Paper citation §2.2 line 37 + Table 5 + Table 4 row 1 (line 139) → symmetric | §5 file names Alg-2 and Alg-2 names the file; full citation present (lines 137, 139, 472) → match |

**Status**: OK

---

#### Paper anchor — §2.2 step-2 Classification Task Identification + Table 6 + Table 4 row 2 → plan Alg-3

##### Paper evidence

§2.2 (paper.md line 39): "Because we need two different approaches for classification and non-classification tasks, we next identify whether the generated instruction represents a classification task or not. We prompt the LM in a few-shot way to determine this, using 12 classification instructions and 19 non-classification instructions from the seed tasks. The prompting template is shown in Table 6." Table 6 (lines 333–398): header "Can the following task be regarded as a classification task with finite output labels?", 31 `Task: <instr>\nIs it classification? Yes|No` exemplar pairs, ends with `Task: {instruction for the target task}` (line 395). Table 4 row "Identifying clf. tasks" (line 311): Temp 0, Top_P 0, Freq 0, Presence 0, Beam 1, Max Length 3, Stop `"\n", "Task:"`.

##### Plan entry

`plan.md §2 / Algorithm 3`, lines 183–220 (`is_classification_task`). `§5 / src/self_instruct/classification_identification.py`.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Few-shot Yes/No gate, 12 clf + 19 non-clf seed exemplars (§2.2 line 39) | Alg-3 `num_clf_exemplars = 12`, `num_nonclf_exemplars = 19` (lines 197–198); Input `seed_exemplars` = 31 pairs (line 203) → faithful | plan pins the 12+19 split with §2.2 line 39 citation (lines 197–198, 203) → match |
| Table 6 header + 31 pairs + trailing `Task: {target}` (lines 333–396); template ends at `Task:` and model generates the Yes/No | Alg-3 step 1 builds the prompt: header + 31 exemplars + `Task: {target_instruction}`, with the explicit "Do not append `Is it classification?`" note (line 210) → faithful | plan reproduces the Table 6 structure and correctly lets the model complete the answer (line 210) → match |
| Table 4 row 2: temp 0, top_p 0, freq 0, presence 0, beam 1, max 3, stop `["\n","Task:"]` (line 311) | Alg-3 Method hyperparameters pin all seven values (lines 189–195); call in step 2 passes them verbatim (line 211) → faithful | plan pins every Table 4 row 2 value with the citation (lines 189–195) → match |
| Yes/No parse → bool | Alg-3 step 4: prefix-match lowercased text to "yes"/"no" → bool (line 213) → faithful | plan parses Yes/No with a conservative prefix-match (line 213) → match |
| Unparseable reply — paper silent on fallback | Alg-3 boundary note: treat as `False` (non-clf, default input-first path) and log; cites §2.2 line 43 that input-first is the default (line 217) — paper-silent slot filled with a faithful conservative reading, documented | plan documents the paper-silent fallback with a §2.2-grounded rationale (line 217) → match |
| Pseudocode integrity | Alg-3 steps 1–5 (lines 209–214) with the exact call and parser → faithful | plan pseudocode passes Table 4 row 2 params verbatim and defines the parse (lines 211–214) → match |
| Inference / prediction procedure — the gate call | Alg-3 "Inference" traces the 5 stages citing Table 6 + Table 4 row 2 (line 219) → faithful | plan's inference trace covers every stage with citations (line 219) → match |
| Method hyperparameters — every symbol resolves | all 9 hyperparameters resolved (lines 189–198) → faithful | every Alg-3 hyperparameter resolves to a cited value (lines 189–198) → match |
| Cross-refs resolve: §5 entry; symmetry; citation | Alg-3 `File / function → §5 / classification_identification.py::is_classification_task` (line 185); §5 file lists `Plan references — §1 / openai; §2 / Alg-3` (line 482); Paper citation §2.2 line 39 + Table 6 + Table 4 row 2 (line 187) → symmetric | §5 file names Alg-3 and Alg-3 names the file; citations present (lines 185, 187, 482) → match |

**Status**: OK

---

#### Paper anchor — §2.2 step-3 Instance Generation Input-first + Table 7 + Table 4 row 3 → plan Alg-4

##### Paper evidence

§2.2 (paper.md line 41): "A natural way to do this is the Input first Approach, where we can ask an LM to come up with the input fields first based on the instruction, and then produce the corresponding output." §2.2 line 43: "We apply the output-first approach to the classification tasks identified in the former step, and the input-first approach to the remaining non-classification tasks." Table 7 (lines 400–447): two-line header, fixed in-context example block (lines 404–444), ends with `Task: {Instruction for the target task}` (line 445). Table 7 caption (line 447): "The model is prompted to generate the instance first, and then generate the corresponding output. For instructions that don't require additional input, the output is allowed to be generated directly." Table 4 row "Generating instances" (line 311): Temp 0, Top_P 0, Freq 0, Presence 1.5, Beam 1, Max Length 300, Stop `"Task:"`.

##### Plan entry

`plan.md §2 / Algorithm 4`, lines 224–263 (`generate_instances_input_first`). `§5 / src/self_instruct/instance_generation.py`.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Input-first: input fields first, then output (§2.2 line 41) | Alg-4 realizes input-first; parser keys off `Output:` / `Example N` markers (lines 252–255) → faithful | plan implements the input-first ordering and parses `(X, Y)` pairs (lines 252–255) → match |
| Applied to non-classification tasks (§2.2 line 43) | Alg-1 step 2.c.ii routes `not is_clf → Alg-4` (line 119); Alg-4 Purpose restates this → faithful | plan routes non-clf to Alg-4 (line 119) → match |
| Table 7 template verbatim (lines 400–445): header + fixed in-context block + `Task: {target}` | Alg-4 step 1 builds the prompt from Table 7 lines 400–445 verbatim (line 249); `incontext_examples` is the FIXED Table 7 block (line 242) → faithful | plan reproduces Table 7 verbatim and uses the fixed in-context block (lines 242, 249) → match |
| Table 7 caption: no-input instructions generate output directly (line 447) | Alg-4 step 4: `Output:` with no input → `(X="", Y=<text>)` (line 253); boundary note "Empty input is valid" (line 261) → faithful | plan handles the no-input case and allows `X=""` (lines 253, 261) → match |
| Table 4 row 3: temp 0, top_p 0, freq 0, presence 1.5, beam 1, max 300, stop `["Task:"]` (line 311) | Alg-4 Method hyperparameters pin all seven values (lines 229–236); call passes them verbatim (line 250) → faithful | plan pins every Table 4 row 3 value with the citation (lines 229–236) → match |
| In-context example selection — paper silent on how instance-gen in-context examples are chosen | Alg-4 `[NOTE]` + Input: the in-context block is FIXED verbatim from Table 7, loaded once, not sampled (line 242) — paper-silent slot filled with a faithful reading (reference repo uses a fixed prompt file), documented | plan documents the paper-silence and the fixed-prompt choice with rationale (line 242) → match |
| Pseudocode integrity | Alg-4 steps 1–5 (lines 249–256) with the exact call and a robust parser → faithful | plan pseudocode passes Table 4 row 3 params verbatim and defines the parser (lines 250–255) → match |
| Inference / prediction procedure — the generation call | Alg-4 "Inference" traces the 5 stages citing Table 7 + Table 4 row 3 + caption (line 262) → faithful | plan's inference trace covers every stage with citations (line 262) → match |
| Method hyperparameters — every symbol resolves | all 8 hyperparameters resolved (lines 229–236) → faithful | every Alg-4 hyperparameter resolves to a cited value (lines 229–236) → match |
| Cross-refs resolve: §5 entry; symmetry; citation | Alg-4 `File / function → §5 / instance_generation.py::generate_instances_input_first` (line 226); §5 file lists `Plan references — §1 / openai; §2 / Alg-4; §2 / Alg-5` (line 495); Paper citation §2.2 lines 41+43 + Table 7 + Table 4 row 3 (line 228) → symmetric | §5 file names Alg-4 and Alg-4 names the file; citations present (lines 226, 228, 495) → match |

**Status**: OK

---

#### Paper anchor — §2.2 step-3 Instance Generation Output-first + Table 8 + Table 4 row 3 → plan Alg-5

##### Paper evidence

§2.2 (paper.md line 43): "we additionally propose an Output-first Approach for classification tasks, where we first generate the possible class labels, and then condition the input generation on each class label. The prompting template is shown in Table 8." Rationale (line 43): "this approach can generate inputs biased toward one label, especially for classification tasks (e.g., for grammar error detection, it usually generates grammatical input)." Table 8 (lines 449–503): header "Given the classification task definition and the class labels, generate an input that corresponds to each of the class labels. If the task doesn't require input, just generate the correct class label.", fixed in-context classification block (lines 452–500) of the form `Class label: <Y>\n<input field>: <X>`, ends with `Task: {instruction for the target task}` (line 501). Table 8 caption (line 503): "The model is prompted to generate the class label first, and then generate the corresponding input. This prompt is used for generating the instances for classification tasks." Same Table 4 row 3 hyperparameters as Alg-4.

##### Plan entry

`plan.md §2 / Algorithm 5`, lines 267–298 (`generate_instances_output_first`). `§5 / src/self_instruct/instance_generation.py`.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Output-first: class labels first, then input conditioned on each label (§2.2 line 43) | Alg-5 step 4 parser: each `Class label:` line → `Y`, following field → `X` conditioned on that label (lines 288–290) → faithful | plan implements label-first parsing and conditions `X` on each `Y` (lines 288–290) → match |
| Applied to classification tasks (§2.2 line 43) | Alg-1 step 2.c.ii routes `is_clf → Alg-5` (line 119) → faithful | plan routes clf to Alg-5 (line 119) → match |
| Rationale: avoids label-biased inputs (§2.2 line 43) | Alg-5 boundary note: parser must preserve `<label Y> → <input X conditioned on Y>`, never re-pair (line 294) → faithful | plan preserves the pairing and cites the §2.2 rationale (line 294) → match |
| Table 8 template verbatim (lines 449–501): header + fixed in-context clf block + `Task: {target}` | Alg-5 step 1 builds the prompt from Table 8 lines 449–501 verbatim (line 285); `incontext_examples` is the FIXED Table 8 block (line 278) → faithful | plan reproduces Table 8 verbatim and uses the fixed block (lines 278, 285) → match |
| Table 8 header: no-input → just generate the correct class label (line 450) | Alg-5 step 4: no field after `Class label:` → `X=""`, `Y=<label>` (line 290); boundary note "Empty input is valid for label-only clf tasks" (line 295) → faithful | plan handles the label-only case (lines 290, 295) → match |
| Table 4 row 3 (shared with Alg-4) | Alg-5 Method hyperparameters identical to Alg-4 (lines 272–273); call passes them verbatim (line 286) → faithful | plan pins every Table 4 row 3 value (lines 272–273) → match |
| In-context example selection — paper silent | Alg-5 `[NOTE]` + Input: fixed Table 8 block, not sampled (line 278), same convention as Alg-4 — documented | plan documents the paper-silence and fixed-prompt choice (line 278) → match |
| Pseudocode integrity | Alg-5 steps 1–5 (lines 285–291) with the exact call and label-first parser → faithful | plan pseudocode passes Table 4 row 3 params verbatim and defines the parser (lines 286–290) → match |
| Inference / prediction procedure — the generation call | Alg-5 "Inference" traces the 5 stages citing Table 8 + Table 4 row 3 + caption + §2.2 line 43 rationale (line 297) → faithful | plan's inference trace covers every stage with citations (line 297) → match |
| Method hyperparameters — every symbol resolves | all 8 hyperparameters resolved (lines 272–273) → faithful | every Alg-5 hyperparameter resolves to a cited value (lines 272–273) → match |
| Cross-refs resolve: §5 entry; symmetry; citation | Alg-5 `File / function → §5 / instance_generation.py::generate_instances_output_first` (line 269); §5 file lists Alg-4 + Alg-5 in Plan references (line 495); Paper citation §2.2 line 43 + Table 8 + Table 4 row 3 (line 271) → symmetric | §5 file names Alg-5 and Alg-5 names the file; citations present (lines 269, 271, 495) → match |

**Status**: OK

---

#### Paper anchor — §2.2 step-4 Filtering & Postprocessing (ROUGE-L < 0.7 dedup + keyword + instance + heuristic) → plan Alg-6

##### Paper evidence

§2.2 (paper.md line 45, verbatim): "To encourage diversity, a new instruction is added to the task pool only when its ROUGE-L similarity with any existing instruction is less than 0.7. We also exclude instructions that contain some specific keywords (e.g., image, picture, graph) that usually can not be processed by LMs. When generating new instances for each instruction, we filter out instances that are exactly the same or those with the same input but different outputs. Invalid generations are identified and filtered out based on heuristics (e.g., instruction is too long or too short, instance output is a repetition of the input)."

Key load-bearing detail on the ROUGE-L rule: the phrase "a new instruction is **added to the task pool** only when its ROUGE-L similarity with **any existing instruction** is less than 0.7" implies add-one-at-a-time semantics — each accepted instruction joins the pool (the reference set of "existing instructions") before the next candidate is evaluated. This is what catches two near-duplicate instructions generated within the same batch. The comparison is instruction-to-instruction ("its ROUGE-L similarity with any existing instruction"). Threshold is strict `< 0.7` ("less than 0.7"). ROUGE-L is the sentence-level LCS variant.

##### Plan entry

`plan.md §2 / Algorithm 6`, lines 302–344 (`filter_tasks`). `§5 / src/self_instruct/filtering.py`.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| ROUGE-L < 0.7 against any existing instruction → add-one-at-a-time (§2.2 line 45) | Alg-6 step 1 initializes `rouge_reference ← [pool instructions]`, iterates candidates in order, computes `max_sim` over the **growing** `rouge_reference`, and on accept **appends `cand.instruction` to `rouge_reference`** before the next candidate (lines 323–327) → faithful to the incremental semantics | plan's step 1 grows the reference set as candidates are accepted within a batch, so same-batch near-duplicates are caught (lines 323–327) → match |
| Strict `< 0.7` ("less than 0.7", §2.2 line 45) | Alg-6 step 1b: `if max_sim < 0.7` (strict); boundary note "a similarity of exactly 0.7 rejects" (line 341) → faithful | plan uses strict `<` and documents the boundary (lines 325, 341) → match |
| Instruction-to-instruction comparison ("its ROUGE-L similarity with any existing instruction", §2.2 line 45) | Alg-6 boundary note: "the ROUGE-L comparison in step 1 is instruction-to-instruction, not instance-to-instruction" (line 340) → faithful | plan compares `cand.instruction` against `ref_instr` (lines 324–325, 340) → match |
| ROUGE-L = sentence-level LCS (package default for sentence-pair similarity) | Alg-6 uses `RougeScorer(["rougeL"])` and `.fmeasure` (line 324); §1 rouge-score note: `rougeL` is sentence-level LCS, `rougeLsum` is summary-level, paper says "ROUGE-L" → use `rougeL` (lines 28, 32) → faithful | plan selects sentence-level `rougeL` with a documented rationale (lines 28, 32, 340) → match |
| Keyword exclusion: image, picture, graph (§2.2 line 45, "e.g.") | Alg-6 `excluded_keywords = ["image","picture","graph"]` with `[NOTE]` that "e.g." signals examples and the list is configurable (line 309); step 2 case-insensitive substring match (line 328) → faithful | plan uses exactly the three paper-named keywords, case-insensitive, and documents the "e.g." intent (lines 309, 328) → match |
| Filter instances that are exactly the same (§2.2 line 45) | Alg-6 step 3a: drop byte-identical instances within a task (line 330) → faithful | plan drops exact-duplicate instances (line 330) → match |
| Filter instances with same input but different outputs (§2.2 line 45) | Alg-6 step 3b: same `X` different `Y` → drop both, with the `X != ""` guard so empty-input instances are not falsely flagged (lines 331, 339) → faithful | plan implements the same-input-diff-output rule with the empty-input guard (lines 331, 339) → match |
| Heuristic: instruction too long or too short (§2.2 line 45) | Alg-6 step 4a: `[UNRESOLVED — search target: SELF-INSTRUCT reference repo yueqis/Self-Instruct … pin them from there during implementation rather than inventing defaults]` (line 310) → paper-silent slot flagged with a concrete search target, not invented | plan marks the instruction-length bounds `[UNRESOLVED]` with the reference-repo search target rather than inventing values (line 310) → acknowledged (advisory #1) |
| Heuristic: instance output is a repetition of the input (§2.2 line 45) | Alg-6 step 4b: `Y == X` exact equality as the conservative reading, with `[NOTE]` that the reference repo is authoritative for any fuzzy variant (line 311) → faithful conservative reading + paper-silence on the cutoff documented | plan uses exact-equality and documents the paper-silence on the fuzzy cutoff (line 311) → match |
| Drop tasks with no valid instances (implied by "n_t ≥ 1" §2.1 + the filter's purpose) | Alg-6 step 5: drop `cand` whose `instances` list is empty after steps 3–4 (line 335) → faithful | plan drops instance-less tasks to preserve the `n_t ≥ 1` invariant (line 335) → match |
| Pseudocode integrity — incremental dedup explicit, all four sub-rules present | Alg-6 steps 1–6 (lines 323–336) with the incremental fold-in, keyword, instance, and heuristic rules → faithful | plan pseudocode captures every paper-stated sub-rule with the incremental semantics (lines 323–336) → match |
| Inference / prediction procedure — pure-Python filter pass | Alg-6 "Inference" traces the filter walk with the growing `rouge_reference` and cites §2.2 line 45 per sub-rule (line 343) → faithful | plan's inference trace covers the filter stages with citations (line 343) → match |
| Method hyperparameters — `rouge_l_threshold=0.7` resolved; length bounds `[UNRESOLVED]` | `rouge_l_threshold = 0.7` resolved (line 308); instruction-length bounds `[UNRESOLVED — search target]` (line 310) → faithful | the resolved symbol is paper-cited; the unresolved symbol carries a concrete search target (lines 308, 310) → match |
| Cross-refs resolve: §5 entry; symmetry; citation | Alg-6 `File / function → §5 / filtering.py::filter_tasks` (line 304); §5 file lists `Plan references — §1 / rouge-score; §2 / Alg-6` (line 507); Paper citation §2.2 line 45 verbatim (line 306) → symmetric | §5 file names Alg-6 and Alg-6 names the file; full verbatim citation present (lines 304, 306, 507) → match |

**Status**: OK

---

#### Paper anchor — §2.3 Finetuning (multi-template prompt, generate output, prompt_loss_weight=0, 2 epochs) → plan Alg-8

##### Paper evidence

§2.3 (paper.md lines 47–49, verbatim): "After creating large-scale instruction data, we use it to finetune the original LM (i.e., SELF-INSTRUCT). To do this, we concatenate the instruction and instance input as a prompt and train the model to generate the instance output in a standard supervised way. To make the model robust to different formats, we use multiple templates to encode the instruction and instance input together. For example, the instruction can be prefixed with 'Task:' or not, the input can be prefixed with 'Input:' or not, 'Output:' can be appended at the end of the prompt or not, and different numbers of break lines can be put in the middle, etc."

§4.1 (line 92): "This finetuning is done through the OpenAI finetuning API. We use the default hyper-parameters, except that we set the prompt loss weight to 0, and we train the model for 2 epochs."

§A.3 (lines 307–309): "We conduct this finetuning via OpenAI's finetuning API. While the details of how the model is finetuned with this API are not currently available (e.g., which parameters are updated, or what the optimizer is), we tune all our models with the default hyperparameters of this API so that the results are comparable. We only set the 'prompt_loss_weight' to 0 since we find this works better in our case, and every finetuning experiment is trained for two epochs to avoid overfitting the training tasks."

§3 line 53 / §A.3 line 309: the base model is the closed `davinci` (GPT-3 175B) via the OpenAI API.

##### Plan entry

`plan.md §2 / Algorithm 8`, lines 381–433 (`finetune_self_instruct`). `§5 / src/self_instruct/finetune.py`.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Concatenate instruction + instance input as prompt; train to generate output (§2.3 line 49) | Alg-8 step 1 builds `{"prompt": <encoded I_t + X>, "completion": Y}` per instance (lines 407–416) → faithful | plan realizes the prompt-concat + completion-target mapping (lines 407–416) → match |
| Multiple templates: Task: yes/no, Input: yes/no, Output: yes/no, break-line count (§2.3 line 49) | Alg-8 step 1a template axes: `use_task_prefix`, `use_input_prefix`, `use_output_suffix`, `num_break_lines` (lines 410–413) — verbatim the four axes the paper names → faithful | plan encodes all four template axes the paper lists (lines 410–413) → match |
| prompt_loss_weight = 0 (§4.1 line 92, §A.3 line 309) → completion-only loss | Alg-8 `completion_only_loss = True` via `SFTConfig(completion_only_loss=True)`, documented as the `prompt_loss_weight=0` equivalent that masks prompt tokens (labels → `-100`) (lines 390, 418) → faithful; trl docs (context7 `/huggingface/trl`, "Train on Completion Only with SFTTrainer") confirm `completion_only_loss=True` is the trl-native mechanism for prompt-completion datasets and defaults to True for that format | plan maps `prompt_loss_weight=0` → `completion_only_loss=True` and the trl API is real and current (context7-verified) (lines 390, 418) → match |
| 2 epochs (§4.1 line 92, §A.3 line 309) | Alg-8 `num_train_epochs = 2` via `SFTConfig(num_train_epochs=2)` (lines 391, 418) → faithful | plan pins 2 epochs with the citation (lines 391, 418) → match |
| Default hyperparameters for the rest (§A.3 line 309); optimizer etc. "not currently available" | Alg-8 `[UNRESOLVED — search target: §A.3 line 309 … do NOT invent values — use the trl/transformers SFTConfig defaults]` (line 392) → paper-silent slot flagged with a concrete search target, not invented | plan leaves LR/optimizer/batch/scheduler at trl defaults and marks `[UNRESOLVED]` rather than inventing (line 392) → acknowledged (advisory #2) |
| Base model = closed `davinci` (§3 line 53, §A.3 line 309) — deviation required (davinci not open-weights; OpenAI finetune API deprecated) | Alg-8 `[NOTE — implementation-surface deviation, METHOD preserved]`: base necessarily changes to a configurable open-weights HF causal LM; METHOD preserved (multi-template, completion-only loss, 2 epochs); cites §3 line 53 / §A.3 line 309 (line 386) → faithful deviation, documented with `[NOTE]` | plan documents the base-model substitution with a `[NOTE]` and preserves the method (line 386) → match |
| trl API real and current: `SFTTrainer`, `SFTConfig(completion_only_loss=True)`, `num_train_epochs=2`, `processing_class=tokenizer` | Alg-8 step 4: `SFTTrainer(model=base_model, args=config, train_dataset=dataset, processing_class=tokenizer)` with the `[NOTE]` that current trl uses `processing_class` and the legacy `tokenizer=` was fully removed (line 419); §1 trl note documents `DataCollatorForCompletionOnlyLM` removal in 0.20.0 pointing to `completion_only_loss` (line 36) → context7 `/huggingface/trl` confirms `SFTTrainer(model, args, train_dataset)` signature, `completion_only_loss` default-True for prompt-completion datasets, and the `{"prompt","completion"}` standard format | plan's trl API usage is real and current (context7-verified); `processing_class` is the correct modern arg (lines 36, 419) → match |
| `openai` still used for Completions generation/querying (Alg-2/3/4/5) | §1 `openai` entry: "Generation / querying ONLY" via `client.completions.create`, with `[NOTE]` that legacy `openai.File`/`openai.FineTune` are NO LONGER used — finetuning moved to trl (lines 13–16) → faithful | plan keeps `openai` for Completions only and documents the finetune-surface removal (lines 13–16) → match |
| Seeds-in-finetuning — paper silent (§2.3 line 49 says "use it to finetune" on the "large-scale instruction data") | Alg-8 `[NOTE — seeds-in-finetuning convention]`: chosen convention seeds INCLUDED, Alg-8 receives `seed_tasks + machine_tasks`, consistent with §2.3 line 49's "large-scale instruction data" = full pool; Alg-1 returns machine_tasks only, union assembled at the Alg-8 boundary (line 387) → paper-silence documented with a faithful convention | plan documents the paper-silence and the chosen convention with citations (line 387) → match |
| Alg-1 ↔ Alg-8 corpus consistency: Alg-1 returns machine_tasks; Alg-8 receives seeds + machine_tasks | Alg-1 Output `machine_tasks` + step 3 "finetuning corpus = UNION seed_tasks + machine_tasks" (lines 106, 123); Alg-8 Input `seed_tasks + machine_tasks` (lines 397–398, 407); `SelfInstructPipeline.run` returns `(seed_tasks, machine_tasks)` so Alg-8 assembles the union (lines 123, 387, 513) → internally consistent | plan's Alg-1 return and Alg-8 receive are consistent; the union is assembled at the Alg-8 boundary and documented (lines 106, 123, 387, 397–398, 513) → match |
| Pseudocode integrity — multi-template encode, dataset build, trainer construct, train, save | Alg-8 steps 1–5 (lines 407–420) with the encode_prompt, `Dataset.from_list`, `SFTConfig`, `SFTTrainer`, `trainer.train()` → faithful | plan pseudocode is implementation-ready with the real trl API (lines 407–420) → match |
| Inference / prediction procedure — load checkpoint, encode prompt, deterministic decode, strip prompt | Alg-8 "Inference" 5 stages: `AutoModelForCausalLM.from_pretrained`, `encode_prompt`, greedy `model.generate(do_sample=False)` (§4.3 line 106 deterministic equivalent), `tokenizer.batch_decode(..., skip_special_tokens=True)` prompt-strip (lines 427–431) → faithful; context7 `/huggingface/transformers` confirms greedy is the default when `do_sample=False` | plan's inference trace covers every stage with the §4.3 citation and verified transformers API (lines 427–432) → match |
| Method hyperparameters — `base_model` (deviation documented), `completion_only_loss=True`, `num_train_epochs=2` resolved; rest `[UNRESOLVED]` | Alg-8 Method hyperparameters: `base_model` `[NOTE-deviation]`, `completion_only_loss=True`, `num_train_epochs=2`, rest `[UNRESOLVED — search target]` (lines 389–392) → faithful | the two paper-named knobs resolve; the base-model deviation is documented; the rest carry `[UNRESOLVED]` (lines 389–392) → match |
| Cross-refs resolve: §5 entry; symmetry; citation; appendix/main-body conflict resolved by `[NOTE]` | Alg-8 `File / function → §5 / finetune.py::finetune_self_instruct` (line 383); §5 file lists `Plan references — §1 / trl; §1 / transformers; §1 / datasets; §1 / torch; §2 / Alg-7; §2 / Alg-8` (line 529); Paper citation §2.3 lines 47–49 + §4.1 line 92 + §A.3 lines 307–309 + §3 line 53 + §4.3 line 106 (line 385); the base-model deviation resolved by `[NOTE]` (line 386) → symmetric | §5 file names Alg-8 and Alg-8 names the file; full citation present; deviation documented (lines 383, 385, 386, 529) → match |

**Status**: OK

---

#### §5 — Algorithm-implementing files

##### Paper evidence

The paper does not name files; the reference set is the union of §2 algorithms → `File / function` declarations. No additional paper material beyond the per-algorithm evidence above.

##### Plan entry

§5 lists 7 files across 4 build phases: `data.py` (Alg-7), `seed.py` (Alg-1/3/8 support), `instruction_generation.py` (Alg-2), `classification_identification.py` (Alg-3), `instance_generation.py` (Alg-4/5), `filtering.py` (Alg-6), `pipeline.py` (Alg-1), `finetune.py` (Alg-8).

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Alg-7 → a data-model file | `data.py` exists with `Task` + `Instance` alias (lines 443–450) → present | §5 entry exists and names `§2 / Alg-7` (line 450) → match |
| Alg-1 → a controller file | `pipeline.py` exists with `SelfInstructPipeline.run` (lines 509–516) → present | §5 entry exists and names `§2 / Alg-1` (line 516) → match |
| Alg-2 → an instruction-gen file | `instruction_generation.py` exists with `generate_instructions` + the Table 5 template + Table 4 row 1 params (lines 464–472) → present | §5 entry exists and names `§2 / Alg-2` (line 472) → match |
| Alg-3 → a classification-id file | `classification_identification.py` exists with `is_classification_task` + Table 6 template + Table 4 row 2 params (lines 474–482) → present | §5 entry exists and names `§2 / Alg-3` (line 482) → match |
| Alg-4/5 → an instance-gen file | `instance_generation.py` exists with both `generate_instances_input_first` and `generate_instances_output_first` + Table 7/8 templates + Table 4 row 3 params + parsers (lines 484–495) → present | §5 entry exists and names `§2 / Alg-4; §2 / Alg-5` (line 495) → match |
| Alg-6 → a filtering file | `filtering.py` exists with `filter_tasks` (incremental ROUGE-L), `make_rouge_scorer`, `ROUGE_L_THRESHOLD=0.7`, `EXCLUDED_KEYWORDS` (lines 499–507) → present | §5 entry exists and names `§2 / Alg-6` (line 507) → match |
| Alg-8 → a finetune file | `finetune.py` exists with `encode_prompt`, `build_finetune_dataset`, `finetune_self_instruct` (trl `SFTTrainer` + `SFTConfig(completion_only_loss=True, num_train_epochs=2)`), `predict` (greedy `.generate()`) (lines 520–529) → present | §5 entry exists and names `§2 / Alg-8` (line 529) → match |
| Per-file integrity: `Purpose`, `Public interface`, `Depends on`, `Consumed by`, `Plan references` filled; DAG holds (deps earlier in §5); signatures consistent with callers | Every §5 file has all five fields filled (lines 443–529); Phase order is data → seeds → generation → filtering/controller → finetune, so `Depends on` entries appear earlier (e.g. `pipeline.py` depends on `data/seed/instruction_generation/classification_identification/instance_generation/filtering`, all Phase 1–3); `Public interface` signatures match the `Consumed by` callers (e.g. `filter_tasks(candidate_tasks, task_pool, scorer)` matches Alg-1 step 2d's call) → faithful | all §5 files have the required fields, the DAG holds, and signatures are internally consistent (lines 443–529) → match |
| Aggregate resolution: every §2 algorithm's `File / function` resolves to a §5 entry; every §5 file's `Plan references` resolves to a §2 algorithm (symmetry) | Alg-1→pipeline.py↔Alg-1; Alg-2→instruction_generation.py↔Alg-2; Alg-3→classification_identification.py↔Alg-3; Alg-4/5→instance_generation.py↔Alg-4/5; Alg-6→filtering.py↔Alg-6; Alg-7→data.py↔Alg-7; Alg-8→finetune.py↔Alg-8 — all symmetric; `seed.py` is a support file referenced by Alg-1/3/8 (lines 460) and lists those in its Plan references → faithful | every §2↔§5 pointer pair is symmetric and resolves (lines 84–529) → match |

**Status**: OK

---

### Blocker summary

No `mismatch`, `missing-in-plan`, or `unverifiable` verdicts were recorded. Two `acknowledged` advisories (paper-silent slots flagged `[UNRESOLVED]` with concrete search targets — these do NOT trigger FAIL):

| # | Plan location | Paper § + lines | Gap type | Description |
|---|---|---|---|---|
| 1 | §2 / Alg-6 step 4a | §2.2 line 45 | acknowledged | Instruction length heuristic bounds ("too long or too short") are paper-silent on numeric values; `[UNRESOLVED — search target: yueqis/Self-Instruct reference repo]` |
| 2 | §2 / Alg-8 Method hyperparameters | §A.3 line 309 | acknowledged | Finetune hyperparameters beyond `prompt_loss_weight=0` + 2 epochs (LR / optimizer / batch / scheduler) are paper-silent ("not currently available"); `[UNRESOLVED — search target: trl/transformers SFTConfig defaults]` |

**Blockers**: 0 · **Advisories**: 2

VERDICT: PASS — plan covers every paper-stated algorithm / method component (§2.1 data structure, §2.2 four-step pipeline incl. Tables 5–8 prompts + Table 4 query hyperparameters, §2.2 ROUGE-L < 0.7 incremental intra-batch dedup, §2.3 finetuning) with paper-faithful detail; the Alg-6 incremental dedup semantics, the Alg-1↔Alg-8 corpus consistency, and the Alg-8 trl finetuning (multi-template, completion-only loss, 2 epochs, `openai` retained for Completions) are all present and correct; the two paper-silent slots are flagged `[UNRESOLVED]` with concrete search targets rather than invented.
