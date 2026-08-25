# Plan-verify audit — `2501.12851_ACEBench` — iter-2

Fresh, independent re-audit of `plan.md` against `paper.md` (main body + appendices). No prior-iteration file was opened. Iteration set by glob of `.verify/plan-verify-iter-*.md` filenames (found iter-0, iter-1) → iteration = 2.

## Plan-verify audit — algorithm & method-component fidelity

**Expected algorithm count** (re-enumerated from the full paper — main body + appendices; every algorithm box / formula block / numbered method step / named method component that DEFINES the ACEBench benchmark-and-evaluation-system method): 9
**§2 algorithm count in plan**: 9 (Alg-1 … Alg-9)

> **Scope note.** ACEBench is a benchmark / automated-evaluation-system paper. Its METHOD = the evaluation procedures / formulas + sandbox + agent loop + data-construction/verification procedures that DEFINE it. Evaluation metrics-as-method, sandbox, agent loop, and data construction ARE in scope. OUT OF SCOPE as method gaps: results-table numbers (Tables 2–8) as experimental outcomes, the scaling-law experiment (§4.3 Fig 7), the prompting-strategy experiment (§4.3 Table 6), and error-distribution RESULTS (Fig 6 / Tables 3/5 counts). Result-table cross-checks used to RESOLVE an open method formula (Acc_Agent composition; Acc_Normal/Special aggregation granularity) are valid evidence, not scope violations — independently re-verified below.

> **Independent arithmetic re-verification of the two table-derived method resolutions.**
> - **Finding 1 (`Acc_Agent = (EA_multi_turn + EA_multi_step)/2`, PA excluded)** — Table 4 EA columns (lines 152–154) vs Table 2 "Agent" (line 133): GPT-4-Turbo (50.0+85.0)/2 = 67.5 = T2 ✓; DeepSeek-V3 (31.5+37.5)/2 = 34.5 = T2 ✓; Claude-3-5-Sonnet (21.5+57.5)/2 = 39.5 = T2 ✓; DouBao-Pro-32k (20.0+30.0)/2 = 25.0 = T2 ✓; Qwen2.5-7B (15.0+12.5)/2 = 13.75 ≈ 13.8 = T2 ✓; Hammer2.1-7B (8.5+25.0)/2 = 16.75 ≈ 16.8 = T2 ✓. Including PA: GPT-4-Turbo (50+66+85+89.5)/4 = 72.625 ≠ 67.5. Resolution reproduces the table; PA is excluded.
> - **Finding 3 (Normal/Special category accuracy = MICRO count-weighted)** — GPT-4o Normal subcolumns (line 133: 93.4, 84.5, 77.0, 85.0, 83.0) macro-mean = 84.58 ≈ 84.6; reported Summary = 87.6. 87.6 ≠ 84.6 ⇒ NOT macro ⇒ count-weighted (MICRO, Atom-dominated) is the only reading consistent with the table. Resolution reproduces.

**Walk list (10 items)**: Alg-1 Normal Evaluation · Alg-2 Special Evaluation · Alg-3 Agent Process Accuracy (n/m) · Alg-4 Agent End-to-End Accuracy · Alg-5 Overall Accuracy (Appendix E verbatim) · Alg-6 Sandbox three components · Alg-7 Agent multi-agent interaction loop + Figure 29 user-simulator · Alg-8 Four Agent scenarios · Alg-9 Data construction & multi-stage verification · §5 Algorithm-implementing files.

---

### Walkthrough

#### Paper anchor — Alg-1 — Normal Evaluation (AST-based function-call grading + candidate answer pool, Accuracy 1/0)

##### Paper evidence

- §3.2.1 lines 99–101 (VERBATIM procedure): "we evaluate Normal Data by comparing the model's function call output with the ground truth using **AST parsing**. For cases with multiple valid answers, we employ a **candidate answer pool where matching any candidate constitutes correctness**. Evaluation uses Accuracy metric (**1=full match, 0=mismatch**)."
- Figure 5 left caption (line 150): "Normal evaluation: AST-based function and parameter verification."
- Normal subcategory structure §A.1 lines 288–300: Single-Turn, Multi-Turn, Similar APIs, Preference, Atom. §A.1 line 292: Single-Turn "is divided into **single-turn single function calls and single-turn parallel function calls**". §A.1 line 294: Multi-Turn splits "(switch) ... (adjust)".
- Table 2 (lines 131–133) "Normal Summary" column is the category-level Normal score feeding Overall; GPT-4o subcolumns 93.4/84.5/77.0/85.0/83.0 macro-mean 84.6 ≠ Summary 87.6 ⇒ the category score is count-weighted MICRO (Finding 3).
- Paper-silent slots: (a) exact param-comparison tolerance under "AST parsing" (string/numeric/key-order normalization) — not stated; (b) whether parallel-call correctness is order-insensitive — not explicitly stated beyond "single + parallel function calls" (line 292).

##### Plan entry

`plan.md §2 / Alg-1`, lines 53–90.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| AST-parsing comparison of model output vs ground truth (§3.2.1 line 100) | Alg-1 Step 1 parses via `ast.parse`→`ast.walk` ALL `Call` nodes, `json.loads` fallback (lines 72–75) | Plan implements AST parsing with the paper-named mechanism + a JSON fallback the paper does not forbid → match |
| Candidate answer pool, matching ANY candidate = correct (§3.2.1 line 101) | Alg-1 Step 3 iterates `cand in ground_truth`, first exact match → accuracy 1 (lines 81–82); `ground_truth: list[list[Call]]` models a pool of call-SETS (line 66) | Plan encodes the pool at call-SET granularity and matches any candidate exactly as the paper requires → match |
| Accuracy 1 = full match, 0 = mismatch (§3.2.1 line 101) | Output `accuracy: Literal[0,1]` (line 68); Steps assign 1/0 accordingly | Plan uses the paper's exact 1/0 mapping → match |
| Single-Turn = single + parallel calls (§A.1 line 292); Multi-Turn = switch/adjust ordered (§A.1 line 294) | Call-set equality: set-equality for parallel/single-turn, ordered-sequence for multi-turn (lines 76–80) | Plan distinguishes ordered (multi-turn) vs order-insensitive (parallel/single) equality per the paper's single+parallel and switch/adjust split → match |
| Category-level Normal score is MICRO (Finding 3, table-derived) | Step v "MICRO aggregation" `Acc_Normal = #correct/#instances`, count-weighted, with Table 2 cross-check (line 89); per-subcategory rates still reported | Plan states MICRO with the table cross-check cited; reproduces Table 2 (87.6≠84.6 macro) → match |
| Paper-silent: param-comparison tolerance; parallel order-sensitivity | Two `[UNRESOLVED — §3.2.1, App. D.1 Figs 23–24]` markers with concrete targets (lines 61–62); strictest faithful default chosen | Plan flags both silent slots with concrete search targets (Appendix D.1 figures) → acknowledged (advisory #1) |
| Error taxonomy (§4.2 lines 147–160) feeds grading diagnostic only | `error_category` OPTIONAL diagnostic emitted only when accuracy==0 (line 70, Steps 4 lines 83–87) | Plan confines the taxonomy to an optional mismatch diagnostic, not a standalone experiment → match |
| Pseudocode integrity | Inputs/outputs declared with types (lines 64–70); numbered steps with explicit control flow (72–87); boundary conditions annotated (line 88) | Integrity holds; AST-parsing logic is explicit, not paraphrased prose → match |
| Inference procedure | 5-stage end-to-end procedure (load→render prompt→query→grade→MICRO aggregate) each stage cites §3.2.1/Fig 5 (line 89) | All stages present and cited; prompt rendering correctly deferred to Appendix D.1 → match |
| Method hyperparameters | Accuracy mapping, candidate-pool semantics, equality semantics all resolved or `[UNRESOLVED]`-marked (lines 59–62) | Every symbol resolves or carries a concrete UNRESOLVED target → match |
| Cross-refs | `File/function → §5 src/eval/normal.py::evaluate_normal`; `Implemented in` normal.py + ast_utils.py (line 56) | Resolves to §5 `normal.py` (lines 397–402) whose `Plan references` lists `§2 / Alg-1` → match |

**Status**: OK

---

#### Paper anchor — Alg-2 — Special Evaluation (defect diagnosis: Incomplete / Error / Irrelevant, Accuracy 1/0)

##### Paper evidence

- §3.2.2 lines 103–105 (VERBATIM): "the evaluation of Special Data primarily assesses the model's capability in problem identification. Specifically, the model must: (1) **detect and alert missing parameters**, (2) **accurately locate erroneous parameters**, and (3) **recognize task-function mismatches**. For each case, **Accuracy is scored as 1 if correctly identified, otherwise 0**."
- Figure 5 middle caption (line 150): "Special evaluation: Imperfect instruction defect diagnosis."
- Special categories §A.1 lines 302–310: Incomplete (missing required params), Error (params/names failing format/constraint), Irrelevant (exceeds function capabilities).
- Construction/answer formats: Figure 9 (lines 356–384) Incomplete — `[Thought] Missing parameters: base|height`; Figure 11/12 (lines 397–418) Error — `[Thought] Error Parameter: football$156`, converted answer `There is incorrect value (football$156) for the (team_name)`; Figure 20 Irrelevant example.
- Special inference prompt: Appendix D.2 Figure 27 (line 585).
- Category-level Special score is the single Table 2 "Special" column; same MICRO (count-weighted) rule as Normal (Finding 3, applied by analogy — the paper gives a single Special column, consistent with count-weighting across Incomplete/Error/Irrelevant).
- Paper-silent: the exact string/JSON schema the model must emit to count as "correctly identified" (must it list every missing param? every erroneous value?).

##### Plan entry

`plan.md §2 / Alg-2`, lines 94–122.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Three defects: missing params / erroneous params / task-function mismatch (§3.2.2 line 105) | `reference.defect_type ∈ {incomplete, error, irrelevant}` matching the three defects (lines 101, 106) | Plan's three defect types map 1:1 to the paper's three → match |
| Accuracy 1 if correctly identified else 0 (§3.2.2 line 105) | Output `accuracy: Literal[0,1]`; Steps 2–3 assign per defect type (lines 108, 114–119) | Plan uses the paper's exact 1/0 identification rule → match |
| Construction/answer formats (Figs 9/11/12) imply the expected schema | Step 1 parses `Missing parameters: ...` (Incomplete), `(param, bad_value)` pairs (Error), mismatch recognition (Irrelevant), citing Fig 9 line 372 + Fig 11 lines 408–417 + Fig 20 (lines 111–114) | Plan derives the acceptance predicate from the paper's own construction/converted-answer formats with verbatim citations → match |
| Category-level Special score = MICRO count-weighted (Finding 3 by analogy) | Step v "MICRO aggregation" `Acc_Special = #correct/#instances`, count-weighted, per-subcategory rates still reported (line 121) | Plan states MICRO for Special consistently with the Normal cross-check and the single Table 2 Special column → match |
| Paper-silent: exact "correctly identified" acceptance schema | `[UNRESOLVED — §3.2.2, App. D.2 Fig 27, App. B.2 Figs 9 & 11]` with concrete figure targets (lines 102) | Plan flags the silent slot with concrete search targets (the rendering of Figure 27) → acknowledged (advisory #2) |
| Error taxonomy (§4.2 lines 156–162, Table 5) is diagnostic only | `error_kind` OPTIONAL diagnostic `error_detection`/`error_correction` emitted only when accuracy==0 (lines 109, 115–119) | Plan confines the Table-5 taxonomy to an optional diagnostic → match |
| Pseudocode integrity | Inputs/outputs typed (lines 104–109); numbered steps (111–119); boundary conditions (line 120) | Integrity holds → match |
| Inference procedure | 5-stage end-to-end (load→render Fig 27→query→grade→MICRO aggregate) each cited (line 121) | All stages present and cited → match |
| Method hyperparameters | Accuracy mapping + defect types resolved; acceptance predicate `[UNRESOLVED]`-marked (lines 100–102) | Every hyperparameter resolves or carries a concrete target → match |
| Cross-refs | `File/function → §5 src/eval/special.py::evaluate_special`; `Implemented in` special.py + ast_utils.py (line 97) | Resolves to §5 `special.py` (lines 404–409) whose `Plan references` lists `§2 / Alg-2` → match |

**Status**: OK

---

#### Paper anchor — Alg-3 — Agent Evaluation: Process Accuracy (n/m)

##### Paper evidence

- §3.2.3 line 113 (VERBATIM): "Process Accuracy is determined by the consistency between the actual function call process and the ideal process. It is expressed as `n/m`, where **m represents the ideal function call process**, and **n represents the degree of match between the actual and ideal processes**."
- Figure 5 right caption (line 150): "Agent evaluation: State transition analysis via user-model interaction."
- Table 4 (lines 152–154) reports PA per scenario (Multi-Turn PA, Multi-Step PA) as a standalone reported metric.
- Table 2 (line 133) "Agent" column = mean of the two EA columns only (Finding 1, verified above) ⇒ PA is reported but NOT an input to Overall Accuracy.
- Paper-silent: the exact n/m matching predicate (is m = number of ideal calls? is n = LCS count? are spurious extras penalized?).

##### Plan entry

`plan.md §2 / Alg-3`, lines 126–150.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| PA = n/m, m = ideal process, n = degree of match (§3.2.3 line 113) | Step 2 `m = len(ideal_process)`; Step 3 `n = len(LCS(actual, ideal))`; Step 4 `process_acc = n/m` (lines 144–146) | Plan encodes n/m with m = ideal-process length and n = an ordered match measure, a literal reading of the paper's definition → match |
| PA reported per scenario in Table 4 | Inference step iv averages within Multi-Turn/Multi-Step for the reported PA column (line 149) | Plan produces the reported per-scenario PA → match |
| PA is NOT an input to Overall (Finding 1, table-derived) | Header + hyperparameter explicitly "PA is a reported metric, NOT an input to Overall Accuracy" (lines 127, 133); does not feed `acc_agent_from_ea` | Plan excludes PA from Overall per the verified Table 2+4 cross-check → match |
| Paper-silent: exact n/m matching rule | `[UNRESOLVED — §3.2.3, Appendix B]` with concrete target; LCS interpretation flagged tentative (lines 134, 150) | Plan flags the silent matching predicate with a concrete search target (Appendix B / released sandbox) → acknowledged (advisory #3) |
| Agent error taxonomy (§4.2 line 164) is diagnostic only | `error_kind` OPTIONAL diagnostic mapping to function_call_error/rule_violation/information_mismanagement when process_acc<1 (lines 141, 147) | Plan confines the taxonomy to an optional diagnostic → match |
| Pseudocode integrity | Inputs/outputs typed (lines 136–141); numbered steps (142–147); boundary conditions incl. m==0 guard and spurious-extra caveat (line 148) | Integrity holds; the m==0 division guard is an explicit boundary condition → match |
| Inference procedure | 4-stage (dialogue logs actual_process → load ideal → grade → average for reported column) cited to §3.2.3 line 113 (line 149) | All stages present and cited → match |
| Method hyperparameters | n/m formula resolved; matching rule `[UNRESOLVED]`-marked (lines 132–134) | Resolves or carries concrete target → match |
| Cross-refs | `File/function → §5 src/eval/agent.py::process_accuracy` (line 128) | Resolves to §5 `agent.py` (lines 499–504) whose `Plan references` lists `§2 / Alg-3` → match |

**Status**: OK

---

#### Paper anchor — Alg-4 — Agent Evaluation: End-to-End Accuracy (instance-attribute exact match)

##### Paper evidence

- §3.2.3 lines 111–113 (VERBATIM): "End-to-End Accuracy is evaluated by comparing the **instance attributes of the corresponding class** with the target. If **all attributes match exactly**, the Accuracy is 1; otherwise, the Accuracy is 0."
- Figure 5 right caption (line 150).
- Table 4 (lines 152–154) reports EA per scenario (Multi-Turn EA, Multi-Step EA).
- Table 2 (line 133) "Agent" = mean of the two EA columns (Finding 1) ⇒ EA (both scenarios) is the SOLE input to `Acc_Agent`.
- Paper-silent: the complete enumerated target attribute set per scenario (examples only: "order status, account balance" §3.1.1 line 67; "core state variables" §A.1 lines 322–328).

##### Plan entry

`plan.md §2 / Alg-4`, lines 154–175.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Compare instance attributes of the corresponding class with the target; all match exactly → 1 else 0 (§3.2.3 lines 111–113) | Steps 1–3: `T = set(target.keys())`; require `final_instance.get(k)==target[k]` for all k; `end_to_end_acc = 1` iff all match else 0 (lines 169–171) | Plan implements the paper's exact all-attributes-match predicate → match |
| EA is the sole input to Acc_Agent (Finding 1, table-derived) | Header + hyperparameter "EA is the SOLE input to the Table 2 combined Agent column" (lines 156, 158); inference step iv "mean of these two EA figures feeds Acc_Agent" (line 174) | Plan routes EA (not PA) into Acc_Agent per the verified cross-check → match |
| EA reported per scenario in Table 4 | Inference step iv averages within Multi-Turn/Multi-Step for the reported EA columns (line 174) | Plan produces the reported per-scenario EA → match |
| Paper-silent: full target attribute set per scenario | `[UNRESOLVED — §3.2.3, Appendix A.1/B.1]` target = core_state_variables of each scenario class (lines 160–161) | Plan flags the silent attribute set with a concrete target (scenario classes in Alg-8, App. B.1 Fig 8) → acknowledged (advisory #4) |
| Pseudocode integrity | Inputs/outputs typed (lines 163–167); numbered steps (169–172); boundary conditions incl. empty-T and type-mismatch (line 173) | Integrity holds → match |
| Inference procedure | 4-stage end-to-end (run dialogue→read final state→grade→average for EA columns) cited (line 174) | All stages present and cited → match |
| Method hyperparameters | Match predicate resolved; target attribute set `[UNRESOLVED]`-marked (lines 159–161) | Resolves or carries concrete target → match |
| Cross-refs | `File/function → §5 src/eval/agent.py::end_to_end_accuracy` (line 156) | Resolves to §5 `agent.py` (lines 499–504) whose `Plan references` lists `§2 / Alg-4` → match |

**Status**: OK

---

#### Paper anchor — Alg-5 — Overall Accuracy (Appendix E verbatim square-root-weighted sum)

##### Paper evidence

- §3.2.4 lines 115–117: "The Overall Accuracy is computed as a **weighted sum** of the accuracies for the Normal, Special, and Agent data types, where the **weights are determined by the square roots of their respective sample sizes**. The details can be found in Appendix E."
- Appendix E lines 467–487 (VERBATIM formula block):
  - `All Acc = A · Acc_Normal + B · Acc_Special + C · Acc_Agent` (line 470)
  - `A = sqrt(n_Normal) / (sqrt(n_Normal) + sqrt(n_Special) + sqrt(n_Agent))` (lines 476, 475 denom)
  - `B = sqrt(n_Special) / (sqrt(n_Normal) + sqrt(n_Special) + sqrt(n_Agent))` (lines 480, 475 denom)
  - `C = sqrt(n_Agent) / (sqrt(n_Normal) + sqrt(n_Special) + sqrt(n_Agent))` (lines 484, 475 denom)
  - `n_Normal, n_Special, n_Agent` = sample sizes (line 487).
- The `Acc_Agent` term composition is left open by the prose (§3.2.3 lists EA + PA; §3.2.4 does not say which enters Overall); resolved by Table 2 + Table 4 cross-check (Finding 1): `Acc_Agent = (EA_multi_turn + EA_multi_step)/2`, PA excluded.

##### Plan entry

`plan.md §2 / Alg-5`, lines 179–212.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| `All Acc = A·Acc_Normal + B·Acc_Special + C·Acc_Agent` (App. E line 470) | Step 5 verbatim `All Acc = A · Acc_Normal + B · Acc_Special + C · Acc_Agent` (line 209) with header "formula copied VERBATIM from Appendix E lines 469–485" (line 195) | Plan copies the Appendix-E formula verbatim, not paraphrased → match |
| A/B/C = sqrt(n_X) / sum of sqrt(n_*) (App. E lines 475–485) | Steps 1–4 verbatim denom = sqrt(n_Normal)+sqrt(n_Special)+sqrt(n_Agent); A/B/C each sqrt(n_X)/denom (lines 205–208) | Plan copies the coefficient definitions verbatim → match |
| Weights = square roots of sample sizes (§3.2.4 line 117) | Hyperparameter "square roots of the respective sample sizes" citing §3.2.4 line 117 + App. E lines 473–485 (line 185) | Plan states the paper's weighting rule with citations → match |
| n_Normal/Special/Agent are dataset-computed sample sizes (App. E line 487) | "Values are dataset statistics, NOT method hyperparameters with fixed numeric defaults; computed at runtime" (line 186) | Plan correctly treats n_* as runtime dataset stats, not invented constants → match |
| Acc_Agent composition resolved by Finding 1 (table-derived) | `acc_agent_from_ea(EA_multi_turn, EA_multi_step) = (EA_multi_turn + EA_multi_step)/2`; PA excluded; 6-model reproducing arithmetic listed (lines 187–194); independently re-verified above | Plan states the resolved formula with the Table 2+Table 4 cross-check cited and reproducing arithmetic; reproduces the tables → match |
| Pseudocode integrity | Both sub-procedures typed (lines 196–210); Appendix-E math verbatim not paraphrased; boundary conditions incl. denom==0 guard (line 210) | Integrity holds; verbatim math preserved → match |
| Inference procedure | 5-stage (Acc_Normal MICRO→Acc_Special MICRO→Acc_Agent from EA mean→count n_*→apply App. E formula) cited (line 211) | All stages present, Acc_Agent correctly sourced from EA-only → match |
| Method hyperparameters | Weighting resolved; n_* runtime; Acc_Agent resolved (was `[UNRESOLVED]`, now `[RESOLVED; was …]`) (lines 185–187) | Resolved advisory counted as resolved, not live → match |
| Cross-refs | `File/function → §5 src/overall.py::overall_accuracy` + `::acc_agent_from_ea` (line 181) | Resolves to §5 `overall.py` (lines 411–416) whose `Plan references` lists `§2 / Alg-5` → match |

**Status**: OK

---

#### Paper anchor — Alg-6 — Sandbox Environment Construction (three core components)

##### Paper evidence

- §3.1.1 line 69 (VERBATIM): "We constructed an isolated sandbox environment with **three core components**: **standardized functional interfaces** with well-defined input/output specifications and preconditions, a **dynamic attribute management system** for real-time state transition monitoring, and an **execution-monitoring module** that logs invocation processes."
- §3.1.1 line 67: core state variables e.g. "order status, account balance".
- Appendix B.1 line 342 (VERBATIM): interaction rules "such as **verifying account, merchant information, and balance status in food delivery orders, and providing user guidance in exceptional cases**."
- Appendix B.1 Figure 8 (lines 336–344, 387–388): 4-step construction workflow (scenario abstraction → code abstraction → interaction rules → question design).
- Paper-silent: exact function signatures, exception types, precondition predicates per interface.

##### Plan entry

`plan.md §2 / Alg-6`, lines 216–245.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Three core components (§3.1.1 line 69) | Component (a) FunctionalInterface, (b) Instance + dynamic attribute management, (c) ExecutionMonitor (lines 222–225, 229–241) | Plan names all three components verbatim and maps each to a concrete construct → match |
| Standardized interfaces with I/O specs + preconditions | `FunctionalInterface(name, params_schema, preconditions, handler)` + `invoke` validates schema, checks preconditions, raises PreconditionError with guidance (lines 230–234) | Plan encodes I/O specs (params_schema) and preconditions per the paper → match |
| Dynamic attribute management for real-time state-transition monitoring | `Instance.apply_transition` records `(attr, old, new, timestamp)` in transition_log; `snapshot()` (lines 235–238) | Plan implements real-time transition logging → match |
| Execution-monitoring module logs invocation process | `ExecutionMonitor.log_call` + `process() -> list[Call]` (lines 239–241) | Plan implements invocation logging consumed by Alg-3 → match |
| Interaction rules: verify account/merchant/balance, user guidance on exceptions (App. B.1 line 342) | Precondition predicates per scenario + `PreconditionError` with guidance (lines 226, 233, 243) | Plan carries the paper's interaction-rule examples into precondition logic → match |
| Paper-silent: exact signatures/exceptions/preconditions per interface | `[UNRESOLVED — Appendix B.1 Figure 8, released sandbox code]` (line 227); minimal contract defined, Alg-8 fills named scenarios | Plan flags the silent detail with concrete targets → acknowledged (advisory #5) |
| Pseudocode integrity | Components (a)(b)(c) + Sandbox orchestrator typed; boundary conditions (line 243) | Integrity holds → match |
| Inference procedure | 4-stage (instantiate Instance→wrap interfaces as @function_tool→execute+mutate+log→snapshot/process) cited to §3.1.1 lines 64–72 (line 244) | All stages present and cited → match |
| Method hyperparameters | Three components resolved; per-interface detail `[UNRESOLVED]`-marked (lines 222–227) | Resolves or carries concrete target → match |
| Cross-refs | `File/function → §5 src/sandbox/base.py::Sandbox` (+ FunctionalInterface, Instance, ExecutionMonitor); `→ src/sandbox/registry.py::InterfaceRegistry` (line 218) | Resolves to §5 `base.py` (lines 420–425) + `registry.py` (lines 427–432), both `Plan references` list `§2 / Alg-6` → match |

**Status**: OK

---

#### Paper anchor — Alg-7 — Agent multi-agent interaction loop (tool-using assistant ↔ gpt-4o user-simulator) + Figure 29 verbatim

##### Paper evidence

- §3.2.3 lines 107–109 (VERBATIM): "we evaluate the agent's capabilities by assessing the model's proficiency in utilizing tools during human-agent interactions, employing **gpt-4o as a user simulator** for testing purposes."
- §A.1 line 314 (VERBATIM): "we employ the **GPT-4o language model to simulate user roles** and replicate real-world interaction processes."
- §A.1 lines 316–318 (VERBATIM): **Multi-step** = "The user participates in only a single interaction throughout the entire dialogue flow"; **Multi-turn** = "The user engages in multiple interactions across the entire dialogue cycle."
- Appendix D.3 Figure 29 (lines 590–592) — VERBATIM user-simulator prompt (table block): "As a user, your role is to interact with an agent. However, during the interaction, you need to follow these guidelines: 1 Break down your inquiries and only raise one question per exchange... 2 Provide all the necessary information for the current step... 3 When asked if you require further assistance, ensure that the main tasks in the instruction have been completed... 4 When the agent asks which message needs to be deleted, proceed with the deletion... You cannot offer proactive help... 5 Once all tasks are complete, generate a 'finish conversation' message as a standalone line to end the discussion. Question: question".
- Appendix D.3 Figure 28 (line 588): scenario-specific assistant inference prompt (image in paper.md).
- §3.1.1 lines 64–72: sandbox + interaction context.

##### Plan entry

`plan.md §2 / Alg-7`, lines 249–289.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| gpt-4o as user simulator (§3.2.3 line 109, §A.1 line 314) | `user_sim_model: str = "gpt-4o"` fixed; build_user_simulator_agent default "gpt-4o" (lines 255, 265, 277) | Plan fixes the user-simulator model to gpt-4o per the paper → match |
| Figure 29 user-simulator prompt VERBATIM | User-simulator system prompt block (lines 272–274) reproduces Figure 29 guidelines 1–5 + `Question: {question}` verbatim | Plan copies Figure 29 verbatim (guidelines 1–5 + Question placeholder), not paraphrased → match |
| `finish conversation` standalone line terminates (Fig 29 guideline 5) | Termination signal = literal `finish conversation` on a standalone line; loop breaks on detection (lines 256, 284) | Plan implements the paper's verbatim termination signal → match |
| Multi-step = single user interaction; Multi-turn = multiple (§A.1 lines 316–318) | `scenario_type: Literal["multi_step","multi_turn"]`; loop body runs once for Multi-step, re-engages for Multi-turn (lines 256, 279, 287) | Plan encodes the paper's scenario-type distinction → match |
| Assistant uses candidate functions (sandbox tools) | `assistant_agent` tools = `sandbox.tools_for_agent()`; user-simulator has NO tools (lines 259, 278) | Plan gives the assistant the sandbox tools and the user-simulator none, faithful to the roles → match |
| OpenAI Agents SDK agent-execution loop | Outer orchestration alternating `Runner.run(assistant)`/`Runner.run(user_sim)` with `to_input_list(mode="normalized")` resume; handoffs rejected with justified reasoning (lines 259, 280–285) | Plan maps the alternating dialogue to an explicit SDK orchestration with a justified design choice over handoffs → match |
| Figure 28 assistant prompt (image, not machine-readable) | `[UNRESOLVED — Appendix D.3 Figure 28]` transcribe at implementation time (lines 258, 267, 275) | Plan flags the image-only assistant prompt with a concrete target → acknowledged (advisory #6) |
| Pseudocode integrity | Inputs/outputs typed (lines 261–270); numbered loop steps (277–286); boundary conditions incl. max_turns fallback + Multi-step single-run (line 287) | Integrity holds → match |
| Inference procedure | 4-stage end-to-end (pick instance→build sandbox→run_agent_dialogue→grade) cited (line 288) | All stages present and cited → match |
| Method hyperparameters | user_sim_model resolved; termination signal resolved; scenario_type resolved; assistant prompt + max_turns `[UNRESOLVED]`-marked (lines 255–267) | Resolves or carries concrete target → match |
| Cross-refs | `File/function → §5 src/agent/loop.py::run_agent_dialogue` + `assistant.py::build_assistant_agent` + `user_sim.py::build_user_simulator_agent` (line 251) | Resolves to §5 `loop.py`/`assistant.py`/`user_sim.py` (lines 478–497), all `Plan references` list `§2 / Alg-7` → match |

**Status**: OK

---

#### Paper anchor — Alg-8 — Four Agent scenarios as concrete sandbox classes (Mobile / Food Delivery / Financial / Travel)

##### Paper evidence

- §A.1 lines 320–330 (VERBATIM scenario list): (1) **Mobile Application Simulation** — "communication services, integrated reminder and memo management systems, and alarm configuration capabilities... notification handling and scheduling precision" (line 322); (2) **Food Delivery Platform** — "merchant search, product browsing and ordering, order status tracking, and cancellation processing... from merchant selection to order completion" (line 324); (3) **Financial Services Scenario** — "deposit/withdrawal transactions, account balance inquiries, fund transfers... loan applications and repayment processes... detailed transaction records... basic financial statements" (line 326); (4) **Travel Booking Platform** — "flight/train ticket inquiry, booking, payment, rescheduling, and cancellation... fare checking, seat selection, and order management... from search to ticket issuance" (line 328).
- §3.1.1 line 67: core state variables e.g. order status, account balance.
- Appendix B.1 lines 336–344 + Figure 8: 4-step construction workflow.
- Paper-silent: complete enumerated state-variable set + full function-interface list + precondition predicates per scenario.

##### Plan entry

`plan.md §2 / Alg-8`, lines 293–315.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Four scenarios (§A.1 lines 320–330) | Four classes MobileScenario/FoodDeliveryScenario/FinancialScenario/TravelScenario (lines 295, 299) | Plan implements all four named scenarios → match |
| Mobile: communication/reminder/memo/alarm, notification+scheduling (§A.1 line 322) | MobileScenario functional modules `communication_services, reminder_management, memo_management, alarm_configuration`; state vars scheduling/notification (lines 304–305) | Plan transcribes the Mobile modules verbatim from §A.1 line 322 → match |
| Food Delivery: search/browse/order/track/cancel (§A.1 line 324) | FoodDeliveryScenario modules `merchant_search, product_browsing, ordering, order_status_tracking, cancellation_processing`; state vars order_status/account_balance (lines 306–307) | Plan transcribes the Food Delivery modules verbatim → match |
| Financial: deposit/withdraw/balance/transfer/loan/repayment/records/statements (§A.1 line 326) | FinancialScenario modules `deposit, withdrawal, balance_inquiry, fund_transfer, loan_application, loan_repayment, transaction_records, financial_statements` (lines 308–309) | Plan transcribes the Financial modules verbatim → match |
| Travel: inquiry/booking/payment/reschedule/cancel/fare/seat/order mgmt (§A.1 line 328) | TravelScenario modules `ticket_inquiry, booking, payment, rescheduling, cancellation, fare_checking, seat_selection, order_management` (lines 310–311) | Plan transcribes the Travel modules verbatim → match |
| Core state variables e.g. order status, account balance (§3.1.1 line 67) | Food Delivery state vars include order_status, account_balance; Financial includes account_balance (lines 300, 307, 309) | Plan captures the paper-named example state variables → match |
| Interaction-rule precondition (App. B.1 line 342) | Food Delivery precondition example verbatim "verifying account, merchant information, and balance status" (line 307) | Plan carries the verbatim precondition example → match |
| Paper-silent: full attribute schema/interface list/preconditions per scenario | `[UNRESOLVED — Appendix B.1 Figure 8, released sandbox code]` per scenario; only paper-NAMED items captured, rest flagged not invented (lines 301, 305, 307, 309, 311, 315) | Plan flags the silent detail per scenario with concrete targets → acknowledged (advisory #7) |
| Pseudocode integrity | Scenario base class + four per-scenario classes typed; per-interface contract from Alg-6 (lines 303, 312); boundary conditions (line 313) | Integrity holds → match |
| Inference procedure | 4-stage (select scenario→build_sandbox→run_agent_dialogue→grade) cited (line 314) | All stages present and cited → match |
| Method hyperparameters | Four scenarios + named modules resolved; full schemas `[UNRESOLVED]`-marked (lines 299–301) | Resolves or carries concrete target → match |
| Cross-refs | `File/function → §5` four scenario files + `scenarios/base.py::Scenario` (line 295) | Resolves to §5 four scenario modules (lines 441–467) + base (lines 434–439), all `Plan references` list `§2 / Alg-8` → match |

**Status**: OK

---

#### Paper anchor — Alg-9 — Data construction & multi-stage verification procedures

##### Paper evidence

- §3.1.1 lines 56–62 (Normal/Special construction): API synthesis via self-evolution hierarchical context tree (line 60); dialogue construction with **3 to 6 candidate APIs per instance** (line 62); template-based generation for simple cases; **multi-agent dialogue pipeline with three agents (user, assistant, tool)** for complex cases (line 62); graph-based sampling for similar APIs / multi-turn (line 62).
- §3.1.2 lines 74–82 (multi-stage verification): Automated Quality Inspection = rule-based 4-dimension module (line 77 VERBATIM: "clarity of API definitions, executability of function calls, accuracy of dialogues, and consistency of data samples") + model-based module "employing a **voting mechanism**" (line 77); Human Quality Inspection = three LLMs assist experts, two-step expert review, three rounds (line 82).
- Appendix B.2 Figure 9 (lines 356–384) VERBATIM Incomplete construction prompt; Figure 11/12 (lines 397–418) Error construction + converted-answer format; §B.2 lines 348–353 Irrelevant = "remove the correct API from the candidate APIs of the common data".
- Figure 29 user-simulator prompt (also captured in Alg-7).
- Paper-silent: hierarchical-tree algorithm (Liu et al. 2024b ToolACE); graph-based sampling algorithm (Wang et al. 2024d ToolFlow); number of judge LLMs / exact voting rule.

##### Plan entry

`plan.md §2 / Alg-9`, lines 319–380.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| 3 to 6 candidate APIs per instance (§3.1.1 line 62) | Hyperparameter "Candidate-API count per Normal/Special instance: 3 to 6" verbatim (line 325) | Plan states the paper's exact count range → match |
| Rule-based 4 dimensions VERBATIM (§3.1.2 line 77) | Rule-based check lists clarity_of_api_definitions / executability_of_function_calls / accuracy_of_dialogues / consistency_of_data_samples (lines 326, 371–375) | Plan names all four dimensions verbatim → match |
| Voting mechanism for LLM-based verification (§3.1.2 line 77) | `llm_based_check` N_judges with majority vote (lines 327, 376) | Plan implements the voting mechanism → match |
| Multi-agent pipeline = three agents user/assistant/tool (§3.1.1 line 62) | Multi-agent dialogue pipeline three agents user/assistant/tool (lines 328, 366–367) | Plan names the three agents verbatim → match |
| Incomplete construction prompt VERBATIM (Fig 9) | Incomplete-data prompt template reproduces Figure 9 lines 357–383 verbatim (lines 333–362) | Plan copies the Figure 9 prompt verbatim, not paraphrased → match |
| Error construction + converted-answer format (Fig 11/12) | Error-data prompt skeleton from Figure 11 lines 397–418; converted answer `There is incorrect value (football$156) for the (team_name)` (line 364) | Plan captures the Figure 11/12 format with the verbatim converted-answer → match |
| Irrelevant = remove correct API (§B.2 line 350) | `build_irrelevant` removes correct API from candidate pool, verbatim rule cited (line 365) | Plan implements the paper's verbatim Irrelevant rule → match |
| Human Quality Inspection (§3.1.2 line 82) | Documented as a manual procedure explicitly out-of-scope for code (line 379) | Plan correctly treats human inspection as a documented manual step, not an invented algorithm → match |
| Paper-silent: judge count / voting rule | `[UNRESOLVED — §3.1.2]` default odd ≥3 majority (line 327) | Plan flags the silent count/rule with a concrete target → acknowledged (advisory #8) |
| Paper-silent: hierarchical-tree + graph-sampling algorithms | Two `[UNRESOLVED — §3.1.1 line 60/62, cited repo ToolACE/ToolFlow]` markers; generators left pluggable (lines 329–330) | Plan flags the cited-repo algorithms with concrete targets → acknowledged (advisory #9) |
| Pseudocode integrity | Construction prompts (A), multi-agent pipeline (B), quality inspector (C) all typed; boundary conditions (line 378) | Integrity holds; verbatim prompt templates preserved → match |
| Inference procedure | 3-stage offline pipeline (generate→automated_quality_inspection→human documented) cited (line 379) | All stages present and cited → match |
| Method hyperparameters | Candidate count, 4 dimensions, voting, three agents resolved; judge count + cited-repo algorithms `[UNRESOLVED]`-marked (lines 325–330) | Resolves or carries concrete target → match |
| Cross-refs | `File/function → §5 src/data/construction.py::build_special_data` + `quality.py::automated_quality_inspection` + prompt templates (line 321) | Resolves to §5 `construction.py` (lines 515–520) + `quality.py` (lines 522–527), both `Plan references` list `§2 / Alg-9` → match |

**Status**: OK

---

#### §5 — Algorithm-implementing files

##### Paper evidence

The paper does not name files directly; it names the set of method components (Alg-1 … Alg-9) re-enumerated above. The reference set here is the union of `File / function` declarations in their plan §2 entries.

##### Plan entry

Every §5 file subsection implementing a §2 algorithm: `src/eval/ast_utils.py`, `src/eval/normal.py`, `src/eval/special.py`, `src/overall.py`, `src/sandbox/base.py`, `src/sandbox/registry.py`, `src/sandbox/scenarios/base.py`, `src/sandbox/scenarios/{mobile,food_delivery,financial,travel}.py`, `src/prompts/user_simulator.py`, `src/agent/user_sim.py`, `src/agent/assistant.py`, `src/agent/loop.py`, `src/eval/agent.py`, `src/prompts/construction.py`, `src/data/construction.py`, `src/data/quality.py`.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Alg-1 `File/function` normal.py::evaluate_normal | §5 `src/eval/normal.py` exists with `evaluate_normal` + `aggregate_normal` (lines 397–402) → match |
| Alg-2 `File/function` special.py::evaluate_special | §5 `src/eval/special.py` exists with `evaluate_special` + `aggregate_special` (lines 404–409) → match |
| Alg-3/Alg-4 `File/function` agent.py::process_accuracy / end_to_end_accuracy | §5 `src/eval/agent.py` exists with both + `evaluate_agent` (lines 499–504) → match |
| Alg-5 `File/function` overall.py::overall_accuracy + acc_agent_from_ea | §5 `src/overall.py` exists with both functions (lines 411–416) → match |
| Alg-6 `File/function` sandbox/base.py::Sandbox + registry.py::InterfaceRegistry | §5 `src/sandbox/base.py` + `registry.py` exist with the named classes (lines 420–432) → match |
| Alg-7 `File/function` agent/loop.py::run_agent_dialogue + assistant.py + user_sim.py | §5 `src/agent/loop.py` + `assistant.py` + `user_sim.py` exist (lines 478–497) → match |
| Alg-8 `File/function` four scenario files + scenarios/base.py::Scenario | §5 four scenario modules + base exist (lines 434–467) → match |
| Alg-9 `File/function` data/construction.py::build_special_data + quality.py::automated_quality_inspection + prompt templates | §5 `construction.py` + `quality.py` + `prompts/construction.py` + `prompts/user_simulator.py` exist (lines 471–527); `build_special_data` dispatcher resolves to the three per-category builders (line 517) → match |
| Per-file §5 fields filled (Purpose / Public interface / Depends on / Consumed by / Plan references) | Every §5 file subsection carries all five fields (lines 388–527) → match |
| `Plan references` includes a `§2 / Alg-X` pointer per file | Each §5 file's `Plan references` names its §2 algorithm(s) (e.g. ast_utils → Alg-1/2/9; normal → Alg-1; overall → Alg-5; base.py → Alg-6; loop → Alg-7; scenarios → Alg-8; construction → Alg-9) → match |
| `Implemented in` ↔ `Plan references` symmetry | For every §2 algorithm, its `Implemented in` files' `Plan references` list that algorithm back, and vice versa (e.g. Alg-7 lists loop/assistant/user_sim; each lists `§2 / Alg-7`) → match |
| DAG holds (Depends on entries appear earlier in §5) | Phase 1 (eval graders, no external deps) → Phase 2 (sandbox) → Phase 3 (agent loop depends on sandbox) → Phase 4 (data, depends on eval/ast_utils); within-phase deps point earlier (e.g. normal.py depends on ast_utils.py, both Phase 1) → match |
| Public-interface signature consistent with every `Consumed by` caller | `parse_function_calls` consumed by normal/special/quality matches the ast_utils signature; `evaluate_normal`/`evaluate_special`/`evaluate_agent` outputs consumed by `overall.py` match; `run_agent_dialogue` output consumed by `agent.py` matches; `Sandbox.tools_for_agent`/`instance.snapshot`/`monitor.process` consumed by loop/agent match → match |
| Aggregate resolution: every §2 `File/function` resolves to a §5 entry; every §5 `Plan references` resolves to a §2 algorithm | All 9 algorithms' `File/function` pointers resolve; all §5 files' `Plan references` resolve to existing §2 algorithms → match |

**Status**: OK

---

### Blocker summary

One row per non-`match` Comparison verdict above.

| # | Plan location | Paper § + lines | Gap type | Description |
|---|---|---|---|---|
| 1 | §2 / Alg-1 hyperparameters | §3.2.1; App. D.1 Figs 23–24 | acknowledged | `[UNRESOLVED — §3.2.1, Appendix D.1 Figures 23–24]` — paper does not state param-comparison tolerance or parallel-vs-ordered equality; strictest faithful default chosen, figure-rendered prompts the concrete search target. |
| 2 | §2 / Alg-2 hyperparameters | §3.2.2; App. D.2 Fig 27; App. B.2 Figs 9 & 11 | acknowledged | `[UNRESOLVED — §3.2.2, App. D.2 Fig 27, App. B.2 Figs 9 & 11]` — paper does not state the exact acceptance schema for "correctly identified"; inferred from construction/converted formats, Figure 27 rendering the concrete target. |
| 3 | §2 / Alg-3 hyperparameters | §3.2.3; Appendix B | acknowledged | `[UNRESOLVED — §3.2.3, Appendix B]` — paper does not define the n/m matching predicate; LCS interpretation flagged tentative, Appendix B / released sandbox the concrete target. |
| 4 | §2 / Alg-4 hyperparameters | §3.2.3; App. A.1/B.1 | acknowledged | `[UNRESOLVED — §3.2.3, Appendix A.1/B.1]` — paper does not enumerate the full target attribute set per scenario; taken from Alg-8 scenario classes, App. B.1 Figure 8 the concrete target. |
| 5 | §2 / Alg-6 hyperparameters | App. B.1 Fig 8; released sandbox | acknowledged | `[UNRESOLVED — Appendix B.1 Figure 8, released sandbox code]` — paper does not give exact function signatures / exception types / precondition predicates per interface. |
| 6 | §2 / Alg-7 hyperparameters | App. D.3 Fig 28 | acknowledged | `[UNRESOLVED — Appendix D.3 Figure 28]` — assistant-side system prompt is image-only in paper.md; to be transcribed at implementation time. |
| 7 | §2 / Alg-8 hyperparameters | App. B.1 Fig 8; released sandbox | acknowledged | `[UNRESOLVED — Appendix B.1 Figure 8, released sandbox code]` — full per-scenario attribute schema / interface list / preconditions not in paper text. |
| 8 | §2 / Alg-9 hyperparameters | §3.1.2 | acknowledged | `[UNRESOLVED — §3.1.2]` — paper does not state the number of judge LLMs or the exact voting rule; default odd ≥3 majority. |
| 9 | §2 / Alg-9 hyperparameters | §3.1.1 lines 60, 62 | acknowledged | `[UNRESOLVED — §3.1.1 line 60 (ToolACE repo), line 62 (ToolFlow repo)]` — hierarchical-context-tree and graph-based-sampling algorithms referenced, not specified; left pluggable. |

Gap types: `missing` · `incorrect` · `unverifiable` (all **blockers**) · `acknowledged` (**advisory**, does NOT trigger FAIL).

**Blockers**: 0 · **Advisories**: 9

---

VERDICT: PASS — plan covers every paper-stated algorithm / method component with paper-faithful detail (Normal/Special/Agent eval procedures, Appendix-E Overall-Accuracy formula verbatim, Acc_Agent=mean(EA) + Acc_Normal/Special MICRO both reproducing the result tables, sandbox three components, four Agent scenarios, multi-agent interaction loop with verbatim Figure 29 user-simulator prompt, data construction + multi-stage verification); 9 advisories are all concrete-target `[UNRESOLVED]` markers on genuinely paper-silent slots, none a blocker.
