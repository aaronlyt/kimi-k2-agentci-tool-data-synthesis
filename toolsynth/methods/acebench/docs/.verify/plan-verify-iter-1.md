# Plan-verify audit — `2501.12851_ACEBench` — algorithm & method-component fidelity

Fresh independent re-audit of `plan.md` against `paper.md` (main body + appendices). Iteration 1 (iteration 0 existed by filename only; never opened). All § + line refs are to `paper.md` unless stated otherwise. This is a **benchmark / automated-evaluation-system** paper: its METHOD = the evaluation procedures/formulas + the sandbox + the multi-agent interaction loop + the data-construction procedures. Experiment RESULTS (Tables 2–8, Fig 7 scaling law, Table 6 prompting, Fig 6 / Tables 3/5 error counts) are OUT OF SCOPE.

## Plan-verify audit — algorithm & method-component fidelity

**Expected algorithm count** (re-enumerated from the full paper — main body + appendices — every algorithm box, every formula block, every numbered method step / named method component): 9
**§2 algorithm count in plan**: 9 (Alg-1 … Alg-9)

**Walk list (9 items + §5 aggregate = 10 mini-sections)**:
1. Paper anchor — Normal Evaluation (AST grading + candidate answer pool)
2. Paper anchor — Special Evaluation (defect-diagnosis: Incomplete/Error/Irrelevant)
3. Paper anchor — Agent Evaluation: Process Accuracy (n/m)
4. Paper anchor — Agent Evaluation: End-to-End Accuracy (instance-attribute exact match)
5. Paper anchor — Overall Accuracy formula (square-root-weighted sum)
6. Paper anchor — Sandbox Environment Construction (three core components)
7. Paper anchor — Agent multi-agent interaction loop (assistant ↔ gpt-4o user-simulator; Figure 29 verbatim)
8. Paper anchor — Four Agent scenarios as concrete sandbox classes
9. Paper anchor — Data construction & multi-stage verification procedures
10. §5 — Algorithm-implementing files (aggregate)

---

### Walkthrough — one mini-section per paper algorithm anchor, then the §5 aggregate

#### Paper anchor — Algorithm 1 — Normal Evaluation (AST grading + candidate answer pool)

##### Paper evidence

- §3.2.1 lines 99–101 (VERBATIM): "As shown in the left part of Figure 5, we evaluate Normal Data by comparing the model's function call output with the ground truth using AST parsing. For cases with multiple valid answers, we employ a candidate answer pool where matching any candidate constitutes correctness. Evaluation uses Accuracy metric (1=full match, 0=mismatch)."
- Figure 5 caption (lines 149–150): left = "Normal evaluation: AST-based function and parameter verification."
- Inputs the paper names implicitly: the model's function-call output text; the ground-truth candidate answer pool.
- Outputs: Accuracy ∈ {1, 0}; 1 = full match against any candidate; 0 = mismatch.
- Method hyperparameters the paper states: (i) AST parsing as the comparison mechanism; (ii) candidate answer pool — matching ANY candidate = correct; (iii) Accuracy mapping 1 = full match, 0 = mismatch.
- Normal subcategories that feed aggregation (§A.1 lines 288–300): Single-Turn, Multi-Turn, Similar APIs, Preference, Atom (Atom split into number/enum/list/bool/object, line 300). These are the per-subcategory buckets the grader's output is aggregated into.
- Paper-silent slot: the paper does NOT state the param-value comparison tolerance (string normalization, numeric tolerance, key-order) beyond "AST parsing" / "full match".

##### Plan entry

`plan.md §2 / Alg-1 — Normal Evaluation`, lines 51–83.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Compare model's function-call output with ground truth using AST parsing (§3.2.1 line 100) | Alg-1 step 1 (lines 69–71): parse `model_output` via `ast.parse` → `Call` node → `name`/`arguments`; `json.loads` fallback — plan captures the AST-parsing mechanism verbatim → match |
| Candidate answer pool; matching ANY candidate = correct (§3.2.1 line 101) | Alg-1 inputs (line 63) declare `ground_truth: list[dict]` = "candidate answer pool"; step 2 (lines 73–75) iterates candidates and returns `accuracy=1` if ANY passes structural equality → match |
| Accuracy metric: 1 = full match, 0 = mismatch (§3.2.1 line 101) | Alg-1 outputs `accuracy: Literal[0,1]`; Method-hyperparameters (line 57) quotes "1=full match, 0=mismatch" verbatim → match |
| Aggregation per Normal subcategory (Single-Turn/Multi-Turn/Similar APIs/Preference/Atom, §A.1 lines 288–300) | Alg-1 inference procedure step (v) (line 82) aggregates per subcategory and into `Acc_Normal` for Alg-4; §5 `aggregate_normal` (line 377) returns per-subcategory + overall `Acc_Normal` → match |
| Paper-silent param-comparison tolerance | Alg-1 `[UNRESOLVED — search target: §3.2.1, Appendix D.1 Figures 23–24]` (line 59) with concrete target; implements strict structural equality as the literal reading → acknowledged (advisory #1) |
| Pseudocode integrity — every paper formula copied verbatim; inputs/outputs declared; numbered steps with explicit control flow; boundary conditions annotated | Alg-1 pseudocode (lines 60–81): Inputs/Outputs declared with shapes/types; numbered steps with explicit parse→iterate→classify flow; boundary conditions (empty model_output, empty ground_truth, int/float distinct) annotated. No paper formula to copy verbatim (the paper states the rule in prose, which the plan preserves as prose) → match |
| Inference/prediction procedure — present, ordered, covers every stage the algorithm needs (load instance · render prompt · query model · grade · aggregate); each stage cites the paper sentence | Alg-1 inference procedure (line 82): (i) load Normal instance; (ii) render prompt (App. D.1 Fig 23/24); (iii) query model; (iv) `evaluate_normal`; (v) aggregate; each stage cites §3.2.1 lines 99–101 + Figure 5 left → match |
| Method hyperparameters — every symbol named in §2 pseudocode resolves to a value or `[UNRESOLVED]` | Accuracy mapping 1/0 (line 57, paper-cited); candidate-pool semantics (line 58, paper-cited); param tolerance marked `[UNRESOLVED]` (line 59) — all symbols resolve → match |
| Cross-refs resolve: `File / function` named → §5 entry; `Implemented in` symmetry; Paper citation present | `File / function → §5 / src/eval/normal.py::evaluate_normal` (line 53); §5 `src/eval/normal.py` exists (lines 375–380) with `evaluate_normal` in its Public interface; `Implemented in` lists `src/eval/normal.py`, `src/eval/ast_utils.py` (line 54) — §5 `src/eval/ast_utils.py` exists (lines 368–373); §5 `src/eval/normal.py` `Plan references` names "§2 / Alg-1" (line 380); §5 `src/eval/ast_utils.py` `Plan references` names "§2 / Alg-1" (line 373). Paper citation present (line 55). No broken pointers → match |

**Status**: OK

---

#### Paper anchor — Algorithm 2 — Special Evaluation (defect-diagnosis: Incomplete/Error/Irrelevant)

##### Paper evidence

- §3.2.2 lines 103–105 (VERBATIM): "As illustrated in the middle section of Figure 5, the evaluation of Special Data primarily assesses the model's capability in problem identification. Specifically, the model must: (1) detect and alert missing parameters, (2) accurately locate erroneous parameters, and (3) recognize task-function mismatches. For each case, Accuracy is scored as 1 if correctly identified, otherwise 0."
- Figure 5 caption (lines 149–150): middle = "Special evaluation: Imperfect instruction defect diagnosis."
- Three defects (§3.2.2 line 105): (1) missing parameters → Incomplete; (2) erroneous parameters → Error; (3) task-function mismatch → Irrelevant.
- Special subcategories (§A.1 lines 302–310): Incomplete (missing "required" params), Error (params/names violating format/pattern/enum constraints), Irrelevant (instruction exceeds function capabilities).
- Construction-prompt formats (Appendix B.2) that imply the expected output schema:
  - Figure 9 (line 372): `[Thought] Missing parameters: base|height`.
  - Figure 11 (lines 408–417): `[Thought] Error Parameter: football$156`; converted answer `[answer] There is incorrect value (football$156) for the (team_name).`
- Accuracy: 1 if correctly identified, else 0 (§3.2.2 line 105).
- Paper-silent slots: the paper does NOT state the exact acceptance predicate (must it list every missing param? name every erroneous param-value pair?).

##### Plan entry

`plan.md §2 / Alg-2 — Special Evaluation`, lines 87–115.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Three defects model must identify: (1) missing params, (2) erroneous params, (3) task-function mismatch (§3.2.2 line 105) | Alg-2 Method-hyperparameters (line 94) lists the three defects verbatim with the Incomplete/Error/Irrelevant mapping; pseudocode step 1 (lines 104–107) parses each of the three declaration types → match |
| Accuracy 1 if correctly identified, else 0 (§3.2.2 line 105) | Alg-2 outputs `accuracy: Literal[0,1]` (line 101); Method-hyperparameters (line 93) quotes "1 if correctly identified, otherwise 0" verbatim; pseudocode steps 2–3 set accuracy per defect type → match |
| Defect output schema implied by Figure 9 (`Missing parameters: base|height`, line 372) and Figure 11 (`Error Parameter: football$156` → `There is incorrect value (football$156) for the (team_name)`, lines 408–417) | Alg-2 step 1 (lines 105–106) parses Incomplete as the set of missing-param names and Error as `(param, bad_value)` pairs, citing Figure 9 line 372 and Figure 11 lines 408–417 → match |
| Aggregation into `Acc_Special` | Alg-2 inference step (v) (line 114) aggregates into `Acc_Special`; §5 `aggregate_special` (line 384) returns per-category + `Acc_Special` → match |
| Paper-silent exact acceptance predicate | Alg-2 `[UNRESOLVED — search target: §3.2.2, Appendix D.2 Figure 27, Appendix B.2 Figures 9 & 11]` (line 95) with concrete target; implements set-equality / pair-equality as the literal reading → acknowledged (advisory #2) |
| Pseudocode integrity — formulas verbatim; inputs/outputs declared; numbered steps; boundary conditions | Alg-2 pseudocode (lines 96–113): Inputs (`model_output`, `reference` with `defect_type`/`expected`) and Outputs (`accuracy`, `error_kind`) declared; numbered steps parse→fail-fast→compare; boundary conditions (defect_type must be one of three, single-defect assumption) annotated → match |
| Inference/prediction procedure — covers load → render prompt → query → grade → aggregate | Alg-2 inference procedure (line 114): load Special instance, render App. D.2 Figure 27 prompt, query model, `evaluate_special`, aggregate; cites §3.2.2 lines 103–105 + Figure 5 middle + §A.1 lines 302–310 + App. B.2 → match |
| Method hyperparameters resolve | Accuracy mapping (line 93, paper-cited); three defects (line 94, paper-cited); acceptance predicate `[UNRESOLVED]` (line 95) → match |
| Cross-refs resolve: File/function → §5; Implemented in symmetry; Paper citation | `File / function → §5 / src/eval/special.py::evaluate_special` (line 89); §5 `src/eval/special.py` exists (lines 382–387) with `evaluate_special` in Public interface; `Implemented in` lists `src/eval/special.py`, `src/eval/ast_utils.py` (line 90); §5 `src/eval/special.py` `Plan references` names "§2 / Alg-2" (line 387); §5 `src/eval/ast_utils.py` `Plan references` names "§2 / Alg-2" (line 373). Paper citation present (line 91). No broken pointers → match |

**Status**: OK

---

#### Paper anchor — Algorithm 3 — Agent Evaluation: Process Accuracy (n/m)

##### Paper evidence

- §3.2.3 line 113 (VERBATIM): "Process Accuracy is determined by the consistency between the actual function call process and the ideal process. It is expressed as $\frac{n}{m}$, where m represents the ideal function call process, and n represents the degree of match between the actual and ideal processes."
- §3.2.3 lines 107–109 context: gpt-4o user simulator; evaluation of agent's tool-use proficiency during human-agent interaction.
- Figure 5 caption (lines 149–150): right = "Agent evaluation: State transition analysis via user-model interaction."
- Inputs implicitly: actual function-call process (logged); ideal function-call process (reference).
- Output: Process Accuracy = n/m, a ratio in [0,1].
- Paper-silent slot: the paper does NOT define the n/m matching rule (is m the count of ideal calls? is n a count of matched calls in order? is it LCS / edit-distance? are extra calls penalized?).

##### Plan entry

`plan.md §2 / Alg-3 — Agent Evaluation: Process Accuracy`, lines 119–142.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Process Accuracy = n/m; m = ideal function call process; n = degree of match between actual and ideal (§3.2.3 line 113) | Alg-3 Method-hyperparameters (line 125) quotes the n/m definition VERBATIM with m/n roles; pseudocode (lines 134–138) computes `m = len(ideal_process)`, `n = len(LCS(actual, ideal))`, `process_acc = n/m` → match |
| Inputs: actual process (logged), ideal process (reference) | Alg-3 inputs (lines 129–130): `actual_process: list[Call]` (logged by sandbox ExecutionMonitor), `ideal_process: list[Call]` → match |
| Output: ratio in [0,1] | Alg-3 output `process_acc: float` in [0,1] (line 132); clipped in step 4 (line 138) → match |
| Aggregation within Multi-Turn / Multi-Step (§A.1 lines 316–318) for PA column | Alg-3 inference step (iv) (line 141) averages across instances within Multi-Turn/Multi-Step for the PA column, citing §A.1 lines 316–318 → match |
| Paper-silent n/m matching predicate | Alg-3 `[UNRESOLVED — search target: §3.2.3, Appendix B]` (line 126) with concrete target; implements ordered LCS as a reasonable literal reading and marks it tentative → acknowledged (advisory #3) |
| Pseudocode integrity — formula n/m preserved as math, not paraphrased as prose | Alg-3 step 4 (line 138) writes `process_acc = n / m` as a math expression, not prose; m and n defined in terms of `len(...)` preserving the paper's n/m form; numbered steps with explicit call-equality + division-by-zero guard (step 2 line 136) → match |
| Inference/prediction procedure — covers dialogue-run → load ideal → grade → aggregate | Alg-3 inference procedure (line 141): dialogue (Alg-7) runs and logs actual_process; load ideal_process; `process_accuracy`; average; cites §3.2.3 line 113 → match |
| Method hyperparameters resolve | n/m formula (line 125, paper-cited); n/m matching predicate `[UNRESOLVED]` (line 126) → match |
| Cross-refs resolve: File/function → §5; Implemented in symmetry; Paper citation | `File / function → §5 / src/eval/agent.py::process_accuracy` (line 121); §5 `src/eval/agent.py` exists (lines 477–482) with `process_accuracy` in Public interface; `Implemented in` lists `src/eval/agent.py` (line 122); §5 `src/eval/agent.py` `Plan references` names "§2 / Alg-3; §2 / Alg-4" (line 482). Paper citation present (line 123). No broken pointers → match |

**Status**: OK

---

#### Paper anchor — Algorithm 4 — Agent Evaluation: End-to-End Accuracy (instance-attribute exact match)

##### Paper evidence

- §3.2.3 lines 111–113 (VERBATIM): "End-to-End Accuracy is evaluated by comparing the instance attributes of the corresponding class with the target. If all attributes match exactly, the Accuracy is 1; otherwise, the Accuracy is 0."
- Inputs implicitly: the instance attributes after the dialogue; the target attribute set.
- Output: Accuracy ∈ {1, 0}; 1 iff ALL attributes match exactly, else 0.
- Example state variables (§3.1.1 line 67): order status, account balance; §A.1 lines 322–328 name per-scenario functional scope.
- Paper-silent slot: the paper does NOT enumerate the full target attribute set per scenario.

##### Plan entry

`plan.md §2 / Alg-4 — Agent Evaluation: End-to-End Accuracy`, lines 146–167.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Compare instance attributes of the corresponding class with the target; ALL match exactly → 1, else 0 (§3.2.3 lines 111–113) | Alg-4 Method-hyperparameters (line 152) quotes the all-match-exactly → 1 else 0 rule verbatim; pseudocode steps 1–3 (lines 161–163) iterate target keys, require deep equality, set acc=1 iff all match → match |
| Inputs: final instance attributes; target attribute dict | Alg-4 inputs (lines 156–157): `final_instance: Instance` (snapshot after dialogue), `target: dict` (target attribute dict for every core state variable) → match |
| Output: 0/1 | Alg-4 output `end_to_end_acc: Literal[0,1]` (line 159) → match |
| Aggregation within Multi-Turn / Multi-Step for EA column (§A.1 lines 316–318) | Alg-4 inference step (iv) (line 166) averages within Multi-Turn/Multi-Step for the EA column, citing §A.1 lines 316–318 → match |
| Paper-silent full target attribute set per scenario | Alg-4 `[UNRESOLVED — search target: §3.2.3, Appendix A.1 / B.1]` (line 153) with concrete target; takes target set from the scenario class's `core_state_variables` (Alg-8) → acknowledged (advisory #4) |
| Pseudocode integrity — rule preserved verbatim, not paraphrased | Alg-4 step 3 (line 163) "end_to_end_acc = 1 iff ALL keys match exactly; else 0 (§3.2.3 line 113)"; numbered steps with type-sensitivity + division-free guards; boundary conditions (T empty → 1.0, type mismatch counts as non-match) annotated (line 165) → match |
| Inference/prediction procedure — dialogue → read final state → grade → aggregate | Alg-4 inference procedure (line 166): run dialogue to `finish conversation`, read sandbox instance final attribute state, `end_to_end_accuracy`, average; cites §3.2.3 lines 111–113 → match |
| Method hyperparameters resolve | all-match predicate (line 152, paper-cited); target attribute set `[UNRESOLVED]` (line 153) → match |
| Cross-refs resolve: File/function → §5; Implemented in symmetry; Paper citation | `File / function → §5 / src/eval/agent.py::end_to_end_accuracy` (line 148); §5 `src/eval/agent.py` exists with `end_to_end_accuracy` in Public interface (line 479); `Implemented in` lists `src/eval/agent.py` (line 149); §5 `src/eval/agent.py` `Plan references` names "§2 / Alg-3; §2 / Alg-4" (line 482) — symmetric. Paper citation present (line 150). No broken pointers → match |

**Status**: OK

---

#### Paper anchor — Algorithm 5 — Overall Accuracy formula (square-root-weighted sum, Appendix E VERBATIM)

##### Paper evidence

- §3.2.4 lines 115–117 (VERBATIM): "The Overall Accuracy is computed as a weighted sum of the accuracies for the Normal, Special, and Agent data types, where the weights are determined by the square roots of their respective sample sizes. The details can be found in Appendix E."
- Appendix E lines 467–487 (VERBATIM formula block):
  - Line 470: `All Acc = A · Acc_Normal + B · Acc_Special + C · Acc_Agent`
  - Lines 476: `A = sqrt(n_Normal) / (sqrt(n_Normal) + sqrt(n_Special) + sqrt(n_Agent))`
  - Lines 480: `B = sqrt(n_Special) / (sqrt(n_Normal) + sqrt(n_Special) + sqrt(n_Agent))`
  - Lines 484: `C = sqrt(n_Agent) / (sqrt(n_Normal) + sqrt(n_Special) + sqrt(n_Agent))`
  - Line 487: `n_Normal, n_Special, n_Agent` are the sample sizes; Accuracy = accuracy of each category.
- Inputs: three category accuracies + three sample sizes. Output: `All Acc`.
- Paper-silent slot: how PA + EA combine into a single `Acc_Agent` for the formula is NOT stated.

##### Plan entry

`plan.md §2 / Alg-5 — Overall Accuracy`, lines 171–190.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| `All Acc = A · Acc_Normal + B · Acc_Special + C · Acc_Agent` (App. E line 470) | Alg-5 step 5 (line 187): `All Acc = A · Acc_Normal + B · Acc_Special + C · Acc_Agent (line 470)` — copied VERBATIM, not paraphrased → match |
| `A = sqrt(n_Normal) / denom` (App. E line 476); `B = sqrt(n_Special) / denom` (line 480); `C = sqrt(n_Agent) / denom` (line 484); `denom = sqrt(n_Normal) + sqrt(n_Special) + sqrt(n_Agent)` | Alg-5 steps 1–4 (lines 183–186): `denom = sqrt(n_Normal) + sqrt(n_Special) + sqrt(n_Agent)`, `A = sqrt(n_Normal)/denom`, `B = sqrt(n_Special)/denom`, `C = sqrt(n_Agent)/denom` — coefficient formulas copied VERBATIM from lines 476/480/484, denom factor extracted but mathematically identical → match |
| Weights determined by square roots of sample sizes (§3.2.4 line 117) | Alg-5 Method-hyperparameters (line 177) quotes "square roots of their respective sample sizes" verbatim, cites App. E lines 473–485 → match |
| `n_Normal, n_Special, n_Agent` = sample sizes (App. E line 487) | Alg-5 inputs (line 180) declare the three `n_*: int`; Method-hyperparameters (line 178) states these are dataset statistics computed at runtime, not fixed defaults → match |
| Pseudocode integrity — every paper formula copied VERBATIM (no paraphrasing) | Alg-5 pseudocode block (lines 179–188) is headed "formula copied VERBATIM from Appendix E lines 469–485"; the `All Acc`, `A`, `B`, `C` expressions match the paper's LaTeX forms symbol-for-symbol; boundary condition `denom==0 → 0.0` is an explicit guard the paper omits (line 188). No paraphrased math → match |
| Inference/prediction procedure — compute three category accuracies → count n_* → apply formula | Alg-5 inference procedure (line 189): compute `Acc_Normal` (Alg-1), `Acc_Special` (Alg-2), `Acc_Agent` (Alg-3+Alg-4), count `n_*`, apply formula, follows App. E lines 467–487 verbatim → match |
| Paper-silent PA+EA combination into `Acc_Agent` | Alg-5 inference step (iii) `[UNRESOLVED — search target: §3.2.3 / §3.2.4]` (line 189) with concrete target; plan uses mean of PA and EA pending confirmation → acknowledged (advisory #5) |
| Method hyperparameters resolve | All symbols (`A`, `B`, `C`, the three `n_*`, the three `Acc_*`) resolve to paper-cited definitions; the PA+EA combination is `[UNRESOLVED]` → match |
| Cross-refs resolve: File/function → §5; Implemented in symmetry; Paper citation | `File / function → §5 / src/overall.py::overall_accuracy` (line 173); §5 `src/overall.py` exists (lines 389–394) with `overall_accuracy` in Public interface; `Implemented in` lists `src/overall.py` (line 174); §5 `src/overall.py` `Plan references` names "§2 / Alg-5" (line 394) — symmetric. Paper citation present (line 175). No broken pointers → match |

**Status**: OK

---

#### Paper anchor — Algorithm 6 — Sandbox Environment Construction (three core components)

##### Paper evidence

- §3.1.1 line 69 (VERBATIM): "We constructed an isolated sandbox environment with three core components: standardized functional interfaces with well-defined input/output specifications and preconditions, a dynamic attribute management system for real-time state transition monitoring, and an execution monitoring module that logs invocation processes."
- The three components (§3.1.1 line 69, VERBATIM):
  - (a) standardized functional interfaces — well-defined input/output specifications + preconditions.
  - (b) dynamic attribute management system — real-time state-transition monitoring.
  - (c) execution monitoring module — logs invocation processes.
- Appendix B.1 lines 336–344 (construction steps): modularize sub-scenarios → code abstraction (user authentication, cost calculation, payment processing, information recording; exception handling) → interaction rules (verifying account, merchant info, balance; user guidance in exceptional cases, line 342) → question design.
- Figure 8 (line 388): scenario sampling → code tailored to scenarios → dialogue rules + question design.
- Consumed by: Alg-3 Process Accuracy (reads the logged invocation process = component c output), Alg-4 End-to-End Accuracy (reads the final attribute state = component b output).
- Paper-silent slots: the paper does NOT give exact function signatures, exception types, or precondition predicates per interface.

##### Plan entry

`plan.md §2 / Alg-6 — Sandbox Environment Construction`, lines 194–223.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Three core components (a/b/c) verbatim (§3.1.1 line 69) | Alg-6 Method-hyperparameters (lines 200–203) lists the three components VERBATIM as (a) standardized functional interfaces, (b) dynamic attribute management system, (c) execution-monitoring module → match |
| (a) standardized functional interfaces — I/O specs + preconditions | Alg-6 Component (a) `FunctionalInterface` (lines 207–212): `name`, `params_schema`, `preconditions: Callable`, `handler`; `invoke` validates args against schema, checks preconditions (`PreconditionError`), runs handler → match |
| (b) dynamic attribute management system — real-time state-transition monitoring | Alg-6 Component (b) `Instance` (lines 213–216): `apply_transition(attr, value)` mutates attributes + records `(attr, old, new, timestamp)` in `transition_log`; `snapshot()` returns current attributes → match |
| (c) execution monitoring module — logs invocation processes | Alg-6 Component (c) `ExecutionMonitor` (lines 217–219): `log_call(name, arguments, result, error)` appends to `invocation_log`; `process()` returns ordered `actual_process` (consumed by Alg-3) → match |
| Interaction rules — verify account/merchant/balance; user guidance in exceptional cases (App. B.1 line 342) | Alg-6 Method-hyperparameters (line 204) quotes App. B.1 line 342 verbatim; preconditions raise `PreconditionError` with guidance (line 211, boundary line 221) → match |
| Consumed by Alg-3 (logged process) + Alg-4 (final attribute state) | Alg-6 inference step (iv) (line 222): `Instance.snapshot()` → Alg-4, `ExecutionMonitor.process()` → Alg-3 → match |
| Paper-silent exact signatures/exception types/precondition predicates | Alg-6 `[UNRESOLVED — search target: Appendix B.1 Figure 8, released sandbox code]` (line 205) with concrete target; defines minimal contract and defers concrete signatures to Alg-8 → acknowledged (advisory #6) |
| Pseudocode integrity — components named + behavior specified; numbered invoke steps; boundary conditions | Alg-6 pseudocode (lines 206–221): each component named with fields/methods; `invoke` has numbered validate→precondition→execute steps; boundary conditions (unknown function name → KeyError → failed call; precondition failure → no state mutation) annotated (line 221) → match |
| Inference/prediction procedure — covers instantiation → tool wrapping → execute/mutate/log → snapshot+process | Alg-6 inference procedure (line 222): instantiate scenario Instance with initial state, wrap interfaces as `@function_tool`, validate→precondition→execute→mutate→log per call, snapshot+process on end; cites §3.1.1 lines 64–72 → match |
| Method hyperparameters resolve | Three components (lines 200–203, paper-cited); interaction rules (line 204, paper-cited); signatures/predicates `[UNRESOLVED]` (line 205) → match |
| Cross-refs resolve: File/function → §5; Implemented in symmetry; Paper citation | `File / function → §5 / src/sandbox/base.py::Sandbox` + `→ §5 / src/sandbox/registry.py::InterfaceRegistry` (line 196); §5 `src/sandbox/base.py` exists (lines 398–403) with `Sandbox` class; §5 `src/sandbox/registry.py` exists (lines 405–410) with `InterfaceRegistry`; `Implemented in` lists `src/sandbox/base.py`, `src/sandbox/registry.py`, `src/sandbox/scenarios/base.py` (line 197); §5 `src/sandbox/base.py` `Plan references` names "§2 / Alg-6" (line 403); §5 `src/sandbox/registry.py` `Plan references` names "§2 / Alg-6" (line 410); §5 `src/sandbox/scenarios/base.py` `Plan references` names "§2 / Alg-6; §2 / Alg-8" (line 417) — symmetric. Paper citation present (line 198). No broken pointers → match |

**Status**: OK

---

#### Paper anchor — Algorithm 7 — Agent multi-agent interaction loop (assistant ↔ gpt-4o user-simulator; Figure 29 verbatim)

##### Paper evidence

- §3.2.3 lines 107–109 (VERBATIM): "we evaluate the agent's capabilities by assessing the model's proficiency in utilizing tools during human-agent interactions, employing gpt-4o as a user simulator for testing purposes."
- §A.1 lines 314–318 (VERBATIM): "we employ the GPT-4o language model to simulate user roles ... Multi-step Scenario: The user participates in only a single interaction throughout the entire dialogue flow. Multi-turn Scenario: The user engages in multiple interactions across the entire dialogue cycle."
- Appendix D.3 Figure 29 lines 590–592 (VERBATIM user-simulator prompt): "As a user, your role is to interact with an agent. However, during the interaction, you need to follow these guidelines:1 Break down your inquiries and only raise one question per exchange to simulate a real user's messages.2 Provide all the necessary information for the current step. For instance, when setting a reminder, you must give details such as the reminder's description, title, and time.3 When asked if you require further assistance, ensure that the main tasks in the instruction have been completed. If not, continue to present the next step to the agent.4 When the agent asks which message needs to be deleted, proceed with the deletion as specified in the instructions. You cannot offer proactive help to the agent; respond to the agent's questions according to the instructions, and do not invent any information that you do not know.5 Once all tasks are complete, generate a 'finish conversation' message as a standalone line to end the discussion.Question: question"
- Termination signal: literal standalone line `finish conversation` (Figure 29 guideline 5).
- Multi-step vs Multi-turn scenario type (§A.1 lines 316–318).
- Consumes: Alg-6 sandbox tools; produces: `final_instance` + `actual_process` for Alg-3/Alg-4.
- Paper-silent slots: Figure 28 (assistant scenario prompt) is image-only in paper.md; max_turns not stated.

##### Plan entry

`plan.md §2 / Alg-7 — Agent multi-agent interaction loop`, lines 227–267.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| gpt-4o as user simulator (§3.2.3 line 109; §A.1 line 314) | Alg-7 Method-hyperparameters (line 233): user-simulator model = gpt-4o, citing both lines; pseudocode input `user_sim_model: str = "gpt-4o"` (line 243), step 1 builds `user_sim_agent = Agent(model="gpt-4o", ...)` (line 255) → match |
| User-simulator prompt = Figure 29 VERBATIM (lines 590–592) | Alg-7 "User-simulator system prompt" block (lines 249–252) reproduces the Figure 29 text character-for-character (guidelines 1–5 + `Question: {question}`), verified against paper lines 590–592 → match |
| Termination = standalone line `finish conversation` (Figure 29 guideline 5) | Alg-7 Method-hyperparameters (line 234) quotes guideline 5; pseudocode step 4d (line 262) breaks when `user_result.final_output` contains the standalone line `finish conversation` → match |
| Multi-step = user single interaction; Multi-turn = user multiple interactions (§A.1 lines 316–318) | Alg-7 Method-hyperparameters (line 235) quotes both definitions verbatim with line cites; pseudocode step 3 (line 257) notes Multi-step = user participates once, Multi-turn = user re-engages each loop iteration → match |
| Figure 29 prompt is the verbatim user-simulator system prompt | Alg-7 step 1 (line 255): `instructions=<verbatim Figure 29 prompt with {question} substituted>`; §5 `src/prompts/user_simulator.py` (lines 449–454) holds `USER_SIMULATOR_PROMPT_TEMPLATE` "verbatim Figure 29" → match |
| Consumes Alg-6 sandbox tools; produces final_instance + actual_process | Alg-7 inputs `sandbox: Sandbox` (line 241); step 2 (line 256) builds assistant with `tools=sandbox.tools_for_agent()`; outputs `final_instance`, `actual_process` (lines 247–248); §5 `run_agent_dialogue` returns `{"final_instance", "actual_process"}` (line 472) → match |
| Paper-silent Figure 28 assistant prompt (image-only) + max_turns | Alg-7 `[UNRESOLVED — search target: Appendix D.3 Figure 28, Appendix B.1]` (line 236) for the assistant prompt and `[UNRESOLVED]` for `max_turns` (line 245) with concrete targets → acknowledged (advisory #7) |
| SDK design choice justified (outer alternation loop, not handoffs) | Alg-7 "Design choice" (line 237) justifies the outer-orchestration-loop mapping over handoffs because the two agents strictly alternate turns (no permanent control yield); cites §3.2.3 + §A.1 + App. D.3 → match |
| Pseudocode integrity — verbatim prompt embedded; numbered loop steps; boundary conditions | Alg-7 pseudocode (lines 238–265): Inputs/Outputs declared; the verbatim Figure 29 prompt embedded as a code block (not paraphrased); numbered build-seed-loop-return steps with explicit `Runner.run` alternation and `to_input_list` threading; boundary conditions (no `finish conversation` within max_turns → terminate and grade partial; Multi-step loop body runs once) annotated (line 265) → match |
| Inference/prediction procedure — pick instance → build sandbox → run dialogue → grade | Alg-7 inference procedure (line 266): pick Agent instance, build scenario Sandbox, `run_agent_dialogue` with `user_sim_model="gpt-4o"`, grade with Alg-3+Alg-4; cites §3.2.3 lines 107–114 + Figure 29 verbatim + Figure 28 → match |
| Method hyperparameters resolve | gpt-4o model (line 233, paper-cited); termination signal (line 234, paper-cited); scenario type (line 235, paper-cited); Figure 28 prompt + max_turns `[UNRESOLVED]` (lines 236, 245) → match |
| Cross-refs resolve: File/function → §5; Implemented in symmetry; Paper citation | `File / function → §5 / src/agent/loop.py::run_agent_dialogue` + `assistant.py::build_assistant_agent` + `user_sim.py::build_user_simulator_agent` (line 229); §5 `src/agent/loop.py` (lines 470–475), `src/agent/assistant.py` (lines 463–468), `src/agent/user_sim.py` (lines 456–461) all exist with the named functions; `Implemented in` lists `src/agent/loop.py`, `src/agent/assistant.py`, `src/agent/user_sim.py`, `src/prompts/user_simulator.py` (line 230); §5 `src/agent/loop.py` `Plan references` names "§1 / openai-agents; §2 / Alg-7" (line 475); §5 `src/agent/assistant.py` `Plan references` names "§1 / openai-agents; §2 / Alg-7" (line 468); §5 `src/agent/user_sim.py` `Plan references` names "§1 / openai-agents; §2 / Alg-7" (line 461); §5 `src/prompts/user_simulator.py` `Plan references` names "§2 / Alg-7; §2 / Alg-9" (line 454) — symmetric. Paper citation present (line 231). No broken pointers → match |

**Status**: OK

---

#### Paper anchor — Algorithm 8 — Four Agent scenarios as concrete sandbox classes (Mobile / Food Delivery / Financial / Travel)

##### Paper evidence

- §3.1.1 line 67 (VERBATIM example state variables): "order status, account balance".
- §A.1 lines 320–330 (VERBATIM scenario list):
  - (1) Mobile Application Simulation (lines 322): "communication services, integrated reminder and memo management systems, and alarm configuration capabilities ... core smartphone operations with particular attention to notification handling and scheduling precision."
  - (2) Food Delivery Platform (lines 324): "merchant search, product browsing and ordering, order status tracking, and cancellation processing ... from merchant selection to order completion."
  - (3) Financial Services Scenario (lines 326): "deposit/withdrawal transactions, account balance inquiries, fund transfers, and other routine banking operations ... loan applications and repayment processes ... detailed transaction records and ... basic financial statements."
  - (4) Travel Booking Platform (lines 328): "flight/train ticket inquiry, booking, payment, rescheduling, and cancellation ... fare checking, seat selection, and order management ... from search to ticket issuance."
- Appendix B.1 lines 336–344 + Figure 8 (4-step construction workflow).
- Consumed by: Alg-7 (build_sandbox), Alg-4 (target attribute set), Alg-6 (concrete interface signatures).
- Paper-silent slots: complete state-variable schemas, full interface lists, precondition predicates per scenario are NOT enumerated.

##### Plan entry

`plan.md §2 / Alg-8 — Agent scenarios as concrete sandbox classes`, lines 271–293.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Four scenarios (§A.1 lines 320–330) | Alg-8 Method-hyperparameters (line 277) lists the four scenarios; four scenario classes defined (lines 282–289) → match |
| (1) Mobile: communication services, reminder/memo management, alarm config; notification + scheduling precision (§A.1 line 322) | Alg-8 `MobileScenario` (line 282) quotes §A.1 line 322 verbatim; functional modules NAMED: `communication_services`, `reminder_management`, `memo_management`, `alarm_configuration` (line 283) → match |
| (2) Food Delivery: merchant search, product browsing, ordering, order-status tracking, cancellation (§A.1 line 324) | Alg-8 `FoodDeliveryScenario` (line 284) quotes §A.1 line 324 verbatim; modules NAMED: `merchant_search`, `product_browsing`, `ordering`, `order_status_tracking`, `cancellation_processing`; state vars `order_status`, `account_balance` (§3.1.1 line 67); precondition example quoted verbatim from App. B.1 line 342 (line 285) → match |
| (3) Financial: deposit/withdrawal, balance inquiry, fund transfer, loan application/repayment, transaction records, financial statements (§A.1 line 326) | Alg-8 `FinancialScenario` (line 286) quotes §A.1 line 326 verbatim; modules NAMED: `deposit`, `withdrawal`, `balance_inquiry`, `fund_transfer`, `loan_application`, `loan_repayment`, `transaction_records`, `financial_statements` (line 287) → match |
| (4) Travel: flight/train ticket inquiry, booking, payment, rescheduling, cancellation, fare checking, seat selection, order management (§A.1 line 328) | Alg-8 `TravelScenario` (line 288) quotes §A.1 line 328 verbatim; modules NAMED: `ticket_inquiry`, `booking`, `payment`, `rescheduling`, `cancellation`, `fare_checking`, `seat_selection`, `order_management` (line 289) → match |
| State variables named: order status, account balance (§3.1.1 line 67) | Alg-8 Method-hyperparameters (line 278) cites §3.1.1 line 67 verbatim; FoodDeliveryScenario/FinancialScenario carry `order_status`/`account_balance` (lines 285, 287) → match |
| Paper-silent complete schemas/interface lists/precondition predicates per scenario | Alg-8 `[UNRESOLVED — search target: Appendix B.1 Figure 8, released sandbox code]` (line 279) with concrete target; captures every NAMED variable/module and marks the rest `[UNRESOLVED]` rather than inventing → acknowledged (advisory #8) |
| Pseudocode integrity — per-scenario verbatim descriptions + named modules; base class contract; boundary conditions | Alg-8 pseudocode (lines 280–291): `Scenario` base class with `core_state_variables`/`initial_state`/`interfaces`/`build_instance`/`build_sandbox`; each scenario quotes the paper verbatim and lists NAMED modules; per-interface contract references Alg-6 component (a); boundary conditions (each scenario defines `initial_state` + `target`; `PreconditionError` with guidance) annotated (line 291) → match |
| Inference/prediction procedure — select scenario → build sandbox → run dialogue → grade | Alg-8 inference procedure (line 292): select scenario class, `build_sandbox()`, hand to `run_agent_dialogue` (Alg-7), grade (Alg-3/Alg-4); cites §A.1 lines 320–328 + App. B.1 lines 336–344 → match |
| Method hyperparameters resolve | Four scenarios (line 277, paper-cited); example state variables (line 278, paper-cited); complete schemas `[UNRESOLVED]` (line 279) → match |
| Cross-refs resolve: File/function → §5; Implemented in symmetry; Paper citation | `File / function → §5 / src/sandbox/scenarios/{mobile,food_delivery,financial,travel}.py::*Scenario` + `base.py::Scenario` (line 273); §5 `src/sandbox/scenarios/base.py` (lines 412–417), `mobile.py` (lines 419–424), `food_delivery.py` (lines 426–431), `financial.py` (lines 433–438), `travel.py` (lines 440–445) all exist with the named classes; `Implemented in` lists all five files (line 274); each §5 scenario file's `Plan references` names "§2 / Alg-8" (lines 424, 431, 438, 445); §5 `src/sandbox/scenarios/base.py` `Plan references` names "§2 / Alg-6; §2 / Alg-8" (line 417) — symmetric. Paper citation present (line 275). No broken pointers → match |

**Status**: OK

---

#### Paper anchor — Algorithm 9 — Data construction & multi-stage verification procedures

##### Paper evidence

- §3.1.1 lines 58–62 (Normal/Special construction, VERBATIM key points):
  - Line 60: "We employ a self-evolution approach by building a hierarchical API context tree to ensure the generated APIs cover a wide range of domains and functionalities (Liu et al., 2024b)."
  - Line 62: "three to six candidate APIs are selected for each evaluation instance"; "graph-based sampling (Wang et al., 2024d)"; "a multi-agent dialogue pipeline ... where three agents (user, assistant, and tool) to simulate real-world interactions."
- §3.1.2 lines 74–82 (Multi-Stage Data Verification, VERBATIM):
  - Line 77: "a rule-based quality inspection module, which evaluates four dimensions: clarity of API definitions, executability of function calls, accuracy of dialogues, and consistency of data samples"; "a model-based quality verification module, which uses LLMs to detect semantic errors, employing a voting mechanism to ensure consistency in evaluation."
  - Line 82: Human Quality inspection — three LLMs assist experts, two-step expert review (two experts assess + third consolidates), three rounds of optimization.
- Appendix B.2 Figures 9 & 11 (lines 356–384, 397–418): VERBATIM Incomplete + Error construction prompts.
- §B.2 line 350 (VERBATIM Irrelevant rule): "The construction method for Irrelevant data is similar to that of Normal data, where we simply remove the correct API from the candidate APIs of the common data."
- Figure 9 line 372 (VERBATIM): `[Thought] Missing parameters: base|height`; Figure 11 lines 408–417 (VERBATIM): `[Thought] Error Parameter: football$156` → `[answer] There is incorrect value (football$156) for the (team_name).`
- Paper-silent slots: judge count + exact voting rule; self-evolution tree algorithm (cited Liu et al. 2024b); graph-based sampling algorithm (cited Wang et al. 2024d); exact multi-agent turn protocol.

##### Plan entry

`plan.md §2 / Alg-9 — Data construction & multi-stage verification procedures`, lines 297–358.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Candidate-API count = 3 to 6 per instance (§3.1.1 line 62) | Alg-9 Method-hyperparameters (line 303): candidate-API count = 3 to 6, citing §3.1.1 line 62 verbatim → match |
| Rule-based 4 dimensions: clarity of API definitions, executability of function calls, accuracy of dialogues, consistency of data samples (§3.1.2 line 77) | Alg-9 Method-hyperparameters (line 304) lists all four dimensions VERBATIM; pseudocode (C) `rule_based_check` (lines 350–353) implements each dimension → match |
| LLM-based verification with voting mechanism (§3.1.2 line 77) | Alg-9 pseudocode (C) (line 354): `N_judge` LLM calls + `majority_vote`; §5 `llm_based_check` (line 502) returns votes + majority verdict → match |
| Multi-agent dialogue pipeline = three agents user/assistant/tool (§3.1.1 line 62) | Alg-9 Method-hyperparameters (line 306) quotes "three agents (user, assistant, and tool)" verbatim; pseudocode (B) (line 345) names the three agents → match |
| Figure 9 Incomplete construction prompt VERBATIM (lines 357–383) | Alg-9 (A) Incomplete-data construction prompt block (lines 312–340) reproduces Figure 9 character-for-character (requirements 1–2, `calculate_triangle_area` example, dialogue example, `{tool_definition}` placeholder), verified against paper lines 357–383 → match |
| Figure 11 Error construction prompt skeleton + converted answer (lines 397–418) | Alg-9 (A) Error-data construction prompt (line 342) captures the candidate function `pattern` constraint, the `[Thought] Error Parameter: football$156`, and the converted `[answer] There is incorrect value (football$156) for the (team_name).`, citing Figure 11 lines 397–418; `[NOTE: Figure 11's full prompt head is image-truncated]` flagged → match |
| Irrelevant = remove correct API from common data (§B.2 line 350) | Alg-9 (A) Irrelevant-data construction (line 343) quotes §B.2 line 350 verbatim; `build_irrelevant` returns a copy with correct API removed → match |
| Reference answer = missing data (§B.2 line 354) | Alg-9 (A) (line 341) cites §B.2 line 354 "extract the corresponding data and reference answers (the missing data)" → match |
| Human Quality Inspection — three LLMs, two-step expert review, three rounds (§3.1.2 line 82) | Alg-9 inference procedure (iii) (line 357) documents Human Quality Inspection as a manual procedure (out of code scope), citing §3.1.2 line 82 — correctly NOT implemented as an algorithm → match |
| Paper-silent judge count + voting rule | Alg-9 `[UNRESOLVED — search target: §3.1.2]` (line 305) with concrete target; default odd N_judges=3 + majority vote → acknowledged (advisory #9) |
| Paper-silent self-evolution tree algorithm (cited Liu et al. 2024b ToolACE) | Alg-9 `[UNRESOLVED — search target: §3.1.1 line 60, cited repo Liu et al. 2024b (ToolACE)]` (line 307) with concrete target; leaves generator pluggable → acknowledged (advisory #10) |
| Paper-silent graph-based sampling algorithm (cited Wang et al. 2024d ToolFlow) | Alg-9 `[UNRESOLVED — search target: §3.1.1 line 62, cited repo Wang et al. 2024d (ToolFlow)]` (line 308) with concrete target; leaves sampler pluggable → acknowledged (advisory #11) |
| Paper-silent multi-agent turn protocol | Alg-9 (B) `[UNRESOLVED — search target: §3.1.1 line 62]` (line 346) with concrete target; implements minimal round-robin, leaves protocol pluggable → acknowledged (advisory #12) |
| Pseudocode integrity — verbatim construction prompts embedded; numbered rule-check steps; boundary conditions | Alg-9 pseudocode (lines 309–356): the Figure 9 prompt is embedded VERBATIM in a code block (not paraphrased); rule-based check has 4 numbered dimensions; boundary conditions (rule-check failures short-circuit, tied LLM votes → reject, prefer odd N_judge) annotated (line 356) → match |
| Inference/prediction procedure — offline pipeline: generate → inspect → (human out of scope) | Alg-9 inference procedure (line 357): offline pipeline, generate via template/multi-agent pipelines, `automated_quality_inspection` filters, Human Quality Inspection documented but not implemented; cites §3.1.1 lines 56–62 + §3.1.2 lines 74–82 → match |
| Method hyperparameters resolve | Candidate-API count (line 303, paper-cited); 4 rule dimensions (line 304, paper-cited); three-agents (line 306, paper-cited); voting rule + tree algorithm + graph sampler + turn protocol all `[UNRESOLVED]` with concrete targets (lines 305, 307, 308, 346) → match |
| Cross-refs resolve: File/function → §5; Implemented in symmetry; Paper citation | `File / function → §5 / src/data/construction.py::build_special_data` + `src/data/quality.py::automated_quality_inspection` + `src/prompts/construction.py` + `src/prompts/user_simulator.py` (line 299); §5 `src/data/construction.py` (lines 493–498), `src/data/quality.py` (lines 500–505), `src/prompts/construction.py` (lines 486–491), `src/prompts/user_simulator.py` (lines 449–454) all exist; the dispatcher `build_special_data` is declared in §5 Public interface (line 495) and resolves to the three concrete builders. `Implemented in` lists all four files (line 300); §5 `src/data/construction.py` `Plan references` names "§1 / openai; §2 / Alg-9" (line 498); §5 `src/data/quality.py` `Plan references` names "§1 / openai; §1 / Python ast; §2 / Alg-9" (line 505); §5 `src/prompts/construction.py` `Plan references` names "§2 / Alg-9" (line 491); §5 `src/prompts/user_simulator.py` `Plan references` names "§2 / Alg-7; §2 / Alg-9" (line 454) — symmetric. Paper citation present (line 301). No broken pointers → match |

**Status**: OK

---

#### §5 — Algorithm-implementing files

##### Paper evidence

The paper does not name files directly; the reference set is the union of algorithms → `File / function` declarations recorded in their plan §2 entries (Alg-1 … Alg-9). No additional paper material needed beyond the per-algorithm Paper evidence.

##### Plan entry

Every §5 file subsection that implements a §2 algorithm (plan.md lines 362–505): `src/eval/ast_utils.py`, `src/eval/normal.py`, `src/eval/special.py`, `src/overall.py`, `src/sandbox/base.py`, `src/sandbox/registry.py`, `src/sandbox/scenarios/base.py`, `src/sandbox/scenarios/{mobile,food_delivery,financial,travel}.py`, `src/prompts/user_simulator.py`, `src/agent/{user_sim,assistant,loop}.py`, `src/eval/agent.py`, `src/prompts/construction.py`, `src/data/construction.py`, `src/data/quality.py`.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| §5 entry for `src/eval/normal.py` (Alg-1 File/function) | Exists (lines 375–380): Purpose, Public interface (`evaluate_normal`, `aggregate_normal`), Depends on (`ast_utils`), Consumed by (`src/overall.py`), Plan references "§2 / Alg-1" → match |
| §5 entry for `src/eval/special.py` (Alg-2) | Exists (lines 382–387): `evaluate_special`, `aggregate_special`; Plan references "§2 / Alg-2" → match |
| §5 entry for `src/eval/agent.py` (Alg-3 + Alg-4) | Exists (lines 477–482): `process_accuracy`, `end_to_end_accuracy`, `evaluate_agent`; Plan references "§2 / Alg-3; §2 / Alg-4" → match |
| §5 entry for `src/overall.py` (Alg-5) | Exists (lines 389–394): `overall_accuracy`, `acc_agent_from_pa_ea`; Plan references "§2 / Alg-5" → match |
| §5 entry for `src/sandbox/base.py` (Alg-6) | Exists (lines 398–403): `FunctionalInterface`, `Instance`, `ExecutionMonitor`, `Sandbox`, `PreconditionError`; Plan references "§2 / Alg-6" → match |
| §5 entry for `src/sandbox/registry.py` (Alg-6) | Exists (lines 405–410): `InterfaceRegistry`; Plan references "§2 / Alg-6" → match |
| §5 entry for `src/sandbox/scenarios/base.py` (Alg-6 + Alg-8) | Exists (lines 412–417): `Scenario`; Plan references "§2 / Alg-6; §2 / Alg-8" → match |
| §5 entries for the four scenario modules (Alg-8) | All four exist (lines 419–445): `MobileScenario`, `FoodDeliveryScenario`, `FinancialScenario`, `TravelScenario`; each Plan references "§2 / Alg-8" → match |
| §5 entry for `src/agent/loop.py` (Alg-7) | Exists (lines 470–475): `run_agent_dialogue`; Plan references "§1 / openai-agents; §2 / Alg-7" → match |
| §5 entry for `src/agent/assistant.py` (Alg-7) | Exists (lines 463–468): `build_assistant_agent`; Plan references "§1 / openai-agents; §2 / Alg-7" → match |
| §5 entry for `src/agent/user_sim.py` (Alg-7) | Exists (lines 456–461): `build_user_simulator_agent`; Plan references "§1 / openai-agents; §2 / Alg-7" → match |
| §5 entry for `src/prompts/user_simulator.py` (Alg-7 + Alg-9) | Exists (lines 449–454): `USER_SIMULATOR_PROMPT_TEMPLATE`, `render_user_simulator_prompt`; Plan references "§2 / Alg-7; §2 / Alg-9" → match |
| §5 entry for `src/eval/ast_utils.py` (Alg-1 + Alg-2 + Alg-9) | Exists (lines 368–373): `parse_function_call`, `normalize_args`; Plan references "§2 / Alg-1; §2 / Alg-2; §2 / Alg-9" → match |
| §5 entry for `src/prompts/construction.py` (Alg-9) | Exists (lines 486–491): `INCOMPLETE_DATA_PROMPT_TEMPLATE`, `ERROR_DATA_PROMPT_TEMPLATE`, renderers; Plan references "§2 / Alg-9" → match |
| §5 entry for `src/data/construction.py` (Alg-9) | Exists (lines 493–498): `build_incomplete_instance`, `build_error_instance`, `build_irrelevant_instance`, `multi_agent_dialogue`, `build_special_data`; Plan references "§1 / openai; §2 / Alg-9" → match |
| §5 entry for `src/data/quality.py` (Alg-9) | Exists (lines 500–505): `rule_based_check`, `llm_based_check`, `automated_quality_inspection`; Plan references "§1 / openai; §1 / Python ast; §2 / Alg-9" → match |
| Per-file integrity — required §5 fields filled (Purpose, Public interface, Depends on, Consumed by, Plan references); Plan references names the algorithm; Depends on appears earlier (DAG); Public interface consistent with callers | Every §5 file subsection has all five fields. DAG holds: `src/eval/ast_utils.py` (depends on: none) is first; graders (`normal`, `special`) depend on `ast_utils`; `overall` depends on `math.sqrt`; `sandbox/base` depends on `openai-agents`; `sandbox/registry` depends on `sandbox/base`; `sandbox/scenarios/base` depends on `sandbox/base` + `registry`; scenario modules depend on `scenarios/base` + `sandbox/base`; `agent/*` depend on `openai-agents` + `sandbox/base` + prompts; `eval/agent` depends on `agent/loop` (type only) + `sandbox/base` (type only); `data/*` depend on `openai` + prompts + `ast_utils`. Each `Plan references` names the implementing algorithm. Public-interface signatures match the §2 pseudocode signatures (e.g. `evaluate_normal(model_output: str, ground_truth: list[dict])` matches Alg-1 inputs; `overall_accuracy(acc_normal, acc_special, acc_agent, n_normal, n_special, n_agent)` matches Alg-5 inputs; `process_accuracy(actual_process, ideal_process)` matches Alg-3 inputs; `run_agent_dialogue(question, sandbox, assistant_model, user_sim_model="gpt-4o", scenario_type, scenario_prompt, max_turns=None)` matches Alg-7 inputs) → match |
| Aggregate resolution — every §2 algorithm's `File / function` resolves to a §5 entry; every algorithm named inside another algorithm's pseudocode exists in §2; every §5 file's `§2 / Alg-X` pointer resolves to an existing §2 algorithm (symmetry) | All 9 algorithms' `File / function` pointers resolve to §5 entries (verified above). Cross-algorithm references all resolve: Alg-3/Alg-4 reference Alg-7 (dialogue) + Alg-6 (sandbox); Alg-5 references Alg-1/Alg-2/Alg-3/Alg-4; Alg-7 references Alg-6 + Alg-8; Alg-8 references Alg-6; Alg-9 references Alg-1 parser. Every §5 `Plan references` `§2 / Alg-X` pointer (Alg-1 through Alg-9) resolves to an existing §2 algorithm, and every algorithm's `Implemented in` list is reciprocated by the §5 file's `Plan references` (verified per-algorithm above). No symmetry breaks → match |

**Status**: OK

---

### Blocker summary

One row per non-`match` Comparison verdict above. All non-`match` verdicts are `acknowledged` advisories (paper-silent slots with concrete `[UNRESOLVED — search target]` markers) — no blockers.

| # | Plan location | Paper § + lines | Gap type | Description |
|---|---|---|---|---|
| 1 | §2 / Alg-1 / Method hyperparameters | §3.2.1, App. D.1 Figs 23–24 | acknowledged | `[UNRESOLVED — search target: §3.2.1, Appendix D.1 Figures 23–24]` — param-comparison tolerance not stated; strict structural equality is the literal reading |
| 2 | §2 / Alg-2 / Method hyperparameters | §3.2.2, App. D.2 Fig 27, App. B.2 Figs 9 & 11 | acknowledged | `[UNRESOLVED]` — exact Special acceptance predicate not stated; set/pair equality inferred from Figures 9–12 |
| 3 | §2 / Alg-3 / Method hyperparameters | §3.2.3, App. B | acknowledged | `[UNRESOLVED]` — n/m matching predicate not defined; LCS interpretation marked tentative |
| 4 | §2 / Alg-4 / Method hyperparameters | §3.2.3, App. A.1 / B.1 | acknowledged | `[UNRESOLVED]` — full target attribute set per scenario not enumerated; taken from scenario `core_state_variables` |
| 5 | §2 / Alg-5 / Inference procedure | §3.2.3 / §3.2.4 | acknowledged | `[UNRESOLVED]` — PA+EA combination into `Acc_Agent` not stated; mean used pending confirmation |
| 6 | §2 / Alg-6 / Method hyperparameters | App. B.1 Fig 8, released sandbox | acknowledged | `[UNRESOLVED]` — exact interface signatures / exception types / precondition predicates not given; minimal contract defined |
| 7 | §2 / Alg-7 / Method hyperparameters | App. D.3 Fig 28, App. B.1 | acknowledged | `[UNRESOLVED]` — Figure 28 assistant prompt is image-only; `max_turns` not stated |
| 8 | §2 / Alg-8 / Method hyperparameters | App. B.1 Fig 8, released sandbox | acknowledged | `[UNRESOLVED]` — complete per-scenario state-variable schemas / interface lists / precondition predicates not enumerated; only NAMED items captured |
| 9 | §2 / Alg-9 / Method hyperparameters | §3.1.2 | acknowledged | `[UNRESOLVED]` — judge count + exact voting rule not stated; default odd N_judges=3 + majority vote |
| 10 | §2 / Alg-9 / Method hyperparameters | §3.1.1 line 60 (Liu et al. 2024b ToolACE) | acknowledged | `[UNRESOLVED]` — hierarchical API context tree algorithm referenced, not specified; generator pluggable |
| 11 | §2 / Alg-9 / Method hyperparameters | §3.1.1 line 62 (Wang et al. 2024d ToolFlow) | acknowledged | `[UNRESOLVED]` — graph-based sampling algorithm referenced, not specified; sampler pluggable |
| 12 | §2 / Alg-9 / (B) | §3.1.1 line 62 | acknowledged | `[UNRESOLVED]` — multi-agent turn protocol not specified; minimal round-robin, protocol pluggable |

Gap types: `missing` · `incorrect` · `unverifiable` (all **blockers**) · `acknowledged` (**advisory**, does NOT trigger FAIL).

**Blockers**: 0 · **Advisories**: 12

---

VERDICT: PASS — plan covers every paper-stated algorithm / method component (Normal/Special/Agent evaluation procedures, Overall-Accuracy formula copied verbatim from Appendix E, the three-component sandbox, the four scenarios, the gpt-4o multi-agent loop with Figure 29 verbatim, and the data-construction/verification procedures) with paper-faithful detail; every paper-silent slot carries a concrete `[UNRESOLVED — search target]` marker (advisory, not blocker); no paraphrased math, no unresolved method hyperparameters, no broken cross-refs or symmetry breaks
