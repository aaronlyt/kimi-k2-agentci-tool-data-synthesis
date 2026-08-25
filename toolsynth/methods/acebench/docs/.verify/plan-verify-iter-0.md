# Plan Verify Log — `2501.12851_ACEBench` — Iteration 0

## Plan-verify audit — algorithm & method-component fidelity

**Expected algorithm count** (re-enumerated from the full paper — main body + appendices; every named method component / procedure / formula block that DEFINES the ACEBench benchmark and its automated evaluation system): 9
**§2 algorithm count in plan**: 9

> **Scope note.** This is a benchmark / automated-evaluation-system paper. Its METHOD = the evaluation procedures, formulas, sandbox, agent loop, and data-construction/verification procedures that DEFINE ACEBench. Experiment results (Tables 2–8 numbers), the scaling-law experiment (§4.3 Fig 7), the prompting-strategy experiment (§4.3 Table 6), and error-distribution RESULTS (Fig 6 / Tables 3/5) are OUT OF SCOPE and not audited as method gaps. The error TAXONOMY is in scope only where it concretely feeds a §2 grading procedure.

**Walk list (9 items + §5 aggregate)**: Alg-1 Normal AST Evaluation (§3.2.1) · Alg-2 Special Defect-Diagnosis Evaluation (§3.2.2 + App. B) · Alg-3 Agent Process Accuracy n/m (§3.2.3) · Alg-4 Agent End-to-End Accuracy (§3.2.3) · Alg-5 Overall Accuracy formula (§3.2.4 + Appendix E, verbatim) · Alg-6 Sandbox Environment three components (§3.1.1) · Alg-7 Agent multi-agent interaction loop + verbatim Figure 29 user-simulator prompt (§3.1.1/§3.2.3/§A.1/App. D) · Alg-8 Four Agent scenarios (§A.1) · Alg-9 Data construction & multi-stage verification (§3.1.1/§3.1.2/App. B) · §5 — Algorithm-implementing files.

---

### Walkthrough — one mini-section per paper algorithm anchor, then the §5 aggregate

#### Paper anchor — Alg-1 — Normal AST Evaluation (§3.2.1)

##### Paper evidence

§3.2.1 (lines 99–101): "we evaluate Normal Data by comparing the model's function call output with the ground truth using AST parsing. For cases with multiple valid answers, we employ a candidate answer pool where matching any candidate constitutes correctness. Evaluation uses Accuracy metric (1=full match, 0=mismatch)."

Figure 5 left (lines 149–150): "Normal evaluation: AST-based function and parameter verification."

Normal subcategories (§A.1 lines 288–300): Single-Turn (single function call / parallel function call), Multi-Turn (switch / adjust), Similar APIs, Preference (supplementary user profile data), Atom (five param types: number, enum, list, bool, object).

The paper states ONLY: (a) AST parsing as the comparison mechanism, (b) a candidate answer pool where matching ANY candidate = correct, (c) Accuracy ∈ {1, 0}. It does NOT state the exact param-comparison tolerance (string normalization, numeric tolerance, key-order, type sensitivity) beyond "AST parsing" + "full match". The Normal error taxonomy (§4.2 lines 147–160: wrong function name, wrong param type, wrong param value, wrong output format) is a result-analysis taxonomy, not part of the grading rule itself.

##### Plan entry

`plan.md §2 / Alg-1`, lines 51–83.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| AST parsing of model output vs ground truth (§3.2.1 line 100) | Alg-1 step 1 (lines 69–72): `ast.parse` → walk for `Call` node → extract `(name, arguments)`; `SyntaxError` fallback to `json.loads`; both failure → parsed None → accuracy 0 | Plan implements AST parsing as the paper states, with a reasonable JSON fallback for parse robustness, and the failure path correctly yields accuracy 0 → match |
| Candidate answer pool; matching ANY candidate = correct (§3.2.1 line 101) | Alg-1 step 2 (lines 73–75): iterate `ground_truth` (the pool), structural equality on `(name, args_dict)`, ANY match → accuracy 1 | Plan's "ANY candidate → 1" exactly matches the paper's "matching any candidate constitutes correctness" → match |
| Accuracy metric 1=full match, 0=mismatch (§3.2.1 line 101) | Alg-1 Outputs (line 65): `accuracy: Literal[0, 1]`; hyperparameter (line 57) cites the 1/0 mapping verbatim | Plan's 1/0 mapping matches the paper verbatim → match |
| Paper is silent on param-comparison tolerance (string/numeric/key-order/type) | Alg-1 hyperparameter (lines 59) `[UNRESOLVED — search target: §3.2.1, Appendix D.1 Figures 23–24]` with a concrete target; plan implements strict structural equality as the literal reading of "full match" | Paper-silent slot is marked `[UNRESOLVED]` with a concrete figure-target and a documented default; per `[UNRESOLVED]` handling this is acknowledged, not a blocker → acknowledged (advisory #1) |
| Pseudocode integrity — inputs/outputs/numbered steps/boundary conditions | Alg-1 declares Inputs (model_output, ground_truth pool with shape), Outputs (accuracy, parsed, error_category), 3 numbered steps, Boundary conditions (empty output, empty pool, int/float distinct) | All integrity fields present and internally consistent → match |
| Inference procedure coverage (load instance → render prompt → query model → grade → aggregate) | Alg-1 Inference procedure (line 82): (i) load instance, (ii) render Normal prompt (App. D.1 Fig 23/24), (iii) query model, (iv) `evaluate_normal`, (v) aggregate per subcategory into `Acc_Normal`; each stage cites the paper | All stages the procedure needs are present and ordered, each citing the paper § or appendix → match |
| Method hyperparameters resolve | Alg-1 hyperparameters (lines 56–59): Accuracy mapping cited; candidate-pool semantics cited; tolerance marked `[UNRESOLVED]` with target | Every symbol/rule resolves to a paper citation or an `[UNRESOLVED]` marker → match |
| Cross-refs resolve: `File / function` → §5 entry; `Implemented in` symmetry; paper citation present | Alg-1 `File / function` = `src/eval/normal.py::evaluate_normal` (line 53); `Implemented in` = `src/eval/normal.py`, `src/eval/ast_utils.py` (line 54); both have §5 entries whose `Plan references` name §2/Alg-1 (§5 lines 380, 373); paper citation lines 55 present | Pointer resolves, symmetry holds, citation present → match |

**Status**: OK

---

#### Paper anchor — Alg-2 — Special Defect-Diagnosis Evaluation (§3.2.2 + App. B)

##### Paper evidence

§3.2.2 (lines 103–105): "the evaluation of Special Data primarily assesses the model's capability in problem identification. Specifically, the model must: (1) detect and alert missing parameters, (2) accurately locate erroneous parameters, and (3) recognize task-function mismatches. For each case, Accuracy is scored as 1 if correctly identified, otherwise 0."

Figure 5 middle (lines 149–150): "Special evaluation: Imperfect instruction defect diagnosis."

Special categories (§A.1 lines 302–310): Incomplete (missing required parameters), Error (parameters/names not meeting format/constraints, e.g. pattern match or predefined list), Irrelevant (instruction exceeds function capabilities).

Construction formats (Appendix B.2): Incomplete construction prompt Figure 9 (lines 356–384) shows the reference format `[Thought] Missing parameters: base|height`; Error Figure 11 (lines 397–418) shows `[Thought] Error Parameter: football$156` and converted answer `There is incorrect value (football$156) for the (team_name)`; Irrelevant (lines 348–353) = "simply remove the correct API from the candidate APIs of the common data". Special inference prompt = Appendix D.2 Figure 27 (line 585). Worked examples = Appendix C.2 Figures 18–20.

The paper does NOT state the exact string/JSON schema the model must emit to count as "correctly identified" (must it list every missing param? name every erroneous param-value pair?). The Special error taxonomy (§4.2 lines 156–162: "Error Detection" vs "Error Correction") is a result-analysis distinction, not part of the grading rule.

##### Plan entry

`plan.md §2 / Alg-2`, lines 87–115.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Three defects: missing params / erroneous params / task-function mismatch (§3.2.2 line 105) | Alg-2 hyperparameter (line 94) lists the three defects verbatim with their category mapping (Incomplete/Error/Irrelevant); pseudocode steps 1–3 handle each | Plan's three-defect structure matches the paper exactly → match |
| Accuracy = 1 if correctly identified, else 0 (§3.2.2 line 105) | Alg-2 Outputs (line 101): `accuracy: Literal[0, 1]`; hyperparameter (line 93) cites the rule verbatim | Plan's 1/0 rule matches the paper verbatim → match |
| Construction/answer formats in App. B.2 Figures 9/11/12 imply the expected output schema | Alg-2 step 1 (lines 104–107) parses the defect declaration using the Figure 9 format (`Missing parameters: base|height`) and Figure 11 format (`Error Parameter: football$156` → `(team_name, football$156)`), cited to line numbers | Plan grounds its parse schema in the verbatim appendix formats rather than inventing → match |
| Paper is silent on the exact acceptance predicate (set equality? partial credit?) | Alg-2 hyperparameter (lines 95) `[UNRESOLVED — search target: §3.2.2, Appendix D.2 Figure 27, Appendix B.2 Figures 9 & 11]` with concrete targets; plan implements set/pair equality as the literal reading of "correctly identified", pending the rendered Figure 27 prompt | Paper-silent slot is marked `[UNRESOLVED]` with concrete figure-targets and a documented default → acknowledged (advisory #2) |
| Pseudocode integrity | Alg-2 declares Inputs (model_output, reference dict with defect_type + expected), Outputs (accuracy, error_kind), 3 numbered steps per defect type, Boundary conditions (single defect assumed per Figures 9–12) | All integrity fields present → match |
| Inference procedure coverage | Alg-2 Inference (line 114): load instance → render Special prompt (Fig 27) → query model → `evaluate_special` → aggregate into `Acc_Special`; each stage cites paper | All stages present and ordered with citations → match |
| Method hyperparameters resolve | Alg-2 hyperparameters (lines 92–95): 1/0 rule cited; three defects cited; acceptance predicate `[UNRESOLVED]` with target | Every rule resolves to a citation or `[UNRESOLVED]` marker → match |
| Cross-refs resolve | Alg-2 `File / function` = `src/eval/special.py::evaluate_special` (line 89); `Implemented in` = `src/eval/special.py`, `src/eval/ast_utils.py` (line 90); both have §5 entries (§5 lines 384, 373) whose `Plan references` name §2/Alg-2; paper citation lines 91 present | Pointer resolves, symmetry holds, citation present → match |

**Status**: OK

---

#### Paper anchor — Alg-3 — Agent Process Accuracy (n/m) (§3.2.3)

##### Paper evidence

§3.2.3 (lines 107–114): "Process Accuracy is determined by the consistency between the actual function call process and the ideal process. It is expressed as n/m, where m represents the ideal function call process, and n represents the degree of match between the actual and ideal processes."

Figure 5 right (lines 149–150): "Agent evaluation: State transition analysis via user-model interaction."

Multi-step vs Multi-turn scenarios (§A.1 lines 316–318): Multi-step = user participates in only a single interaction; Multi-turn = user engages in multiple interactions. Table 4 reports PA separately for Multi-Turn and Multi-Step.

The paper does NOT define the exact n/m matching rule: it does not say whether `m` = number of ideal function calls, whether `n` = count of in-order matches, whether spurious extra calls are penalized, or whether it is an LCS / edit-distance over the call sequence. No appendix (including Appendix B) gives the matching predicate.

##### Plan entry

`plan.md §2 / Alg-3`, lines 119–142.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Process Accuracy = n/m; m = ideal process, n = degree of match (§3.2.3 line 113) | Alg-3 hyperparameter (lines 125) quotes the paper sentence verbatim; pseudocode step 3/4 computes `n = len(LCS(actual, ideal))`, `m = len(ideal_process)`, `process_acc = n/m` | Plan quotes the formula verbatim and implements a concrete n/m; the LCS choice is a reasonable literal reading of "degree of match" → match (on the formula text); the matching predicate itself is `[UNRESOLVED]` below |
| Paper is silent on the exact n/m matching predicate | Alg-3 hyperparameter (line 126) `[UNRESOLVED — search target: §3.2.3, Appendix B]` with concrete target; plan implements LCS (ordered match) and explicitly flags spurious-extra-call handling as pending Appendix B confirmation (lines 140, 142) | Paper-silent slot is marked `[UNRESOLVED]` with concrete target and a documented default; the plan does not silently invent a value → acknowledged (advisory #3) |
| Pseudocode integrity | Alg-3 declares Inputs (actual_process, ideal_process as ordered Call lists), Outputs (process_acc float, error_kind), 5 numbered steps with LCS, Boundary conditions (m==0 → 1.0 guard, empty actual → 0.0, spurious-call handling noted as pending) | All integrity fields present; division-by-zero guarded → match |
| Inference procedure coverage | Alg-3 Inference (line 141): Agent dialogue runs → sandbox logs actual_process → load ideal_process → `process_accuracy` → average within Multi-Turn/Multi-Step for the PA column; each stage cites paper | All stages present and ordered with citations → match |
| Method hyperparameters resolve | Alg-3 hyperparameters (lines 124–126): formula quoted verbatim; matching predicate `[UNRESOLVED]` with target | Every component resolves to a citation or `[UNRESOLVED]` marker → match |
| Cross-refs resolve | Alg-3 `File / function` = `src/eval/agent.py::process_accuracy` (line 121); `Implemented in` = `src/eval/agent.py` (line 122); §5 entry (line 477) `Plan references` = §2/Alg-3, §2/Alg-4; paper citation line 123 present | Pointer resolves, symmetry holds, citation present → match |

**Status**: OK

---

#### Paper anchor — Alg-4 — Agent End-to-End Accuracy (instance-attribute exact match) (§3.2.3)

##### Paper evidence

§3.2.3 (lines 111–113): "End-to-End Accuracy is evaluated by comparing the instance attributes of the corresponding class with the target. If all attributes match exactly, the Accuracy is 1; otherwise, the Accuracy is 0."

Figure 5 right (lines 149–150): "State transition analysis via user-model interaction." Table 4 reports EA separately for Multi-Turn and Multi-Step.

The paper does NOT enumerate the full target attribute set per scenario; it names examples informally — "order status, account balance" (§3.1.1 line 67) and "core state variables (e.g., order status, account balance)" (§3.1.1 line 67) — and lists each scenario's functional modules in §A.1 lines 322–328.

##### Plan entry

`plan.md §2 / Alg-4`, lines 146–167.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| EA = compare instance attributes of the corresponding class with the target; ALL match exactly → 1 else 0 (§3.2.3 lines 111–113) | Alg-4 hyperparameter (line 152) cites the rule verbatim; pseudocode steps 2–3 (lines 162–163): for each key in target, deep-equality required; ALL match → 1 else 0 | Plan's "ALL target attributes match exactly → 1 else 0" matches the paper verbatim → match |
| "instance attributes of the corresponding class" = the scenario class's core state variables | Alg-4 Inputs (line 156): `final_instance` = the dynamic-attribute system's final state (Alg-6 component b); `target` = the target attribute dict for the scenario class | Plan correctly grounds "instance attributes" in the sandbox Instance state (component b of Alg-6) → match |
| Paper does not enumerate the full target attribute set per scenario | Alg-4 hyperparameter (line 153) `[UNRESOLVED — search target: §3.2.3, Appendix A.1 / B.1]`; plan takes the target set = the `core_state_variables` declared by each scenario class in Alg-8, to be confirmed against App. B.1 Fig 8 / released sandbox | Paper-silent slot is marked `[UNRESOLVED]` with concrete target and a documented default → acknowledged (advisory #4) |
| Pseudocode integrity | Alg-4 declares Inputs (final_instance, target dict), Outputs (end_to_end_acc), 4 numbered steps, Boundary conditions (empty T → 1.0 vacuous, type mismatch counts as non-match, non-target attributes ignored) | All integrity fields present → match |
| Inference procedure coverage | Alg-4 Inference (line 166): run Agent dialogue to `finish conversation` → read final instance state → `end_to_end_accuracy` → average within Multi-Turn/Multi-Step for EA column; each stage cites paper | All stages present and ordered with citations → match |
| Method hyperparameters resolve | Alg-4 hyperparameters (lines 151–153): match predicate cited verbatim; target attribute set `[UNRESOLVED]` with target | Every component resolves to a citation or `[UNRESOLVED]` marker → match |
| Cross-refs resolve | Alg-4 `File / function` = `src/eval/agent.py::end_to_end_accuracy` (line 148); `Implemented in` = `src/eval/agent.py` (line 149); §5 entry (line 477) `Plan references` includes §2/Alg-4; paper citation line 150 present | Pointer resolves, symmetry holds, citation present → match |

**Status**: OK

---

#### Paper anchor — Alg-5 — Overall Accuracy formula (§3.2.4 + Appendix E, VERBATIM)

##### Paper evidence

§3.2.4 (line 117): "The Overall Accuracy is computed as a weighted sum of the accuracies for the Normal, Special, and Agent data types, where the weights are determined by the square roots of their respective sample sizes. The details can be found in Appendix E."

Appendix E (lines 467–487), VERBATIM formula block:

$$\text{All Acc} = A \cdot \text{Acc}_{\text{Normal}} + B \cdot \text{Acc}_{\text{Special}} + C \cdot \text{Acc}_{\text{Agent}}$$

$$A = \frac{\sqrt{n_{\text{Normal}}}}{\sqrt{n_{\text{Normal}}} + \sqrt{n_{\text{Special}}} + \sqrt{n_{\text{Agent}}}}$$

$$B = \frac{\sqrt{n_{\text{Special}}}}{\sqrt{n_{\text{Normal}}} + \sqrt{n_{\text{Special}}} + \sqrt{n_{\text{Agent}}}}$$

$$C = \frac{\sqrt{n_{\text{Agent}}}}{\sqrt{n_{\text{Normal}}} + \sqrt{n_{\text{Special}}} + \sqrt{n_{\text{Agent}}}}$$

where `n_Normal, n_Special, n_Agent` are the sample sizes for the three categories (line 487).

The paper does NOT state how Process Accuracy (PA) and End-to-End Accuracy (EA) combine into the single `Acc_Agent` that feeds this formula — §3.2.3 defines PA and EA as two separate metrics, and Appendix E takes a single `Acc_Agent` as given.

##### Plan entry

`plan.md §2 / Alg-5`, lines 171–190.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| `All Acc = A·Acc_Normal + B·Acc_Special + C·Acc_Agent` (Appendix E line 470) | Alg-5 pseudocode step 5 (line 187): `All Acc = A · Acc_Normal + B · Acc_Special + C · Acc_Acc_Agent` (plan labels it "line 470"); hyperparameter (line 177) cites App. E lines 473–485 | Plan copies the weighted-sum formula verbatim with the same coefficient names and the same term order → match |
| A = sqrt(n_Normal)/(sqrt(n_Normal)+sqrt(n_Special)+sqrt(n_Agent)) and symmetric B, C (Appendix E lines 476–485) | Alg-5 pseudocode steps 1–4 (lines 183–186): `denom = sqrt(n_Normal)+sqrt(n_Special)+sqrt(n_Agent)`; `A = sqrt(n_Normal)/denom`; `B = sqrt(n_Special)/denom`; `C = sqrt(n_Agent)/denom` | Plan restates each coefficient with a factored `denom`; mathematically identical and structure-preserving (not paraphrased into prose); labeled "math verbatim, lines 469–485" → match |
| Weights = square roots of sample sizes (§3.2.4 line 117) | Alg-5 hyperparameter (line 177) quotes §3.2.4 line 117 verbatim ("square roots of their respective sample sizes") | Plan's weighting description matches the paper verbatim → match |
| n_Normal, n_Special, n_Agent are sample sizes, computed from the dataset (Appendix E line 487) | Alg-5 hyperparameter (line 178): sample sizes are dataset statistics, not fixed numeric defaults, computed at runtime | Plan correctly treats n_* as runtime dataset statistics rather than inventing numeric values → match |
| Paper is silent on how PA + EA combine into Acc_Agent | Alg-5 Inference (line 189): `[UNRESOLVED — search target: §3.2.3 / §3.2.4]` — plan uses the mean of PA and EA as `Acc_Agent` pending confirmation; `acc_agent_from_pa_ea` placeholder exposed in §5 | Paper-silent slot is marked `[UNRESOLVED]` with a concrete target and a documented default (mean); the plan does not silently invent → acknowledged (advisory #5) |
| Pseudocode integrity — formula copied VERBATIM, not paraphrased | Alg-5 labels the block "(formula copied VERBATIM from Appendix E lines 469–485)" (line 179) and preserves every coefficient symbol and the sqrt structure; Boundary conditions guard denom==0 → 0.0 and single-category → weight 1 | Formula integrity preserved; no paraphrasing of math into prose → match |
| Inference procedure coverage | Alg-5 Inference (line 189): compute Acc_Normal (Alg-1 avg), Acc_Special (Alg-2 avg), Acc_Agent (Alg-3+Alg-4, combination `[UNRESOLVED]`), count n_*, apply formula; cites App. E lines 467–487 | All stages present and ordered; the one paper-silent combination step is `[UNRESOLVED]` → match |
| Method hyperparameters resolve | Alg-5 hyperparameters (lines 176–178): weighting cited; n_* = runtime statistics; PA+EA combination `[UNRESOLVED]` in Inference | Every component resolves to a citation or `[UNRESOLVED]` marker → match |
| Cross-refs resolve | Alg-5 `File / function` = `src/overall.py::overall_accuracy` (line 173); `Implemented in` = `src/overall.py` (line 174); §5 entry (line 389) `Plan references` = §2/Alg-5; paper citation line 175 present | Pointer resolves, symmetry holds, citation present → match |

**Status**: OK

---

#### Paper anchor — Alg-6 — Sandbox Environment Construction (three core components) (§3.1.1)

##### Paper evidence

§3.1.1 Sandbox Environment Construction (lines 67–69): "We constructed an isolated sandbox environment with three core components: standardized functional interfaces with well-defined input/output specifications and preconditions, a dynamic attribute management system for real-time state transition monitoring, and an execution monitoring module that logs invocation processes."

Agent Data Construction (1) Scenario Construction (§3.1.1 line 67): "we design functional modules with well-defined business semantics and specify each scenario's core state variables (e.g., order status, account balance) and intrinsic property sets."

Appendix B.1 (lines 336–344) Agent Data construction workflow: modularize real-world scenarios into sub-scenarios → implement logical abstraction through code (user authentication, cost calculation, payment processing, information recording, exception handling) → design interaction rules (verifying account/merchant/balance; user guidance in exceptional cases) → design question forms and solutions.

The paper does NOT give the exact function signatures, exception types, or precondition predicates per interface; it names categories only.

##### Plan entry

`plan.md §2 / Alg-6`, lines 194–223.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Component (a) standardized functional interfaces with well-defined I/O specs and preconditions (§3.1.1 line 69) | Alg-6 Component (a) `FunctionalInterface` (lines 207–212): `name`, `params_schema`, `preconditions`, `handler`; `invoke` validates args, checks preconditions (raise `PreconditionError` with guidance per App. B.1 line 342), executes handler | Plan's component (a) captures both "well-defined I/O specs" (params_schema) and "preconditions" (preconditions callable) verbatim from the paper → match |
| Component (b) dynamic attribute management for real-time state-transition monitoring (§3.1.1 line 69) | Alg-6 Component (b) `Instance` (lines 213–216): `attributes` dict, `apply_transition(attr,value)` mutates and records `(attr,old,new,timestamp)` in `transition_log`, `snapshot()` returns current state | Plan's component (b) captures "real-time state transition monitoring" via the transition log → match |
| Component (c) execution-monitoring module that logs the invocation process (§3.1.1 line 69) | Alg-6 Component (c) `ExecutionMonitor` (lines 217–219): `log_call(name,arguments,result,error)` appends Call record; `process()` returns ordered `actual_process` for Alg-3 | Plan's component (c) captures "logs the invocation process" verbatim → match |
| Interaction rules per scenario — verify account/merchant/balance, user guidance in exceptions (App. B.1 line 342) | Alg-6 hyperparameter (line 204) quotes App. B.1 line 342 verbatim; `PreconditionError` carries user guidance | Plan grounds the precondition semantics in the verbatim appendix sentence → match |
| Paper does not enumerate exact function signatures/exception types/precondition predicates | Alg-6 hyperparameter (line 205) `[UNRESOLVED — search target: Appendix B.1 Figure 8, released sandbox code]`; plan defines a minimal contract and delegates concrete signatures to Alg-8 scenarios | Paper-silent slot is marked `[UNRESOLVED]` with concrete target; plan does not invent → acknowledged (advisory #6) |
| Pseudocode integrity | Alg-6 declares all three components with their inputs/methods, a `Sandbox` orchestrator (registry + Instance + monitor + `tools_for_agent()`), and Boundary conditions (unknown function → KeyError monitored; precondition failure → no state mutation) | All integrity fields present → match |
| Inference procedure coverage | Alg-6 Inference (line 222): instantiate scenario Instance with initial state → wrap interfaces as `@function_tool` → validate/precondition/execute/mutate/log on each call → snapshot + process() at end; cites §3.1.1 lines 64–72 | All stages present and ordered with citations → match |
| Method hyperparameters resolve | Alg-6 hyperparameters (lines 199–205): three components cited verbatim; interaction rules cited; exact signatures `[UNRESOLVED]` | Every component resolves to a citation or `[UNRESOLVED]` marker → match |
| Cross-refs resolve | Alg-6 `File / function` = `src/sandbox/base.py::Sandbox` + `src/sandbox/registry.py::InterfaceRegistry` (line 196); `Implemented in` = `src/sandbox/base.py`, `src/sandbox/registry.py`, `src/sandbox/scenarios/base.py` (line 197); §5 entries (lines 398, 405, 412) `Plan references` name §2/Alg-6; paper citation line 198 present | Pointers resolve, symmetry holds, citation present → match |

**Status**: OK

---

#### Paper anchor — Alg-7 — Agent multi-agent interaction loop + verbatim Figure 29 user-simulator prompt (§3.1.1/§3.2.3/§A.1/App. D)

##### Paper evidence

§3.2.3 (lines 107–109): "we evaluate the agent's capabilities by assessing the model's proficiency in utilizing tools during human-agent interactions, employing gpt-4o as a user simulator for testing purposes."

§A.1 (line 314): "we employ the GPT-4o language model to simulate user roles and replicate real-world interaction processes."

§A.1 Multi-step vs Multi-turn (lines 316–318): Multi-step = user participates in only a single interaction; Multi-turn = user engages in multiple interactions.

Appendix D.3 Figure 28 (line 588): the Agent (assistant) inference prompt for a specific scenario (rendered as image). Appendix D.3 Figure 29 (lines 590–592): the user-simulator inference prompt, VERBATIM text block:

"As a user, your role is to interact with an agent. However, during the interaction, you need to follow these guidelines:1 Break down your inquiries and only raise one question per exchange to simulate a real user's messages.2 Provide all the necessary information for the current step. For instance, when setting a reminder, you must give details such as the reminder's description, title, and time.3 When asked if you require further assistance, ensure that the main tasks in the instruction have been completed. If not, continue to present the next step to the agent.4 When the agent asks which message needs to be deleted, proceed with the deletion as specified in the instructions. You cannot offer proactive help to the agent; respond to the agent's questions according to the instructions, and do not invent any information that you do not know.5 Once all tasks are complete, generate a 'finish conversation' message as a standalone line to end the discussion.Question: question"

The OpenAI Agents SDK is the required execution substrate (per the task parameters). Figure 28's exact assistant-side wording is image-rendered and not machine-readable in paper.md.

##### Plan entry

`plan.md §2 / Alg-7`, lines 227–267.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| gpt-4o as the user simulator (§3.2.3 line 109, §A.1 line 314) | Alg-7 hyperparameter (line 233) cites both lines; pseudocode step 1 builds `user_sim_agent` with `model="gpt-4o"`; Inputs (line 243) `user_sim_model: str = "gpt-4o"` | Plan fixes gpt-4o as the user-simulator model exactly as the paper states → match |
| Figure 29 user-simulator prompt VERBATIM (lines 590–592) | Alg-7 User-simulator system prompt (lines 249–252) reproduces the Figure 29 text verbatim including all five numbered guidelines and the `Question: {question}` placeholder; §5 `src/prompts/user_simulator.py` (line 451) holds it as a `str.format`-able template | Plan copies the Figure 29 prompt verbatim rather than paraphrasing; the only substitution is `{question}` for the placeholder, which is faithful → match |
| Termination = `finish conversation` on a standalone line (Figure 29 guideline 5) | Alg-7 hyperparameter (line 234) + step 4d (line 262): break when `user_result.final_output` contains the standalone line `finish conversation` | Plan's termination condition matches Figure 29 guideline 5 verbatim → match |
| Multi-step (single user interaction) vs Multi-turn (multiple user interactions) (§A.1 lines 316–318) | Alg-7 hyperparameter (line 235) cites both lines; pseudocode step 3 + Boundary (lines 257, 265) vary the loop body for Multi-step (runs once) vs Multi-turn | Plan's scenario-type handling matches the §A.1 definitions → match |
| Figure 28 assistant prompt is image-rendered (not machine-readable) | Alg-7 hyperparameter (line 236) `[UNRESOLVED — search target: Appendix D.3 Figure 28]`; Figure 29 IS captured verbatim; assistant prompt to be transcribed from Figure 28 at implementation time | Paper-silent (image-rendered) slot is marked `[UNRESOLVED]` with a concrete figure target; Figure 29 itself is verbatim → acknowledged (advisory #7) |
| `max_turns` not stated in the paper | Alg-7 Inputs (line 245) `max_turns: int` marked `[UNRESOLVED — search target: Appendix D.3 Figure 28]`; plan follows SDK default pending the figure | Paper-silent slot marked `[UNRESOLVED]` with target → acknowledged (advisory #8) |
| OpenAI Agents SDK is the required execution substrate | Alg-7 Design choice (lines 237) + §1 `openai-agents` entry (lines 9–21): the loop alternates `Runner.run(assistant_agent)` and `Runner.run(user_sim_agent)` passing `result.to_input_list(mode="normalized")` each turn; context7-verified SDK signatures cited | Plan uses the required SDK with verified API signatures and a justified handoffs-vs-outer-loop design choice → match |
| Pseudocode integrity | Alg-7 declares Inputs (question, sandbox, assistant_model, user_sim_model=gpt-4o, scenario_type, max_turns), Outputs (final_instance, actual_process), the verbatim user-simulator prompt, a 5-step loop, Boundary conditions (no `finish conversation` within max_turns → terminate and grade partial; Multi-step runs once) | All integrity fields present → match |
| Inference procedure coverage | Alg-7 Inference (line 266): pick Agent instance → build scenario Sandbox → `run_agent_dialogue(...)` → grade with Alg-3+Alg-4; cites §3.2.3 lines 107–114 + Figures 28–29 | All stages present and ordered with citations → match |
| Method hyperparameters resolve | Alg-7 hyperparameters (lines 232–236): gpt-4o cited; termination cited; scenario types cited; assistant prompt + max_turns `[UNRESOLVED]` | Every component resolves to a citation or `[UNRESOLVED]` marker → match |
| Cross-refs resolve | Alg-7 `File / function` = `src/agent/loop.py::run_agent_dialogue`, `src/agent/assistant.py::build_assistant_agent`, `src/agent/user_sim.py::build_user_simulator_agent` (line 229); `Implemented in` adds `src/prompts/user_simulator.py` (line 230); §5 entries (lines 456, 463, 470, 449) `Plan references` name §2/Alg-7; paper citation line 231 present | Pointers resolve, symmetry holds, citation present → match |

**Status**: OK

---

#### Paper anchor — Alg-8 — Four Agent scenarios as concrete sandbox classes (§A.1)

##### Paper evidence

§A.1 Agent Data (lines 320–330): "Agent Data currently encompasses the following fundamental scenarios: (1) Mobile Application Simulation ... communication services, integrated reminder and memo management systems, and alarm configuration capabilities ... notification handling and scheduling precision. (2) Food Delivery Platform ... merchant search, product browsing and ordering, order status tracking, and cancellation processing ... from merchant selection to order completion. (3) Financial Services Scenario ... deposit/withdrawal transactions, account balance inquiries, fund transfers ... loan applications and repayment processes ... detailed transaction records and ... basic financial statements. (4) Travel Booking Platform ... flight/train ticket inquiry, booking, payment, rescheduling, and cancellation ... fare checking, seat selection, and order management ... from search to ticket issuance."

§3.1.1 line 67: core state variables (e.g., order status, account balance) and intrinsic property sets.

Appendix B.1 (lines 336–344) + Figure 8: the 4-step construction workflow (scenario abstraction → code abstraction → interaction rules → question design).

The paper does NOT give the COMPLETE enumerated state-variable set, full function-interface list, or precondition predicates per scenario; it names functional modules and example state variables only.

##### Plan entry

`plan.md §2 / Alg-8`, lines 271–293.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Four scenarios: Mobile / Food Delivery / Financial / Travel (§A.1 lines 320–330) | Alg-8 hyperparameter (line 277) lists the four scenarios; pseudocode defines `MobileScenario`, `FoodDeliveryScenario`, `FinancialScenario`, `TravelScenario` | Plan's four-scenario set matches the paper exactly → match |
| Each scenario's functional modules named in §A.1 lines 322–328 | Alg-8 transcribes the named modules per scenario (lines 282–289): Mobile (communication/reminder/memo/alarm), Food Delivery (merchant search/browsing/ordering/tracking/cancellation), Financial (deposit/withdrawal/balance/transfer/loan app/repayment/records/statements), Travel (inquiry/booking/payment/rescheduling/cancellation/fare/seat/order mgmt) — each citing the verbatim §A.1 line | Plan captures every functional module the paper names, verbatim-cited, per scenario → match |
| Core state variables e.g. order status, account balance (§3.1.1 line 67) | Alg-8 hyperparameter (line 278) cites line 67; Food Delivery state vars include `order_status`, `account_balance` (line 285); Financial includes `account_balance` (line 287) | Plan captures the paper-named example state variables → match |
| Precondition example — verify account/merchant/balance in food delivery (App. B.1 line 342) | Alg-8 Food Delivery (line 285) quotes App. B.1 line 342 verbatim as the precondition example | Plan grounds the precondition in the verbatim appendix sentence → match |
| Paper does not enumerate complete state-variable set / full interface list / preconditions per scenario | Alg-8 hyperparameter (line 279) `[UNRESOLVED — search target: Appendix B.1 Figure 8, released sandbox code]`; plan captures every NAMED module/variable and marks the rest `[UNRESOLVED]` rather than inventing | Paper-silent slot is marked `[UNRESOLVED]` with concrete target; plan does not silently invent → acknowledged (advisory #9) |
| Pseudocode integrity | Alg-8 declares a `Scenario` base class + four concrete classes, each with functional modules registered as `FunctionalInterface`, per-interface contract (params_schema with pattern/enum/required, preconditions, handler), Boundary conditions (initial_state, target per instance) | All integrity fields present → match |
| Inference procedure coverage | Alg-8 Inference (line 292): select scenario class → `build_sandbox()` → hand to `run_agent_dialogue` (Alg-7) → grade (Alg-3/Alg-4); cites §A.1 lines 320–328 + App. B.1 lines 336–344 | All stages present and ordered with citations → match |
| Method hyperparameters resolve | Alg-8 hyperparameters (lines 276–279): four scenarios cited; state variables cited; complete schema `[UNRESOLVED]` | Every component resolves to a citation or `[UNRESOLVED]` marker → match |
| Cross-refs resolve | Alg-8 `File / function` = 4 scenario files + `src/sandbox/scenarios/base.py::Scenario` (line 273); `Implemented in` (line 274) lists the same 5 files; §5 entries (lines 419, 426, 433, 440, 412) `Plan references` name §2/Alg-8; paper citation line 275 present | Pointers resolve, symmetry holds, citation present → match |

**Status**: OK

---

#### Paper anchor — Alg-9 — Data construction & multi-stage verification procedures (§3.1.1/§3.1.2/App. B)

##### Paper evidence

§3.1.1 Normal/Special Data Construction (lines 58–62): "(1) API Synthesis. ... synthetic APIs ... self-evolution approach by building a hierarchical API context tree ... (Liu et al., 2024b). (2) Dialogue Construction. ... three to six candidate APIs are selected for each evaluation instance ... template-based generation ... multi-agent dialogue pipeline for more complex scenarios, where three agents (user, assistant, and tool) to simulate real-world interactions. Both pipelines are supported by carefully hand-crafted examples ... graph-based sampling (Wang et al., 2024d)."

§3.1.2 Multi-Stage Data Verification (lines 74–82): "Automated Quality Inspection. The data first undergoes a rule-based quality inspection module, which evaluates four dimensions: clarity of API definitions, executability of function calls, accuracy of dialogues, and consistency of data samples ... Next, the data enters the model-based quality verification module, which uses LLMs to detect semantic errors, employing a voting mechanism to ensure consistency in evaluation. Human Quality Inspection. ... three LLMs ... assist human experts ... two experts independently assess ... a third expert consolidates ... three rounds of optimization."

Appendix B.2 Irrelevant (lines 348–353): "The construction method for Irrelevant data is similar to that of Normal data, where we simply remove the correct API from the candidate APIs of the common data."

Appendix B.2 Incomplete construction prompt Figure 9 (lines 356–384, verbatim) and Error construction prompt Figure 11 (lines 397–418, verbatim with converted-answer format `There is incorrect value (football$156) for the (team_name)`).

The paper does NOT specify: the exact hierarchical-API-context-tree algorithm (referenced to Liu et al. 2024b/ToolACE), the exact graph-based sampling algorithm (referenced to Wang et al. 2024d/ToolFlow), the number of LLM judges or the exact voting rule, or the multi-agent dialogue turn protocol.

##### Plan entry

`plan.md §2 / Alg-9`, lines 297–358.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| 3–6 candidate APIs per Normal/Special instance (§3.1.1 line 62) | Alg-9 hyperparameter (line 303) cites line 62 verbatim ("three to six candidate APIs") | Plan captures the candidate-count range verbatim → match |
| Multi-agent dialogue pipeline = three agents user/assistant/tool (§3.1.1 line 62) | Alg-9 hyperparameter (line 306) cites line 62 verbatim; pseudocode (B) (line 345) defines three agents user/assistant/tool | Plan captures the three-agent structure verbatim → match |
| Rule-based inspection 4 dimensions: clarity of API definitions / executability of function calls / accuracy of dialogues / consistency of data samples (§3.1.2 line 77) | Alg-9 hyperparameter (line 304) lists all four dimensions verbatim with the citation; pseudocode (C) (lines 350–353) implements each dimension as a named check | Plan captures all four dimensions verbatim → match |
| LLM-based verification with a voting mechanism (§3.1.2 line 77) | Alg-9 hyperparameter (line 305) cites the voting mechanism; pseudocode (C) (line 354) implements `N_judge` LLM calls + `majority_vote`; number of judges marked `[UNRESOLVED]` | Plan implements voting; the paper-silent judge count is `[UNRESOLVED]` → match on mechanism, acknowledged on count |
| Irrelevant = remove correct API from candidate pool (App. B.2 line 350) | Alg-9 (A) Irrelevant (line 343) quotes App. B.2 line 350 verbatim; `build_irrelevant` removes the correct API | Plan captures the Irrelevant rule verbatim → match |
| Incomplete construction prompt Figure 9 verbatim (lines 357–383) | Alg-9 (A) (lines 311–340) reproduces the Figure 9 prompt verbatim including the tool_definition / dialogue_example / `{tool_definition}` placeholder | Plan copies the Figure 9 prompt verbatim → match |
| Error construction prompt Figure 11 verbatim (lines 397–418) | Alg-9 (A) (line 342) describes the Figure 11 skeleton verbatim (candidate function with pattern, `[Thought] Error Parameter: football$156`, converted answer) with a `[NOTE]` that the figure head is image-truncated | Plan captures the Figure 11 content faithfully; the image-truncation is flagged `[NOTE]` rather than silently filled → match |
| Human Quality Inspection (§3.1.2 line 82): three LLMs assist, two-expert review + third consolidates, three rounds | Alg-9 Inference (line 357) documents this as a manual procedure (out of code scope), not implemented as an algorithm | Plan correctly treats the human-inspection procedure as a documented manual step rather than silently dropping or half-implementing it → match |
| Hierarchical API context tree (referenced, not specified; Liu et al. 2024b) | Alg-9 hyperparameter (line 307) `[UNRESOLVED — search target: §3.1.1 line 60, cited repo Liu et al. 2024b (ToolACE)]`; plan leaves the generator pluggable | Referenced-but-unspecified algorithm marked `[UNRESOLVED]` with concrete target; plan does not invent → acknowledged (advisory #10) |
| Graph-based sampling (referenced, not specified; Wang et al. 2024d) | Alg-9 hyperparameter (line 308) `[UNRESOLVED — search target: §3.1.1 line 62, cited repo Wang et al. 2024d (ToolFlow)]`; plan leaves the sampler pluggable | Referenced-but-unspecified algorithm marked `[UNRESOLVED]` with concrete target → acknowledged (advisory #11) |
| Number of judge LLMs / exact voting rule not stated | Alg-9 hyperparameter (line 305) `[UNRESOLVED — search target: §3.1.2]`; plan default odd ≥3 judges with majority vote | Paper-silent slot marked `[UNRESOLVED]` with target → acknowledged (advisory #12) |
| Multi-agent dialogue turn protocol not specified | Alg-9 (B) (line 346) `[UNRESOLVED — search target: §3.1.1 line 62]`; plan implements a minimal round-robin, leaves the exact protocol pluggable | Paper-silent slot marked `[UNRESOLVED]` with target → acknowledged (advisory #13) |
| Pseudocode integrity | Alg-9 declares (A) verbatim construction prompts, (B) three-agent pipeline, (C) `automated_quality_inspection` with the 4 rule checks + LLM voting, Boundary conditions (rule-check short-circuit, tied votes reject) | All integrity fields present; verbatim prompts preserved → match |
| Inference procedure coverage | Alg-9 Inference (line 357): offline pipeline — generate candidates via template/multi-agent → `automated_quality_inspection` filters → Human Inspection documented (manual, out of code scope); cites §3.1.1 lines 56–62 + §3.1.2 lines 74–82 | All stages present and ordered with citations → match |
| Method hyperparameters resolve | Alg-9 hyperparameters (lines 302–308): candidate count cited; 4 dimensions cited; voting cited; 3 agents cited; tree/sampling/protocol/judge-count `[UNRESOLVED]` | Every component resolves to a citation or `[UNRESOLVED]` marker → match |
| Cross-refs resolve — `File / function` names `src/data/construction.py::build_special_data` (line 299) | §5 `src/data/construction.py` Public interface (line 495) lists `build_incomplete_instance`, `build_error_instance`, `build_irrelevant_instance`, `multi_agent_dialogue` — there is NO function named `build_special_data` | The `File / function` pointer names a function `::build_special_data` that does not appear in the §5 public interface; this is a broken pointer (the file resolves but the named function does not) → unverifiable (gap #1) |

**Status**: FAIL

---

#### §5 — Algorithm-implementing files

##### Paper evidence

The paper does not name files directly; what it names is the set of algorithms (re-enumerated above) that need an implementing site. The reference set here is the union of algorithms → `File / function` declarations recorded in their plan §2 entries. No additional paper material is needed beyond the per-algorithm Paper evidence already captured.

##### Plan entry

§5 file subsections (lines 366–505): `src/eval/ast_utils.py`, `src/eval/normal.py`, `src/eval/special.py`, `src/overall.py`, `src/sandbox/base.py`, `src/sandbox/registry.py`, `src/sandbox/scenarios/base.py`, `mobile.py`, `food_delivery.py`, `financial.py`, `travel.py`, `src/prompts/user_simulator.py`, `src/agent/user_sim.py`, `src/agent/assistant.py`, `src/agent/loop.py`, `src/eval/agent.py`, `src/prompts/construction.py`, `src/data/construction.py`, `src/data/quality.py`.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Alg-1 → `src/eval/normal.py`, `src/eval/ast_utils.py` | §5 entries exist (lines 368, 375); both `Plan references` name §2/Alg-1 | Files resolve, symmetry holds → match |
| Alg-2 → `src/eval/special.py`, `src/eval/ast_utils.py` | §5 entries exist (lines 382, 368); both `Plan references` name §2/Alg-2 | Files resolve, symmetry holds → match |
| Alg-3, Alg-4 → `src/eval/agent.py` | §5 entry exists (line 477); `Plan references` = §2/Alg-3, §2/Alg-4 | File resolves, symmetry holds → match |
| Alg-5 → `src/overall.py` | §5 entry exists (line 389); `Plan references` = §2/Alg-5 | File resolves, symmetry holds → match |
| Alg-6 → `src/sandbox/base.py`, `src/sandbox/registry.py`, `src/sandbox/scenarios/base.py` | §5 entries exist (lines 398, 405, 412); all `Plan references` name §2/Alg-6 | Files resolve, symmetry holds → match |
| Alg-7 → `src/agent/loop.py`, `src/agent/assistant.py`, `src/agent/user_sim.py`, `src/prompts/user_simulator.py` | §5 entries exist (lines 470, 463, 456, 449); all `Plan references` name §2/Alg-7 | Files resolve, symmetry holds → match |
| Alg-8 → `src/sandbox/scenarios/{base,mobile,food_delivery,financial,travel}.py` | §5 entries exist (lines 412, 419, 426, 433, 440); all `Plan references` name §2/Alg-8 | Files resolve, symmetry holds → match |
| Alg-9 → `src/data/construction.py`, `src/data/quality.py`, `src/prompts/construction.py`, `src/prompts/user_simulator.py` | §5 entries exist (lines 493, 500, 486, 449); `Plan references` name §2/Alg-9 | Files resolve, symmetry holds → match |
| Per-file integrity: required §5 fields filled (`Purpose`, `Public interface`, `Depends on`, `Consumed by`, `Plan references`); DAG holds; signatures consistent with callers | Every §5 entry has all five fields; `Depends on` entries reference earlier-phase modules (Phase 1 → Phase 2 → Phase 3 → Phase 4); `Public interface` signatures match the `Consumed by` call sites (e.g. `evaluate_normal(model_output, ground_truth)` consumed by `src/overall.py`; `run_agent_dialogue(...)` consumed by `src/eval/agent.py`) | All per-file fields present, DAG ordering coherent, signatures internally consistent → match |
| Aggregate resolution: every §2 algorithm's `File / function` resolves to a §5 entry; every §2 algorithm named inside another's pseudocode exists in §2; every §5 file's `§2/Alg-X` pointer resolves | All §2 `File / function` file targets resolve to §5 entries; §2 algorithms cross-reference only existing §2 algorithms (Alg-3/4 ← Alg-7, Alg-4 ← Alg-6, Alg-5 ← Alg-1/2/3/4, Alg-7 ← Alg-6/8, Alg-9 ← Alg-1 parser); §5 `Plan references` pointers all resolve — EXCEPT Alg-9's `File / function` names `::build_special_data` which has no corresponding §5 public-interface function | One named-function pointer (`build_special_data`) does not resolve to a §5-declared function; all file-level pointers and all `Plan references` symmetry checks otherwise hold → unverifiable (gap #1) (same defect as the Alg-9 cross-ref row) |

**Status**: FAIL

---

### Blocker summary

One row per non-`match` Comparison verdict above.

| # | Plan location | Paper § + lines | Gap type | Description |
|---|---|---|---|---|
| 1 | §2 / Alg-9 `File / function` (line 299) + §5 `src/data/construction.py` (line 495) | §3.1.1 lines 58–62; App. B.2 | unverifiable | Alg-9's `File / function` pointer names `src/data/construction.py::build_special_data`, but the §5 `src/data/construction.py` Public interface declares only `build_incomplete_instance`, `build_error_instance`, `build_irrelevant_instance`, `multi_agent_dialogue` — there is no function `build_special_data`. Broken named-function pointer (file resolves, function does not). Fix: rename the §2 pointer to one of the declared functions (e.g. a dispatcher `build_special_data` added to the §5 public interface, or point to the specific builders). |

Gap types: `missing` · `incorrect` · `unverifiable` (all **blockers**) · `acknowledged` (**advisory**, does NOT trigger FAIL).

**Blockers**: 1 · **Advisories**: 13

---

VERDICT: FAIL — 1 blockers (13 advisories)
