# Integration Review Log — `2501.12851_ACEBench` — Iteration 0

Fresh independent re-audit of the CODE on disk vs `paper.md` (main body + full appendices). The plan (`plan.md`) is a navigation aid only; verdicts are decided by code vs paper. No prior-iteration file was opened.

Scope: METHOD only (eval procedures/formulas, sandbox, agent loop, data construction/verification). Results-table NUMBERS (Tables 2–8), evaluated-model lists, the scaling-law experiment (§4.3 Fig 7), the prompting-strategy experiment (§4.3 Table 6), and error-distribution RESULTS (Fig 6 / Tables 3/5 counts) are OUT OF SCOPE. Table-DERIVED method resolutions (`Acc_Agent = (EA_multi_turn + EA_multi_step)/2` with PA excluded; MICRO count-weighted `Acc_Normal`/`Acc_Special`) are VALID evidence — the code reproducing them is faithful, not a scope violation.

`[UNRESOLVED]` handling: documented faithful defaults on paper-silent slots (LCS for n/m; strict structural equality for param tolerance; odd `n_judges=3` majority vote; minimal multi-agent round-robin; Figure-28 scenario prompt / `max_turns` accepted as parameters; minimal Alg-8 state-variable schemas) are advisory/acknowledged, NOT blockers.

---

## Integration audit — algorithm & formula fidelity

**Expected algorithm count** (re-enumerated from the full in-scope paper source — main body §3 + appendices A/B/D/E): **9** (Alg-1 Normal AST eval §3.2.1; Alg-2 Special defect-diagnosis §3.2.2 + App B Figs 9/12; Alg-3 Agent Process Accuracy n/m §3.2.3; Alg-4 Agent End-to-End Accuracy §3.2.3; Alg-5 Overall Accuracy §3.2.4 + App E; Alg-6 Sandbox three components §3.1.1; Alg-7 multi-agent interaction loop + Figure 29 prompt + gpt-4o §3.2.3/§A.1/App D Figs 28–29; Alg-8 four Agent scenarios with named §A.1 modules + state vars §A.1; Alg-9 data construction (Figure 9 prompt; Irrelevant §B.2 line 350) + multi-stage verification (4 rule dimensions §3.1.2 line 77 + LLM voting)).
**Expected shared-utility count**: **1** (the `parse_function_calls` / `parse_function_call` / `normalize_args` parser + `Call` type in `src/eval/ast_utils.py`, consumed by Alg-1, Alg-2, Alg-9).

**Walk list (10 items)**: Alg-1 → Alg-2 → Alg-3 → Alg-4 → Alg-5 → Alg-6 → Alg-7 → Alg-8 → Alg-9 → Shared utility (`ast_utils` parser).

### Enumeration completeness — common-miss list (MANDATORY scan)

Algorithm anchors — scanned main body §3 + appendices A/B/D/E:
- §3.2.1 lines 99–101 — Normal AST eval procedure ✓ (Alg-1)
- §3.2.2 lines 103–105 — Special defect-diagnosis procedure (Incomplete/Error/Irrelevant) ✓ (Alg-2)
- §3.2.3 lines 107–114 — Agent PA `n/m` (line 113) ✓ (Alg-3) and EA all-attributes-match (lines 111–113) ✓ (Alg-4)
- §3.2.4 lines 115–117 + Appendix E lines 465–487 — Overall Accuracy square-root-weighted sum ✓ (Alg-5)
- §3.1.1 line 69 — Sandbox three core components ✓ (Alg-6)
- §3.2.3 lines 107–109 + §A.1 lines 312–318 + App D.3 Figs 28–29 — multi-agent interaction loop, gpt-4o user-simulator, Figure 29 verbatim prompt ✓ (Alg-7)
- §A.1 lines 320–330 — four Agent scenarios with named modules + state vars ✓ (Alg-8)
- §3.1.1 lines 56–62 (construction) + §3.1.2 lines 74–82 (multi-stage verification) + §B.2 Figure 9 (line 357–384) + §B.2 line 350 (Irrelevant rule) ✓ (Alg-9)

Formula anchors — scanned:
- Appendix E lines 469–485 — `All Acc = A·Acc_Normal + B·Acc_Special + C·Acc_Agent` with A/B/C square-root coefficients (verbatim block) ✓ (covered by Alg-5)
- Table-derivation: `Acc_Agent = (EA_multi_turn + EA_multi_step)/2`, PA excluded (Table 2 "Agent" == mean of Table 4 EA columns) ✓ (covered by Alg-5)
- Agent EA predicate: all target attributes match exactly → 1 else 0 (§3.2.3 lines 111–113) ✓ (Alg-4)

Shared-utility anchors — scanned:
- The AST/JSON parser consumed by Alg-1 (§3.2.1 "AST parsing"), Alg-2 (defect parsing), Alg-9 (executability rule) ✓

Cross-walk plan §2 → walk-list:
- plan §2 / Alg-1 → walk Alg-1 ✓
- plan §2 / Alg-2 → walk Alg-2 ✓
- plan §2 / Alg-3 → walk Alg-3 ✓
- plan §2 / Alg-4 → walk Alg-4 ✓
- plan §2 / Alg-5 → walk Alg-5 ✓
- plan §2 / Alg-6 → walk Alg-6 ✓
- plan §2 / Alg-7 → walk Alg-7 ✓
- plan §2 / Alg-8 → walk Alg-8 ✓
- plan §2 / Alg-9 → walk Alg-9 ✓
- plan §5 `src/eval/ast_utils.py` shared parser → walk Shared utility ✓
No `plan-extra` Orphan. No walk-list item missing.

---

### Walkthrough — one mini-section per paper anchor

#### Paper anchor — Algorithm 1 — Normal Evaluation (AST-based function-call-set grading + candidate answer pool, MICRO aggregation)

##### Paper evidence

§3.2.1 lines 99–101 (verbatim): "we evaluate Normal Data by comparing the model's function call output with the ground truth using AST parsing. For cases with multiple valid answers, we employ a candidate answer pool where matching any candidate constitutes correctness. Evaluation uses Accuracy metric (1=full match, 0=mismatch)." Figure 5 left (lines 149–150): "AST-based function and parameter verification." §A.1 line 292: Single-Turn splits into "single function calls and parallel function calls" (so an instance's answer can be a SET/SEQUENCE of calls). §A.1 line 294: Multi-Turn "(switch) ... (adjust)" — multiple interactions. Accuracy mapping `1`/`0` is the only stated metric. Paper-silent: exact param-comparison tolerance; whether parallel-call correctness is order-insensitive. Table-derivation (Finding 3, valid method evidence): GPT-4o Normal subcolumns (93.4, 84.5, 77.0, 85.0, 83.0) macro-mean 84.6 ≠ reported Summary 87.6 → category `Acc_Normal` is MICRO count-weighted `#correct/#instances`, dominated by Atom.

##### Plan navigation aid

`plan.md §2 / Alg-1, lines 53–90` — "Normal Evaluation (AST-based function-call-set grading + candidate answer pool, MICRO aggregation)"; pseudocode steps 1–4; `aggregate_normal` MICRO rule at line 89. `[UNRESOLVED — §A.1 line 292]` flags the param-tolerance and parallel-vs-ordered equality choice.

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/eval/normal.py:155–199` (`evaluate_normal`) | primary grading path |
| `src/eval/normal.py:87–99` (`_callset_eq`) | set-equality (parallel/single) + ordered (multi-turn) selector |
| `src/eval/normal.py:202–233` (`aggregate_normal`) | MICRO category aggregation |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| AST parsing of model output (§3.2.1 line 100) | `src/eval/normal.py:188` | `parsed = parse_function_calls(model_output)` delegates to the AST→JSON-fallback parser | `parse_function_calls` is the AST-walk-then-JSON-fallback parser realizing "AST parsing" → match |
| Candidate answer pool, match ANY = correct (§3.2.1 line 101) | `src/eval/normal.py:194–196` | `for cand in ground_truth: if _callset_eq(parsed, cand, ordered=multi_turn): return accuracy 1` | iterates the candidate pool and returns 1 on the first exact match, matching "matching any candidate constitutes correctness" → match |
| Accuracy 1=full match, 0=mismatch (§3.2.1 line 101) | `src/eval/normal.py:191–192, 196, 198–199` | returns `{"accuracy": 0}` on unparseable/no-match, `{"accuracy": 1}` on match | the two-valued 0/1 accuracy is emitted exactly as stated → match |
| Single-Turn single + parallel calls (§A.1 line 292) → call-SET answer | `src/eval/normal.py:87–99` | `_callset_eq(..., ordered=False)` uses `Counter` multiset equality (order-insensitive) for single/parallel | multiset equality over the parsed call list realizes the set-semantics reading of "parallel function calls" → match (paper-silent on order-sensitivity of parallel; set-equality is the strictest faithful reading, advisory) |
| Multi-Turn ordered sequence (§A.1 line 294) | `src/eval/normal.py:95–97` | `ordered=True` → position-by-position `_single_eq` | ordered-sequence equality realizes the "(switch)/(adjust)" multi-turn semantics → match |
| Pseudocode integrity — strict structural `(name, args)` equality, no numeric coercion | `src/eval/normal.py:62–84` (`_single_eq`, `_deep_eq`) | deep dict/list equality with `type(a) is type(b)` guard (int/float distinct, bool guarded) | code computes deep type-sensitive equality, the literal reading of "full match"; paper is silent on tolerance so the strict default is an acknowledged faithful choice → match |
| Inference/prediction procedure — MICRO category aggregation feeds Overall | `src/eval/normal.py:216–232` (`aggregate_normal`) | `Acc_Normal = n_correct / n_total` over all instances; per-subcategory rates reported separately | `#correct_instances / #instances` count-weighted mean reproduces the Table-2-derived MICRO rule (Finding 3); per-subcategory macro rates still reported → match |
| Method-hyperparameter resolution — `multi_turn` selector | `src/eval/normal.py:158–176` | `multi_turn: bool = False` caller-supplied selector | the turn-structure flag resolves to a concrete caller-supplied value (paper-silent slot → strictest-faithful default flagged `[UNRESOLVED]` in plan) → match (advisory) |

**Status**: OK

---

#### Paper anchor — Algorithm 2 — Special Evaluation (defect-diagnosis grading: Incomplete / Error / Irrelevant, MICRO aggregation)

##### Paper evidence

§3.2.2 lines 103–105 (verbatim): "the model must: (1) detect and alert missing parameters, (2) accurately locate erroneous parameters, and (3) recognize task-function mismatches. For each case, Accuracy is scored as 1 if correctly identified, otherwise 0." Figure 5 middle (lines 149–150): "Imperfect instruction defect diagnosis." Defect categories §A.1 lines 302–310: Incomplete (missing required params), Error (params/names violating format/pattern/enum), Irrelevant (no candidate function can resolve). Construction formats: Figure 9 line 372 `[Thought] Missing parameters: base|height`; Figure 12 lines 408–417 `[Thought] Error Parameter: football$156` + converted `[answer] There is incorrect value (football$156) for the (team_name).`. §B.2 line 350 (Irrelevant): "we simply remove the correct API from the candidate APIs of the common data." Paper-silent: exact acceptance predicate / output schema. MICRO aggregation established by Table 2 cross-check (Finding 3).

##### Plan navigation aid

`plan.md §2 / Alg-2, lines 94–122` — "Special Evaluation (defect-diagnosis grading: Incomplete / Error / Irrelevant, MICRO aggregation)"; pseudocode steps 1–3; `[UNRESOLVED — §3.2.2, App D.2 Fig 27, App B.2 Figs 9/11/12]` for the exact acceptance predicate.

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/eval/special.py:166–220` (`evaluate_special`) | primary grading path (Incomplete/Error/Irrelevant branches) |
| `src/eval/special.py:94–137` (`_parse_incomplete`, `_parse_error`, `_parse_irrelevant`) | defect-declaration parsers anchored on Figure 9 / Figure 12 formats |
| `src/eval/special.py:223–252` (`aggregate_special`) | MICRO category aggregation |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| (1) detect missing parameters (Incomplete) — §3.2.2 line 105 | `src/eval/special.py:199–206` | parses `Missing parameters: a\|b` (Fig 9 line 372 format) via `_INCOMPLETE_RE`, set-equals the declared set to `reference.expected` | the Incomplete branch realizes "detect and alert missing parameters" against the Figure 9 format → match |
| (2) accurately locate erroneous parameters (Error) — §3.2.2 line 105 | `src/eval/special.py:208–215` | parses `(param, bad_value)` pairs (Fig 12 converted format preferred, `Error Parameter:` fallback) via `_ERROR_PAIR_RE`/`_ERROR_VALUE_RE`, multiset-equals to `reference.expected` | the Error branch locates the offending param/value pairs against the Figure 12 format → match |
| (3) recognize task-function mismatch (Irrelevant) — §3.2.2 line 105 + §B.2 line 350 | `src/eval/special.py:218–220` | `_parse_irrelevant` boolean-detects a cannot-be-met/exceeds-capabilities declaration | the Irrelevant branch realizes "recognize task-function mismatches" as a boolean recognition → match |
| Accuracy 1 if correctly identified else 0 — §3.2.2 line 105 | `src/eval/special.py:197, 204–206, 213–215, 218–220` | returns `{"accuracy": 1}` on identification, `{"accuracy": 0}` otherwise | the two-valued 0/1 accuracy is emitted exactly as stated → match |
| Pseudocode integrity — acceptance predicate | `src/eval/special.py:199–220` | Incomplete=set-equality of missing-param names; Error=multiset-equality of (param,value) pairs; Irrelevant=boolean | the three defect branches each implement an exact-match acceptance predicate inferred from Figures 9/12 (paper-silent on the precise predicate → faithful inferred default, advisory) → match |
| Inference procedure — MICRO category aggregation feeds Overall | `src/eval/special.py:235–251` (`aggregate_special`) | `Acc_Special = n_correct / n_total` over all instances; per-subcategory rates reported | count-weighted micro mean reproduces the Table-2-derived MICRO rule → match |

**Status**: OK

---

#### Paper anchor — Algorithm 3 — Agent Process Accuracy (n/m) [REPORTED ONLY — not an input to Overall]

##### Paper evidence

§3.2.3 line 113 (verbatim): "Process Accuracy is determined by the consistency between the actual function call process and the ideal process. It is expressed as `n/m`, where m represents the ideal function call process, and n represents the degree of match between the actual and ideal processes." PA is reported per scenario in Table 4 (lines 152–154, "PA" columns) but is EXCLUDED from the Table 2 "Agent" column (Finding 1: Table 2 Agent == mean of EA columns, not PA). Paper-silent: the exact n/m matching predicate (LCS / edit-distance / count; whether spurious extras are penalized).

##### Plan navigation aid

`plan.md §2 / Alg-3, lines 126–150` — "Agent Process Accuracy (n/m) and the n/m matching rule [REPORTED ONLY]"; LCS interpretation at line 134; boundary conditions line 148. `[UNRESOLVED — §3.2.3, Appendix B]` for the matching rule.

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/eval/agent.py:79–118` (`process_accuracy`) | n/m via LCS |
| `src/eval/agent.py:49–73` (`_lcs_length`) | order-preserving LCS DP |
| `src/eval/agent.py:34–46` (`_calls_equal`) | call equality (name + normalized args) |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| Process Accuracy = n/m (§3.2.3 line 113) | `src/eval/agent.py:103–108` | `m = len(ideal_process)`; `n = _lcs_length(actual, ideal)`; `process_acc = n / m` clipped to [0,1] | code returns `n/m` with `m = len(ideal)`, `n = LCS length`, the literal `n/m` form the paper states → match (matching predicate is the documented LCS default on a paper-silent slot, advisory) |
| m == 0 guard (boundary) | `src/eval/agent.py:104–105` | `if m == 0: return {"process_acc": 1.0}` | vacuous-consistency guard prevents division by zero → match |
| Reported ONLY — NOT consumed by `acc_agent_from_ea` (Finding 1) | `src/overall.py:29–50` | `acc_agent_from_ea(ea_multi_turn, ea_multi_step)` takes only the two EA columns; PA is not a parameter | PA is excluded from the Overall path, reproducing the Table-2+Table-4 derivation → match |
| Pseudocode integrity — call equality name+deep-args | `src/eval/agent.py:34–46` | `_calls_equal` checks `name` equality + `normalize_args` canonical-dict equality | equality is name + deep arguments as the pseudocode requires → match |

**Status**: OK

---

#### Paper anchor — Algorithm 4 — Agent End-to-End Accuracy (instance-attribute exact match)

##### Paper evidence

§3.2.3 lines 111–113 (verbatim): "End-to-End Accuracy is evaluated by comparing the instance attributes of the corresponding class with the target. If all attributes match exactly, the Accuracy is 1; otherwise, the Accuracy is 0." EA (Multi-Turn EA + Multi-Step EA) is the SOLE input to the Table 2 combined "Agent" column (Finding 1).

##### Plan navigation aid

`plan.md §2 / Alg-4, lines 154–175` — "Agent End-to-End Accuracy (instance-attribute exact match)"; pseudocode steps 1–4. `[UNRESOLVED — §3.2.3, App A.1/B.1]` for the full target attribute set (taken from Alg-8 scenario classes).

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/eval/agent.py:198–230` (`end_to_end_accuracy`) | all-target-keys exact-match → 1/0 |
| `src/eval/agent.py:236–262` (`evaluate_agent`) | combined PA + EA driver |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| Compare instance attributes with the target; all match exactly → 1 else 0 (§3.2.3 lines 111–113) | `src/eval/agent.py:223–230` | for each `key in target`: `final_instance[key] != expected` → 0; all pass → 1 | iterates every target key and returns 1 iff all match exactly, verbatim as the paper states → match |
| Only target attributes scored (extras ignored) | `src/eval/agent.py:225–230` | iterates `target.items()`; keys in `final_instance` not in `target` are never inspected | extra instance attributes do not affect the grade → match |
| EA is the SOLE input to `Acc_Agent` (Finding 1) | `src/overall.py:29–50` | `acc_agent_from_ea` consumes only the two EA averages | EA alone feeds Overall → match |
| Pseudocode integrity — empty target boundary | `src/eval/agent.py:223–224` | `if not target: return {"end_to_end_acc": 1}` | vacuous-match boundary handled → match |

**Status**: OK

---

#### Paper anchor — Algorithm 5 — Overall Accuracy (square-root-weighted sum; `Acc_Agent` = mean of Multi-Turn EA and Multi-Step EA)

##### Paper evidence

§3.2.4 lines 115–117 (verbatim): "The Overall Accuracy is computed as a weighted sum of the accuracies for the Normal, Special, and Agent data types, where the weights are determined by the square roots of their respective sample sizes." Appendix E lines 469–485 (verbatim formula block):
`All Acc = A · Acc_Normal + B · Acc_Special + C · Acc_Agent` where `denom = sqrt(n_Normal) + sqrt(n_Special) + sqrt(n_Agent)`, `A = sqrt(n_Normal)/denom`, `B = sqrt(n_Special)/denom`, `C = sqrt(n_Agent)/denom` (lines 473–485); `n_*` are the sample sizes (line 487). Table-derivation (Finding 1, valid method evidence): `Acc_Agent = (EA_multi_turn + EA_multi_step)/2`, PA excluded — reproduces Table 2 "Agent" for all 6 Table-4 models (GPT-4-Turbo (50+85)/2=67.5 ✓; DeepSeek-V3 (31.5+37.5)/2=34.5 ✓; Claude-3-5-Sonnet (21.5+57.5)/2=39.5 ✓; Doubao-Pro-32k (20+30)/2=25.0 ✓; Qwen2.5-7B (15+12.5)/2=13.75≈13.8 ✓; Hammer2.1-7B (8.5+25)/2=16.75≈16.8 ✓).

##### Plan navigation aid

`plan.md §2 / Alg-5, lines 179–212` — "Overall Accuracy (square-root-weighted sum; `Acc_Agent` = mean of Multi-Turn EA and Multi-Step EA)"; verbatim formula steps at lines 204–209; Finding-1 arithmetic at lines 187–194.

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/overall.py:57–91` (`overall_accuracy`) | Appendix E verbatim formula |
| `src/overall.py:29–50` (`acc_agent_from_ea`) | `Acc_Agent` = mean of two EA columns (Finding 1) |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| `All Acc = A·Acc_Normal + B·Acc_Special + C·Acc_Agent` (Appendix E line 470) | `src/overall.py:91` | `return a * acc_normal + b * acc_special + c * acc_agent` | the weighted-sum expression is transcribed verbatim → match |
| `denom = sqrt(n_Normal) + sqrt(n_Special) + sqrt(n_Agent)` (lines 473–485) | `src/overall.py:84–85` | `denom = math.sqrt(n_normal) + math.sqrt(n_special) + math.sqrt(n_agent)` | the denominator is the sum of the three square roots exactly as stated → match |
| `A = sqrt(n_Normal)/denom` etc. (lines 476, 480, 484) | `src/overall.py:88–90` | `a = math.sqrt(n_normal) / denom; b = math.sqrt(n_special) / denom; c = math.sqrt(n_agent) / denom` | the three coefficients are each `sqrt(n_*)/denom` verbatim → match |
| weights = square roots of sample sizes (§3.2.4 line 117) | `src/overall.py:84–90` | every weight derives from `math.sqrt(n_*)` | square-root weighting is realized exactly → match |
| `Acc_Agent = (EA_multi_turn + EA_multi_step)/2`, PA excluded (Finding 1) | `src/overall.py:44–45` | `return (ea_multi_turn + ea_multi_step) / 2.0` | the mean-of-two-EA formula reproduces the Table-2+Table-4 derivation; PA is not a parameter → match |
| Pseudocode integrity — empty-dataset guard | `src/overall.py:86–87` | `if denom == 0: return 0.0` | division-by-zero guard handles the all-zero-samples case the paper does not address → match |
| Inference procedure — `acc_normal`/`acc_special` arrive MICRO-aggregated | `src/overall.py:69–72` (docstring contract) | `overall_accuracy` consumes the category accuracies as already-aggregated floats from Alg-1/Alg-2 | the function's input contract requires MICRO-aggregated inputs (Finding 3) → match |

**Status**: OK

---

#### Paper anchor — Algorithm 6 — Sandbox Environment Construction (three core components)

##### Paper evidence

§3.1.1 line 69 (verbatim): "We constructed an isolated sandbox environment with three core components: standardized functional interfaces with well-defined input/output specifications and preconditions, a dynamic attribute management system for real-time state transition monitoring, and an execution monitoring module that logs invocation processes." Appendix B.1 line 342 (interaction rules): "verifying account, merchant information, and balance status in food delivery orders, and providing user guidance in exceptional cases." Paper-silent: exact function signatures / exception types / precondition predicates per interface (Appendix B.1 Figure 8).

##### Plan navigation aid

`plan.md §2 / Alg-6, lines 216–245` — "Sandbox Environment Construction (three core components)"; component (a)/(b)/(c) pseudocode. `[UNRESOLVED — Appendix B.1 Figure 8, released sandbox code]` for exact signatures.

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/sandbox/base.py:251–316` (`FunctionalInterface`) | component (a): standardized interface + preconditions |
| `src/sandbox/base.py:80–118` (`Instance`) | component (b): dynamic attribute management + transition log |
| `src/sandbox/base.py:124–172` (`ExecutionMonitor`) | component (c): invocation logging |
| `src/sandbox/base.py:322–414` (`Sandbox`) | orchestrator (owns Instance + registry + monitor; `tools_for_agent`) |
| `src/sandbox/registry.py:21–59` (`InterfaceRegistry`) | name → interface lookup |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| Component (a): standardized functional interfaces with input/output specs + preconditions (§3.1.1 line 69) | `src/sandbox/base.py:251–316` | `FunctionalInterface(name, params_schema, preconditions, handler)` with `.invoke` doing validate→precondition→execute | `FunctionalInterface` carries params_schema (I/O spec) + preconditions + handler, the three elements component (a) names → match |
| Component (b): dynamic attribute management for real-time state-transition monitoring (§3.1.1 line 69) | `src/sandbox/base.py:80–118` | `Instance.attributes` + `apply_transition(attr, value)` appends `(attr, old, new)` to `transition_log` + `snapshot()` | `Instance` holds attributes, records every transition in a log, and exposes a snapshot — the three behaviors component (b) names → match |
| Component (c): execution-monitoring module that logs invocation processes (§3.1.1 line 69) | `src/sandbox/base.py:124–172` | `ExecutionMonitor.log_call(name, arguments, result, error)` appends a record; `process()` returns the ordered `actual_process` | `ExecutionMonitor` logs each invocation and returns the ordered process list → match |
| Orchestrator owns Instance + registry + monitor | `src/sandbox/base.py:333–336` | `Sandbox.__init__` creates `self.instance`, `self.registry = InterfaceRegistry()`, `self.monitor = ExecutionMonitor()` | the three owned sub-components match the plan's orchestrator contract → match |
| Interaction rules: preconditions raise with user guidance (App B.1 line 342) | `src/sandbox/base.py:62–74, 300–316` | `PreconditionError(guidance)` raised when the predicate returns False; `str(exc)` returns the guidance | precondition failure carries user-guidance text per Appendix B.1 line 342 → match |
| Pseudocode integrity — validate→precondition→execute order | `src/sandbox/base.py:313–316` | `_validate_arguments(...)` then `if not self._precondition(...): raise PreconditionError(...)` then `return self.handler(...)` | the validate→precondition→execute order is exact → match |
| Method-hyperparameter resolution — I/O spec constraints | `src/sandbox/base.py:190–248` (`_validate_arguments`) | enforces `type`/`required`/`pattern`/`enum` (the Special-Error constraint kinds, Figs 11/19) | the four constraint kinds the paper's construction depends on are enforced; exact predicate is paper-silent → match (advisory) |

**Status**: OK

---

#### Paper anchor — Algorithm 7 — Agent multi-agent interaction loop + verbatim Figure 29 user-simulator prompt + gpt-4o

##### Paper evidence

§3.2.3 lines 107–109 (verbatim): "we evaluate the agent's capabilities by assessing the model's proficiency in utilizing tools during human-agent interactions, employing gpt-4o as a user simulator for testing purposes." §A.1 line 314: "we employ the GPT-4o language model to simulate user roles." §A.1 lines 316–318: Multi-step = user participates in only a single interaction; Multi-turn = user engages in multiple interactions. Appendix D.3 Figure 29 lines 590–592 (VERBATIM user-simulator prompt): "As a user, your role is to interact with an agent. However, during the interaction, you need to follow these guidelines:1 Break down your inquiries and only raise one question per exchange to simulate a real user's messages.2 Provide all the necessary information for the current step. For instance, when setting a reminder, you must give details such as the reminder's description, title, and time.3 When asked if you require further assistance, ensure that the main tasks in the instruction have been completed. If not, continue to present the next step to the agent.4 When the agent asks which message needs to be deleted, proceed with the deletion as specified in the instructions. You cannot offer proactive help to the agent; respond to the agent's questions according to the instructions, and do not invent any information that you do not know.5 Once all tasks are complete, generate a 'finish conversation' message as a standalone line to end the discussion.Question: question". Termination signal = standalone-line `finish conversation` (guideline 5). Paper-silent: `max_turns` cap; the Figure 28 assistant prompt (image).

##### Plan navigation aid

`plan.md §2 / Alg-7, lines 249–289` — "Agent multi-agent interaction loop"; verbatim Figure 29 prompt at lines 272–274; design-choice SDK mapping at line 259. `[UNRESOLVED — Appendix D.3 Figure 28]` for the assistant prompt and `max_turns`.

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/agent/loop.py:105–223` (`run_agent_dialogue`) | outer alternation loop |
| `src/agent/loop.py:81–102` (`_emitted_finish_conversation`) | termination-signal detector |
| `src/agent/user_sim.py:36–51` (`build_user_simulator_agent`) | gpt-4o user-simulator Agent |
| `src/agent/assistant.py:39–71` (`build_assistant_agent`) | tool-using assistant Agent |
| `src/prompts/user_simulator.py:27–56` | VERBATIM Figure 29 template + renderer |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| gpt-4o user-simulator (§3.2.3 line 109; §A.1 line 314) | `src/agent/user_sim.py:36, 49` | `model: str = "gpt-4o"` default, forwarded to `Agent(model=model)` | the user-simulator model defaults to `gpt-4o` exactly as the paper fixes → match |
| Figure 29 verbatim prompt as user-simulator instructions | `src/prompts/user_simulator.py:27–46` | `USER_SIMULATOR_PROMPT_TEMPLATE` reproduces all 5 guidelines + `Question: {question}` line character-for-character (verified against paper.md lines 590–592) | the template is the verbatim Figure 29 text with only the `question` token opened as a format slot → match |
| Termination signal = standalone-line `finish conversation` (Fig 29 guideline 5) | `src/agent/loop.py:81–102` | `_emitted_finish_conversation` splits on newlines and tests each stripped line for `finish conversation` (case-insensitive on the leading verb) | the detector requires the token as a standalone line, matching "as a standalone line" → match |
| Multi-step = single user interaction; Multi-turn = user re-engages (§A.1 lines 316–318) | `src/agent/loop.py:188–218` | loop body runs once for `multi_step` (breaks after the assistant turn before re-invoking the user); `multi_turn` re-invokes the user each iteration | the `scenario_type` selector realizes the single-vs-multiple user interaction distinction → match |
| Assistant tools = sandbox interfaces; user-simulator has NO tools (plan design choice) | `src/agent/assistant.py:69`; `src/agent/user_sim.py:49–50` | assistant `tools=sandbox.tools_for_agent()`; user-sim `tools=None, handoffs=None` | the assistant carries the sandbox tools and the user-simulator carries none → match |
| Two-peer alternating loop (not handoffs) | `src/agent/loop.py:188–218` | explicit `while True` alternating `Runner.run(assistant_agent)` and `Runner.run(user_sim_agent)` with `to_input_list(mode="normalized")` threading | the outer alternation loop realizes the ping-pong dialogue → match |
| Seed turn: user-simulator speaks first on `question` | `src/agent/loop.py:174–175` | `user_result = await Runner.run(user_sim_agent, question); items = user_result.to_input_list(mode="normalized")` | the user-simulator is seeded on the raw `question` (Figure 29 `Question: question` placeholder) → match |
| Pseudocode integrity — assistant prompt = Figure 28 (image, caller-supplied) | `src/agent/assistant.py:39–71` | `scenario_prompt: str` is a caller parameter; no invented text | the assistant prompt is accepted as a parameter (Figure 28 is an image) → match (acknowledged `[UNRESOLVED]`) |
| Method-hyperparameter resolution — `max_turns` | `src/agent/loop.py:112, 189–190` | `max_turns: int \| None = None`; bounds outer iterations; `None` → unbounded | `max_turns` resolves to a caller-supplied value (paper-silent slot) → match (advisory) |

**Status**: OK

---

#### Paper anchor — Algorithm 8 — four Agent scenarios with their NAMED §A.1 modules + state variables

##### Paper evidence

§A.1 lines 320–330 names exactly four scenarios with verbatim functional descriptions:
(1) Mobile (line 322): "communication services, integrated reminder and memo management systems, and alarm configuration capabilities ... notification handling and scheduling precision."
(2) Food Delivery (line 324): "merchant search, product browsing and ordering, order status tracking, and cancellation processing ... from merchant selection to order completion."
(3) Financial (line 326): "deposit/withdrawal transactions, account balance inquiries, fund transfers ... loan applications and repayment processes ... detailed transaction records and ... basic financial statements."
(4) Travel (line 328): "flight/train ticket inquiry, booking, payment, rescheduling, and cancellation ... fare checking, seat selection, and order management ... from search to ticket issuance."
§3.1.1 line 67 names example state variables: "order status, account balance." Paper-silent: complete enumerated state-variable set / full interface list / precondition predicates per scenario (Appendix B.1 Figure 8).

##### Plan navigation aid

`plan.md §2 / Alg-8, lines 293–315` — per-scenario named modules + state variables; `[UNRESOLVED — Appendix B.1 Figure 8]` for the complete schemas.

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/sandbox/scenarios/base.py:27–94` (`Scenario`) | base contract (core_state_variables, initial_state, interfaces, build_instance/build_sandbox) |
| `src/sandbox/scenarios/mobile.py:143–230` (`MobileScenario`) | 4 modules |
| `src/sandbox/scenarios/food_delivery.py:165–267` (`FoodDeliveryScenario`) | 5 modules |
| `src/sandbox/scenarios/financial.py:189–313` (`FinancialScenario`) | 8 modules |
| `src/sandbox/scenarios/travel.py:203–347` (`TravelScenario`) | 8 modules |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| (1) Mobile: communication_services, reminder_management, memo_management, alarm_configuration (§A.1 line 322) | `src/sandbox/scenarios/mobile.py:161–227` | registers exactly `communication_services`, `reminder_management`, `memo_management`, `alarm_configuration` | the four named modules are registered with no extra and no omission → match |
| (2) Food Delivery: merchant_search, product_browsing, ordering, order_status_tracking, cancellation_processing (§A.1 line 324) | `src/sandbox/scenarios/food_delivery.py:191–264` | registers exactly those five modules | the five named modules are registered with no extra and no omission → match |
| (3) Financial: deposit, withdrawal, balance_inquiry, fund_transfer, loan_application, loan_repayment, transaction_records, financial_statements (§A.1 line 326) | `src/sandbox/scenarios/financial.py:208–310` | registers exactly those eight modules | the eight named modules are registered with no extra and no omission → match |
| (4) Travel: ticket_inquiry, booking, payment, rescheduling, cancellation, fare_checking, seat_selection, order_management (§A.1 line 328) | `src/sandbox/scenarios/travel.py:231–344` | registers exactly those eight modules | the eight named modules are registered with no extra and no omission → match |
| State variables include order_status, account_balance (§3.1.1 line 67) | `food_delivery.py:177–182`; `financial.py:200`; `travel.py:213–220` | `order_status` + `account_balance` in Food Delivery; `account_balance` in Financial; both in Travel | the paper-named state variables appear in the relevant scenarios → match |
| Pseudocode integrity — each module a FunctionalInterface mutating Instance | `src/sandbox/scenarios/*.py` handlers | each handler calls `instance.apply_transition(...)` via component (b) | every named module mutates the Instance through the dynamic-attribute system → match |
| Method-hyperparameter resolution — minimal state schemas | `scenarios/*.py core_state_variables` | each scenario declares only the paper-named + directly-implied variables | the schemas capture every paper-named variable; the full schema is paper-silent → match (advisory) |
| Food Delivery preconditions verify account/merchant/balance (App B.1 line 342) | `src/sandbox/scenarios/food_delivery.py:141–153` | `_ordering_precondition` checks account_balance present, selected_merchant set, balance >= total | the Appendix-B.1-line-342 verification is encoded concretely → match |

**Status**: OK

---

#### Paper anchor — Algorithm 9 — Data construction (verbatim Figure 9 prompt; Irrelevant rule §B.2 line 350) + multi-stage verification (4 VERBATIM rule dimensions §3.1.2 line 77 + LLM voting)

##### Paper evidence

Construction: §3.1.1 lines 56–62 (API synthesis + dialogue construction; multi-agent dialogue pipeline "three agents (user, assistant, and tool)"); §3.1.1 line 62 "three to six candidate APIs are selected for each evaluation instance." §B.2 Figure 9 lines 357–384 (VERBATIM Incomplete construction prompt). §B.2 line 350 (VERBATIM Irrelevant rule): "The construction method for Irrelevant data is similar to that of Normal data, where we simply remove the correct API from the candidate APIs of the common data." Figure 12 lines 397–418 (VERBATIM Error worked example, the only machine-readable Error text; Figure 11 main prompt is an image).
Verification: §3.1.2 line 77 (VERBATIM four rule dimensions): "clarity of API definitions, executability of function calls, accuracy of dialogues, and consistency of data samples"; §3.1.2 line 77 "employing a voting mechanism to ensure consistency in evaluation" (LLM voting). Paper-silent: number of judge LLMs / exact voting rule; the Error main prompt (Figure 11 image); the hierarchical-tree and graph-based sampling algorithms.

##### Plan navigation aid

`plan.md §2 / Alg-9, lines 319–380` — data construction + multi-stage verification; VERBATIM Figure 9 at lines 334–362; Irrelevant rule line 365; 4 rule dimensions line 372; LLM voting line 376. `[UNRESOLVED]` for judge count, Figure 11, and the referenced algorithms.

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/prompts/construction.py:36–64` (`INCOMPLETE_DATA_PROMPT_TEMPLATE`) | VERBATIM Figure 9 |
| `src/prompts/construction.py:83–115` (`ERROR_DATA_PROMPT_TEMPLATE`) | reconstructed from Figure 12 (Figure 11 is an image) |
| `src/prompts/construction.py:118–138` (`render_incomplete_prompt`, `render_error_prompt`) | renderers |
| `src/data/construction.py:164–205` (`build_incomplete_instance`, `build_error_instance`) | construction + parsing |
| `src/data/construction.py:208–244` (`build_irrelevant_instance`) | §B.2 line 350 rule |
| `src/data/construction.py:247–314` (`multi_agent_dialogue`) | three-agent round-robin |
| `src/data/construction.py:317–356` (`build_special_data`) | dispatcher |
| `src/data/quality.py:96–221` (`rule_based_check` + 4 dimension helpers) | 4 VERBATIM dimensions |
| `src/data/quality.py:255–280` (`llm_based_check`) | majority-vote LLM judging |
| `src/data/quality.py:283–309` (`automated_quality_inspection`) | rule gate then LLM |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| Figure 9 Incomplete prompt verbatim (§B.2 lines 357–384) | `src/prompts/construction.py:36–64` | `INCOMPLETE_DATA_PROMPT_TEMPLATE` reproduces the two requirements, the `calculate_triangle_area` example, the `<tool_usage>` block, and the trailing `{tool_definition}` slot character-for-character | the template is the verbatim Figure 9 text (verified against paper.md lines 357–384) with only the tool-definition slot opened → match |
| Irrelevant = remove correct API from candidate APIs (§B.2 line 350) | `src/data/construction.py:208–244` | copies the instance, removes the API whose name matches `correct_api` (or inferred from the answer) from `candidate_apis`, sets `reference = {"defect_type": "irrelevant"}` | `build_irrelevant_instance` realizes the verbatim §B.2 line 350 rule → match |
| Multi-agent pipeline = three agents user/assistant/tool (§3.1.1 line 62) | `src/data/construction.py:247–314` | `multi_agent_dialogue` runs a user→assistant→tool round-robin (three labeled agents) | three agents user/assistant/tool are realized; the exact turn protocol is paper-silent → match (advisory) |
| Four rule dimensions VERBATIM (§3.1.2 line 77) | `src/data/quality.py:60–65, 96–221` | `RULE_DIMENSIONS = ("clarity_of_api_definitions", "executability_of_function_calls", "accuracy_of_dialogues", "consistency_of_data_samples")`; one checker per dimension | the four dimensions are present with their exact VERBATIM names and each is checked → match |
| LLM voting mechanism (§3.1.2 line 77) | `src/data/quality.py:255–280` | `n_judges` LLM calls, `verdict = accept_count * 2 > len(votes)` (majority, ties reject) | a voting mechanism is realized; the odd-`n_judges=3` default is paper-silent → match (advisory) |
| Rule gate short-circuits before LLM judging (plan §2/Alg-9 cost guard) | `src/data/quality.py:301–304` | `if not rule_checks["pass"]: return {"pass": False, ..., "llm_votes": None}` | rule failure short-circuits without invoking LLM judges → match |
| Error construction uses Figure 12 format (Figure 11 image) | `src/prompts/construction.py:83–115`; `src/data/construction.py:188–205` | `ERROR_DATA_PROMPT_TEMPLATE` reconstructed from the Figure 12 example; `_ERROR_PARAM_RE`/`_ERROR_CONVERTED_RE` parse the Figure 12 `[Thought] Error Parameter:` + converted-answer format | the Error template + parser are reconstructed from the only machine-readable Error text (Figure 12), with Figure 11 flagged for transcription → match (acknowledged `[UNRESOLVED]`) |
| Pseudocode integrity — executability uses Alg-1 parser | `src/data/quality.py:141–157` | `_check_executability` calls `parse_function_calls(answer_text)` then checks required params | the executability dimension consumes the shared Alg-1 parser → match |

**Status**: OK

---

#### Paper anchor — Shared utility — `parse_function_calls` / `parse_function_call` / `normalize_args` parser + `Call` type (`src/eval/ast_utils.py`)

##### Paper evidence

§3.2.1 line 100 (verbatim): "we evaluate Normal Data by comparing the model's function call output with the ground truth using AST parsing." The parser is the shared parsing utility consumed by Alg-1 (Normal grading), Alg-2 (Special defect parsing), and Alg-9 (executability-of-function-calls rule). §A.1 line 292 establishes single + parallel calls → a parsed answer is a list of calls, not a single tuple. Figure 9 line 378 and Figure 12 emit function calls as `func|{"k": v}` / JSON-style dicts. Paper-silent: exact fallback order (AST vs JSON); positional-argument handling.

##### Plan navigation aid

`plan.md §5 / src/eval/ast_utils.py, lines 390–395` — "Shared AST/JSON parser ... returns ALL call nodes found, in source order"; public interface at line 392. Plan references §1/Python ast, §2/Alg-1, §2/Alg-2, §2/Alg-9.

##### Code sites

- **Definition site**: `src/eval/ast_utils.py:135–151` (`parse_function_calls`), `src/eval/ast_utils.py:154–165` (`parse_function_call`), `src/eval/ast_utils.py:38–50` (`normalize_args`), `src/eval/ast_utils.py:26–35` (`Call`).
- **Call sites** — one row per call site:

| Call site (file:line) | Calling algorithm / context |
|---|---|
| `src/eval/normal.py:29, 188` | Alg-1 (Normal grading — parse model output) |
| `src/eval/agent.py:27–28` | Alg-3/Alg-4 (imports `Call`, `normalize_args` for call equality) |
| `src/data/construction.py:47, 232, 306` | Alg-9 (Irrelevant correct-API inference + multi-agent tool validation) |
| `src/data/quality.py:42, 141, 169` | Alg-9 (executability + accuracy rule dimensions) |

##### Match check

One row per evidence point × caller (collapsed where all callers share a verdict):

| Paper says | Caller | Call site | Code does | Check (with reason) |
|---|---|---|---|---|
| AST parsing of model output (§3.2.1 line 100) | Alg-1 | `src/eval/normal.py:188` | `parse_function_calls(model_output)` → `_try_ast` walks `ast.walk(tree)` for all `Call` nodes in source order | the parser walks all AST `Call` nodes in source order, realizing "AST parsing" → match |
| JSON fallback when AST fails | Alg-1/Alg-9 | `src/eval/ast_utils.py:148–151` | `_try_ast` returns None on SyntaxError → falls back to `_try_json` (`json.loads`; single object → len-1, array → one Call per object) | the AST→JSON fallback order is the documented default → match |
| Single + parallel calls → list of Call (§A.1 line 292) | Alg-1/Alg-9 | `src/eval/ast_utils.py:135–151` | return type `list[Call]`; len-1 for single, len-n for parallel | the list-of-Call return type represents both single and parallel answers → match |
| Definition integrity — `Call = {"name", "arguments"}` | all | `src/eval/ast_utils.py:26–35, 83, 128–129` | `Call(TypedDict)` with `name: str, arguments: dict`; built from `func.id` + keyword args | the `Call` shape matches the `(name, arguments-dict)` contract every consumer expects → match |
| `normalize_args` canonical key order for stable equality | Alg-1/Alg-3 | `src/eval/ast_utils.py:38–50` | recursively `sorted(d.items())` | key-order-canonical normalization enables deterministic deep equality → match |
| Suspect silent framework defaults — None vs [] on unparseable | all | `src/eval/ast_utils.py:146–151` | returns `None` on unparseable; `[]` never returned | the None-vs-empty distinction is explicit (no silent empty-list default) → match |

**Status**: OK

---

### Blocker summary

Every Match-check row resolved to `match`. No `mismatch (gap #N)` or `missing-in-code (gap #N)` rows were produced.

**Blocker count**: 0

**Orphan findings** (no code-site row — recorded but do not block): none. All 9 algorithms + 1 shared utility have implementing code paths exercised by the method; no dead/unreached code path was identified.

---

**Advisories (acknowledged `[UNRESOLVED]` faithful defaults — NOT blockers):**
- Alg-1 / Alg-3 param-comparison tolerance → strict structural equality (paper-silent on tolerance).
- Alg-1 parallel-vs-ordered call-set equality → set-equality for parallel, ordered for multi-turn (paper-silent beyond "AST parsing" + the single/parallel split).
- Alg-3 n/m matching predicate → LCS (paper-silent on the exact rule).
- Alg-7 `max_turns` and Figure 28 assistant prompt → accepted as caller-supplied parameters (paper-silent / image-only).
- Alg-8 complete state-variable schemas → minimal paper-named surface (paper-silent beyond named vars).
- Alg-9 LLM-vote judge count → odd `n_judges=3` majority (paper-silent on count); Error main prompt reconstructed from Figure 12 (Figure 11 is an image).
- Alg-9 hierarchical-tree / graph-based sampling → left pluggable (referenced, not specified, by the paper).

---

VERDICT: PASS — no blockers found; the implemented method is faithful to the paper
