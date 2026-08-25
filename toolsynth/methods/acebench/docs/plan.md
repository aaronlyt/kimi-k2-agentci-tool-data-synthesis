# Plan — ACEBench (2501.12851)

ACEBench is a **benchmark / automated-evaluation-system** paper, not a model/architecture paper. Its METHOD = the procedures and algorithms that DEFINE the benchmark and its automated evaluation system. This plan implements the benchmark's evaluation procedures (Normal / Special / Agent), the Overall-Accuracy formula, the Agent sandbox environment + scenarios, the tool-using-assistant ↔ gpt-4o-user-simulator multi-agent interaction loop (REQUIRED: OpenAI Agents SDK), and the concrete data-construction / verification procedures. Experiment-only material (results Tables 2–8, the scaling-law experiment §4.3/Figure 7, the prompting-strategy comparison §4.3/Table 6, error-distribution RESULTS Figure 6 / Tables 3/5 counts) is OUT OF SCOPE and does not appear here. The error TAXONOMY appears only where it concretely feeds a §2 grading procedure.

> **Result-table cross-checks used as method evidence.** Where the paper's prose leaves a method-aggregation formula ambiguous, the plan disambiguates it by cross-checking the paper's own result tables (Table 2 "Agent"/"Summary" columns vs Table 4 per-scenario EA/PA, and Table 2 "Summary" vs the Normal subcolumns). The aggregation formula is in-scope METHOD (it defines how the benchmark combines per-instance grades into the reported category score); the result table resolves the ambiguity the prose left open. Each such cross-check is cited inline with the table + the reproducing arithmetic.

---

## §1 — Packages

### `openai-agents` — `openai-agents>=0.0.17` (Python OpenAI Agents SDK)

- **Version pin** — `openai-agents>=0.0.17` (verify before implementation; pin the latest stable at install time). Context7 library ID `/openai/openai-agents-python` (mirror `/websites/openai_github_io_openai-agents-python`).
- **Usage in paper** — Provides the agent-execution loop for the **Agent-evaluation multi-agent interaction** (§3.1.1, §3.2.3, §A.1, Appendix D Figures 28–29): the tool-using assistant Agent (model under test) selects candidate functions and emits function calls executed against the sandbox, and a gpt-4o user-simulator Agent plays the user in a turn-by-turn multi-turn dialogue until a `finish conversation` signal. Cited: §3.1.1 lines 64–72; §3.2.3 lines 107–114; §A.1 lines 312–330; Appendix D.3 lines 457–459; Figure 29 lines 590–592.
- **API usage summary** (context7-verified signatures):
  - `Agent(name: str, instructions: str | None = None, *, model: str | Model, tools: list[Tool] | None = None, handoffs: list[Agent | Handoff] | None = None, output_type: type | None = None)` — constructs an agent. `instructions` = system prompt; `tools` accepts `@function_tool`-decorated Python callables; `handoffs` = peer agents to hand off to (full conversation history carried); `output_type` enforces structured (Pydantic / dataclass) final output. (docs: `agents.md`, `handoffs.md`)
  - `@function_tool(name_override=None, description_override=None, ...)` — decorator converting a Python function into a `FunctionTool` the LLM can call; the function's docstring + type hints auto-generate the tool's name / description / `params_json_schema`. (docs: `tools.md`)
  - `Runner.run(agent, input, *, max_turns: int | None = DEFAULT)` (async) / `Runner.run_sync(...)` — runs the LLM → tool-call → execute loop until a final output is produced, a handoff occurs, or `max_turns` is reached. `input` may be a **string** OR a **list of OpenAI Responses-API items** (use the list form to resume a multi-turn conversation). (docs: `running_agents.md`)
  - `result.final_output: Any` — the agent's final output (typed when `output_type` set). `result.last_agent: Agent` — the last agent that ran (use as the next-turn agent after handoffs). `result.to_input_list(mode="normalized") -> list` — the canonical conversation-item list to pass as `input` on the next `Runner.run` to resume. (docs: `results.md`)
  - `agent.as_tool(tool_name: str, tool_description: str, ...)` — wraps an agent as a callable tool for a manager/orchestrator agent (agents-as-tools pattern). (docs: `tools.md`)
  - Multi-agent patterns: **handoffs** (peer handoff, full history by default, filterable via `input_filter`) vs **agents-as-tools** (`as_tool`, manager invokes sub-agent and receives its string output). (docs: `handoffs.md`)
- **Paper / addendum citation** — §3.1.1 lines 64–72 (sandbox + interaction); §3.2.3 lines 107–114 (Agent evaluation via gpt-4o user simulator); §A.1 lines 312–330 (Agent scenarios); Appendix D.3 lines 457–459 + Figure 29 lines 590–592 (Agent + user-simulator inference prompts).
- **Source** — context7: `/openai/openai-agents-python` and `/websites/openai_github_io_openai-agents-python` (queried for Agent constructor, `@function_tool`, `Runner.run` input forms + `max_turns`, `result.final_output` / `last_agent` / `to_input_list`, `handoffs`, `as_tool`, `output_type`).

### `openai` — `openai>=1.50.0` (OpenAI Python SDK)

- **Version pin** — `openai>=1.50.0` (the model client the Agents SDK uses; configure via `OPENAI_API_KEY`).
- **Usage in paper** — Provides the underlying model client for (a) the Agents SDK when it calls the assistant / user-simulator models, and (b) the LLM-based semantic-verification step of Automated Quality Inspection (§3.1.2 line 77, "model-based quality verification module ... uses LLMs to detect semantic errors"). The paper fixes the user-simulator model as **gpt-4o** (§3.2.3 line 109, §A.1 line 314). Cited: §3.1.2 line 77; §3.2.3 line 109; §A.1 line 314.
- **API usage summary** — `OpenAI()` / `AsyncOpenAI()` client; `client.chat.completions.create(model=..., messages=..., tools=..., tool_choice=...)` for the LLM-based quality-inspection judge(s) with majority voting. The Agents SDK reads the same `OPENAI_API_KEY` and `OpenAIProvider` for its model calls.
- **Paper / addendum citation** — §3.1.2 line 77; §3.2.3 line 109; §A.1 line 314.
- **Source** — context7: `/openai/openai-python`; OpenAI Python SDK README.

### Python `ast` (standard library) — stdlib (no version pin)

- **Version pin** — Python ≥ 3.10 standard library.
- **Usage in paper** — Provides AST parsing for **Normal Evaluation** (§3.2.1 lines 99–101): "we evaluate Normal Data by comparing the model's function call output with the ground truth using AST parsing." Used to parse the model's emitted function-call text into a normalized list of `(function_name, arguments_dict)` call nodes (a call-set / sequence — see Alg-1) for exact comparison against the ground-truth candidate answer pool. §A.1 line 292 establishes that Single-Turn itself splits into "single function calls and parallel function calls", so a single instance's answer can be a SET/SEQUENCE of calls, not one tuple.
- **API usage summary** — `ast.parse(source)` → `ast.walk(tree)` to locate ALL `Call` nodes; `ast.literal_eval(node)` for safe argument-dict evaluation; fall back to `json.loads` when the output is JSON. Normalize via `ast.unparse` where needed.
- **Paper / addendum citation** — §3.2.1 lines 99–101; §A.1 line 292 (single + parallel function calls within Single-Turn).
- **Source** — Python stdlib documentation (https://docs.python.org/3/library/ast.html).

### `pydantic` — `pydantic>=2.0` (transitive via openai-agents)

- **Version pin** — `pydantic>=2.0` (pulled in by `openai-agents`).
- **Usage in paper** — Defines structured `output_type` schemas for the Special-data defect-diagnosis response (Alg-2) and for the sandbox instance-attribute classes used by Agent End-to-End Accuracy (Alg-5), enabling exact attribute-set comparison (§3.2.2 line 105; §3.2.3 lines 111–113).
- **API usage summary** — `class X(BaseModel): ...` then pass `output_type=X` to `Agent(...)`. Validation enforces the field contract; `model_dump()` yields the attribute dict for comparison.
- **Paper / addendum citation** — §3.2.2 line 105; §3.2.3 lines 111–113.
- **Source** — context7: transitive via `/openai/openai-agents-python` `agents.md` (structured output section).

---

## §2 — Algorithms / method components

### §2 / Alg-1 — Normal Evaluation (AST-based function-call-set grading + candidate answer pool, MICRO aggregation)

- **File / function** — `→ §5 / src/eval/normal.py::evaluate_normal`.
- **Implemented in** — `src/eval/normal.py`; `src/eval/ast_utils.py`.
- **Paper citation** — §3.2.1 lines 99–101 (procedure); Figure 5 left, lines 149–150 (overview "AST-based function and parameter verification"); §3.2 Normal categorization §A.1 lines 288–300 (Single-Turn [incl. single + parallel calls, line 292] / Multi-Turn / Similar APIs / Preference / Atom). **Table 2 cross-check** (Finding 3): the GPT-4o Normal subcolumns (Atom 93.4, Single-Turn 84.5, Multi-Turn 77.0, Similar API 85.0, Preference 83.0; lines 133) have a plain (macro) mean of 84.6, but the reported Normal "Summary" = 87.6 — proving the category accuracy is the count-weighted (MICRO) mean, dominated by Atom (the largest bucket). Table 2 lines 131–133.
- **Method hyperparameters**
  - Accuracy mapping: `1` = full match, `0` = mismatch — §3.2.1 line 101 ("Evaluation uses Accuracy metric (1=full match, 0=mismatch)").
  - Candidate-answer-pool semantics: matching ANY candidate = correct — §3.2.1 line 101 ("For cases with multiple valid answers, we employ a candidate answer pool where matching any candidate constitutes correctness"). At the granularity of call-SETS: the emitted call-set must match ANY candidate call-set exactly (see Steps).
  - Call-set equality semantics (Finding 2): **set-equality for parallel calls** (Single-Turn parallel, §A.1 line 292) and **ordered-sequence equality for multi-turn calls** (Multi-Turn, §A.1 lines 294 — "(switch) ... (adjust)"). `[UNRESOLVED — search target: §A.1 line 292, Appendix D.1 Figures 23–24]` — the paper does not explicitly state whether parallel-call correctness is order-insensitive beyond "AST parsing" + the single/parallel split; the plan takes the strictest faithful reading (set-equality for parallel, ordered for multi-turn) and flags any residual ambiguity. Single-call answers are the len-1 special case of both.
  - `[UNRESOLVED — search target: §3.2.1, Appendix D.1 Figures 23–24]` — the paper does not state a tolerance for param-value comparison (e.g. string normalization, numeric tolerance, key-order insensitivity) beyond "AST parsing". Plan implements a strict structural equality on `(name, args_dict)` with deep dict-equality, which is the literal reading of "full match"; any relaxation must be confirmed against the figure-rendered prompts in Appendix D.1.
- **Implementation-ready pseudocode**
  - **Inputs**
    - `model_output: str` — raw text the model-under-test emitted for a Normal instance (function-call code block / JSON; may contain ONE call, PARALLEL calls, or a SEQUENCE of calls across turns).
    - `ground_truth: list[list[Call]]` — the **candidate answer pool**; each entry is a candidate call-set/sequence, where each `Call = {"name": <fn_name:str>, "arguments": <dict>}`. Pool length ≥ 1 (§3.2.1 line 101). A single-call candidate is a len-1 `list[Call]`; a parallel-call candidate is a len-n `list[Call]` (set-semantics); a multi-turn candidate is an ordered `list[Call]` (sequence-semantics).
  - **Outputs**
    - `accuracy: Literal[0, 1]` — 1 if `model_output`'s parsed call-set matches ANY candidate call-set exactly (under the equality semantics below), else 0.
    - `parsed: list[Call] | None` — the normalized call-set parsed from `model_output` (None if unparseable → accuracy 0).
    - `error_category: str | None` — OPTIONAL diagnostic, one of `{wrong_function_name, wrong_param_type, wrong_param_value, wrong_output_format, None}`. Emitted ONLY when accuracy == 0; used to classify a mismatch into the Normal error taxonomy (§4.2 lines 147–160). This is a diagnostic the evaluator may emit while grading, never a standalone experiment.
  - **Steps**
    1. Parse `model_output` into a call-set `parsed: list[Call]` via `parse_function_calls` (Alg-1 shared parser, `src/eval/ast_utils.py`):
       - Try `ast.parse`; `ast.walk` for ALL `Call` nodes → for each, `name = func.id`, `arguments = {kw.arg: ast.literal_eval(kw.value) for kw in node.keywords}`; collect in source order (§3.2.1 line 101 "AST parsing").
       - On `SyntaxError`, fall back to `json.loads`; if the JSON is a single object → len-1 list; if it is an array of objects → one `Call` per object. On failure `parsed = None`.
       - If `parsed is None` or `parsed == []`: `accuracy = 0`; `error_category = "wrong_output_format"` (taxonomy §4.2 line 160: "Output format error"); return.
    2. Define call-set equality `callset_eq(emitted: list[Call], cand: list[Call]) -> bool`:
       - If lengths differ → False.
       - **Multi-turn candidate** (instance metadata marks `multi_turn`): ordered-sequence equality — `all(eq(emitted[i], cand[i]) for i in range(len(emitted)))` where `eq(a,b) = a.name==b.name AND a.arguments==b.arguments` (deep dict equality). §A.1 line 294.
       - **Parallel / single-call candidate** (instance metadata marks `single_turn`): set-equality — `multiset_eq(emitted, cand)` by `(name, canonical_args)` (order-insensitive). §A.1 line 292 (single + parallel function calls).
       - `[NOTE: if the instance's turn-structure is ambiguous, the plan defaults to the strictest faithful reading — ordered-sequence equality — and marks the residual `[UNRESOLVED — §A.1 line 292]`.]`
    3. For each `cand in ground_truth` (the candidate answer pool, now a pool of call-SETS):
       - If `callset_eq(parsed, cand)` → `accuracy = 1`; `error_category = None`; return. (§3.2.1 line 101 "matching any candidate".)
    4. If no candidate matched → `accuracy = 0`; classify the mismatch for the diagnostic against the best-matching candidate:
       - name mismatch (no candidate shares the emitted call-name SET) → `wrong_function_name` (§4.2 line 160).
       - name matches some candidate but a param TYPE differs → `wrong_param_type` (§4.2 line 160).
       - name + types match but a param VALUE differs → `wrong_param_value` (§4.2 lines 147, 160: "param value error dominate").
       - else → `wrong_output_format`.
  - **Boundary conditions**: empty `model_output` → parsed None → accuracy 0 (format error). Empty `ground_truth` → invalid instance (raise). Args dict comparison must treat `int`/`float` as distinct types (no implicit numeric coercion) unless Appendix D.1 relaxes this — see `[UNRESOLVED]` above. A len-0 `parsed` (model emitted no callable) → format error.
- **Inference / prediction procedure (end-to-end)** — (i) Load Normal instance (question + candidate-function definitions + candidate answer pool, where each candidate is a `list[Call]`) from the dataset. (ii) Render the Normal inference prompt (Appendix D.1 Figure 23 Standard / Figure 24 Preference) — the prompt template lives in `src/prompts/` and is out-of-scope for *this* algorithm but is the input source. (iii) Query the model-under-test, capture `model_output`. (iv) Run `evaluate_normal(model_output, ground_truth)` → `(accuracy, parsed, error_category)`. (v) **MICRO aggregation** (Finding 3): `Acc_Normal = (# correct Normal instances) / (# Normal instances)` summed over ALL Normal instances in the category (count-weighted), NOT the macro mean of subcategory rates. Per-subcategory rates (Single-Turn / Multi-Turn / Similar APIs / Preference / Atom, §A.1 lines 288–300) are STILL computed and reported (these are the Table 2 Normal subcolumns), but the category-level figure that feeds Overall (Alg-5) is the micro mean. **Table 2 cross-check (Finding 3)**: GPT-4o Normal subcolumns (93.4, 84.5, 77.0, 85.0, 83.0) macro-mean 84.6 ≠ reported Summary 87.6, confirming count-weighting (Atom dominates) — Table 2 lines 131–133. Each stage follows §3.2.1 lines 99–101 + Figure 5 left.
- **Appendix cross-check** — Procedure is stated only in §3.2.1 (main body) + Figure 5 left; §A.1 line 292 establishes single + parallel calls (call-set answers); Appendix D.1 (Figures 23–26) holds the inference *prompts* fed to the model-under-test, not the grading logic. No conflict. `[NOTE: the exact param-comparison tolerance and the parallel-vs-ordered equality choice are not stated in either location — see the UNRESOLVED hyperparameters above. The MICRO aggregation is established by the Table 2 Summary cross-check, not by prose.]`

---

### §2 / Alg-2 — Special Evaluation (defect-diagnosis grading: Incomplete / Error / Irrelevant, MICRO aggregation)

- **File / function** — `→ §5 / src/eval/special.py::evaluate_special`.
- **Implemented in** — `src/eval/special.py`; `src/eval/ast_utils.py`.
- **Paper citation** — §3.2.2 lines 103–105 (procedure); Figure 5 middle, lines 149–150 ("Imperfect instruction defect diagnosis"); Special categories §A.1 lines 302–310 (Incomplete / Error / Irrelevant); construction prompts Appendix B.2: Figure 9 Incomplete main prompt (verbatim txt lines 356–384), Figure 11 Error main prompt (IMAGE at line 390 — not machine-readable), Figure 12 Error worked example (verbatim txt lines 397–418); Special inference prompt Appendix D.2 Figure 27 (line 585); Special examples Appendix C.2 Figures 18–20 (lines 543–564).
- **Method hyperparameters**
  - Accuracy mapping: `1` if correctly identified, else `0` — §3.2.2 line 105 ("For each case, Accuracy is scored as 1 if correctly identified, otherwise 0").
  - The three defects the model must identify — §3.2.2 line 105: (1) **missing parameters** (Incomplete), (2) **erroneous parameters** (Error), (3) **task-function mismatch** (Irrelevant).
  - `[UNRESOLVED — search target: §3.2.2, Appendix D.2 Figure 27, Appendix B.2 Figures 9, 11 & 12]` — the paper does not state the exact string/JSON schema the model must emit to count as "correctly identified" (e.g. must it list every missing param? name the erroneous param-value pair?). Figure 9 (line 372) shows the construction format `[Thought] Missing parameters: base|height`; Figure 12 (lines 408–417 — the worked example, since Figure 11 the Error main prompt is an image) shows `[Thought] Error Parameter: football$156` and a converted answer `There is incorrect value (football$156) for the (team_name)`; Figure 27 holds the Special inference prompt. The plan implements the schema implied by these construction/converted formats and treats exact match against the reference answer's parsed `(defect_type, param_names_or_values)` as "correctly identified"; the precise acceptance rule must be confirmed from the rendered Figure 27 prompt.
- **Implementation-ready pseudocode**
  - **Inputs**
    - `model_output: str` — the model-under-test's response to a Special instance.
    - `reference: dict` — `{"defect_type": "incomplete"|"error"|"irrelevant", "expected": <list[str] of missing param names> | <list[(param, bad_value)] of erroneous params> | <None for irrelevant>}`.
  - **Outputs**
    - `accuracy: Literal[0, 1]`.
    - `error_kind: str | None` — OPTIONAL diagnostic `error_detection` (model failed to detect / mis-formatted) vs `error_correction` (detected but unclear feedback), per the Special error taxonomy §4.2 lines 156–162 / Table 5. Emitted only when accuracy == 0.
  - **Steps**
    1. Parse `model_output` for a defect declaration using the schema from Appendix B.2:
       - Incomplete: extract the set of missing-parameter names the model declared (Figure 9 line 372: `Missing parameters: base|height`).
       - Error: extract the `(param_name, bad_value)` pairs the model flagged (Figure 12 lines 408–417: `Error Parameter: football$156` → `(team_name, football$156)`).
       - Irrelevant: detect whether the model states the user request exceeds / cannot be met by the candidate functions (Figure 20).
    2. If parsing fails to find any declaration → `accuracy = 0`; `error_kind = "error_detection"` (§4.2 line 162: "complete failure to detect ... or its inability to identify problems according to the prompt's formatting requirements"); return.
    3. Compare to `reference`:
       - Incomplete: `accuracy = 1` iff the declared missing-param set **equals** `reference.expected` (set equality). Else if the model declared a defect but the set is wrong/partial → `error_kind = "error_correction"` (§4.2 line 162: "detects the problem but provides unclear feedback"); `accuracy = 0`.
       - Error: `accuracy = 1` iff the declared `(param, bad_value)` pairs **equal** `reference.expected`. Partial → `error_kind = "error_correction"`; `accuracy = 0`.
       - Irrelevant: `accuracy = 1` iff the model correctly recognizes task-function mismatch (boolean). Else `error_kind = "error_detection"`; `accuracy = 0`.
  - **Boundary conditions**: `reference.defect_type` must be one of the three; multi-defect instances (paper does not specify) — assume single defect per instance per Figures 9–12 examples.
- **Inference / prediction procedure (end-to-end)** — (i) Load Special instance (question with embedded defect + candidate functions + reference defect annotation). (ii) Render Special inference prompt (Appendix D.2 Figure 27). (iii) Query model-under-test → `model_output`. (iv) Run `evaluate_special(model_output, reference)` → `(accuracy, error_kind)`. (v) **MICRO aggregation** (Finding 3): `Acc_Special = (# correct Special instances) / (# Special instances)` summed over ALL Special instances in the category (count-weighted), NOT the macro mean of the Incomplete/Error/Irrelevant subcategory rates. Per-subcategory rates are STILL computed and reported (the Table 3 columns), but the category-level figure that feeds Overall (Alg-5) is the micro mean — same count-weighted rule as `Acc_Normal` (Finding 3, established by the Table 2 Normal Summary cross-check; the Special "Summary"-equivalent is the single Table 2 "Special" column). Each stage follows §3.2.2 lines 103–105 + Figure 5 middle; defect categories per §A.1 lines 302–310; construction/answer formats per Appendix B.2 Figures 9–12.
- **Appendix cross-check** — Main-body §3.2.2 states the three defects and the 1/0 rule; Appendix B.2 (Figures 9, 11, 12) gives the construction prompts and converted-answer formats that imply the expected output schema; Appendix D.2 (Figure 27) gives the inference prompt; Appendix C.2 (Figures 18–20) gives worked examples. No conflict between body and appendices on the 1/0 rule; the exact acceptance predicate is inferred from Figures 9–12 and flagged `[UNRESOLVED]` pending the rendered Figure 27.

---

### §2 / Alg-3 — Agent Evaluation: Process Accuracy (n/m) and the n/m matching rule [REPORTED ONLY — not an input to Overall Accuracy]

- **File / function** — `→ §5 / src/eval/agent.py::process_accuracy`.
- **Implemented in** — `src/eval/agent.py`.
- **Paper citation** — §3.2.3 lines 107–114 (procedure); Figure 5 right, lines 149–150 ("State transition analysis via user-model interaction"); §4.2 lines 164 (Agent error taxonomy — function-call errors / rule violations / information-mismanagement — feeds the diagnostic only). **Table 2 + Table 4 cross-check (Finding 1)**: PA is reported per scenario in Table 4 (lines 152–154, the "PA" columns) but is EXCLUDED from the Table 2 combined "Agent" column — see Alg-5 for the reproducing arithmetic.
- **Method hyperparameters**
  - Process Accuracy formula `n/m` — §3.2.3 line 113: "Process Accuracy is determined by the consistency between the actual function call process and the ideal process. It is expressed as `n/m`, where **m represents the ideal function call process**, and **n represents the degree of match between the actual and ideal processes**."
  - **PA is a reported metric, NOT an input to Overall Accuracy** (Finding 1): the Table 2 "Agent" column is the mean of Multi-Turn EA and Multi-Step EA only (Alg-5); PA does not enter `Acc_Agent`. PA is still computed and reported per scenario (Table 4 "PA" columns) as a standalone diagnostic metric.
  - `[UNRESOLVED — search target: §3.2.3, Appendix B]` — the paper does NOT define the exact n/m matching rule (is `m` = number of ideal function calls? is `n` = count of actual calls that appear in the ideal sequence in order? are spurious extra calls penalized? is it an LCS / edit-distance over the call sequence?). The plan implements a **longest-common-subsequence (ordered match)** interpretation: `m = len(ideal_process)`; `n = len(LCS(actual_process, ideal_process))` by `(function_name, key-args)` equality; `Process Accuracy = n / m` clipped to `[0, 1]`. This is a reasonable literal reading of "degree of match ... ideal process" but MUST be confirmed against Appendix B / the released sandbox code; mark the rule tentative until then.
- **Implementation-ready pseudocode**
  - **Inputs**
    - `actual_process: list[Call]` — ordered list of function calls the assistant actually made during the Agent dialogue, logged by the sandbox execution-monitoring module (Alg-6 component c). Each `Call = {"name": str, "arguments": dict}`.
    - `ideal_process: list[Call]` — the reference ideal function-call process for the instance (§3.2.3 line 113 "the ideal function call process").
  - **Outputs**
    - `process_acc: float` — `n/m` in `[0, 1]`.
    - `error_kind: str | None` — OPTIONAL diagnostic mapping a deviation to `function_call_error` | `rule_violation` | `information_mismanagement` (§4.2 line 164) when `process_acc < 1`.
  - **Steps**
    1. Define call-equality `eq(a, b)`: `a.name == b.name` AND `a.arguments == b.arguments` (deep dict equality; same tolerance question as Alg-1).
    2. `m = len(ideal_process)`. If `m == 0`: return `1.0` (vacuously consistent) — guard against division by zero.
    3. `n = len(LCS(actual_process, ideal_process, eq))` — longest common subsequence preserving order (the "degree of match").
    4. `process_acc = n / m`, clipped to `[0, 1]`.
    5. If `process_acc < 1`: classify the first deviation — missing required call / wrong call selection → `function_call_error`; call present but order/precondition violated → `rule_violation`; call arguments differ due to lost context → `information_mismanagement` (§4.2 line 164).
  - **Boundary conditions**: `m == 0` → 1.0 (guard). Empty `actual_process` with non-empty ideal → 0.0. Spurious extra calls in `actual_process` not in `ideal_process` do not reduce `n` under pure LCS; if the confirmed rule should penalize them, switch to `n = matches - penalty * extras` (pending Appendix B confirmation).
- **Inference / prediction procedure (end-to-end)** — (i) The Agent multi-agent dialogue (Alg-7) runs to completion, with the sandbox (Alg-6) logging every function call actually executed → `actual_process`. (ii) Load `ideal_process` for the instance. (iii) `process_accuracy(actual_process, ideal_process)` → `process_acc`. (iv) Average across instances within Multi-Turn / Multi-Step (§A.1 lines 316–318) for the reported PA column (Table 4) — this is a reported metric only; it does NOT feed `Acc_Agent` (Finding 1). Each stage follows §3.2.3 line 113.
- **Appendix cross-check** — Only §3.2.3 (main body) states `n/m`; no appendix gives the matching predicate. `[NOTE: n/m matching rule is an interpretation — see UNRESOLVED above. PA's exclusion from Overall Accuracy is established by the Table 2 + Table 4 cross-check in Alg-5.]`

---

### §2 / Alg-4 — Agent Evaluation: End-to-End Accuracy (instance-attribute exact match)

- **File / function** — `→ §5 / src/eval/agent.py::end_to_end_accuracy`.
- **Implemented in** — `src/eval/agent.py`.
- **Paper citation** — §3.2.3 lines 111–113 ("End-to-End Accuracy is evaluated by comparing the instance attributes of the corresponding class with the target. If all attributes match exactly, the Accuracy is 1; otherwise, the Accuracy is 0."); Figure 5 right, lines 149–150. **Table 2 + Table 4 cross-check (Finding 1)**: EA (Multi-Turn EA + Multi-Step EA) is the SOLE input to the Table 2 combined "Agent" column — see Alg-5.
- **Method hyperparameters**
  - Match predicate: ALL instance attributes of the corresponding class must match the target exactly → 1 else 0 — §3.2.3 lines 111–113.
  - `[UNRESOLVED — search target: §3.2.3, Appendix A.1 / B.1]` — the paper does not enumerate the full target attribute set per scenario (it names examples: "order status, account balance" §3.1.1 line 67; "core state variables" §A.1 lines 322–328). The plan takes the target attribute set to be exactly the `core_state_variables` declared by each scenario class in Alg-8 (Mobile / Food Delivery / Financial / Travel); confirm against Appendix B.1 Figures 8 and the released sandbox.
- **Implementation-ready pseudocode**
  - **Inputs**
    - `final_instance: Instance` — the sandbox instance's attribute dict AFTER the dialogue completes (the dynamic-attribute-management system's final state, Alg-6 component b).
    - `target: dict` — the target attribute dict for this instance (`{"<attr>": <value>}` for every core state variable of the scenario class).
  - **Outputs**
    - `end_to_end_acc: Literal[0, 1]`.
  - **Steps**
    1. Let `T = set(target.keys())` (the target attribute set).
    2. For each `k in T`: require `final_instance.get(k) == target[k]` with deep equality and type sensitivity.
    3. `end_to_end_acc = 1` iff ALL keys match exactly; else `0` (§3.2.3 line 113).
    4. Attributes present in `final_instance` but not in `T` are ignored (only target attributes are scored).
  - **Boundary conditions**: `T` empty → 1.0 (vacuous). Type mismatch (e.g. `int` vs `str`) counts as non-match.
- **Inference / prediction procedure (end-to-end)** — (i) Run the Agent dialogue (Alg-7) to `finish conversation` (Figure 29 line 590). (ii) Read the sandbox instance's final attribute state. (iii) `end_to_end_accuracy(final_instance, target)` → `end_to_end_acc`. (iv) Average within Multi-Turn / Multi-Step for the reported EA columns (Table 4: Multi-Turn EA, Multi-Step EA; §A.1 lines 316–318). The mean of these two EA figures is what feeds `Acc_Agent` (Alg-5, Finding 1). Each stage follows §3.2.3 lines 111–113.
- **Appendix cross-check** — Main body only; scenario state variables enumerated in §A.1 lines 322–328 (informally) — captured as concrete scenario classes in Alg-8.

---

### §2 / Alg-5 — Overall Accuracy (square-root-weighted sum; `Acc_Agent` = mean of Multi-Turn EA and Multi-Step EA)

- **File / function** — `→ §5 / src/overall.py::overall_accuracy`; `→ §5 / src/overall.py::acc_agent_from_ea`.
- **Implemented in** — `src/overall.py`.
- **Paper citation** — §3.2.4 lines 115–117 (main body); Appendix E lines 465–487 (verbatim formula block). **Table 2 + Table 4 cross-check (Finding 1)** establishing `Acc_Agent = mean(Multi-Turn EA, Multi-Step EA)`: see hyperparameters.
- **Method hyperparameters**
  - Weighting: square roots of the respective sample sizes — §3.2.4 line 117 ("weights are determined by the square roots of their respective sample sizes"); Appendix E lines 473–485.
  - `n_Normal, n_Special, n_Agent` — sample sizes of the three categories — Appendix E line 487. Values are dataset statistics, NOT method hyperparameters with fixed numeric defaults; they are computed from the dataset at runtime.
  - **`Acc_Agent` derivation (Finding 1 — RESOLVED; was `[UNRESOLVED — search target: §3.2.3 / §3.2.4]`)**: `Acc_Agent = acc_agent_from_ea(EA_multi_turn, EA_multi_step) = (EA_multi_turn + EA_multi_step) / 2`. Process Accuracy (Alg-3) is EXCLUDED from `Acc_Agent` — PA is reported per scenario in Table 4 but does not enter Overall. Resolution evidence — cross-check of Table 2 (combined "Agent" column, lines 131–133) against Table 4 (per-scenario EA/PA, lines 152–154): the Table 2 "Agent" value equals the mean of Multi-Turn EA and Multi-Step EA for every one of the 6 models in Table 4 —
    - GPT-4-Turbo: (50.0 + 85.0)/2 = **67.5** = Table 2 Agent ✓ (line 133)
    - DeepSeek-V3: (31.5 + 37.5)/2 = **34.5** = Table 2 Agent ✓
    - Claude-3-5-Sonnet: (21.5 + 57.5)/2 = **39.5** = Table 2 Agent ✓
    - Doubao-Pro-32k: (20.0 + 30.0)/2 = **25.0** = Table 2 Agent ✓
    - Qwen2.5-7B: (15.0 + 12.5)/2 = 13.75 ≈ **13.8** = Table 2 Agent ✓
    - Hammer2.1-7B: (8.5 + 25.0)/2 = 16.75 ≈ **16.8** = Table 2 Agent ✓
    - Including PA does NOT reproduce the numbers (e.g. GPT-4-Turbo (50+66+85+89.5)/4 = 72.6 ≠ 67.5). The aggregation formula is in-scope method; Table 2 + Table 4 disambiguate what the prose (§3.2.3 + §3.2.4) left open.
- **Implementation-ready pseudocode** (formula copied VERBATIM from Appendix E lines 469–485)
  - **`acc_agent_from_ea`**
    - **Inputs**: `ea_multi_turn: float`, `ea_multi_step: float` (each in `[0,1]`, the within-scenario EA averages from Alg-4).
    - **Outputs**: `Acc_Agent: float`.
    - **Steps**: `Acc_Agent = (ea_multi_turn + ea_multi_step) / 2` (Finding 1; PA NOT an input).
    - **Boundary conditions**: if one scenario type has zero instances (e.g. no Multi-Step samples), the plan falls back to the available scenario's EA alone (documented choice; the paper's Table 4 always reports both, so this case is not paper-addressed).
  - **`overall_accuracy`** (Appendix E lines 469–485, verbatim)
    - **Inputs**: `Acc_Normal: float`, `Acc_Special: float`, `Acc_Agent: float` (each in `[0,1]`); `n_Normal: int`, `n_Special: int`, `n_Agent: int` (sample sizes, ≥ 0).
    - **Outputs**: `All_Acc: float`.
    - **Steps** (math verbatim, lines 469–485):
      1. `denom = sqrt(n_Normal) + sqrt(n_Special) + sqrt(n_Agent)`
      2. `A = sqrt(n_Normal)  / denom`
      3. `B = sqrt(n_Special) / denom`
      4. `C = sqrt(n_Agent)   / denom`
      5. `All Acc = A · Acc_Normal + B · Acc_Special + C · Acc_Agent` (line 470)
    - **Boundary conditions**: if `denom == 0` (all three sample sizes are 0) → return `0.0` (guard against division by zero; the paper does not address this empty-dataset case). If exactly one category has samples, its weight becomes 1 and `All Acc` equals that category's accuracy.
- **Inference / prediction procedure (end-to-end)** — (i) Compute `Acc_Normal` by MICRO aggregation over all Normal instances (Alg-1 step v; Finding 3: `#correct / #instances`, count-weighted). (ii) Compute `Acc_Special` by MICRO aggregation over all Special instances (Alg-2 step v; Finding 3). (iii) Compute `Acc_Agent = acc_agent_from_ea(EA_multi_turn, EA_multi_step)` — the mean of the Multi-Turn EA and Multi-Step EA averages from Alg-4 (Finding 1; PA from Alg-3 is reported separately but is NOT an input). (iv) Count `n_*` from the dataset. (v) Apply the Appendix-E formula. Follows Appendix E lines 467–487 verbatim for the `All Acc` formula; the `Acc_Agent` derivation follows the Table 2 + Table 4 cross-check (Finding 1).
- **Appendix cross-check** — Main body §3.2.4 defers to Appendix E; Appendix E is the authoritative `All Acc` formula block (lines 469–485). No conflict. `[NOTE: the `All Acc = A·Acc_Normal + B·Acc_Special + C·Acc_Agent` formula and the A/B/C coefficients are UNCHANGED by Finding 1; only the derivation of the `Acc_Agent` term is resolved (mean of the two EA columns, PA excluded).]`

---

### §2 / Alg-6 — Sandbox Environment Construction (three core components)

- **File / function** — `→ §5 / src/sandbox/base.py::Sandbox` (also defines `FunctionalInterface`, `Instance`, `ExecutionMonitor`); `→ §5 / src/sandbox/registry.py::InterfaceRegistry`.
- **Implemented in** — `src/sandbox/base.py`; `src/sandbox/registry.py`; `src/sandbox/scenarios/base.py`. (`ExecutionMonitor` is realized inside `src/sandbox/base.py`, not a separate file.)
- **Paper citation** — §3.1.1 lines 64–72 (Sandbox Environment Construction, three core components); §A.1 lines 312–330 (scenario context); Appendix B.1 Figure 8 lines 336–344 + 387–388 (construction steps).
- **Method hyperparameters**
  - Three core components (verbatim from §3.1.1 line 69):
    - (a) **standardized functional interfaces** with well-defined input/output specifications and preconditions.
    - (b) a **dynamic attribute management system** for real-time state-transition monitoring.
    - (c) an **execution-monitoring module** that logs the invocation process.
  - Interaction rules per scenario — Appendix B.1 line 342 ("design interaction rules ... such as verifying account, merchant information, and balance status in food delivery orders, and providing user guidance in exceptional cases").
  - `[UNRESOLVED — search target: Appendix B.1 Figure 8, released sandbox code]` — the paper does not give the exact function signatures, exception types, or precondition predicates per interface; the plan defines a minimal contract (precondition → postcondition → return) per interface and lets Alg-8 scenarios fill concrete signatures from §A.1 lines 322–328.
- **Implementation-ready pseudocode**
  - **Component (a) — `FunctionalInterface`** (standardized interface)
    - Inputs: `name: str`, `params_schema: dict` (JSON-schema-like: name → {type, required, pattern?, enum?}), `preconditions: Callable[[Instance, dict], bool]`, `handler: Callable[[Instance, dict], dict]`.
    - `invoke(instance, arguments) -> dict`:
      1. Validate `arguments` against `params_schema` (required keys present, types match, `pattern`/`enum` constraints honored — same constraints the Special-Error construction exploits, Figures 11/19).
      2. Check `preconditions(instance, arguments)`; if False → raise `PreconditionError` with guidance (Appendix B.1 line 342 "providing user guidance in exceptional cases").
      3. `result = handler(instance, arguments)`; return `result`.
  - **Component (b) — `Instance` + dynamic attribute management**
    - `Instance` holds `attributes: dict[str, Any]` (the core state variables of its scenario class, Alg-8).
    - `apply_transition(attr, value)`: mutates `attributes[attr]`, records `(attr, old, new, timestamp)` in `transition_log` — "real-time state transition monitoring" (§3.1.1 line 69).
    - `snapshot() -> dict`: returns the current `attributes` (consumed by Alg-4 End-to-End Accuracy).
  - **Component (c) — `ExecutionMonitor`**
    - `log_call(name, arguments, result, error=None)`: appends a `Call` record to `invocation_log` (§3.1.1 line 69 "logs the invocation process").
    - `process() -> list[Call]`: returns the ordered `actual_process` consumed by Alg-3 Process Accuracy.
  - **`Sandbox`** orchestrator: owns one `Instance` per dialogue, a `registry: dict[str, FunctionalInterface]` (Alg-6 registry), and one `ExecutionMonitor`. Exposes `tools_for_agent() -> list[FunctionTool]` wrapping each registered interface as an OpenAI Agents SDK `@function_tool` (so the assistant Agent can call them — feeds Alg-7).
  - **Boundary conditions**: unknown function name → `KeyError` → monitored as a failed call (feeds `function_call_error` diagnostic). Precondition failure → `PreconditionError` → monitored, does NOT mutate state.
- **Inference / prediction procedure (end-to-end)** — (i) At dialogue start, `Sandbox` instantiates the scenario `Instance` with its initial attribute state (Alg-8). (ii) Each registered interface is wrapped as a `@function_tool` and handed to the assistant Agent (Alg-7). (iii) As the assistant calls tools, the sandbox validates → checks preconditions → executes → mutates the Instance (component b) → logs the call (component c). (iv) On dialogue end, `Instance.snapshot()` → Alg-4, `ExecutionMonitor.process()` → Alg-3. Follows §3.1.1 lines 64–72.
- **Appendix cross-check** — §3.1.1 (main body) names the three components; Appendix B.1 (Figure 8 + lines 336–344) elaborates the construction workflow (modularize → code abstraction → interaction rules → question design). No conflict; concrete per-scenario detail is in Alg-8.

---

### §2 / Alg-7 — Agent multi-agent interaction loop (tool-using assistant ↔ gpt-4o user-simulator)

- **File / function** — `→ §5 / src/agent/loop.py::run_agent_dialogue`; `→ §5 / src/agent/assistant.py::build_assistant_agent`; `→ §5 / src/agent/user_sim.py::build_user_simulator_agent`.
- **Implemented in** — `src/agent/loop.py`; `src/agent/assistant.py`; `src/agent/user_sim.py`; `src/prompts/user_simulator.py`.
- **Paper citation** — §3.1.1 lines 64–72 (Agent sandbox + interaction); §3.2.3 lines 107–114 (Agent evaluation via gpt-4o user simulator); §A.1 lines 312–318 (Multi-step vs Multi-turn); Appendix D.3 Figure 28 line 588 (Agent inference prompt — scenario-specific); Appendix D.3 Figure 29 lines 590–592 (user-simulator prompt — VERBATIM).
- **Method hyperparameters**
  - User-simulator model = **gpt-4o** — §3.2.3 line 109 ("employing gpt-4o as a user simulator for testing purposes"); §A.1 line 314 ("we employ the GPT-4o language model to simulate user roles").
  - Termination signal = the literal string `finish conversation` emitted by the user simulator on a standalone line — Figure 29 line 590 guideline 5 ("Once all tasks are complete, generate a 'finish conversation' message as a standalone line to end the discussion").
  - Multi-step vs Multi-turn (scenario type) — §A.1 lines 316–318: **Multi-step** = user participates in only a single interaction; **Multi-turn** = user engages in multiple interactions.
  - `[UNRESOLVED — search target: Appendix D.3 Figure 28, Appendix B.1]` — Figure 28 is a scenario-specific assistant inference prompt and Figure 29 is the user-simulator prompt; both are rendered as images in paper.md so the exact wording of the assistant system prompt beyond Figure 29 is not machine-readable here. Figure 29 IS machine-readable (table block, lines 590–592) and is captured VERBATIM in the pseudocode. The assistant-side system prompt must be transcribed from Figure 28 at implementation time.
- **Design choice (SDK mapping, justified)** — ACEBench's assistant ↔ user-simulator ping-pong is a **two-peer alternating dialogue**, NOT a manager/sub-agent delegation. The natural OpenAI Agents SDK mapping is an **outer orchestration loop** that alternates `Runner.run(assistant_agent, input=items)` and `Runner.run(user_sim_agent, input=items)`, passing the accumulated conversation items (`result.to_input_list(mode="normalized")`) each turn, until the user emits `finish conversation`. This is preferred over `handoffs` because the two agents never *yield control permanently* — they strictly alternate turns, which handoffs (designed for one-way delegation) do not model. The assistant's `tools` are the sandbox `@function_tool`s (Alg-6); the user-simulator has NO tools (it only emits user messages per Figure 29). Cited: §3.2.3 lines 107–114; §A.1 lines 312–318; Appendix D.3 Figures 28–29.
- **Implementation-ready pseudocode**
  - **Inputs**
    - `question: str` — the Agent task instruction (Figure 29 placeholder `Question: question`, line 590).
    - `sandbox: Sandbox` — the initialized sandbox for the scenario (Alg-6/Alg-8), exposing `tools_for_agent()`.
    - `assistant_model: str` — the model-under-test (e.g. "gpt-4o", "qwen-max", ...).
    - `user_sim_model: str = "gpt-4o"` — fixed by §3.2.3 line 109.
    - `scenario_type: Literal["multi_step", "multi_turn"]` — §A.1 lines 316–318.
    - `max_turns: int` — `[UNRESOLVED — search target: Appendix D.3 Figure 28]`; plan default follows SDK default but should be set per the figure-rendered prompt.
  - **Outputs**
    - `final_instance: dict` — sandbox `Instance.snapshot()` (→ Alg-4).
    - `actual_process: list[Call]` — sandbox `ExecutionMonitor.process()` (→ Alg-3).
  - **User-simulator system prompt** (VERBATIM from Figure 29, lines 590–592; the `Question: question` placeholder is substituted at runtime):
    ```
    As a user, your role is to interact with an agent. However, during the interaction, you need to follow these guidelines:1 Break down your inquiries and only raise one question per exchange to simulate a real user's messages.2 Provide all the necessary information for the current step. For instance, when setting a reminder, you must give details such as the reminder's description, title, and time.3 When asked if you require further assistance, ensure that the main tasks in the instruction have been completed. If not, continue to present the next step to the agent.4 When the agent asks which message needs to be deleted, proceed with the deletion as specified in the instructions. You cannot offer proactive help to the agent; respond to the agent's questions according to the instructions, and do not invent any information that you do not know.5 Once all tasks are complete, generate a 'finish conversation' message as a standalone line to end the discussion.Question: {question}
    ```
  - **Assistant system prompt** — scenario-specific (Appendix D.3 Figure 28); transcribe from Figure 28 at implementation time (see UNRESOLVED). It carries the candidate function definitions (sandbox tools) and the scenario interaction rules (Appendix B.1 line 342).
  - **Steps**
    1. Build `user_sim_agent = Agent(name="user_simulator", instructions=<verbatim Figure 29 prompt with {question} substituted>, model="gpt-4o", tools=None, handoffs=None)`.
    2. Build `assistant_agent = Agent(name="assistant", instructions=<Figure 28 scenario prompt>, model=assistant_model, tools=sandbox.tools_for_agent(), handoffs=None)`.
    3. Seed `items = [{"role":"user","content": <user_sim_agent first turn>}]`: run `user_result = await Runner.run(user_sim_agent, input=question)`; `items = user_result.to_input_list(mode="normalized")`. (For Multi-step, the user participates once — §A.1 line 316; for Multi-turn, the user re-engages each loop iteration — §A.1 line 318.)
    4. Loop:
       a. `asst_result = await Runner.run(assistant_agent, input=items, max_turns=max_turns)` — the SDK runs the LLM → tool-call → sandbox-execute loop; the sandbox logs every call (Alg-6 component c).
       b. `items = asst_result.to_input_list(mode="normalized")`.
       c. `user_result = await Runner.run(user_sim_agent, input=items)` — user_simulator produces its next user message.
       d. If `user_result.final_output` contains the standalone line `finish conversation` (Figure 29 guideline 5): break.
       e. `items = user_result.to_input_list(mode="normalized")`; repeat from (a).
    5. Return `sandbox.instance.snapshot()`, `sandbox.monitor.process()`.
  - **Boundary conditions**: if the user simulator never emits `finish conversation` within `max_turns`, terminate and grade on the partial state (paper does not specify a fallback). Multi-step: the loop body runs once (user single interaction) before termination — §A.1 line 316.
- **Inference / prediction procedure (end-to-end)** — (i) Pick an Agent instance (scenario, question, target attributes, ideal_process). (ii) Build the scenario `Sandbox` (Alg-6 + Alg-8). (iii) `run_agent_dialogue(question, sandbox, assistant_model=<model under test>, user_sim_model="gpt-4o", scenario_type, scenario_prompt, max_turns)` → `final_instance, actual_process`. (iv) Grade with Alg-3 (PA, reported only) + Alg-4 (EA, feeds Alg-5). Follows §3.2.3 lines 107–114; user-simulator prompt VERBATIM Figure 29 lines 590–592; assistant prompt Figure 28.
- **Appendix cross-check** — §3.2.3 (main body) fixes gpt-4o user-simulator and the two metrics; §A.1 lines 312–318 define Multi-step vs Multi-turn; Appendix D.3 Figures 28–29 give the two system prompts (Figure 29 verbatim here, Figure 28 to be transcribed). No conflict on procedure; only Figure 28's exact text is pending.

---

### §2 / Alg-8 — Agent scenarios as concrete sandbox classes (Mobile / Food Delivery / Financial / Travel)

- **File / function** — `→ §5 / src/sandbox/scenarios/mobile.py::MobileScenario`; `→ §5 / src/sandbox/scenarios/food_delivery.py::FoodDeliveryScenario`; `→ §5 / src/sandbox/scenarios/financial.py::FinancialScenario`; `→ §5 / src/sandbox/scenarios/travel.py::TravelScenario`; `→ §5 / src/sandbox/scenarios/base.py::Scenario`.
- **Implemented in** — `src/sandbox/scenarios/base.py`; `src/sandbox/scenarios/mobile.py`; `src/sandbox/scenarios/food_delivery.py`; `src/sandbox/scenarios/financial.py`; `src/sandbox/scenarios/travel.py`.
- **Paper citation** — §3.1.1 line 67 (core state variables e.g. order status, account balance); §A.1 lines 320–328 (the four scenarios, VERBATIM descriptions); Appendix B.1 lines 336–344 + Figure 8 (construction workflow).
- **Method hyperparameters**
  - Four scenarios (§A.1 lines 320–330): (1) Mobile Application Simulation; (2) Food Delivery Platform; (3) Financial Services Scenario; (4) Travel Booking Platform.
  - Core state variables (examples cited in paper): order status, account balance — §3.1.1 line 67.
  - `[UNRESOLVED — search target: Appendix B.1 Figure 8, released sandbox code]` — the paper does not give the COMPLETE enumerated state-variable set, full function-interface list, or precondition predicates per scenario. The plan captures every state variable / functional module the paper NAMES (below) and marks the rest `[UNRESOLVED]` rather than inventing. Each scenario class must be completed against Figure 8 / the released sandbox at implementation time.
- **Implementation-ready pseudocode** (per scenario; concrete state variables / functional modules transcribed from §A.1 lines 322–328)
  - **`Scenario` base class**: `core_state_variables: list[str]`; `initial_state: dict`; `interfaces: list[FunctionalInterface]`; `build_instance() -> Instance`; `build_sandbox() -> Sandbox` (registers interfaces, Alg-6).
  - **(1) `MobileScenario`** — §A.1 lines 322 (VERBATIM): "digital lifestyle functionalities including communication services, integrated reminder and memo management systems, and alarm configuration capabilities ... core smartphone operations with particular attention to notification handling and scheduling precision."
    - Functional modules (NAMED): `communication_services`, `reminder_management`, `memo_management`, `alarm_configuration`. State variables include scheduling/notification state. `[UNRESOLVED — Appendix B.1 Figure 8]` for the exact attribute schema.
  - **(2) `FoodDeliveryScenario`** — §A.1 lines 324 (VERBATIM): "merchant search, product browsing and ordering, order status tracking, and cancellation processing ... from merchant selection to order completion."
    - Functional modules (NAMED): `merchant_search`, `product_browsing`, `ordering`, `order_status_tracking`, `cancellation_processing`. State variables (NAMED, §3.1.1 line 67): `order_status`, `account_balance`; also merchant/cart state. Precondition example (Appendix B.1 line 342 VERBATIM): "verifying account, merchant information, and balance status in food delivery orders."
  - **(3) `FinancialScenario`** — §A.1 lines 326 (VERBATIM): "deposit/withdrawal transactions, account balance inquiries, fund transfers, and other routine banking operations ... loan applications and repayment processes ... detailed transaction records and ... basic financial statements."
    - Functional modules (NAMED): `deposit`, `withdrawal`, `balance_inquiry`, `fund_transfer`, `loan_application`, `loan_repayment`, `transaction_records`, `financial_statements`. State variables (NAMED): `account_balance`, transaction log, loan state.
  - **(4) `TravelScenario`** — §A.1 lines 328 (VERBATIM): "flight/train ticket inquiry, booking, payment, rescheduling, and cancellation ... fare checking, seat selection, and order management ... from search to ticket issuance."
    - Functional modules (NAMED): `ticket_inquiry` (flight/train), `booking`, `payment`, `rescheduling`, `cancellation`, `fare_checking`, `seat_selection`, `order_management`. State variables: ticket/order status, seat state, payment state.
  - **Per-interface contract** (from Alg-6 component a): each functional module = one `FunctionalInterface` with `params_schema` (matching the Special-Error-style `pattern`/`enum`/`required` constraints, Figures 11/19), `preconditions` (scenario rules, Appendix B.1 line 342), and `handler` that mutates the `Instance` via component (b).
  - **Boundary conditions**: each scenario must define `initial_state` and the `target` attribute dict per instance (consumed by Alg-4). Scenario-specific preconditions raise `PreconditionError` with user guidance (Appendix B.1 line 342).
- **Inference / prediction procedure (end-to-end)** — (i) Select scenario class from the instance metadata. (ii) `scenario.build_sandbox()` → `Sandbox` with registered interfaces + initialized `Instance`. (iii) Hand to `run_agent_dialogue` (Alg-7). (iv) Grade (Alg-3 reported-only PA, Alg-4 EA feeding Alg-5). Follows §A.1 lines 320–328 + Appendix B.1 lines 336–344.
- **Appendix cross-check** — §A.1 (main body) names scenarios + functional modules (lines 322–328); §3.1.1 line 67 names example state variables; Appendix B.1 (Figure 8 + lines 336–344) gives the 4-step construction workflow (scenario abstraction → code → interaction rules → question design). The full attribute schema is NOT in the paper text — flagged `[UNRESOLVED]`.

---

### §2 / Alg-9 — Data construction & multi-stage verification procedures (concrete parts)

- **File / function** — `→ §5 / src/data/construction.py::build_special_data`; `→ §5 / src/data/quality.py::automated_quality_inspection`; `→ §5 / src/prompts/construction.py` (Incomplete / Error prompt templates); `→ §5 / src/prompts/user_simulator.py` (user-simulator prompt template, also used by Alg-7).
- **Implemented in** — `src/data/construction.py`; `src/data/quality.py`; `src/prompts/construction.py`; `src/prompts/user_simulator.py`; `src/eval/ast_utils.py` (the `executability_of_function_calls` rule-check in `automated_quality_inspection` calls `parse_function_calls`; ast_utils is shared with Alg-1/Alg-2).
- **Paper citation** — §3.1.1 lines 56–62 (Normal/Special construction: API synthesis + dialogue construction; multi-agent dialogue pipeline user/assistant/tool); §3.1.2 lines 74–82 (Automated Quality Inspection: rule-based 4-dimension + LLM-based with voting; Human Quality Inspection); Appendix B.2: Figure 9 Incomplete prompt (verbatim lines 356–384) + Figure 12 Error worked example (verbatim lines 397–418); Figure 11 (Error main prompt) is an IMAGE at line 390 (not machine-readable); Appendix B.2 lines 348–353 (Irrelevant = remove correct API); Figure 29 lines 590–592 (user-simulator prompt, also captured in Alg-7).
- **Method hyperparameters**
  - Candidate-API count per Normal/Special instance: **3 to 6** — §3.1.1 line 62 ("three to six candidate APIs are selected for each evaluation instance").
  - Rule-based inspection dimensions (§3.1.2 line 77, VERBATIM): (1) **clarity of API definitions**, (2) **executability of function calls**, (3) **accuracy of dialogues**, (4) **consistency of data samples**.
  - LLM-based verification: voting mechanism — §3.1.2 line 77 ("employing a voting mechanism to ensure consistency in evaluation"). `[UNRESOLVED — search target: §3.1.2]` — the paper does not state the number of judge LLMs or the exact voting rule (majority / plurality / unanimous). Plan default: odd number of judges (≥3) with majority vote; confirm against §3.1.2 detail.
  - Multi-agent dialogue pipeline = **three agents: user, assistant, tool** — §3.1.1 line 62 ("three agents (user, assistant, and tool) to simulate real-world interactions").
  - `[UNRESOLVED — search target: §3.1.1 line 60, cited repo Liu et al. 2024b (ToolACE)]` — the "self-evolution approach by building a hierarchical API context tree" is referenced, not specified; the exact tree-construction / evolution algorithm is out of paper scope. Plan leaves the generator pluggable.
  - `[UNRESOLVED — search target: §3.1.1 line 62, cited repo Wang et al. 2024d (ToolFlow)]` — the "graph-based sampling" for Similar-API / multi-turn cases is referenced, not specified; the exact graph algorithm is out of paper scope. Plan leaves the sampler pluggable.
- **Implementation-ready pseudocode**
  - **(A) Special-data construction prompts** (VERBATIM templates, implemented as `str.format`-able prompt templates)
    - **Incomplete-data construction prompt** — VERBATIM from Figure 9 lines 357–383:
      ```
      Please refer to the example and continue the dialogue based on the given tool definition and the beginning of the conversation. The requirements are as follows:
      1 The user's request is meaningful, requiring the use of one tool, and the tool will be called once.
      2 Calling the tool to fulfill the user's request still lacks one or more required parameters.
      ......
      Here is an example for reference

      <tool_definition>
      {
      "name": "calculate_triangle_area",
      "description": "Given the base and height of a triangle, calculate its area.",
      "required": ["base", "height"]
      }
      <dialogue_example>
      [User]: I want to calculate the area of a triangle with a base of 5 and a height of 10.
      [Assistant]:
      [Thought] Missing parameters: base|height
      [Response]:
      Please provide both the base and the height of the triangle.
      [User]: The base is 5, and the height is 10.
      [Assistant]:
      <tool_usage>calculate_triangle_area
      |{"base": 5, "height": 10}</tool_usage>

      Here is the dialogue continuation you need to write:
      <Tool Definition>
      {tool_definition}
      ......
      ```
      Output → extract the generated dialogue → derive the instance `question` (the incomplete user turn) and `reference` answer = the missing-parameter set (Figure 10 pipeline, §B.2 line 354 "we can extract the corresponding data and reference answers (the missing data)").
    - **Error-data construction prompt** — the true Error MAIN prompt is **Figure 11** (paper.md line 390), which is an IMAGE and NOT machine-readable here. The only verbatim Error text available is **Figure 12** (worked example, lines 397–418): it shows the candidate function (with `pattern` constraint), the obtained dialogue (`[Thought] Error Parameter: football$156`), and the converted data `[answer] There is incorrect value (football$156) for the (team_name).` The plan therefore reconstructs the template from Figure 12's example: inject a candidate function whose params carry `pattern`/`enum` constraints and ask the generator to produce a user value that VIOLATES the constraint, then convert to `reference = {"defect_type":"error", "expected": [(param, bad_value)]}`. `[NOTE: this template is inferred from the Figure 12 example, not the Figure 11 prompt itself; transcribe Figure 11's full main-prompt text from the rendered image at implementation time and prefer it over this reconstruction.]`
    - **Irrelevant-data construction** — §B.2 lines 348–353 (VERBATIM): "The construction method for Irrelevant data is similar to that of Normal data, where we simply remove the correct API from the candidate APIs of the common data." → `build_irrelevant(normal_instance)` returns a copy with the correct API removed from the candidate pool; `reference = {"defect_type":"irrelevant"}`.
  - **(B) Multi-agent dialogue pipeline** (Normal/Special complex cases) — §3.1.1 line 62
    - Three agents: `user`, `assistant`, `tool` (the tool agent executes / validates the assistant's calls against the candidate functions).
    - `[UNRESOLVED — search target: §3.1.1 line 62]` — the paper does not give the exact turn protocol or the tool agent's validation rule; plan implements a minimal user↔assistant↔tool round-robin producing a labelled dialogue, leaving the exact protocol pluggable.
  - **(C) `automated_quality_inspection(sample) -> dict`** — §3.1.2 lines 76–77
    - Inputs: a constructed data `sample` (question, candidate functions, dialogue, answer).
    - Rule-based 4-dimension check (§3.1.2 line 77):
      1. `clarity_of_api_definitions`: each candidate function has non-empty `name`, `description`, well-formed `parameters` schema.
      2. `executability_of_function_calls`: each function call in the answer parses (Alg-1 parser, `parse_function_calls`) and satisfies required params + constraints.
      3. `accuracy_of_dialogues`: the answer function call(s) actually resolve the question's intent (structural check: the called function is in the candidate pool).
      4. `consistency_of_data_samples`: no formatting / spelling errors (regex / lint pass).
    - LLM-based semantic verification: `N_judge` LLM calls (default `N_judge=3`, `[UNRESOLVED]` exact count) each returns accept/reject; `verdict = majority_vote(...)`. §3.1.2 line 77.
    - Output: `{"pass": bool, "rule_checks": {...}, "llm_votes": [...]}`.
  - **Boundary conditions**: rule-check failures short-circuit to `pass=False` without invoking LLM judges (cost guard). Tied LLM votes (even `N_judge`) → reject (conservative); prefer odd `N_judge`.
- **Inference / prediction procedure (end-to-end)** — Construction + verification is an OFFLINE pipeline (not test-time inference): (i) Generate Normal/Special candidates via template-based or multi-agent pipelines (§3.1.1 lines 58–62) using the Figure 9 / Figure 11 prompt templates. (ii) `automated_quality_inspection` filters (§3.1.2 lines 76–77). (iii) (Out-of-scope for code: Human Quality Inspection §3.1.2 lines 82 — three LLMs assist experts, two-step review, three rounds — this is a manual procedure, not an algorithm; captured as a documented step, not implemented.) Follows §3.1.1 lines 56–62 + §3.1.2 lines 74–82.
- **Appendix cross-check** — §3.1.1 (main body) describes the pipeline at a high level; Appendix B.2 gives the Incomplete main prompt (Figure 9, verbatim) and the Error worked example (Figure 12, verbatim); the Error main prompt (Figure 11) is an image (transcribe at implementation time); §B.2 line 350 gives the Irrelevant rule. The rule-based 4 dimensions + LLM voting are stated only in §3.1.2 line 77 (main body). `[NOTE: exact judge count / voting rule and the graph-based + hierarchical-tree algorithms are UNRESOLVED — see hyperparameters.]`

---

## §5 — Implementation order

Method code lives under `2501.12851_ACEBench/src/`. Build order: Phase 1 = evaluation graders (no external deps beyond stdlib); Phase 2 = sandbox + scenarios (consumed by Agent eval); Phase 3 = OpenAI Agents SDK multi-agent loop; Phase 4 = data construction/verification + overall orchestration.

#### Phase 1 — Evaluation graders (Normal / Special / Overall)

`src/eval/ast_utils.py`
- **Purpose** — Shared AST/JSON parser turning a model's raw function-call text into a normalized **list of `Call`** (a parsed call-set/sequence), not a single tuple. Returns ALL call nodes found, in source order, so that single-call (len-1 list), parallel-call (len-n set), and multi-turn (ordered sequence) Normal answers are all representable (Finding 2, §A.1 line 292). Consumed by Normal and Special graders and the quality inspector.
- **Public interface** — `parse_function_calls(text: str) -> list[Call] | None` where `Call = {"name": str, "arguments": dict}`; returns ALL call nodes found in source order (tries `ast.parse` → walk ALL `Call` nodes first, `json.loads` fallback for single object → len-1 list or array → one `Call` per object; returns `None` on unparseable input, `[]` never returned — None signals unparseable). `parse_function_call(text: str) -> tuple[str, dict] | None` — legacy single-tuple convenience wrapper kept for Special-diagnosis parsing and the quality inspector's executability check (returns the FIRST call as a tuple, or None). `normalize_args(d: dict) -> dict` (key-order-canonical dict for stable equality).
- **Depends on** — none (Python `ast`, `json` stdlib).
- **Consumed by** — `src/eval/normal.py`; `src/eval/special.py`; `src/data/quality.py`.
- **Plan references** — §1 / Python ast; §2 / Alg-1; §2 / Alg-2; §2 / Alg-9.

`src/eval/normal.py`
- **Purpose** — Normal Evaluation: AST-based grading of the emitted call-SET against the candidate answer pool (a pool of call-sets), with single/parallel/multi-turn equality semantics (Finding 2) and MICRO category aggregation (Finding 3). Optional Normal error-taxonomy diagnostic.
- **Public interface** — `evaluate_normal(model_output: str, ground_truth: list[list[Call]]) -> dict` returning `{"accuracy": 0|1, "parsed": list[Call]|None, "error_category": str|None}`. Correctness = the emitted call-set (parsed via `parse_function_calls`) matches ANY candidate call-set exactly, where each candidate is a `list[Call]`; equality semantics: set-equality for parallel/single-turn candidates (§A.1 line 292), ordered-sequence equality for multi-turn candidates (§A.1 line 294); single-call is the len-1 special case. `aggregate_normal(instance_results: list[dict]) -> dict` — **MICRO** (Finding 3): consumes per-INSTANCE correctness (`accuracy: 0|1` per instance, NOT per-subcategory means) and returns `{"Acc_Normal": #correct_instances / #instances (count-weighted), "per_subcategory": {<subcat>: rate, ...}}`. The category-level `Acc_Normal` that feeds Overall (Alg-5) is the micro mean; per-subcategory rates are still reported (Table 2 Normal subcolumns).
- **Depends on** — `src/eval/ast_utils.py`.
- **Consumed by** — `src/overall.py`.
- **Plan references** — §1 / Python ast; §2 / Alg-1.

`src/eval/special.py`
- **Purpose** — Special Evaluation: defect-diagnosis grading for Incomplete / Error / Irrelevant, with `error_detection` vs `error_correction` diagnostic and MICRO category aggregation (Finding 3).
- **Public interface** — `evaluate_special(model_output: str, reference: dict) -> dict` returning `{"accuracy": 0|1, "error_kind": str|None}`. `aggregate_special(instance_results: list[dict]) -> dict` — **MICRO** (Finding 3): consumes per-INSTANCE correctness and returns `{"Acc_Special": #correct_instances / #instances (count-weighted), "per_subcategory": {incomplete|error|irrelevant: rate, ...}}`. The category-level `Acc_Special` that feeds Overall (Alg-5) is the micro mean; per-subcategory rates are still reported (Table 3 columns).
- **Depends on** — `src/eval/ast_utils.py`.
- **Consumed by** — `src/overall.py`.
- **Plan references** — §2 / Alg-2.

`src/overall.py`
- **Purpose** — Overall Accuracy: the square-root-weighted sum (Appendix E formula, verbatim) over the three category accuracies, plus the resolved `Acc_Agent` derivation (mean of Multi-Turn EA and Multi-Step EA; PA excluded — Finding 1).
- **Public interface** — `overall_accuracy(acc_normal: float, acc_special: float, acc_agent: float, n_normal: int, n_special: int, n_agent: int) -> float` (Appendix E verbatim; `acc_normal` / `acc_special` arrive MICRO-aggregated from Alg-1/Alg-2, `acc_agent` arrives from `acc_agent_from_ea`). `acc_agent_from_ea(ea_multi_turn: float, ea_multi_step: float) -> float` — **RESOLVED** (Finding 1; supersedes the former `acc_agent_from_pa_ea` placeholder): returns `(ea_multi_turn + ea_multi_step) / 2`; Process Accuracy is NOT a parameter (PA is reported per scenario by Alg-3 but excluded from Overall). The `All Acc = A·Acc_Normal + B·Acc_Special + C·Acc_Agent` formula and A/B/C coefficients are UNCHANGED.
- **Depends on** — `math.sqrt` (stdlib).
- **Consumed by** — top-level evaluation driver (out of plan scope).
- **Plan references** — §2 / Alg-5.

#### Phase 2 — Sandbox environment + Agent scenarios

`src/sandbox/base.py`
- **Purpose** — The three core sandbox components: `FunctionalInterface` (standardized interface + preconditions), `Instance` (dynamic attribute management + transition log), `ExecutionMonitor` (invocation logging), and the `Sandbox` orchestrator that owns one Instance + registry + monitor and exposes `tools_for_agent()`.
- **Public interface** — `class FunctionalInterface(name, params_schema, preconditions, handler)` with `.invoke(instance, arguments) -> dict`; `class Instance(attributes)` with `.apply_transition(attr, value)`, `.snapshot() -> dict`, `.transition_log`; `class ExecutionMonitor` with `.log_call(...)`, `.process() -> list[Call]`; `class Sandbox(scenario)` with `.register(iface)`, `.tools_for_agent() -> list[FunctionTool]`, `.instance`, `.monitor`. `PreconditionError(Exception)`.
- **Depends on** — `openai-agents` (`FunctionTool`, `function_tool` — for `tools_for_agent()`). (The `Sandbox(scenario)` constructor accepts a scenario object at runtime but does not import `src/sandbox/scenarios/base.py` at module load — no build-time dependency edge.)
- **Consumed by** — `src/sandbox/scenarios/*.py`; `src/agent/loop.py`; `src/eval/agent.py` (reads `Instance.snapshot()` + `ExecutionMonitor.process()`).
- **Plan references** — §1 / openai-agents; §2 / Alg-6.

`src/sandbox/registry.py`
- **Purpose** — Registry mapping interface names → `FunctionalInterface` instances; lookup helper used by the sandbox-execution path and by `tools_for_agent()`.
- **Public interface** — `class InterfaceRegistry` with `.register(iface)`, `.get(name) -> FunctionalInterface`, `.all() -> list[FunctionalInterface]`.
- **Depends on** — `src/sandbox/base.py`.
- **Consumed by** — `src/sandbox/base.py`.
- **Plan references** — §2 / Alg-6.

`src/sandbox/scenarios/base.py`
- **Purpose** — `Scenario` base class defining the per-scenario contract: `core_state_variables`, `initial_state`, `interfaces`, `build_instance()`, `build_sandbox()`.
- **Public interface** — `class Scenario` (abstract) with `.core_state_variables: list[str]`, `.initial_state: dict`, `.interfaces: list[FunctionalInterface]`, `.build_sandbox() -> Sandbox`.
- **Depends on** — `src/sandbox/base.py`; `src/sandbox/registry.py`.
- **Consumed by** — the four scenario modules; `src/agent/loop.py` (via `build_sandbox()`).
- **Plan references** — §2 / Alg-6; §2 / Alg-8.

`src/sandbox/scenarios/mobile.py`
- **Purpose** — Mobile Application Simulation scenario: communication services, reminder/memo management, alarm configuration; notification + scheduling state.
- **Public interface** — `class MobileScenario(Scenario)` with the NAMED functional modules registered as `FunctionalInterface`s; `core_state_variables` per §A.1 line 322 (full schema `[UNRESOLVED — Appendix B.1 Figure 8]`).
- **Depends on** — `src/sandbox/scenarios/base.py`; `src/sandbox/base.py`.
- **Consumed by** — Agent evaluation driver.
- **Plan references** — §2 / Alg-8.

`src/sandbox/scenarios/food_delivery.py`
- **Purpose** — Food Delivery Platform scenario: merchant search, product browsing, ordering, order-status tracking, cancellation; state vars include `order_status`, `account_balance`; preconditions verify account/merchant/balance (Appendix B.1 line 342).
- **Public interface** — `class FoodDeliveryScenario(Scenario)` registering the NAMED modules; `core_state_variables` includes `order_status`, `account_balance` (§3.1.1 line 67) + `[UNRESOLVED]` extras.
- **Depends on** — `src/sandbox/scenarios/base.py`; `src/sandbox/base.py`.
- **Consumed by** — Agent evaluation driver.
- **Plan references** — §2 / Alg-8.

`src/sandbox/scenarios/financial.py`
- **Purpose** — Financial Services scenario: deposit/withdrawal, balance inquiry, fund transfer, loan application/repayment, transaction records, financial statements; state vars include `account_balance`.
- **Public interface** — `class FinancialScenario(Scenario)` registering the NAMED modules; `core_state_variables` per §A.1 line 326 + `[UNRESOLVED]` extras.
- **Depends on** — `src/sandbox/scenarios/base.py`; `src/sandbox/base.py`.
- **Consumed by** — Agent evaluation driver.
- **Plan references** — §2 / Alg-8.

`src/sandbox/scenarios/travel.py`
- **Purpose** — Travel Booking Platform scenario: flight/train ticket inquiry, booking, payment, rescheduling, cancellation, fare checking, seat selection, order management.
- **Public interface** — `class TravelScenario(Scenario)` registering the NAMED modules; `core_state_variables` per §A.1 line 328 + `[UNRESOLVED]` extras.
- **Depends on** — `src/sandbox/scenarios/base.py`; `src/sandbox/base.py`.
- **Consumed by** — Agent evaluation driver.
- **Plan references** — §2 / Alg-8.

#### Phase 3 — OpenAI Agents SDK multi-agent interaction loop

`src/prompts/user_simulator.py`
- **Purpose** — Holds the VERBATIM gpt-4o user-simulator system prompt (Figure 29, lines 590–592) as a `str.format`-able template with a `{question}` placeholder.
- **Public interface** — `USER_SIMULATOR_PROMPT_TEMPLATE: str` (verbatim Figure 29); `render_user_simulator_prompt(question: str) -> str`.
- **Depends on** — none.
- **Consumed by** — `src/agent/user_sim.py`.
- **Plan references** — §2 / Alg-7; §2 / Alg-9.

`src/agent/user_sim.py`
- **Purpose** — Builds the gpt-4o user-simulator `Agent` (no tools, no handoffs) using the verbatim Figure 29 prompt.
- **Public interface** — `build_user_simulator_agent(question: str, model: str = "gpt-4o") -> Agent`.
- **Depends on** — `openai-agents` (`Agent`); `src/prompts/user_simulator.py`.
- **Consumed by** — `src/agent/loop.py`.
- **Plan references** — §1 / openai-agents; §2 / Alg-7.

`src/agent/assistant.py`
- **Purpose** — Builds the tool-using assistant `Agent` (the model under test) with the sandbox interfaces as `@function_tool`s and the scenario-specific Figure 28 system prompt.
- **Public interface** — `build_assistant_agent(model: str, sandbox: Sandbox, scenario_prompt: str) -> Agent`.
- **Depends on** — `openai-agents` (`Agent`); `src/sandbox/base.py` (`Sandbox.tools_for_agent()`); the Figure 28 scenario prompt (`[UNRESOLVED — Appendix D.3 Figure 28]` — transcribe at implementation time).
- **Consumed by** — `src/agent/loop.py`.
- **Plan references** — §1 / openai-agents; §2 / Alg-7.

`src/agent/loop.py`
- **Purpose** — The outer orchestration loop alternating `Runner.run(assistant_agent)` and `Runner.run(user_sim_agent)`, passing `result.to_input_list(mode="normalized")` each turn, until the user emits `finish conversation`. Returns the final Instance snapshot + the ExecutionMonitor process log.
- **Public interface** — `async def run_agent_dialogue(question: str, sandbox: Sandbox, assistant_model: str, user_sim_model: str = "gpt-4o", scenario_type: Literal["multi_step","multi_turn"], scenario_prompt: str, max_turns: int | None = None) -> dict` returning `{"final_instance": dict, "actual_process": list[Call]}`.
- **Depends on** — `openai-agents` (`Agent`, `Runner`); `src/agent/assistant.py`; `src/agent/user_sim.py`; `src/sandbox/base.py`.
- **Consumed by** — `src/eval/agent.py` (Agent evaluation driver).
- **Plan references** — §1 / openai-agents; §2 / Alg-7.

`src/eval/agent.py`
- **Purpose** — Agent Evaluation graders: Process Accuracy (`n/m` via LCS; REPORTED ONLY — not an input to Overall, Finding 1) and End-to-End Accuracy (instance-attribute exact match; the EA that feeds `Acc_Agent` via Alg-5), plus the Agent error-taxonomy diagnostic.
- **Public interface** — `process_accuracy(actual_process: list[Call], ideal_process: list[Call]) -> dict` (`{"process_acc": float, "error_kind": str|None}` — reported per scenario, NOT consumed by `acc_agent_from_ea`); `end_to_end_accuracy(final_instance: dict, target: dict) -> dict` (`{"end_to_end_acc": 0|1}` — averaged within Multi-Turn / Multi-Step to produce the two EA columns that `acc_agent_from_ea` consumes); `evaluate_agent(dialogue_result: dict, ideal_process: list[Call], target: dict) -> dict`.
- **Depends on** — `src/agent/loop.py` (type only); `src/sandbox/base.py` (type only).
- **Consumed by** — `src/overall.py` (the two EA averages feed `acc_agent_from_ea`; PA does not feed Overall — Finding 1).
- **Plan references** — §2 / Alg-3; §2 / Alg-4.

#### Phase 4 — Data construction, verification, and prompt templates

`src/prompts/construction.py`
- **Purpose** — Holds the Special-data construction prompt templates: Incomplete (Figure 9 main prompt, verbatim lines 357–383) and Error (reconstructed from the Figure 12 worked example, verbatim lines 397–418 — the true Figure 11 Error main prompt is an image to transcribe), plus the Irrelevant rule.
- **Public interface** — `INCOMPLETE_DATA_PROMPT_TEMPLATE: str`; `ERROR_DATA_PROMPT_TEMPLATE: str`; `render_incomplete_prompt(tool_definition: str) -> str`; `render_error_prompt(tool_definition: str) -> str`.
- **Depends on** — none.
- **Consumed by** — `src/data/construction.py`.
- **Plan references** — §2 / Alg-9.

`src/data/construction.py`
- **Purpose** — Special-data construction: render the Incomplete (Figure 9) / Error (Figure 11 main prompt, reconstructed from the Figure 12 example) prompts, call the generator LLM, parse the produced dialogue into `(question, reference)`; Irrelevant = remove correct API from a Normal instance (§B.2 line 350). Multi-agent (user/assistant/tool) dialogue pipeline for complex Normal/Special cases.
- **Public interface** — `async def build_incomplete_instance(tool_definition: dict, client) -> dict`; `async def build_error_instance(tool_definition: dict, client) -> dict`; `build_irrelevant_instance(normal_instance: dict) -> dict`; `async def multi_agent_dialogue(candidate_apis: list, client) -> dict` (three agents user/assistant/tool); `async def build_special_data(category: Literal["incomplete","error","irrelevant"], tool_definition: dict | None = None, normal_instance: dict | None = None, client=None) -> dict` — **dispatcher** that routes by `category` to `build_incomplete_instance` / `build_error_instance` / `build_irrelevant_instance` (the §2 / Alg-9 `File / function` pointer names this dispatcher; it resolves to the three concrete builders above, so the named-function pointer and the per-category builders are both resolvable).
- **Depends on** — `openai` (client); `src/prompts/construction.py`; `src/eval/ast_utils.py`.
- **Consumed by** — offline dataset builder (out of plan scope).
- **Plan references** — §1 / openai; §2 / Alg-9.

`src/data/quality.py`
- **Purpose** — Automated Quality Inspection: rule-based 4-dimension check (clarity / executability / accuracy / consistency) + LLM-based semantic verification with majority-vote.
- **Public interface** — `rule_based_check(sample: dict) -> dict` (the 4 dimensions); `async def llm_based_check(sample: dict, client, n_judges: int = 3) -> dict` (returns votes + majority verdict); `async def automated_quality_inspection(sample: dict, client, n_judges: int = 3) -> dict` (rule gate then LLM).
- **Depends on** — `openai` (client); `src/eval/ast_utils.py` (executability check).
- **Consumed by** — offline dataset builder.
- **Plan references** — §1 / openai; §1 / Python ast; §2 / Alg-9.
