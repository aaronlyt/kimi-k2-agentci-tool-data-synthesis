# Integration Review — `ToolACE` — Iteration 0

Fresh, full code-vs-paper audit of the ToolACE method implementation against
`paper.md` (main body + Appendix B/Table 4 line 296 + Appendix F) and
`addendum.md` (D1 OpenAI-compatible `deepseek-v4-flash`; D1.1 LOCAL
`transformers` `Qwen3-0.6B` evaluator for Alg-3 Eq. 1; D2 reconstructed prompts;
D3 inferred thresholds). `plan.md` is used as a NAVIGATION AID ONLY — every
verdict is decided code-vs-paper, never code-vs-plan. The addendum-authorized
values (`deepseek-v4-flash`, `Qwen3-0.6B`, the `[INFERRED …]` prompts and
thresholds) are AUTHORITATIVE ground truth for the paper-silent slots, NOT
blockers.

Scope: METHOD only — §2.1/§2.2.1/§2.2.2/§2.2.3/§2.3, Appendix B rule set,
Appendix F (no agent prompts — D2 reconstruction). §3 experiments, ablations,
benchmarks (§C.1), training hyper-parameters (Table 5 / §C.2) are OUT OF SCOPE.

## Integration audit — algorithm & formula fidelity

**Expected algorithm count** (re-enumerated from the full in-scope paper source
— main body §2.1–§2.3, Appendix B / Table 4 line 296, addendum D1/D1.1/D2/D3):
6 (Alg-1 TSS; Alg-2 Multi-Agent Dialog Generation; Alg-3 Data Complexity
Evaluation / Eq. 1; Alg-4 Self-Guided Complication; Alg-5 Rule Verification
Layer; Alg-6 Model Verification Layer).

**Expected shared-utility count** (re-enumerated from the full in-scope paper
source — utilities used by more than one algorithm or call site, including the
appendix-only JSON-Schema / regex utilities of §B line 296): 6
(`LLMClient` OpenAI-compatible generation client; `jsonschema.Draft7Validator`
schema validation; the FIFO API-example buffer; the uniform subtree sampler;
the uniform per-dialog API sampler; the `complexity_loss` LOCAL forward pass).

**Walk list (12 items)**: Alg-1 → Alg-2 → Alg-3 → Alg-4 → Alg-5 → Alg-6 →
`LLMClient` → `jsonschema.Draft7Validator` → FIFO API-example buffer → Uniform
subtree sampler → Uniform per-dialog API sampler → LOCAL Eq. 1 forward pass.

### Enumeration completeness — common-miss list (MANDATORY scan)

Algorithm anchors scanned across main body + addendum + appendices:

- `Algorithm` / `Procedure` boxes — the paper has NO boxed pseudocode; the six
  algorithms are prose-described method components in §2.1/§2.2.1/§2.2.2/§2.2.3/
  §2.3. All six enumerated.
- Numbered method steps in §Method — Alg-1's "1) Speciation, 2) Adaptation,
  3) Evolution" (§2.1 line 50); Alg-2's per-turn loop (§2.2.1 line 74); Alg-4's
  too-simple/too-complex adjustment (§2.2.3 line 106). All captured in their
  algorithm's walk.
- "Where" clauses defining sub-procedures — Eq. 1 inline (§2.2.2 lines 82–86);
  the four DLV rule aspects (§2.3 line 112 + §B Table 4 line 296); Alg-6's three
  sub-queries (§2.3 lines 118–122). All captured.
- Appendix algorithm boxes — Appendix B Table 4 line 296 IS the Alg-5 rule set
  (in scope, captured). Appendix F line 390 contains NO agent prompts (D2
  reconstruction); not an algorithm anchor. Appendix A / Figure 9 is an example
  subtree, not an algorithm.
- Footnotes / inline operators — none define a method constant or operator the
  code must implement.

Formula anchors scanned:

- Numbered display equations — Eq. 1 (§2.2.2 lines 82–86), the only numbered
  method equation. Captured in Alg-3.
- Unnumbered inline equations — the calibration lower/upper bound definition
  (§2.2.2 line 100: "the associated loss serves as a reference lower/upper
  bound"). Captured in Alg-3.
- Equations inside §Background / §Preliminaries that the method depends on —
  none (§2.2.2 IS the method).
- Recursive formulas inside an algorithm step — Alg-1's recursive speciation
  ("Children nodes of the context tree are recursively generated at each step",
  §2.1 line 54). Captured in Alg-1.
- Equations introduced via `=:` / `≜` — none.

Cross-walk the plan (final completeness check):

1. `plan.md §2 / Alg-1` (TSS) → Alg-1 walk item — present.
2. `plan.md §2 / Alg-2` (Multi-Agent) → Alg-2 walk item — present.
3. `plan.md §2 / Alg-3` (Eq. 1) → Alg-3 walk item — present.
4. `plan.md §2 / Alg-4` (Self-Guided Complication) → Alg-4 walk item — present.
5. `plan.md §2 / Alg-5` (Rule Verification) → Alg-5 walk item — present.
6. `plan.md §2 / Alg-6` (Model Verification) → Alg-6 walk item — present.
7. `plan.md §1 / openai` (`LLMClient`) → `LLMClient` shared-utility walk item —
   present.
8. `plan.md §1 / jsonschema` (`Draft7Validator.check_schema`) →
   `jsonschema.Draft7Validator` shared-utility walk item — present.
9. `plan.md §2 / Alg-1` API-example buffer (§2.1 line 58) → FIFO API-example
   buffer shared-utility walk item — present.
10. `plan.md §2 / Alg-1` subtree sampler (§2.1 line 56) → Uniform subtree
    sampler shared-utility walk item — present.
11. `plan.md §2 / Alg-2` API sampler (§2.2.1 line 72) → Uniform per-dialog API
    sampler shared-utility walk item — present.
12. `plan.md §2 / Alg-3` LOCAL forward pass (addendum D1.1) → LOCAL Eq. 1
    forward pass shared-utility walk item — present.

No `plan-extra` Orphan (the plan invents no anchor the paper does not state).

---

### Walkthrough — one mini-section per paper anchor

#### Paper anchor — Algorithm 1 — Tool Self-Evolution Synthesis (TSS): Speciation → Adaptation → Evolution

##### Paper evidence

§2.1 lines 48–60. Three steps:

- **Speciation** (lines 52–54): "we propose to create a hierarchical API context
  tree to guide the synthesis process with possible API domains and
  functionalities … we prompt an agent powered by a frontier LLM to extract an
  API domain along with all possible API functionalities or use cases from each
  document. Children nodes of the context tree are recursively generated at each
  step, with each node denoting a possible API functionality (e.g., get the
  weather forecast, get the stock price, send an email)."
- **Adaptation** (line 56): "we sample a subtree and obtain unique
  functionalties from the API context tree for each individual API, so that
  different APIs possess distinct functionalities. For example, some APIs may
  cover more nodes, thereby acquiring more domain-specific and detailed
  capabilities. Whereas some APIs may only include a single node from the
  context tree, focusing on an easy, straightforward purpose."
- **Evolution** (line 58): "An LLM is instructed to synthesize new APIs
  according to a sampled subtree of the API context tree and an API example.
  The generated definitions of new APIs are required to be clear and thorough.
  We then apply a set of diversity indicators, e.g., adding new functionalities
  or parameters, including additional constraints, mutating parameter type, and
  updating returned results, to diversify the generated APIs. We maintain an API
  example buffer containing various API examples. Iteratively, we sample an
  example from the buffer, adapt it to the current subtree of functionalities,
  and generate the next generation of the APIs."

Pool size: "a comprehensive API pool of 26,507 diverse APIs" (Abstract line 9;
Table 1 line 21 "#API 26507"); pool mixes real + synthesized ("incorporating
both real and synthesized APIs. Beyond collecting real API data, we developed a
Tool Self-Evolution Synthesis (TSS) module", §2.1 line 50). Nested types
explicitly supported (§2.1 line 60: "nested types including lists of lists or
lists of dictionaries"). Domain count = 390 (Table 1). Appendix A / Figure 9
(lines 285–288) shows an example subtree.

Addendum D1 line 26: the frontier LLM is `deepseek-v4-flash` via the
OpenAI-compatible client. D2 lines 64–88: agent prompts reconstructed from the
paper prose (Appendix F contains none). D3 lines 90–103: paper-silent scalars
(depth/branching caps, buffer size, retry bound) are inferred faithful defaults.

##### Plan navigation aid

`plan.md §2 / Alg-1, lines 64–148` (Method hyperparameters, pseudocode Steps
S0'–S3, inference procedure).

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/toolace/tss/synthesis.py:67–200` | primary entry `ToolSelfEvolutionSynthesis.synthesize_api_pool` (Steps S0'→S1→(S2→S3)*) |
| `src/toolace/tss/speciation.py:50–145` | Step S1 `run_speciation` + recursive `_expand_functionality` |
| `src/toolace/tss/adaptation.py:29–37` | Step S2 `sample_adaptation` |
| `src/toolace/tss/evolution.py:68–114` | Step S3 `evolve_one_api` (evolve + indicator rewrite + validate + bounded retry) |
| `src/toolace/tss/evolution.py:117–254` | `apply_diversity_indicators` (LLM rewrite default + programmatic fallback) |
| `src/toolace/tss/api_context_tree.py:116–237` | `ContextTree` (insert_domain / add_functionality / can_expand / sample_subtree) |
| `src/toolace/tss/prompts.py:35–112` | speciation + recursive-expansion prompt builders |
| `src/toolace/tss/prompts.py:120–274` | evolution + diversity-indicator prompt builders |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| Speciation builds a hierarchical context tree from raw docs via a frontier-LLM agent (§2.1 lines 52–54) | `speciation.py:50–73` | `run_speciation` iterates `raw_docs`, calls the OpenAI-compatible client on `build_speciation_prompt(doc)`, inserts `{"domain", "functionalities"}` into a `ContextTree` | `run_speciation` realizes "create a hierarchical API context tree … we prompt an agent powered by a frontier LLM to extract an API domain along with all possible API functionalities or use cases from each document" — agent is the OpenAI-compatible client (default `deepseek-v4-flash` per D1), tree insertion via `tree.insert_domain`; faithful → match |
| "Children nodes of the context tree are recursively generated at each step" (§2.1 line 54) | `speciation.py:104–145` | `_expand_functionality` adds the node via `tree.add_functionality`, recurses on each newly-proposed child functionality returned by `build_speciation_expansion_prompt`, stops when no new distinct functionality or `can_expand` is False | recursive expansion matches "recursively generated at each step", termination via the two caps (`MAX_TREE_DEPTH`/`MAX_CHILDREN_PER_NODE`, addendum-D3 inferred) or no-new-functionality — faithful → match |
| "we sample a subtree … so that different APIs possess distinct functionalities" (§2.1 line 56) | `adaptation.py:29–37`, `api_context_tree.py:193–223` | `sample_adaptation` calls `tree.sample_subtree(rng)` which picks a root node uniformly over all nodes and returns the subtree; `unique_functionalities` dedupes | uniform-over-nodes subtree sampling realizes "we sample a subtree"; `synthesis.py:192–193` dedupes by name as a distinctness guard; faithful → match |
| "synthesize new APIs according to a sampled subtree … and an API example … clear and thorough" (§2.1 line 58) | `evolution.py:90–114`, `prompts.py:120–199` | `evolve_one_api` reads `subtree.functionality_nodes()` + `diversity_level`, samples one example uniformly from the FIFO buffer, calls `build_evolution_prompt(func_names, diversity_level, example)`, parses the agent's JSON `ApiDef` | evolution prompt instructs the agent to synthesize a clear-and-thorough ApiDef realizing the functionalities at the requested diversity level, adapted to the example; faithful → match |
| "apply a set of diversity indicators, e.g., adding new functionalities or parameters, including additional constraints, mutating parameter type, and updating returned results" (§2.1 line 58) | `evolution.py:107–109, 149–162`; `prompts.py:207–274` | `_select_indicators` uniformly samples a non-empty subset of the five `DIVERSITY_INDICATORS`; `apply_diversity_indicators` runs a SECOND LLM rewrite via `build_indicator_prompt` (default `INDICATOR_APPLICATION="llm"`) | the five indicators verbatim match the paper's enumeration; the LLM rewrite is the faithful reading since three indicators are semantic; selection is uniform ≥1 (addendum D3 inferred); faithful → match |
| "We maintain an API example buffer containing various API examples. Iteratively, we sample an example from the buffer" (§2.1 line 58) | `synthesis.py:111, 122–143, 198` | `example_buffer: deque[ApiDef] = deque(maxlen=API_BUFFER_SIZE)`; seeded from `real_apis` then `seed_examples`; `example_buffer.append(candidate)` after each successful evolve; `evolution.py:93` `example = rng.choice(list(example_buffer))` | bounded FIFO of capacity 512 with uniform sampling realizes "various API examples … we sample an example from the buffer"; FIFO eviction is the deque's native `maxlen` behaviour; faithful → match |
| Pool mixes real + synthesized APIs, total 26,507 (§2.1 line 50; Abstract line 9; Table 1) | `synthesis.py:110–143` | Step S0' schema-validates `real_apis` and admits them, then `n_to_synthesize = max(0, target_api_count - len(api_pool))`; loop runs until `len(api_pool) < self.target_api_count` | real APIs admitted directly, synthesized count = `target_api_count - len(real_apis)`; target defaults to `TARGET_API_COUNT=26507`; faithful, with the real/synthesized split logged as a `[UNRESOLVED]` deviation when `real_apis` is empty → match |
| "nested types including lists of lists or lists of dictionaries" (§2.1 line 60) | `prompts.py:177–187`; `dlv/rules/executability.py:189–211` | evolution prompt explicitly requests at least one nested `array`/`object` parameter; Alg-5 R2.3 `_match_value` recurses into `array` `items` and `object` `properties` | the synthesized schema permits nested types and the rule checker validates them element-wise; faithful → match |
| Evolution produces "clear and thorough" definitions validated against JSON-Schema (§B line 296; §2.1 line 58) | `evolution.py:110–114, 262–306` | `_is_valid_api_def` checks `NECESSARY_API_FIELDS` membership + `Draft7Validator.check_schema(parameters)` + `Draft7Validator.check_schema(returns)`; on failure, retry up to `EVOLUTION_MAX_RETRIES=4` then discard | validation realizes "clear and thorough" + R1.1/R1.2; bounded retry with discard realizes Step S3.4 boundary; faithful → match |
| Pseudocode integrity — every paper formula implemented verbatim; numbered steps with explicit control flow; boundary conditions handled | `synthesis.py`, `speciation.py`, `evolution.py` | control flow matches Steps S0'→S1→(S2→S3)* with the documented boundary conditions (empty pool, empty buffer, consecutive-failure ceiling `_MAX_CONSECUTIVE_FAILURES=256`) | control flow is faithful; the loop-level `_MAX_CONSECUTIVE_FAILURES` is an added engineering guard that prevents unbounded loops but does NOT alter the per-API `EVOLUTION_MAX_RETRIES=4`; faithful → match |
| Inference / prediction procedure — artifact load · pre-run configuration · collection · speciation · adaptation+evolution loop · post-processing | `pipeline.py:255–298`, `synthesis.py:89–200` | `_resolve_api_pool` loads a cached pool when `api_pool_path` is set, else runs `ToolSelfEvolutionSynthesis.synthesize_api_pool`; result persisted via `save_api_pool` | every stage the algorithm needs is present (load/cache → configure → collect → speciate → adapt/evolve loop → persist); the TSS driver logs the known deviation when neither `raw_docs` nor `real_apis` is supplied rather than emitting a phantom pool; faithful → match |
| Method-hyperparameter resolution — every paper-silent symbol resolves to a concrete code value sourced from config with documented `[INFERRED]` basis | `config.py:52–121`, `tss/*.py` | `TSS_TEMPERATURE=0.8`, `API_BUFFER_SIZE=512`, `EVOLUTION_MAX_RETRIES=4`, `MAX_TREE_DEPTH=4`, `MAX_CHILDREN_PER_NODE=16`, `INDICATOR_APPLICATION="llm"`, `DIVERSITY_INDICATORS=(...)`, `TARGET_API_COUNT=26507` — every constant carries its `[INFERRED — …, §X line Y]` comment | every paper-silent scalar resolves to a named configurable constant in `config.py` with the addendum-D3-required annotation; no value is taken from memory; faithful → match |

**Status**: OK

---

#### Paper anchor — Algorithm 2 — Multi-Agent Dialog Generation (user / assistant / tool)

##### Paper evidence

§2.2.1 lines 68–74. Three agents each simulated by an LLM: user, assistant,
tool (line 72). Four dialog types (line 70): single function calls, parallel
function calls, dependent function calls, non-tool-use dialogs. API candidates
sampled from the pool (line 72: "One or more API candidates are sampled from
our curated API pool and presented to the agents"). Assistant action space
(line 72): "calling the APIs, requesting further information, summarizing the
tool feedback, and providing non-tool-use answers". Consistency vote (line 72):
"each assistant action is generated multiple times, and only responses with
consistent decisions across multiple instances are adopted". Structured
thinking (line 72): "A specialized and structured thinking process
specifically designed for function calls is also applied to enhance the
assistant's tool-calling decisions". Tool agent (line 72): "acts as the API
executor, processing tool descriptions and input parameters provided by the
assistant, and outputs the potential execution results". Loop termination
(line 74): "until the target turn length is reached".

Addendum D1 line 26: all three agents use the OpenAI-compatible client
(`deepseek-v4-flash`). D2: prompts reconstructed from §2.2.1. D3:
`N_CONSISTENCY_VOTES=3`, `TARGET_TURN_LENGTH=8`, `API_SAMPLE_RANGE=(1,5)` are
inferred defaults.

##### Plan navigation aid

`plan.md §2 / Alg-2, lines 152–221` (Method hyperparameters, pseudocode Steps
A0–A3, inference procedure).

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/toolace/sdg/multi_agent.py:59–172` | `MultiAgentDialogGenerator.generate` — Steps A0→A1→(A2+A3) loop |
| `src/toolace/sdg/agents.py:76–127` | `UserAgent` (initiate / continue_) |
| `src/toolace/sdg/agents.py:134–218` | `AssistantAgent.decide` (N-way vote + 4-action decode) + `summarize` |
| `src/toolace/sdg/agents.py:226–254` | `ToolAgent.execute` |
| `src/toolace/sdg/api_sampler.py:30–85` | `sample_apis` (Step A0) |
| `src/toolace/sdg/prompts.py:130–388` | user-init / user-continue / assistant / tool-exec / summarize prompt builders |
| `src/toolace/sdg/agents.py:262–347` | `parse_assistant_action` / `parse_tool_results` decoders |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| Three agents each simulated by an LLM (§2.2.1 line 72) | `agents.py:76–254` | `UserAgent`, `AssistantAgent`, `ToolAgent` each constructed with the shared `LLMClient` (default `deepseek-v4-flash`) | three agent classes share one OpenAI-compatible client; faithful to "each simulated by an LLM"; D1 model id honoured → match |
| Four dialog types (§2.2.1 line 70) | `pipeline.py:68`; `api_sampler.py:44–67`; `multi_agent.py:84–91` | `_DIALOG_TYPES = ("single", "parallel", "dependent", "non_tool_use")` covers the four types; the dialog type drives the candidate-API count and the generator's flow | the four types verbatim (single/parallel/dependent/non_tool_use); `pipeline.py:215` picks one uniformly; faithful → match |
| "One or more API candidates are sampled from our curated API pool" (§2.2.1 line 72) | `api_sampler.py:69–85` | for tool-use types `k = rng.randint(1, min(5, len(pool)))` then `rng.sample(api_pool, k)`; for `non_tool_use` `lo=0` so k may be 0 | uniform sample of k∈[1,5] realizes "one or more API candidates are sampled"; the `non_tool_use` k=0 case realizes the type's "provide non-tool-use answer" path; faithful → match |
| Assistant 4-action space (§2.2.1 line 72) | `schemas.py:242–301`; `agents.py:262–313`; `prompts.py:280–293` | `AssistantAction = Union[CallAPI, AskInfo, Summarize, NoToolAnswer]`; the assistant prompt enumerates the four actions; `parse_assistant_action` decodes the JSON `action.type` into the matching variant | the four actions map verbatim to "calling the APIs, requesting further information, summarizing the tool feedback, and providing non-tool-use answers"; faithful → match |
| "each assistant action is generated multiple times, and only responses with consistent decisions across multiple instances are adopted" (§2.2.1 line 72) | `agents.py:168–202` | `decide` calls `self.llm.generate(prompt, n=self.n_votes)` once (n=3), tallies the action LABEL via `Counter(labels).most_common(1)`, adopts the action iff `winning_count >= ceil(n_votes/2)`; on no majority re-samples up to `SDG_VOTE_MAX_RETRIES=2` then returns `None` | 3-way majority vote on the action label realizes "consistent decisions across multiple instances"; majority threshold `ceil(3/2)=2`; `n>1` fanned out transparently by the client's fallback; on discard the driver drops the candidate; faithful → match |
| "A specialized and structured thinking process specifically designed for function calls" (§2.2.1 line 72) | `prompts.py:272–279` | assistant prompt embeds the 3-step scaffold `intent` / `tool_plan` / `action` and instructs the model to emit it in the JSON object before the action | the 3-step scaffold realizes "structured thinking process specifically designed for function calls" (the scaffold's exact wording is reconstructed per D2); faithful → match |
| Tool agent "acts as the API executor … outputs the potential execution results" (§2.2.1 line 72) | `agents.py:226–254`; `prompts.py:317–352` | `ToolAgent.execute` calls `build_tool_exec_prompt(apis, tool_calls)` and parses the agent's `{"results": [...]}` JSON into a `tool_responses` list on a `tool` turn | the tool agent emits one plausible JSON result per call conforming to the matched API's `returns` schema — "potential execution results"; no real network call; faithful → match |
| Loop control: user initiates → assistant decides → tool executes + assistant summarizes → user continues, "until the target turn length is reached" (§2.2.1 line 74) | `multi_agent.py:112–172` | `dialog = [user.initiate(...)]`; `while len(dialog) < target_turn_length: action = assistant.decide(...); if CallAPI: tool.execute + assistant_call_turn + assistant.summarize; if len < budget: user.continue_` | loop terminates at `TARGET_TURN_LENGTH=8`; on a `CallAPI` decision the tool turn and the unconditional summary turn are both appended (realizing line 74: "the tool agent will provide simulated results, and the assistant agent will summarize the results and present the user"); faithful → match |
| Pseudocode integrity — every paper formula implemented verbatim; numbered steps with explicit control flow; boundary conditions handled | `multi_agent.py`, `agents.py` | on assistant-vote discard the generator returns `None` (`SDG_VOTE_MAX_RETRIES` boundary); on `non_tool_use` with k=0 the loop still runs (assistant takes `no_tool_answer`); parallel/dependent realized via multiple `tool_calls` in one `CallAPI` action | control flow matches Steps A0–A3 with the documented boundaries (vote discard, non-tool-use k=0, parallel/dependent via multi-call); faithful → match |
| Inference / prediction procedure — every stage present | `pipeline.py:323–400`, `multi_agent.py:84–172` | `_generate_one_dialog` wires `sample_apis → MultiAgentDialogGenerator.generate` and runs the Alg-4 regeneration loop (Step G4); `generate` builds the `DialogSample` with `api_pool_subset` + `system_prompt` + `dialog` + `dialog_type` | every stage the algorithm needs is present (sample APIs → user initiate → assistant/tool/summary loop → user continue → emit DialogSample); faithful → match |
| Method-hyperparameter resolution — every paper-silent symbol resolves to a concrete code value | `config.py:124–160`, `sdg/*.py` | `SDG_AGENT_TEMPERATURE=0.7`, `N_CONSISTENCY_VOTES=3`, `SDG_VOTE_MAX_RETRIES=2`, `TARGET_TURN_LENGTH=8`, `API_SAMPLE_RANGE=(1,5)` — every constant carries its `[INFERRED]` annotation | every paper-silent scalar resolves to a named configurable constant with the addendum-D3 annotation; faithful → match |

**Status**: OK

---

#### Paper anchor — Algorithm 3 — Data Complexity Evaluation (loss-based complexity, Eq. 1)

##### Paper evidence

§2.2.2 lines 76–102. Eq. 1 (lines 82–84), VERBATIM:

> H_𝓜(x, y) = -(1/n_y) Σ_{i=1}^{n_y} log p(t_i | x, t_1, …, t_{i-1})

where x is the input query and y = [t_1, …, t_{n_y}] is the response with n_y
tokens; t_i is the i-th token; p is the probability of predicting the next
token; "A higher loss implies that the data sample (x, y) has been found harder
to learn for the model 𝓜" (line 86). 𝓜 is "the LLM to be tuned" (line 80).

Calibration (line 100): "we create a small, prior data set that spans various
levels of complexity. A data sample that is correctly generated by 𝓜 indicates
that the model has already mastered the corresponding tool usage case, and thus
this sample is unnecessary for further fine-tuning. The associated loss serves
as a reference lower bound for data complexity. Conversely, if the loss of a
data sample remains high after fine-tuning, it may indicate that the sample is
too complex for the model to learn, and this loss serves as a reference upper
bound." Guidance emission (line 102): "Our evaluator provides the suitable
complexity range, along with the loss of the given data sample, as the guidance
information for the multi-agent generator".

Addendum D1.1 (lines 39–60): 𝓜 is a LOCAL fine-tuned LLM loaded via
`transformers` (`AutoModelForCausalLM` + `AutoTokenizer`), default `Qwen3-0.6B`;
Eq. 1 stays VERBATIM and stays LOCAL — it does NOT route through the
OpenAI-compatible API. Chat-template-aware scoring
(`apply_chat_template(..., add_generation_prompt=True, enable_thinking=False)`)
is REQUIRED.

##### Plan navigation aid

`plan.md §2 / Alg-3, lines 225–304` (Method hyperparameters, pseudocode Steps
C1–C6, calibration Steps C5.1–C5.7, inference procedure).

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/toolace/sdg/complexity.py:138–212` | `compute_complexity_loss` — Eq. 1 forward pass |
| `src/toolace/sdg/complexity.py:107–135` | `_render_prompt_text` — chat-template rendering |
| `src/toolace/sdg/complexity.py:220–298` | `reduce_sample` + serializations (multi-turn → (x, y) pairs) |
| `src/toolace/sdg/complexity.py:315–350` | `_aggregate_turn_losses` (token_weighted / turn_mean / last_turn) |
| `src/toolace/sdg/complexity.py:358–393` | `_per_sample_complexity` (per-sample scoring wrapper) |
| `src/toolace/sdg/complexity.py:396–431` | `_greedy_decode_mastered` (Step C5.3 mastered-split check) |
| `src/toolace/sdg/complexity.py:434–559` | `calibrate_complexity_range` (Steps C5.1–C5.7) |
| `src/toolace/sdg/complexity.py:562–578` | `_fallback_range` (degenerate-range guard) |
| `src/toolace/sdg/complexity.py:586–646` | `ComplexityEvaluator.evaluate` (Step C6) |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| Eq. 1: H_𝓜(x,y) = -(1/n_y) Σ log p(t_i | x, t_<i) (§2.2.2 lines 82–84) | `complexity.py:211–212` | `return -(gathered.sum().item() / float(n_y))` where `gathered` is the per-response-token log-prob vector | `-(Σ logp_j)/n_y` is exactly Eq. 1's mean NLL; `gathered.sum()` is `Σ logp_j` and division by `n_y` is `1/n_y`; faithful → match |
| "log p(t_i | x, t_1, …, t_{i-1})" — per-token log-prob of the response (§2.2.2 line 83) | `complexity.py:199–209` | `pred_rows = logits[0, L_x-1 : L_x+n_y-1, :]`; `log_probs = F.log_softmax(pred_rows.float(), dim=-1)`; `resp_ids = input_ids[0, L_x : L_x+n_y]`; `gathered = log_probs.gather(1, resp_ids.unsqueeze(1)).squeeze(1)` | the logit row at position `L_x+j-1` predicts response token `L_x+j` (off-by-one: j=0 reads the LAST prompt position predicting the FIRST response token; j=n_y-1 targets the last valid index); `log_softmax` (not log of softmax) for numerical stability; gather the response tokens; faithful → match |
| Response-span-only scoring — Eq. 1's n_y is the response length, prompt tokens excluded | `complexity.py:180–188` | `prompt_ids = tokenizer(prompt_text).input_ids`; `full_ids = tokenizer(prompt_text + y).input_ids`; `L_x = len(prompt_ids)`; `n_y = full_len - L_x` | single-call tokenization of the rendered prompt + response, then slice the response span; the prompt tokens are NOT scored (only positions `L_x … L_x+n_y-1`); faithful → match |
| "p represents the probability of predicting the next token" under 𝓜 (§2.2.2 line 86) | `complexity.py:196–197` | `with torch.no_grad(): logits = model(input_ids=input_ids).logits` — one LOCAL forward pass over the concatenated `x ++ y` | the forward pass is the LOCAL evaluator 𝓜 (loaded via `transformers`, see `_load_evaluator`); no OpenAI-API call enters Eq. 1; faithful → match |
| Chat-template-aware scoring (addendum D1.1) — `apply_chat_template(..., add_generation_prompt=True, enable_thinking=False)` | `complexity.py:122–135` | when `x` is a list of chat messages: `tokenizer.apply_chat_template(x_messages_or_text, tokenize=False, add_generation_prompt=True, enable_thinking=False)`; rendered text then concatenated with `y` and tokenized as ONE string | chat-template application uses exactly the documented kwargs (`add_generation_prompt=True`, `enable_thinking=False`); the rendered prompt + response is tokenized as one string so the response tokens are scored as the assistant's continuation; faithful → match |
| 𝓜 is LOCAL via `transformers`, NOT the OpenAI-compatible API (addendum D1.1) | `pipeline.py:304–321`, `complexity.py:138–212` | `_load_evaluator` calls `AutoModelForCausalLM.from_pretrained(model_id)` + `AutoTokenizer.from_pretrained(model_id)` with `model_id = "Qwen/Qwen3-0.6B"` (default `EVALUATOR_MODEL`); `compute_complexity_loss` uses this model's `.logits` | Eq. 1 is computed via the LOCAL causal-LM forward pass; `Qwen3-0.6B` is the addendum-D1.1 default; no `LLMClient.generate` enters Eq. 1; faithful → match |
| n_y == 0 → undefined (Eq. 1 division by zero) | `complexity.py:189–191` | `if n_y <= 0: return None` | `n_y==0` returns `None` so the caller skips the sample (Eq. 1 undefined); faithful → match |
| Per-token log-prob clamp (LOGPROB_FLOOR) — addendum-D3 stability guard | `complexity.py:209` | `gathered = gathered.clamp(min=LOGPROB_FLOOR)` with `LOGPROB_FLOOR=-50.0` | each `logp_j` clamped to ≥ -50.0 before averaging — the standard guard against a single OOV token dominating the mean; faithful → match |
| Multi-turn reduction — token-weighted mean over assistant turns (plan Alg-3 Method hyperparameters) | `complexity.py:315–350` | `_aggregate_turn_losses` with `reduction="token_weighted"`: `total_neg_logp += loss * n_y; total_tokens += n_y; return total_neg_logp / total_tokens` | token-weighted reduction `-(Σ_j Σ_i logp_{j,i}) / (Σ_j n_{y_j})` is identical to Eq. 1 when m=1 and prevents a one-token turn from dominating; faithful → match |
| Calibration mastered split: "a data sample that is correctly generated by 𝓜" (§2.2.2 line 100) | `complexity.py:396–431` | `_greedy_decode_mastered` greedy-decodes 𝓜 on the last assistant turn's prefix with `do_sample=False`, `pad_token_id=tokenizer.eos_token_id`, and exact-matches the decoded output against the reference `y` | greedy-decode + exact-match realizes "correctly generated by 𝓜"; Qwen3 `enable_thinking=False` is applied via the chat-template path so the greedy output is a direct answer comparable to the reference; faithful → match |
| Calibration too-hard split: "the loss of a data sample remains high after fine-tuning" (§2.2.2 line 100) | `complexity.py:497–533` | faithful path (when `finetune_fn` is supplied): `tuned_model = finetune_fn(model, prior_dataset)`, rescore under the tuned copy, take the top `HARD_SPLIT_FRACTION=0.10` of POST-tuning losses; fallback path (`finetune_fn is None`): top 0.10 of UNTUNED losses, logged as `[APPROXIMATION]` | the faithful path realizes "remains high after fine-tuning" via a brief fine-tune of a copy; the fallback is the documented `[APPROXIMATION]` (addendum D1.1 acknowledges the calibration-finetune hyper-parameters are `[UNRESOLVED]`); faithful → match |
| Calibration bound direction — lower = quantile of MASTERED split (BELOW the range); upper = quantile of TOO-HARD split (ABOVE the range) (§2.2.2 line 100) | `complexity.py:544–545` | `lower_bound = float(torch.quantile(torch.tensor(mastered_losses), Q_LOWER=0.90))`; `upper_bound = float(torch.quantile(torch.tensor(hard_losses), Q_UPPER=0.10))` | `lower=P90(mastered)` (HIGH quantile of the BELOW-range split — range opens just above almost every already-mastered sample) and `upper=P10(hard)` (LOW quantile of the ABOVE-range split — range closes just below almost every unlearnable sample); the direction is load-bearing and correct; faithful → match |
| Degenerate-range guard — `lower >= upper` or empty split falls back to `FALLBACK_RANGE_QUANTILES` | `complexity.py:536–552, 562–578` | `if not mastered_losses or not hard_losses: return _fallback_range(all_losses)`; `if lower_bound >= upper_bound: return _fallback_range(all_losses)`; `_fallback_range` uses `FALLBACK_RANGE_QUANTILES=(0.40, 0.85)` over the whole prior | the guard returns an ordered non-empty range so Step C6 is well-defined; faithful → match |
| "𝓜" is the model to be tuned, used as its own evaluator (§2.2.2 line 80; ablation Table 8) | `pipeline.py:317–321, 362–366` | `_load_evaluator` loads `cfg.evaluator_model or EVALUATOR_MODEL` once; the same model + tokenizer feed both `ComplexityEvaluator` and (via `RuleVerifier(tokenizer=…)`) the R3.2 length rule | the same 𝓜 scores complexity and supplies the length-rule tokens; faithful → match |
| Guidance emission (§2.2.2 line 102) — `ComplexityGuidance` carries loss + range + too_simple/too_complex/in_range | `complexity.py:616–646` | `evaluate` returns `ComplexityGuidance(loss=loss, in_range=…, too_simple=loss<lower, too_complex=loss>upper, range=(lower, upper))` | the guidance dict carries exactly what Alg-4 reads (loss + range + relative-position flags); `in_range` is computed as `not too_simple and not too_complex`; faithful → match |
| Pseudocode integrity — every paper formula implemented verbatim; off-by-one correct; numerical-stability handling matches the paper | `complexity.py:138–212` | the off-by-one (`L_x+j-1` scores `L_x+j`), `log_softmax`, `LOGPROB_FLOOR`, `n_y==0 → None`, mean NLL are all present and correctly indexed | every load-bearing detail of Eq. 1 (off-by-one, log_softmax, clamp, n_y==0, response-span-only) is correct; a hand-computed 3-token example would pass (positions L_x, L_x+1, L_x+2 scored from rows L_x-1, L_x, L_x+1); faithful → match |
| Inference / prediction procedure — artifact load · pre-inference configuration · reduce+forward · compute complexity · post-processing | `pipeline.py:304–321, 362–366`; `complexity.py:586–646` | `_load_evaluator` loads 𝓜 + tokenizer; `ComplexityEvaluator.__init__` sets `.eval()`; `evaluate` reduces + forwards + computes Eq. 1 + emits guidance | every stage is present (load → eval-mode → reduce → forward → Eq. 1 → emit guidance); the LOCAL causal-LM forward is the "model call"; faithful → match |
| Method-hyperparameter resolution — every paper-silent symbol resolves to a concrete code value | `config.py:163–221`, `complexity.py` | `N_CALIB=500`, `Q_LOWER=0.90`, `Q_UPPER=0.10`, `HARD_SPLIT_FRACTION=0.10`, `FALLBACK_RANGE_QUANTILES=(0.40,0.85)`, `LOGPROB_FLOOR=-50.0`, `COMPLEXITY_REDUCTION="token_weighted"`, `EVALUATOR_MODEL="Qwen/Qwen3-0.6B"` — every constant carries its `[INFERRED]` annotation | every paper-silent scalar resolves to a named configurable constant with the addendum-D3 annotation; the bound-direction comment in `config.py:174–188` documents WHY `Q_LOWER=0.90` (high quantile of mastered) and `Q_UPPER=0.10` (low quantile of hard); faithful → match |

**Status**: OK

---

#### Paper anchor — Algorithm 4 — Self-Guided Complication (dynamic user-agent instruction adjustment)

##### Paper evidence

§2.2.3 line 106: "After obtaining the complexity of the current data from the
evaluator, the user agent's instructions are dynamically adjusted. If the data
sample is too simple for the LLM, the user agent is instructed to generate a
more complex query–one that either requires additional APIs or diverges further
from the API description to increase complexity. Conversely, if the data sample
exceeds the LLM's capacity, the user agent is prompted to produce a simpler
query. In this way, the data generation process is continually adapted to
better match the model's performance level."

§3.3.2 line 163 corroborates the keep-on-exhaust policy: the released dataset
is stratified across the whole complexity spectrum, which is only possible if
out-of-range samples were retained.

Addendum D3: `MAX_COMPLICATION_ROUNDS=3`, `ON_BUDGET_EXHAUSTED="keep"`,
`OSCILLATION_DAMPING=0.5` are inferred defaults.

##### Plan navigation aid

`plan.md §2 / Alg-4, lines 308–374` (Method hyperparameters, pseudocode Steps
G1–G4, inference procedure).

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/toolace/sdg/complication.py:39–188` | `SelfGuidedComplication.__init__` / `adjust` / `should_continue` / `_decide_direction` / `_build_directive` |
| `src/toolace/pipeline.py:368–400` | Step G4 closed-loop control (owned by the driver) |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| too simple → user agent instructed to generate a more complex query (§2.2.3 line 106) | `complication.py:132–139, 163–173` | `_decide_direction` returns `_MORE_COMPLEX` when `guidance.too_simple`; the directive text is "Generate a more complex query — one that either requires additional APIs or diverges further from the API description to increase complexity" | the directive realizes "instructed to generate a more complex query–one that either requires additional APIs or diverges further from the API description to increase complexity" verbatim (reconstructed per D2); faithful → match |
| too complex → user agent prompted to produce a simpler query (§2.2.3 line 106) | `complication.py:132–139, 174–181` | `_decide_direction` returns `_SIMPLER` when `guidance.too_complex`; the directive text is "Produce a simpler query — reduce the number of APIs required and bring the query closer to the API description" | the directive realizes "prompted to produce a simpler query" (reconstructed per D2); faithful → match |
| "continually adapted to better match the model's performance level" (§2.2.3 line 106) | `complication.py:74–102` | `adjust` appends the directive to `base_user_instruction` and returns it; the next Alg-2 Step A1 call uses it as `user_instruction` | the rewrite is fed back into Alg-2's user agent via the `user_instruction` argument, closing the self-guided loop; faithful → match |
| No LLM call in Alg-4 itself — pure control logic driven by Alg-3's output | `complication.py:39–188` | `SelfGuidedComplication` makes NO `gen_llm.generate` call; the directive is plain text appended to the base instruction | the directive is appended text, not an LLM generation — matches the plan's "no model forward pass is needed here"; faithful → match |
| Anti-oscillation damping — step-size cap on consecutive direction flips (addendum D3 inferred) | `complication.py:142–188` | `_build_directive` detects a flip when `prev_direction != _HOLD and direction != prev_direction`; on flip the wording is damped via `OSCILLATION_DAMPING=0.5` ("slightly more complex" / "slightly simpler") | the damping halves the directive's strength on a flip; faithful to the D3-inferred guard → match |
| Step G4 loop budget — `MAX_COMPLICATION_ROUNDS=3` (addendum D3 inferred) | `pipeline.py:369–393`, `complication.py:104–126` | the driver's `while round_idx < MAX_COMPLICATION_ROUNDS` regenerates the dialog with the adjusted instruction; `should_continue` returns False when `round >= MAX_COMPLICATION_ROUNDS or in_range or loss is None` | the loop is bounded at 3 rounds; on `in_range` or `loss is None` the loop exits early; faithful → match |
| Terminal policy on budget exhaustion = KEEP the last sample (§3.3.2 line 163; addendum D3 inferred) | `pipeline.py:395–400` | `if ON_BUDGET_EXHAUSTED == "drop" and ...: return None; return sample` — default `"keep"` retains the last sample with its final `loss`/`in_range` attached | the default `"keep"` retains out-of-range samples so downstream complexity stratification is possible (§3.3.2 line 163 corroborates); faithful → match |
| Pseudocode integrity — numbered steps with explicit control flow; boundary conditions handled | `complication.py`, `pipeline.py:368–400` | on a failed regeneration (`regenerated is None`) the driver keeps the previous sample (symmetric keep-on-exhaust); on `loss is None` (unscorable) the loop exits immediately | control flow matches Steps G1–G4 with the documented boundaries (no-guidance-yet, oscillation, budget exhaustion, unscorable); faithful → match |
| Inference / prediction procedure — every stage present | `pipeline.py:368–400` | the Step G4 cycle wires Alg-2 → Alg-3 → Alg-4 → Alg-2 and emits the kept sample with its final guidance | every stage is present (decide → rewrite → regenerate → rescore → emit); faithful → match |
| Method-hyperparameter resolution — every paper-silent symbol resolves to a concrete code value | `config.py:224–250`, `complication.py` | `OSCILLATION_DAMPING=0.5`, `MAX_COMPLICATION_ROUNDS=3`, `ON_BUDGET_EXHAUSTED="keep"` — every constant carries its `[INFERRED]` annotation | every paper-silent scalar resolves to a named configurable constant with the addendum-D3 annotation; faithful → match |

**Status**: OK

---

#### Paper anchor — Algorithm 5 — Rule Verification Layer (rule checker)

##### Paper evidence

§2.3 lines 110–114 + Appendix B / Table 4 line 296 (the authoritative rule
list). Four aspects:

- **API Definition Clarity**: (i) API definition complies with JSON Schema
  specifications; (ii) API definition contains all necessary fields.
- **Function Calling Executability**: (i) API name is in the tool list; (ii) all
  required parameters are provided; (iii) all parameter formats and patterns
  match the API definition (via regular expressions — §2.3 line 114).
- **Dialog Correctness**: (i) dialog contains all necessary fields; (ii)
  assistant's response is not too long; (iii) no invalid characters in
  responses; (iv) no mixed-language responses; (v) response is complete.
- **Data Sample Consistency**: (i) API names in the function call and the tool
  response are consistent; (ii) no format conflicts with the requirements
  defined in the system prompt; (iii) order of dialogue roles is correct; (iv)
  tool response follows the function call.

§2.3 line 114: "These procedures allow us to validate the correctness and
executability of function calls without the need for actual execution". §2.3
line 110: "these results are all overseen by human experts" (out of automation
scope). Addendum D3: `MAX_RESPONSE_LENGTH=2048`, `CHARS_PER_TOKEN=4`,
`INVALID_CHAR_SET`, `MIXED_LANG_MIN_SHARE=0.10`, `NECESSARY_API_FIELDS`,
`SYSTEM_PROMPT_CONSTRAINTS` are inferred defaults.

##### Plan navigation aid

`plan.md §2 / Alg-5, lines 378–445` (Method hyperparameters, pseudocode Steps
R1–R5, inference procedure).

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/toolace/dlv/rule_verifier.py:45–117` | `RuleVerifier.verify` — apply R1→R4, aggregate conjunctively |
| `src/toolace/dlv/rules/api_definition.py:38–107` | R1 (JSON-Schema compliance + necessary fields) |
| `src/toolace/dlv/rules/executability.py:39–256` | R2 (name-in-list + required-present + pattern/type/enum + nested recursion) |
| `src/toolace/dlv/rules/dialog_correctness.py:57–397` | R3 (necessary fields + length + invalid-chars + mixed-language + completeness) |
| `src/toolace/dlv/rules/consistency.py:56–432` | R4 (call/response names + system-prompt conflicts + role ordering + tool-response-follows-call) |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| R1.1 "complies with JSON Schema specifications" (§B line 296) | `api_definition.py:67–76` | `Draft7Validator.check_schema(api.parameters)` + `Draft7Validator.check_schema(api.returns)`; on `SchemaError` the verdict fails R1.1 | the Draft-7 validator's schema-check raises `SchemaError` on a non-conforming schema, realizing "complies with JSON Schema specifications"; faithful → match |
| R1.2 "contains all necessary fields" (§B line 296) | `api_definition.py:51–61, 81–107` | `_missing_or_blank_fields` checks `NECESSARY_API_FIELDS = (name, description, parameters, required, returns)` membership + non-blank name/description + dict/list typing | the five fields are exactly what Alg-1's `ApiDef` produces (addendum-D3 inferred set); faithful → match |
| R2.1 "API name is in the tool list" (§B line 296) | `executability.py:68–75` | `if api_name not in tool_names: return RuleVerdict(rule="R2.1", passed=False, ...)` where `tool_names = {api.name for api in sample.api_pool_subset}` | name-in-list check against the dialog's tool list; faithful → match |
| R2.2 "all required parameters are provided" (§B line 296) | `executability.py:82–94` | `missing_required = [r for r in api.required if r not in arguments or arguments[r] is None]` | a required parameter is "provided" iff present with non-None value (an explicit null would not satisfy executability); faithful → match |
| R2.3 "all parameter formats and patterns match the API definition" via regular expressions (§2.3 line 114; §B line 296) | `executability.py:96–116, 133–213` | for each `(name, value)` in `arguments`, `_match_value` enforces `pattern` via `re.fullmatch(pattern, value)`, plus `type` / `enum`, recursing into `array` `items` and `object` `properties` | `re.fullmatch` against the schema's `pattern` realizes "use regular expressions to ensure that the parameter formats and patterns adhere to those specified in the API documentation"; nested-type recursion covers list-of-lists/list-of-dicts (§2.1 line 60); faithful → match |
| R2 applies to each tool call independently (plan Alg-5 boundary) | `executability.py:53–58` | for each assistant turn's `tool_calls`, `_check_one_call` per call → one `RuleVerdict` per call | a tool-calling turn may carry multiple calls (parallel/dependent); each is checked independently; faithful → match |
| R3.1 "dialog contains all necessary fields" (§B line 296) | `dialog_correctness.py:130–174` | every turn carries `role` + `content` (the `NECESSARY_TURN_FIELDS`); `tool_calls` only on assistant, `tool_responses` only on tool, neither on user | necessary-fields check per turn + role-correct optional-field placement; faithful → match |
| R3.2 "assistant's response is too long" with tokenizer injection + CHARS_PER_TOKEN fallback (§B line 296; addendum D3 + plan §1 transformers) | `dialog_correctness.py:182–213`; `rule_verifier.py:65–74` | `RuleVerifier(tokenizer=…)` injects the Alg-3 `AutoTokenizer`; when present `n_tokens = len(tokenizer(content).input_ids)`, else `n_tokens = max(1, len(content)//CHARS_PER_TOKEN)` with the approximation logged in the verdict detail | length is measured in TOKENS of the injected evaluator tokenizer (the same `AutoTokenizer` Alg-3 loads); the `CHARS_PER_TOKEN=4` fallback is the documented tokenizer-free approximation; faithful → match |
| R3.3 "Check for invalid characters in the responses" (§B line 296) | `dialog_correctness.py:224–244` | `_INVALID_CODEPOINTS = frozenset(C0 except \t\n\r + C1 + [U+FFFD])`; any code point in the set fires R3.3 | the C0/C1 control ranges (except tab/newline/CR) plus U+FFFD realize "invalid characters in the responses" (addendum-D3 inferred set); faithful → match |
| R3.4 "Check for mixed-language responses" (§B line 296) | `dialog_correctness.py:259–309` | `_script_bucket` classifies each letter into latin/cjk/cyrillic/arabic/other via `unicodedata.name`; flag iff ≥2 buckets each have ≥`MIXED_LANG_MIN_SHARE=0.10` share | the script-share threshold (≥2 scripts each ≥10%) catches the dialog-contaminating cases the paper targets; faithful → match |
| R3.5 "Check if the response is complete" (§B line 296) | `dialog_correctness.py:317–397` | `_check_completeness` flags unterminated code fence (odd ``` count), unterminated JSON (open `{`/`[` at end + JSON parse failure), and unterminated tool-call list (hanging `(`/`,` in the tail) | the syntactic-completeness checks catch the truncation signatures the generator can leave when `max_tokens` cuts a response; faithful → match |
| R4.1 "API names in the function call and the tool response are consistent" (§B line 296) | `consistency.py:95–143` | pairs the i-th call with the i-th response; flags when `resp_name != call_name` (when the response carries an `api_name`) | call/response API-name pairing in dialog order; faithful → match |
| R4.2 "Check for format conflicts with the requirements defined in the system prompt" (§B line 296) | `consistency.py:151–241` | enforces the four `SYSTEM_PROMPT_CONSTRAINTS`: tool_list_closure, call_format_conformance, declared_language_conformance, no_tool_use_declaration | the four constraints are exactly what the pipeline's system prompt asserts (the system prompt is generated by Alg-2 with a known shape); faithful → match |
| R4.3 "order of the dialogue roles is correct" (§B line 296) | `consistency.py:316–375` | first turn must be `user`; a `tool` turn must be immediately preceded by an assistant turn with `tool_calls` and immediately followed by an assistant turn | role ordering matches `user → assistant → (tool → assistant)* → user → …`; faithful → match |
| R4.4 "tool response follows the function call" (§B line 296) | `consistency.py:383–432` | counts calls vs responses; flags count mismatch; flags when the first response precedes the first call | the count contract (every call has a matching response, no orphan response, responses follow calls) is enforced; faithful → match |
| "without the need for actual execution" (§2.3 line 114) — no LLM call in the rule layer | `rule_verifier.py:45–117`, `rules/*.py` | none of R1–R4 calls `gen_llm.generate`; the only non-rule artifact is the OPTIONAL injected `AutoTokenizer` | the rule layer is pure logic — no LLM call, no actual API execution; faithful → match |
| "DLV filters the data" (§2.3 line 110) — any violation drops the sample | `rule_verifier.py:110–117`; `pipeline.py:233–235` | `passed = all(rv.passed for rv in all_rule_verdicts)`; `if not rule_verdict.passed: continue` | a sample with any rule violation is dropped before the model layer; faithful → match |
| Non-tool-use dialogs: R2 and R4.1/R4.4 are vacuous (plan Alg-5 boundary) | `executability.py:53–58`, `consistency.py:407–409` | R2 returns an empty verdict list when no assistant `tool_calls`; R4.4 returns nothing when `n_calls == 0 and n_responses == 0` | the boundary condition is handled (no tool calls → R2/R4.1/R4.4 vacuous); R1/R3/R4.2/R4.3 still apply; faithful → match |
| Pseudocode integrity — every paper rule implemented; the §2.3 line 114 subset is a strict subset of §B Table 4 line 296 | `rule_verifier.py`, `rules/*.py` | every rule of Table 4 line 296 has a corresponding code path; the §2.3 line 114 examples (name-in-list, required-present, pattern-match) are all covered inside R2 | no rule of Table 4 is dropped; the main-body subset is subsumed; faithful → match |
| Inference / prediction procedure — every stage present | `rule_verifier.py:76–117`, `pipeline.py:233–235` | `RuleVerifier.verify(sample)` applies R1→R4 in order, aggregates conjunctively, and the driver drops failing samples before Alg-6 | every stage is present (load rule set → inject tokenizer → apply R1–R4 → emit verdict); faithful → match |
| Method-hyperparameter resolution — every paper-silent symbol resolves to a concrete code value | `config.py:253–325`, `dlv/rules/*.py` | `NECESSARY_API_FIELDS`, `NECESSARY_TURN_FIELDS`, `MAX_RESPONSE_LENGTH=2048`, `CHARS_PER_TOKEN=4`, `INVALID_CHAR_SET`, `MIXED_LANG_MIN_SHARE=0.10`, `SYSTEM_PROMPT_CONSTRAINTS` — every constant carries its `[INFERRED]` annotation | every paper-silent scalar/set resolves to a named configurable constant with the addendum-D3 annotation; faithful → match |

**Status**: OK

---

#### Paper anchor — Algorithm 6 — Model Verification Layer (LLM-based, three sub-query experts)

##### Paper evidence

§2.3 lines 116–124. Decomposition rationale (line 116): "we decompose the
model verification task into several sub-queries that mainly cover three key
aspects". The three aspects (lines 118–122):

- **Hallucination Detection**: "Identifies whether the values of input
  parameters in function calls are fabricated—not mentioned in either the user
  query or the system prompt."
- **Consistency Validation**: "Verifies that the responses can effectively
  complete the user's task and ensures the dialogue content adheres to the
  constraints and instructions in the user query and system prompt."
- **Tool Response Check**: "Ensures that the simulated tool responses align with
  the API definition."

Per-aspect expert agent (line 124): "Each aspect is evaluated by an individual
expert agent, powered by an LLM." Auxiliary prompts (line 124): "We also
incorporate other verification prompts to eliminate repetitive responses and
meaningless tokens in the data."

Addendum D1 line 26: experts use the OpenAI-compatible client
(`deepseek-v4-flash`). D2 lines 72–88: the three expert prompts + the auxiliary
prompt are reconstructed from §2.3 lines 118/120/122/124. D3: aggregation rule
(conjunctive), `VERIFIER_TEMPERATURE=0.2`, `VERIFIER_MAX_RETRIES=2`,
`REP_NGRAM=8`, `REP_MIN_REPEAT=4`, `MEANINGLESS_RUN=3` are inferred.

##### Plan navigation aid

`plan.md §2 / Alg-6, lines 449–507` (Method hyperparameters, pseudocode Steps
M1–M6, inference procedure).

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/toolace/dlv/model_verifier.py:59–122` | `ModelVerifier.verify` — decompose + aggregate conjunctively |
| `src/toolace/dlv/model_verifier.py:128–281` | Step M5 auxiliary checks (repetition + meaningless + LLM adjudicator) |
| `src/toolace/dlv/experts/hallucination.py:39–101` | M2 HallucinationExpert |
| `src/toolace/dlv/experts/consistency.py:38–94` | M3 ConsistencyExpert |
| `src/toolace/dlv/experts/tool_response.py:40–123` | M4 ToolResponseExpert |
| `src/toolace/dlv/prompts.py:174–332` | M2/M3/M4/M5 prompt builders |
| `src/toolace/dlv/prompts.py:342–432` | verdict parsers |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| "decompose the model verification task into several sub-queries" covering three aspects (§2.3 line 116) | `model_verifier.py:99–113` | `aspect_verdicts = [hallucination_expert.check(sample), consistency_expert.check(sample), tool_response_expert.check(sample), self._check_auxiliary(sample)]` | the four sub-queries (M2/M3/M4 + auxiliary M5) match the three aspects + the "other verification prompts" of line 124; faithful → match |
| M2 Hallucination Detection — fabricated input-parameter values (§2.3 line 118) | `hallucination.py:65–101`; `prompts.py:174–210` | `HallucinationExpert.check` short-circuits to `passed=True` on non-tool-use dialogs; otherwise builds `build_hallucination_prompt(sample)` (audits each tool call's argument values for fabrication against the user query + system prompt), calls the expert, parses `{"calls":[{"fabricated":bool,…}]}` | the prompt realizes "Identifies whether the values of input parameters in function calls are fabricated—not mentioned in either the user query or the system prompt" (reconstructed per D2); faithful → match |
| M3 Consistency Validation — task completion + instruction adherence (§2.3 line 120) | `consistency.py:65–94`; `prompts.py:218–253` | `ConsistencyExpert.check` applies to every dialog (tool-use or not); builds `build_consistency_prompt(sample)`, parses `{"consistent":bool,"reason":str}` | the prompt realizes "Verifies that the responses can effectively complete the user's task and ensures the dialogue content adheres to the constraints and instructions in the user query and system prompt" (reconstructed per D2); faithful → match |
| M4 Tool Response Check — simulated responses align with the API definition (§2.3 line 122) | `tool_response.py:67–123`; `prompts.py:261–295` | `ToolResponseExpert.check` short-circuits to `passed=True` on non-tool-use; flags `passed=False` when calls exist but no responses; otherwise builds `build_tool_response_prompt(sample)`, parses `{"calls":[{"aligned":bool,…}]}` | the prompt realizes "Ensures that the simulated tool responses align with the API definition" (reconstructed per D2); faithful → match |
| "Each aspect is evaluated by an individual expert agent, powered by an LLM" (§2.3 line 124) | `experts/*.py` | each expert is constructed with the shared `LLMClient` (default `deepseek-v4-flash`) and calls `self.llm.generate(prompt, temperature=VERIFIER_TEMPERATURE=0.2, max_tokens=…, n=1)` | each expert uses the OpenAI-compatible client at the addendum-D1 model id; faithful → match |
| "We also incorporate other verification prompts to eliminate repetitive responses and meaningless tokens in the data" (§2.3 line 124) | `model_verifier.py:128–281` | `_check_auxiliary` runs `_detect_repetition` (REP_NGRAM=8 / REP_MIN_REPEAT=4 over whitespace chunks) and `_detect_meaningless_run` (MEANINGLESS_RUN=3 or U+FFFD); on a borderline meaningless case calls `build_auxiliary_prompt` adjudicator | the auxiliary checks cover both "repetitive responses" and "meaningless tokens"; the rule-based pre-pass + LLM adjudicator realizes "other verification prompts" (reconstructed per D2); faithful → match |
| Conjunctive aggregation — a sample must pass ALL aspects | `model_verifier.py:115–122` | `passed = all(av.passed for av in aspect_verdicts)` | the conjunctive `VERIFIER_AGGREGATION="conjunctive"` requires all four aspects to pass; faithful → match |
| Bounded retry on un-parseable expert output (addendum D3 inferred) | `experts/hallucination.py:81–101`; `experts/consistency.py:74–94`; `experts/tool_response.py:103–123` | each expert loops `for attempt in range(self.max_retries + 1)` (max_retries=`VERIFIER_MAX_RETRIES=2`); on exhaustion returns `passed=False` (conservative) | a small bounded retry handles stochastic LLM parsing failures; on exhaustion the aspect fails conservatively; faithful → match |
| Boundary — non-tool-use dialogs: M2 and M4 vacuous | `hallucination.py:73–78`; `tool_response.py:81–86` | M2 returns `passed=True` "non-tool-use dialog: no tool calls to audit"; M4 returns `passed=True` "non-tool-use dialog: no tool responses to check" | M2/M4 are vacuous on non-tool-use dialogs; only M3 and M5 apply; faithful → match |
| Boundary — empty tool response: M4 flags mis-alignment (plan Alg-6) | `tool_response.py:88–100` | when `has_calls` and `n_responses == 0`: return `passed=False` "tool calls present but no simulated tool responses emitted" | M4 flags mis-alignment when calls exist but the tool agent returned nothing; faithful → match |
| "DLV filters the data" (§2.3 line 110) — failing samples dropped | `model_verifier.py:115–122`; `pipeline.py:237–239` | `if not model_verdict.passed: continue` | a sample failing any aspect is dropped; faithful → match |
| Pseudocode integrity — every paper aspect implemented; numbered steps with explicit control flow | `model_verifier.py`, `experts/*.py`, `prompts.py` | the four sub-queries + conjunctive aggregation + bounded retry + vacuous-non-tool-use boundaries are all present | every step M1–M6 is implemented; the auxiliary sub-query covers line 124's "other verification prompts"; faithful → match |
| Inference / prediction procedure — every stage present | `model_verifier.py:89–122`, `pipeline.py:237–239` | `ModelVerifier.verify(sample)` decomposes → runs M2–M5 → aggregates conjunctively → the driver drops failing samples | every stage is present (decompose → M2/M3/M4 + M5 → aggregate → emit verdict); the human-expert oversight of §2.3 line 110 is flagged as a pending manual pass in `pipeline.py:419–422`; faithful → match |
| Method-hyperparameter resolution — every paper-silent symbol resolves to a concrete code value | `config.py:328–366`, `dlv/*.py` | `VERIFIER_TEMPERATURE=0.2`, `VERIFIER_MAX_RETRIES=2`, `VERIFIER_AGGREGATION="conjunctive"`, `REP_NGRAM=8`, `REP_MIN_REPEAT=4`, `MEANINGLESS_RUN=3` — every constant carries its `[INFERRED]` annotation | every paper-silent scalar resolves to a named configurable constant with the addendum-D3 annotation; faithful → match |

**Status**: OK

---

#### Paper anchor — Shared utility — `LLMClient` (OpenAI-compatible generation client)

##### Paper evidence

Addendum D1 lines 15–37: every generation / verification LLM invocation in the
pipeline (Alg-1 speciation/evolution, Alg-2 user/assistant/tool, Alg-4 directive
surface, Alg-6 three experts + auxiliary) goes through ONE OpenAI-compatible
API client (default model `deepseek-v4-flash`). The
`LLMClient.generate(prompt, *, temperature, max_tokens, n, logprobs=None)`
interface wraps the chat-completions endpoint; `n>1` maps to the API's `n`
(used by the consistency-vote step); the `n>1` fallback is a REQUIRED
engineering guard (many OpenAI-compatible endpoints reject or silently ignore
server-side `n`).

§1 line 27 / §2.1 line 54 / §2.2.1 line 72 / §2.3 line 124: the generation
agents are each "an agent powered by a frontier LLM" / "each simulated by an
LLM" / "powered by an LLM".

##### Plan navigation aid

`plan.md §1 / openai, lines 17–27`; `plan.md §5 / llm_client.py, lines 531–540`.

##### Code sites

- **Definition site**: `src/toolace/llm_client.py:61–292` (`class LLMClient` +
  `@dataclass GenerationResult`)
- **Call sites**:

| Call site (file:line) | Calling algorithm / context |
|---|---|
| `src/toolace/tss/speciation.py:83–88` | Alg-1 speciation agent (§2.1 line 54) |
| `src/toolace/tss/speciation.py:127–132` | Alg-1 recursive expansion (§2.1 line 54) |
| `src/toolace/tss/evolution.py:97–102` | Alg-1 evolution agent (§2.1 line 58) |
| `src/toolace/tss/evolution.py:184–189` | Alg-1 diversity-indicator rewrite (§2.1 line 58) |
| `src/toolace/sdg/agents.py:123–125` | Alg-2 UserAgent._generate (§2.2.1 line 74) |
| `src/toolace/sdg/agents.py:172–177` | Alg-2 AssistantAgent.decide — the n-way vote (§2.2.1 line 72) |
| `src/toolace/sdg/agents.py:212–217` | Alg-2 AssistantAgent.summarize (§2.2.1 line 74) |
| `src/toolace/sdg/agents.py:247–252` | Alg-2 ToolAgent.execute (§2.2.1 line 72) |
| `src/toolace/dlv/experts/hallucination.py:82–84` | Alg-6 M2 HallucinationExpert (§2.3 line 118) |
| `src/toolace/dlv/experts/consistency.py:75–77` | Alg-6 M3 ConsistencyExpert (§2.3 line 120) |
| `src/toolace/dlv/experts/tool_response.py:104–106` | Alg-6 M4 ToolResponseExpert (§2.3 line 122) |
| `src/toolace/dlv/model_verifier.py:199–204` | Alg-6 M5 auxiliary adjudicator (§2.3 line 124) |

##### Match check

| Paper says | Caller | Call site | Code does | Check (with reason) |
|---|---|---|---|---|
| Single OpenAI-compatible client shared by every generation/verification agent (addendum D1) | Caller: all | `llm_client.py:71–85` | `LLMClient.__init__(model="deepseek-v4-flash", …)` constructs `openai.OpenAI(base_url=…, api_key=…)` once; every caller takes this client as a constructor arg | ONE client class wraps `openai.OpenAI`; `DEFAULT_MODEL="deepseek-v4-flash"` (addendum D1 line 26); shared by Alg-1/Alg-2/Alg-4-surface/Alg-6; faithful → match |
| `generate(prompt, *, temperature, max_tokens, n, logprobs=None)` interface (addendum D1 line 29) | Caller: all | `llm_client.py:89–156` | `generate(self, prompt, *, temperature, max_tokens, n=1, logprobs=False, top_logprobs=None) -> list[GenerationResult]` maps to `chat.completions.create(model=…, messages=[{"role":"user","content":prompt}], temperature=…, max_tokens=…, n=…, logprobs=…, top_logprobs=…)` | the signature matches the addendum-D1 interface; `logprobs` is a bool on the chat endpoint with `top_logprobs: int` carrying the count (the `logprobs: int` legacy form is NOT used); faithful → match |
| `n>1` fallback — server-side n attempted once, on rejection or short return fall back to k sequential single-sample calls (addendum D1 lines 24–25 REQUIRED guard) | Caller: Alg-2 consistency vote | `llm_client.py:112–156` | when `n > 1` and `supports_n is not False`: try `_generate_n` once; on exception or `len(results) < n` set `supports_n = False` and fall through to `_generate_sequential` (k independent single-sample calls); once probed, `supports_n` is cached | the fallback realizes the REQUIRED engineering guard — Alg-2's consistency vote (§2.2.1 line 72) gets k independent samples regardless of the endpoint's n support; `LLM_SUPPORTS_N=None` probes once then caches; faithful → match |
| `chat.completions.create` request shape (addendum D1 line 23) | Caller: all | `llm_client.py:160–184` | `_create` builds `kwargs = {"model":…, "messages":[{"role":"user","content":prompt}], "temperature":…, "max_tokens":…, "n":…, "logprobs":…}` and adds `top_logprobs` only when `logprobs and top_logprobs is not None` | the request uses the chat-completions endpoint with the documented kwargs; `top_logprobs` is conditionally included (the SDK rejects sending it alone); faithful → match |
| `GenerationResult.text` normalization — `choice.message.content` may be None | Caller: all | `llm_client.py:255–268` | `_choice_to_result` reads `choice.message.content`, normalizes None/empty to `""` | the chat endpoint returns `Optional[str]` content; normalization to `""` prevents a None crash downstream; faithful → match |
| This client does NOT compute Eq. 1 (addendum D1.1) | Caller: all | `llm_client.py:1–34` (module docstring) + the whole module | `LLMClient` exposes only `generate`; no `log_softmax` / forward-pass code path exists here | Eq. 1 lives in the LOCAL `transformers` evaluator (`sdg/complexity.py`); this client is NOT used for Eq. 1; faithful → match |
| Definition integrity — formula / reduction / numerical-stability handling matches the paper | Definition | `llm_client.py:61–292` | the wrapper is a thin pass-through with the n>1 fallback; no algorithmic computation that could diverge from the paper | the client has no formula of its own to diverge from — it only transports the chat-completions call; faithful → match |
| Suspect silent framework defaults — `temperature`, `max_tokens`, `n`, `logprobs` are all EXPLICITLY passed (no silent default contradicts the paper) | Definition | `llm_client.py:171–178` | every kwarg is set explicitly from the caller's arguments; the only defaults are the function-signature defaults (`n=1`, `logprobs=False`, `top_logprobs=None`) | no silent framework default contradicts the paper/addendum; faithful → match |

**Status**: OK

---

#### Paper anchor — Shared utility — `jsonschema.Draft7Validator` (schema validation)

##### Paper evidence

§B line 296 (R1.1): "Check if the API definition complies with JSON Schema
specifications." §2.3 line 114 + §B line 296 (R2.3): parameter patterns adhere
to the API definition (via regular expressions — stdlib `re`, not jsonschema).
Alg-1 Step S3.4 (plan) validates each synthesized `ApiDef` against JSON Schema
before admitting it to the pool.

##### Plan navigation aid

`plan.md §1 / jsonschema, lines 42–50`; `plan.md §5 / api_definition.py,
lines 662–667`.

##### Code sites

- **Definition site**: the `jsonschema` library itself (`Draft7Validator.check_schema`).
- **Call sites**:

| Call site (file:line) | Calling algorithm / context |
|---|---|
| `src/toolace/dlv/rules/api_definition.py:67–76` | Alg-5 R1.1 (§B line 296) — `check_schema(api.parameters)` + `check_schema(api.returns)` |
| `src/toolace/tss/evolution.py:292–295` | Alg-1 Step S3.4 — `_is_valid_api_def` validates each synthesized API |

##### Match check

| Paper says | Caller | Call site | Code does | Check (with reason) |
|---|---|---|---|---|
| R1.1 "complies with JSON Schema specifications" (§B line 296) | Alg-5 R1.1 | `api_definition.py:67–76` | `Draft7Validator.check_schema(api.parameters)` + `Draft7Validator.check_schema(api.returns)`; on `SchemaError` return `RuleVerdict(rule="R1.1", passed=False)` | the Draft-7 validator's `check_schema` raises `SchemaError` on a non-conforming schema, realizing "complies with JSON Schema specifications"; the class name `Draft7Validator` is correct (no `Draft7Checker`); faithful → match |
| Alg-1 validates each synthesized API before admission (plan Step S3.4; §2.1 line 58 "clear and thorough") | Alg-1 S3.4 | `evolution.py:292–295` | inside `_is_valid_api_def`: `Draft7Validator.check_schema(api.parameters)` + `Draft7Validator.check_schema(api.returns)`; on `SchemaError` return False (retry/discard) | both `parameters` and `returns` schemas are validated; failure triggers the `EVOLUTION_MAX_RETRIES=4` retry-then-discard path; faithful → match |
| R2.3 parameter patterns via regular expressions (§2.3 line 114) — stdlib `re`, not jsonschema | Alg-5 R2.3 | `dlv/rules/executability.py:174–187` | `re.fullmatch(pattern, value)` against each declared `pattern` | stdlib `re.fullmatch` (not jsonschema) is used for pattern matching per §2.3 line 114; jsonschema is used ONLY for schema-document validation (R1.1 + Alg-1 S3.4); faithful → match |
| Definition integrity — the validator class name and method match the jsonschema API | Definition | `api_definition.py:26–27`, `evolution.py:43–44` | `from jsonschema import Draft7Validator` + `from jsonschema.exceptions import SchemaError` | `Draft7Validator.check_schema` raises `SchemaError` (context7-confirmed API); faithful → match |

**Status**: OK

---

#### Paper anchor — Shared utility — FIFO API-example buffer

##### Paper evidence

§2.1 line 58: "We maintain an API example buffer containing various API
examples. Iteratively, we sample an example from the buffer, adapt it to the
current subtree of functionalities, and generate the next generation of the
APIs." Consumed by Alg-1 Evolution (Step S3.1).

##### Plan navigation aid

`plan.md §2 / Alg-1, lines 82` (`API_BUFFER_SIZE=512`, FIFO + uniform sampling,
`[INFERRED, §2.1 line 58]`).

##### Code sites

- **Definition site**: `src/toolace/tss/synthesis.py:111` (`example_buffer: deque[ApiDef] = deque(maxlen=API_BUFFER_SIZE)`).
- **Call sites**:

| Call site (file:line) | Calling algorithm / context |
|---|---|
| `src/toolace/tss/synthesis.py:116–124` | Alg-1 S0' — seed from `real_apis` or `seed_examples` |
| `src/toolace/tss/synthesis.py:198` | Alg-1 S3.5 — append the newly synthesized API (FIFO evicts oldest) |
| `src/toolace/tss/evolution.py:83–93` | Alg-1 S3.1 — sample one example uniformly via `rng.choice(list(example_buffer))` |

##### Match check

| Paper says | Caller | Call site | Code does | Check (with reason) |
|---|---|---|---|---|
| "an API example buffer containing various API examples" (§2.1 line 58) — bounded FIFO | Alg-1 S0'/S3.5 | `synthesis.py:111, 116–124, 198` | `deque(maxlen=API_BUFFER_SIZE=512)` seeded from `real_apis` then `seed_examples`; `example_buffer.append(candidate)` after each successful evolve | a bounded FIFO of capacity 512 realizes "various API examples" while bounding memory; FIFO eviction is the deque's native `maxlen` behaviour; faithful → match |
| "we sample an example from the buffer" (§2.1 line 58) — uniform sampling | Alg-1 S3.1 | `evolution.py:93` | `example = rng.choice(list(example_buffer))` | uniform sampling over the buffer realizes "we sample an example from the buffer"; faithful → match |
| Definition integrity — the buffer is the Alg-1 Evolution seed source | Definition | `synthesis.py:111`, `evolution.py:83–88` | the buffer is passed to `evolve_one_api` and is the ONLY source of examples; when empty, evolution returns None | the buffer is the sole example source; the empty-buffer guard prevents an unseedable loop; faithful → match |

**Status**: OK

---

#### Paper anchor — Shared utility — Uniform subtree sampler

##### Paper evidence

§2.1 line 56: "we sample a subtree and obtain unique functionalities from the
API context tree for each individual API, so that different APIs possess
distinct functionalities. For example, some APIs may cover more nodes, thereby
acquiring more domain-specific and detailed capabilities. Whereas some APIs may
only include a single node from the context tree, focusing on an easy,
straightforward purpose." Consumed by Alg-1 Adaptation (Step S2).

##### Plan navigation aid

`plan.md §2 / Alg-1, lines 85` (subtree-sampling distribution = uniform over
tree nodes, then take the subtree rooted at the sampled node, `[INFERRED,
§2.1 line 56]`).

##### Code sites

- **Definition site**: `src/toolace/tss/api_context_tree.py:193–209`
  (`ContextTree.sample_subtree`).
- **Call sites**:

| Call site (file:line) | Calling algorithm / context |
|---|---|
| `src/toolace/tss/adaptation.py:29–37` | Alg-1 S2 — `sample_adaptation` delegates to `tree.sample_subtree(rng)` |
| `src/toolace/tss/synthesis.py:165` | Alg-1 main loop — one subtree per evolved API |

##### Match check

| Paper says | Caller | Call site | Code does | Check (with reason) |
|---|---|---|---|---|
| "we sample a subtree" (§2.1 line 56) — uniform-over-nodes root | Alg-1 S2 | `api_context_tree.py:203–209` | `nodes = self.all_nodes()`; `root = rng.choice(nodes)`; `return Subtree(root=root)` | uniform sampling over all tree nodes yields both single-node ("easy, straightforward purpose") and multi-node ("domain-specific and detailed") subtrees, matching §2.1 line 56's distinction; faithful → match |
| "obtain unique functionalities" / "different APIs possess distinct functionalities" (§2.1 line 56) | Alg-1 S2/S3.5 | `api_context_tree.py:211–223`, `synthesis.py:192–193` | `unique_functionalities(subtree)` dedupes functionality names; `synthesis.py` dedupes by candidate name before appending | the distinctness guard prevents duplicate APIs; faithful → match |
| `diversity_level` = node count drives the evolution prompt breadth (§2.1 line 56) | Alg-1 S3 | `api_context_tree.py:94–109`, `evolution.py:91–94` | `Subtree.diversity_level` = count of functionality nodes (depth ≥ 2); `evolution.py` passes `diversity_level` into `build_evolution_prompt` | the diversity level (single-node → focused, multi-node → broad) steers the evolution prompt; faithful → match |
| Definition integrity — uniform-over-nodes root, subtree = descendants of the chosen root | Definition | `api_context_tree.py:193–209` | `sample_subtree` picks one node uniformly and wraps it in `Subtree(root=node)` whose `walk()` returns the subtree | the sampler is uniform over all nodes (root + all descendants); the subtree is the chosen node's descendant closure; faithful → match |

**Status**: OK

---

#### Paper anchor — Shared utility — Uniform per-dialog API sampler

##### Paper evidence

§2.2.1 line 72: "One or more API candidates are sampled from our curated API
pool and presented to the agents." Figure 2(a)/(b) confirm the
candidate/utilized counts are variable knobs, not constants. Consumed by Alg-2
Step A0.

##### Plan navigation aid

`plan.md §2 / Alg-2, lines 166` (`API_SAMPLE_RANGE=(1,5)` drawn uniformly per
dialog, `[INFERRED, §2.2.1 line 72]`).

##### Code sites

- **Definition site**: `src/toolace/sdg/api_sampler.py:30–85` (`sample_apis`).
- **Call sites**:

| Call site (file:line) | Calling algorithm / context |
|---|---|
| `src/toolace/pipeline.py:345` | Alg-2 Step A0 — pre-sample the candidate set per dialog |

##### Match check

| Paper says | Caller | Call site | Code does | Check (with reason) |
|---|---|---|---|---|
| "One or more API candidates are sampled from our curated API pool" (§2.2.1 line 72) | Alg-2 A0 | `api_sampler.py:69–85` | for tool-use types `k = rng.randint(1, min(5, len(pool)))` then `rng.sample(api_pool, k)`; for `non_tool_use` `lo=0` so k may be 0 | uniform `k ∈ [1,5]` realizes "one or more"; the `non_tool_use` k=0 case realizes the type's "provide non-tool-use answer" path (plan boundary); faithful → match |
| Figure 2(a)/(b): candidate/utilized counts are variable knobs | Alg-2 A0 | `api_sampler.py:80` | `k = rng.randint(lo, min(hi, len(api_pool)))` — k varies per dialog | the count is a per-dialog uniform draw, not a constant; faithful → match |
| Definition integrity — uniform sampling over the pool with no API preference | Definition | `api_sampler.py:83–85` | `return rng.sample(api_pool, k)` | `rng.sample` is uniform without replacement over the pool; faithful → match |

**Status**: OK

---

#### Paper anchor — Shared utility — LOCAL Eq. 1 forward pass (`transformers`)

##### Paper evidence

Addendum D1.1 lines 39–60: 𝓜 is a LOCAL fine-tuned LLM loaded via
`transformers` (`AutoModelForCausalLM` + `AutoTokenizer`), default
`Qwen3-0.6B`; Eq. 1 stays VERBATIM and stays LOCAL — it does NOT route through
the OpenAI-compatible API. §2.2.2 lines 82–86: `p` is the probability of
predicting the next token under 𝓜. The same 𝓜 is used for the calibration
(§2.2.2 line 100).

This utility is the forward-pass kernel Alg-3 (Eq. 1 scoring + calibration)
and Alg-5 R3.2 (length-rule token count, via the shared tokenizer) both
consume. It is DISTINCT from `LLMClient` (which serves Alg-1/Alg-2/Alg-4/Alg-6
generation, NOT Eq. 1).

##### Plan navigation aid

`plan.md §1 / transformers, lines 29–40`; `plan.md §2 / Alg-3, lines 225–304`.

##### Code sites

- **Definition site**: `src/toolace/sdg/complexity.py:138–212`
  (`compute_complexity_loss`).
- **Call sites**:

| Call site (file:line) | Calling algorithm / context |
|---|---|
| `src/toolace/sdg/complexity.py:375` | Alg-3 `_per_sample_complexity` — Eq. 1 per (x, y) pair |
| `src/toolace/sdg/complexity.py:421–428` | Alg-3 Step C5.3 `_greedy_decode_mastered` — `model.generate(do_sample=False)` for the mastered-split check |
| `src/toolace/pipeline.py:319–321` | `_load_evaluator` — `AutoModelForCausalLM.from_pretrained` + `AutoTokenizer.from_pretrained` |
| `src/toolace/pipeline.py:208` (via `RuleVerifier(tokenizer=…)`) | Alg-5 R3.2 length-rule token count |

##### Match check

| Paper says | Caller | Call site | Code does | Check (with reason) |
|---|---|---|---|---|
| 𝓜 loaded via `transformers` (addendum D1.1 lines 47–51) | Alg-3 + Alg-5 R3.2 | `pipeline.py:315–321` | `AutoModelForCausalLM.from_pretrained(model_id)` + `AutoTokenizer.from_pretrained(model_id)` with `model_id="Qwen/Qwen3-0.6B"` (default `EVALUATOR_MODEL`); `model.eval()` | the LOCAL causal-LM + tokenizer are loaded via `transformers` (NOT the OpenAI client); `Qwen3-0.6B` is the addendum-D1.1 default; `.eval()` sets eval mode; faithful → match |
| Eq. 1 per-token log-prob via `log_softmax` (addendum D1.1 line 51) | Alg-3 | `complexity.py:199–209` | `logits = model(input_ids=input_ids).logits`; `pred_rows = logits[0, L_x-1:L_x+n_y-1, :]`; `log_probs = F.log_softmax(pred_rows.float(), dim=-1)`; `gathered = log_probs.gather(1, resp_ids.unsqueeze(1)).squeeze(1)` | `torch.nn.functional.log_softmax` (not `log` of `softmax`) supplies the per-token log-probs of the response span; faithful → match |
| Greedy-decoded 𝓜 for the mastered-split check (§2.2.2 line 100 "correctly generated by 𝓜") | Alg-3 C5.3 | `complexity.py:421–428` | `model.generate(**inputs, max_new_tokens=…, do_sample=False, pad_token_id=tokenizer.eos_token_id)` | greedy decoding (`do_sample=False`) realizes "correctly generated by 𝓜"; `enable_thinking=False` is applied via the chat-template render of the prefix; faithful → match |
| 𝓜 does NOT route through the OpenAI-compatible API (addendum D1.1 lines 55–60) | Alg-3 | `complexity.py:138–212` | the forward pass uses `model(...)` (the LOCAL 𝓜); no `LLMClient.generate` is called anywhere in `compute_complexity_loss`, `calibrate_complexity_range`, or `_greedy_decode_mastered` | Eq. 1 + calibration + mastered-check are all LOCAL; only the generation/verification agents (Alg-1/Alg-2/Alg-4/Alg-6) use the OpenAI client; faithful → match |
| Shared tokenizer reused by Alg-5 R3.2 (plan §1 transformers; addendum D1.1) | Alg-5 R3.2 | `pipeline.py:208` | `RuleVerifier(tokenizer=self._evaluator_tokenizer)` injects the same `AutoTokenizer` Alg-3 loads | the same tokenizer instance supplies both Alg-3 Eq. 1 tokenization and Alg-5 R3.2 length-rule token count; faithful → match |
| `torch.quantile` for the calibration quantiles (plan §1 transformers) | Alg-3 C5.5 | `complexity.py:544–545, 571–572` | `torch.quantile(torch.tensor(mastered_losses), Q_LOWER)` / `torch.quantile(torch.tensor(hard_losses), Q_UPPER)` / `torch.quantile(all_losses, FALLBACK_RANGE_QUANTILES[i])` | `torch.quantile` supplies the calibration quantiles; no additional statistics dependency; faithful → match |
| Definition integrity — `log_softmax` (not log of softmax); off-by-one correct; numerical-stability clamp matches the paper | Definition | `complexity.py:199–212` | `F.log_softmax` + the `L_x-1:L_x+n_y-1` slice + `gather` + `LOGPROB_FLOOR` clamp + `-(sum/n_y)` | the forward-pass kernel matches Eq. 1 verbatim; the off-by-one is correct (`j=0` reads the last prompt position predicting the first response token); faithful → match |
| Suspect silent framework defaults — `do_sample=False` (greedy), `pad_token_id=eos`, `dim=-1` for log_softmax are EXPLICIT | Definition | `complexity.py:204, 423–427` | `F.log_softmax(..., dim=-1)`; `model.generate(..., do_sample=False, pad_token_id=tokenizer.eos_token_id)` | every framework default that could diverge from the paper is explicit; greedy decoding for the mastered check, log_softmax dim=-1 over the vocab; faithful → match |

**Status**: OK

---

### Blocker summary

Every Match-check row across the 12 walk-list items resolved to `match`. No
`mismatch (gap #N)` or `missing-in-code (gap #N)` verdict was recorded.

| # | Category | Type | Plan position | Code site | Paper cite | Description |
|---|---|---|---|---|---|---|
| — | — | — | — | — | — | (no blockers) |

**Orphan findings** (no code-site row — recorded but do not block):

| Code site | Description |
|---|---|
| — | (no orphan code paths; every implementing site is exercised by the method's entry `pipeline.ToolACEPipeline.run`) |

**Blocker count**: 0

---

VERDICT: PASS — no blockers found; the implemented method is faithful to the paper
