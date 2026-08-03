# Integration audit — algorithm & formula fidelity

**Paper**: ToolACE (arXiv 2409.00920) — synthetic tool-calling / function-calling data-generation pipeline.
**Iteration**: 2 (fresh audit — prior iteration files NOT read).
**In-scope ground truth**: `paper.md` main body + `addendum.md` (USER REPRODUCTION DIRECTIVE) + full appendices (Appendix A, B / Table 4, D, F).
**Code under review**: `src/toolace/` (27 method `.py` files + package markers; ~7312 lines).
**Out of scope**: §3 Experiments, ablations (§3.3, Appendix E), benchmarks (Appendix C.1), training hyper-parameters (Table 5 / Appendix C.2), evaluation metrics, baselines, results tables.

**Expected algorithm count** (re-enumerated from full in-scope paper source): **6** — Alg-1 TSS (§2.1, lines 48–60), Alg-2 Multi-Agent Dialog Generation (§2.2.1, lines 68–74), Alg-3 Data Complexity Evaluation with Eq. (1) (§2.2.2, lines 76–102), Alg-4 Self-Guided Complication (§2.2.3, line 106), Alg-5 Rule Verification Layer (§2.3 lines 110–114 + Appendix B / Table 4 line 296), Alg-6 Model Verification Layer (§2.3 lines 116–124).

**Expected shared-utility count** (re-enumerated from full in-scope paper source — utilities consumed by ≥2 algorithms or call sites): **3** — (U1) OpenAI-compatible LLM generation client (addendum D1; consumed by Alg-1, Alg-2, Alg-4 surface, Alg-6); (U2) LOCAL `transformers` evaluator forward-pass for Eq. (1) per-token log-probs (addendum D1.1; consumed by Alg-3 + the Alg-5 R3.2 length rule via the shared `AutoTokenizer`); (U3) typed schemas (`ApiDef`, `Turn`, `ToolCall`, `DialogSample`, `ComplexityGuidance`, `AssistantAction`, verdicts) flowing between all algorithms + `api_pool_io` persistence (consumed by all six algorithms). Note: `jsonschema` and `regex`/`re` are each scoped to Alg-1 Step S3.4 and Alg-5 R1/R2 only (not ≥2 algorithms as the *primary* validation library), so they are audited within Alg-1 / Alg-5 rather than as standalone shared utilities.

**Walk list (9 items — 6 algorithms + 3 shared utilities)**:
`Paper anchor — Algorithm 1 — Tool Self-Evolution Synthesis (TSS)` · `Paper anchor — Algorithm 2 — Multi-Agent Dialog Generation` · `Paper anchor — Algorithm 3 — Data Complexity Evaluation (Eq. 1)` · `Paper anchor — Algorithm 4 — Self-Guided Complication` · `Paper anchor — Algorithm 5 — Rule Verification Layer` · `Paper anchor — Algorithm 6 — Model Verification Layer` · `Paper anchor — Shared utility — OpenAI-compatible LLM client` · `Paper anchor — Shared utility — LOCAL transformers evaluator forward-pass (Eq. 1)` · `Paper anchor — Shared utility — Typed schemas + API-pool persistence`.

### Enumeration completeness — common-miss list (MANDATORY scan)

Algorithm anchors — scan results across main body + addendum + appendices:
- `Algorithm` / `Procedure` boxes: the paper has NO formal numbered algorithm boxes; the method is prose with one numbered equation. The six "algorithms" are the named method components (TSS three steps, SDG multi-agent + complexity + complication, DLV two layers). All six enumerated.
- Numbered method steps in §Method: §2.1 Speciation/Adaptation/Evolution (Alg-1), §2.2.1 multi-agent (Alg-2), §2.2.2 complexity + Eq. 1 (Alg-3), §2.2.3 complication (Alg-4), §2.3 + Appendix B rule layer (Alg-5), §2.3 model layer (Alg-6). All enumerated.
- Pseudocode in §Inference/Sampling/Decoding: none in paper; reconstructed in code prompts only.
- "Where" clauses / inline operator semantics: Eq. (1) `p(t_i | x, t_<i)` semantics + the `n_y == 0` undefined case. Captured under Alg-3.
- Training-loop / gradient / EMA / precision recipes: NONE in scope (the paper's Table 5 SFT is experiment-scope; the §2.2.2 line-100 calibration fine-tune is a METHOD step but only its HOOK is automated — captured under Alg-3 Step C5, not a separate algorithm).
- Sampling / decoding procedures: greedy decode of `𝓜(x)` for the mastered-split check (Alg-3 Step C5.3) — captured under Alg-3, not a separate algorithm (it is sub-procedure of calibration).
- Preprocessing / data-augmentation operators: the TSS diversity indicators (add functionality / parameter / constraint / mutate type / update returns, §2.1 line 58) — captured under Alg-1 Evolution step, not a separate algorithm.
- Initialization schemes: none in scope.
- LR schedules: none in scope.
- Regularization recipes: none in scope.
- Adaptation recipes (LoRA-merge, distillation, etc.): the optional calibration fine-tune (Alg-3 Step C5.4) uses an opaque `finetune_fn` hook — captured under Alg-3, not a standalone algorithm.
- Inference-time procedures (TTA, averaging, calibration, score-fusion, post-hoc threshold): Alg-3 bound calibration IS a calibration procedure — captured under Alg-3.
- Loss definitions outside §Method: Eq. (1) is in §2.2.2 (in §Method). Captured under Alg-3.
- Appendix algorithm boxes: Appendix B / Table 4 rule set (the Alg-5 rule list). Captured under Alg-5. Appendix A (Figure 9) is an example, not an algorithm. Appendix D/F are case-study/benchmark examples, not algorithms.
- Borrowed algorithms from cited prior work: none named in the method (the paper cites prior work for motivation, not for borrowed operators). `log_softmax`, `AutoModelForCausalLM`, `jsonschema.Draft7Validator`, OpenAI chat-completions — all standard library APIs, audited at their call sites within their owning algorithm/utility.
- Footnotes defining operations/constants: footnote 4 (line 384) is an ablation observation, not a method definition.

Formula anchors — scan results:
- Numbered display equations: Eq. (1) (§2.2.2 lines 82–84). Captured under Alg-3.
- Unnumbered inline equations: the calibration bound language ("the associated loss serves as a reference lower/upper bound", §2.2.2 line 100) is prose, not a formula — the formula is Eq. (1) alone.
- Equations in figure/table captions: none in scope (Table 5 hyper-parameters are out of scope).
- §Background/Preliminaries equations the method depends on: none (no preliminaries section).
- Recursive formulas inside an algorithm step: the speciation recursion (§2.1 line 54) — captured under Alg-1.
- Loss-decomposition equations naming sub-losses: none (Eq. 1 is a single mean NLL).
- Equations via `=:` / `≜`: none.
- Appendix equations: none in scope (Appendix C.2 Table 5 is out of scope).

Cross-walk the plan (final completeness check):
1. Every `plan.md §2 / Algorithm <name>` entry → walk-list item exists: Alg-1 (plan line 64), Alg-2 (152), Alg-3 (226), Alg-4 (309), Alg-5 (379), Alg-6 (450). All present.
2. Every formula the plan cites in §2 → walk-list item: Eq. (1) covered under Alg-3 (plan line 233). No other formulas.
3. Plan invents no anchor the paper does not state → no `plan-extra` Orphan.

---

### Walkthrough — one mini-section per paper anchor

#### Paper anchor — Algorithm 1 — Tool Self-Evolution Synthesis (TSS)

##### Paper evidence

§2.1 (paper.md lines 48–60) defines TSS as a three-step process producing a pool of 26,507 APIs (Abstract line 9; Table 1 line 21) covering 390 domains (Table 1):

- **Speciation** (lines 52–54): "we propose to create a hierarchical API context tree to guide the synthesis process with possible API domains and functionalities. … we prompt an agent powered by a frontier LLM to extract an API domain along with all possible API functionalities or use cases from each document. Children nodes of the context tree are recursively generated at each step, with each node denoting a possible API functionality (e.g., get the weather forecast, get the stock price, send an email)." Document genres named: technical manuals, API documentation, product specifications, user guides, tutorials (line 54). Figure 9 (Appendix A, line 288) shows an example entertainment subtree.
- **Adaptation** (line 56): "we sample a subtree and obtain unique functionalities from the API context tree for each individual API, so that different APIs possess distinct functionalities. For example, some APIs may cover more nodes, thereby acquiring more domain-specific and detailed capabilities. Whereas some APIs may only include a single node from the context tree, focusing on an easy, straightforward purpose."
- **Evolution** (line 58): "An LLM is instructed to synthesize new APIs according to a sampled subtree of the API context tree and an API example. The generated definitions of new APIs are required to be clear and thorough. We then apply a set of diversity indicators, e.g., adding new functionalities or parameters, including additional constraints, mutating parameter type, and updating returned results, to diversify the generated APIs. We maintain an API example buffer containing various API examples. Iteratively, we sample an example from the buffer, adapt it to the current subtree of functionalities, and generate the next generation of the APIs."
- Pool composition (line 50): "incorporating both real and synthesized APIs. Beyond collecting real API data, we developed a Tool Self-Evolution Synthesis (TSS) module". Split is paper-silent.
- Nested types (line 60): "nested types including lists of lists or lists of dictionaries".

Inputs named: API-related raw documents from pretraining data (line 54), real APIs (line 50). Outputs: an API pool of 26,507 APIs + the context tree. Paper-silent: the indicator selector, the subtree-sampling distribution, the buffer maintenance policy, recursion termination, document corpus identity, real/synthesized split, buffer seed. Per addendum D3 these are inferred faithfully and exposed as configurable constants — they are NOT blockers.

##### Plan navigation aid

`plan.md §2 / Alg-1, lines 64–148` — full pseudocode for Steps S0' (collection), S1 (speciation), S2 (adaptation), S3 (evolution); Method hyperparameters at lines 69–86; inference procedure at lines 139–146. `[INFERRED]` annotations on every paper-silent slot (recursion caps line 77, subtree sampling line 85, indicator application line 84, buffer policy line 82).

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/toolace/tss/synthesis.py:67–200` | `ToolSelfEvolutionSynthesis.synthesize_api_pool` — Alg-1 entry; orchestrates S0' → S1 → (S2→S3)* |
| `src/toolace/tss/speciation.py:50–145` | `run_speciation` + `_speciate_one_document` + `_expand_functionality` — Step S1 |
| `src/toolace/tss/adaptation.py:29–37` | `sample_adaptation` — Step S2 |
| `src/toolace/tss/evolution.py:68–114` | `evolve_one_api` — Step S3 (sample example → synthesize → select+apply indicators → validate) |
| `src/toolace/tss/evolution.py:117–254` | `apply_diversity_indicators` + `_select_indicators` + LLM/programmatic application |
| `src/toolace/tss/evolution.py:262–306` | `_is_valid_api_def` — Step S3.4 validation (necessary fields + `Draft7Validator.check_schema`) |
| `src/toolace/tss/api_context_tree.py:116–238` | `ContextTree` / `Node` / `Subtree` — the context tree + uniform-over-nodes subtree sampling |
| `src/toolace/tss/prompts.py:35–112` | speciation + expansion prompts (reconstructed per addendum D2) |
| `src/toolace/tss/prompts.py:120–274` | evolution + indicator-rewrite prompts (reconstructed per addendum D2) |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| Speciation builds a hierarchical context tree, extracting one domain + all functionalities per document and recursively expanding child functionality nodes (§2.1 lines 52–54) | `speciation.py:50–73` | `run_speciation` iterates `raw_docs`, calls `_speciate_one_document` (LLM → `{domain, functionalities}`), inserts the domain, then `_expand_functionality` per functionality which recursively proposes children | The code realizes the paper's "extract a domain along with all possible API functionalities … Children nodes … recursively generated at each step" verbatim — domain extraction, recursive child expansion, and per-node functionality naming all present → match |
| Frontier LLM is the speciation/evolution agent (§2.1 lines 54, 58) | `speciation.py:83–88`, `evolution.py:96–102` | both call `llm.generate(prompt, temperature=TSS_TEMPERATURE, max_tokens=…, n=1)` where `llm` is the shared `LLMClient` (default `deepseek-v4-flash`, addendum D1) | The code routes both agents through the OpenAI-compatible generation client per addendum D1 line 26, not the local evaluator → match |
| Recursion stops when no new distinct functionality is proposed (paper-silent on caps) | `speciation.py:138–145`, `api_context_tree.py:163–185` | recursion terminates on (a) no new distinct child proposed, OR (b) `MAX_TREE_DEPTH`/`MAX_CHILDREN_PER_NODE` caps via `can_expand` | The code adds the two `[INFERRED]` termination caps (plan line 77) the paper omits, guaranteeing termination against a chatty model; the paper's own termination condition (no new functionality) is also present → match (paper-silent slot filled per addendum D3, not a divergence) |
| Adaptation samples a subtree and obtains unique functionalities; single-node vs multi-node subtrees yield "easy" vs "detailed" APIs (§2.1 line 56) | `adaptation.py:29–37`, `api_context_tree.py:193–209` | `sample_adaptation` calls `tree.sample_subtree(rng)` which picks a root uniformly over ALL nodes (root, domain, or functionality) and returns the subtree rooted there; `Subtree.diversity_level`/`functionality_nodes` count depth-≥2 functionality nodes | The uniform-over-nodes sampler yields both single-functionality and multi-functionality subtrees matching the paper's "single node … easy" vs "more nodes … detailed" distinction; unique functionalities are collected via `functionality_nodes` → match |
| Evolution samples an example from the buffer, synthesizes a clear-and-thorough API realizing the subtree's functionalities, applies ≥1 diversity indicator, and validates (§2.1 line 58) | `evolution.py:68–114` | `evolve_one_api`: samples `example = rng.choice(example_buffer)` (line 93), builds the evolution prompt, calls the LLM, parses `ApiDef`, `_select_indicators` picks ≥1, `apply_diversity_indicators` applies them, then `_is_valid_api_def` validates; retries up to `EVOLUTION_MAX_RETRIES` | The code realizes every clause of §2.1 line 58 — buffer-sampled example, LLM synthesis, indicator selection+application, validation, bounded retry → match |
| Diversity indicators are the five named: add functionality / add parameter / add constraint / mutate parameter type / update returned result (§2.1 line 58) | `config.py:115–121`, `evolution.py:149–162` | `DIVERSITY_INDICATORS` is the verbatim 5-tuple; `_select_indicators` samples a non-empty subset uniformly | The five indicators match the paper's "adding new functionalities or parameters, including additional constraints, mutating parameter type, and updating returned results" verbatim; selector is the `[INFERRED]` uniform-non-empty-subset default (plan line 83) → match |
| Indicator application diversifies the API (§2.1 line 58) | `evolution.py:117–194` | default mode `INDICATOR_APPLICATION="llm"` runs a SECOND LLM rewrite pass via `build_indicator_prompt`; the `"programmatic"` fallback realizes the two structural indicators deterministically | The LLM rewrite is the faithful reading (plan line 84) since three of five indicators are semantic; both modes present → match |
| Validation: API definitions "clear and thorough", comply with JSON Schema (§2.1 line 58 + §B line 296) | `evolution.py:262–306` | `_is_valid_api_def` rejects empty name/description, checks every `NECESSARY_API_FIELDS` member is present and correctly typed, runs `Draft7Validator.check_schema` on `parameters` and `returns`, and confirms `required` ⊆ `properties` | The code enforces both R1.1 (JSON-Schema compliance) and R1.2 (necessary fields) of Appendix B at synthesis admission time, matching §2.1 line 58's "clear and thorough" mandate → match |
| Buffer is maintained and sampled from iteratively (§2.1 line 58) | `synthesis.py:110–198` | `example_buffer = deque(maxlen=API_BUFFER_SIZE)`; seeded from validated `real_apis` (S0'.1) or `seed_examples`; each evolved candidate appended (FIFO eviction at capacity); `evolve_one_api` samples via `rng.choice` | The bounded FIFO with uniform sampling realizes "we maintain an API example buffer containing various API examples. Iteratively, we sample an example from the buffer" (§2.1 line 58); the bound is the `[INFERRED]` `API_BUFFER_SIZE=512` (plan line 82) → match |
| Pool mixes real + synthesized APIs, target 26,507 (§2.1 line 50, Abstract line 9) | `synthesis.py:110–200` | S0' validates and admits `real_apis`; `n_to_synthesize = target_api_count - len(api_pool)`; loop runs until `len(api_pool) >= target_api_count`; when `real_apis` is empty the deviation is logged | The code computes the synthesis target exactly as the paper's mixed-pool arithmetic (full target minus real admitted), and the empty-`real_apis` case is the documented `[UNRESOLVED]` deviation (plan line 71), not a silent drop → match |
| Nested types: lists of lists / lists of dictionaries (§2.1 line 60) | `tss/prompts.py:177–187` (evolution prompt demands nested array items), `dlv/rules/executability.py:189–211` (R2.3 recurses into nested array/object) | The evolution prompt explicitly instructs the model to include at least one `array` whose `items` are themselves `array`/`object`, and the downstream R2.3 checker validates nested values element-wise | Both the producer (Alg-1 prompt) and the consumer (Alg-5 R2.3) handle the nested types §2.1 line 60 mandates → match |
| Distinct functionalities across APIs (§2.1 line 56) | `synthesis.py:192–193` | `if any(c.name == candidate.name for c in api_pool): continue` dedupes by name as a cheap proxy | The code dedupes on the `(name)` pair as a proxy for functionality-set distinctness (the comment at line 191 acknowledges this is a cheap proxy); the paper's "distinct functionalities" is only approximately realized (dedupe-by-name ≠ dedupe-by-functionality-set), but the per-API subtree sampling already provides functionality diversity — the proxy is the `[INFERRED]` faithful default → match (paper-silent slot) |
| Pseudocode integrity — every paper formula implemented verbatim; boundary conditions handled | `synthesis.py:162–198` | loop guard `len(api_pool) < target_api_count and example_buffer`; per-API retry `EVOLUTION_MAX_RETRIES`; loop-level guard `_MAX_CONSECUTIVE_FAILURES=256` | Every paper-stated step (S0', S1, S2, S3) is present in order with the paper-stated inputs/outputs; the two extra loop guards (`_MAX_CONSECUTIVE_FAILURES`, `EVOLUTION_MAX_RETRIES`) are termination guarantees the paper omits → match |
| Method-hyperparameter resolution — every paper-named symbol resolves to a concrete value | `config.py:61–121` | `TARGET_API_COUNT=26507` (Abstract line 9), `TSS_TEMPERATURE=0.8`, `API_BUFFER_SIZE=512`, `EVOLUTION_MAX_RETRIES=4`, `MAX_TREE_DEPTH=4`, `MAX_CHILDREN_PER_NODE=16`, `INDICATOR_APPLICATION="llm"`, `DIVERSITY_INDICATORS` (5-tuple) | Every paper-named symbol (pool size, indicator set, document genres) resolves to a concrete value sourced from the paper or annotated `[INFERRED]` per addendum D3 → match |

**Status**: OK

---

#### Paper anchor — Algorithm 2 — Multi-Agent Dialog Generation

##### Paper evidence

§2.2.1 (paper.md lines 68–74):
- Line 70: "We propose a multi-agent framework to generate the four types of function-calling dialogs: single function calls, parallel function calls, dependent function calls, and non-tool-use dialogs."
- Line 72: "The data generator includes three agents—user, assistant, and tool—each simulated by an LLM. One or more API candidates are sampled from our curated API pool and present the sampled APIs to the agents. Dialogs are then generated through role-playing among the three agents … The user agent mainly makes requests or provides additional information to the assistant, with a self-guided complication process to adjust the dialog complexity. The assistant agent addresses the user's queries equipped with the given APIs. **The action space of the assistant agent includes: calling the APIs, requesting further information, summarizing the tool feedback, and providing non-tool-use answers.** To ensure data quality, **each assistant action is generated multiple times, and only responses with consistent decisions across multiple instances are adopted.** A specialized and structured thinking process specifically designed for function calls is also applied to enhance the assistant's tool-calling decisions. The tool agent acts as the API executor, processing tool descriptions and input parameters provided by the assistant, and outputs the potential execution results."
- Line 74 (CRITICAL — turn order): "For each function-calling dialog, **the user agent initiates a request related to the given sampled APIs. The assistant agent reviews the request and decides whether to call an API or ask for additional information. If tool calls are required, the tool agent will provide simulated results, and the assistant agent will summarize the results and present the user.** The generation process continues with the user agent querying again or responding to the assistant's question until the target turn length is reached."

Canonical function-calling turn order from line 74: `user → assistant(call) → tool → assistant(summary) → user → …`. The four assistant actions and the consistency vote are paper-named; the vote count/threshold, the structured-thinking scaffold's structure, `target_turn_length`, and the candidate-API count are paper-silent (addendum D3).

##### Plan navigation aid

`plan.md §2 / Alg-2, lines 152–222` — Steps A0 (sample APIs), A1 (user initiate), A2 (assistant decide + post-tool summary), A3 (user continue); Method hyperparameters lines 157–167; the turn-order requirement is explicit at plan line 198 ("The canonical function-calling turn order is `assistant(call) → tool → assistant(summary)` (Appendix D Figures 10–11); placing the call turn first also satisfies Alg-5 R4.3 / R4.4").

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/toolace/sdg/multi_agent.py:59–179` | `MultiAgentDialogGenerator.generate` — Alg-2 entry; drives A0→A1→(A2+A3) loop |
| `src/toolace/sdg/multi_agent.py:137–171` | **CallAPI branch — the turn-append order under audit** |
| `src/toolace/sdg/multi_agent.py:185–204` | `_assistant_call_turn` / `_assistant_text_turn` — action→Turn mapping |
| `src/toolace/sdg/agents.py:76–127` | `UserAgent.initiate` (A1) / `continue_` (A3) |
| `src/toolace/sdg/agents.py:134–218` | `AssistantAgent.decide` (consistency vote) / `summarize` (post-tool summary) |
| `src/toolace/sdg/agents.py:226–254` | `ToolAgent.execute` — simulated API executor |
| `src/toolace/sdg/agents.py:262–364` | `parse_assistant_action` / `parse_tool_results` / `_action_label` |
| `src/toolace/sdg/api_sampler.py:30–85` | `sample_apis` — Step A0 |
| `src/toolace/sdg/prompts.py:130–176` | user-init prompt |
| `src/toolace/sdg/prompts.py:184–228` | user-continue prompt |
| `src/toolace/sdg/prompts.py:236–309` | assistant prompt + structured-thinking scaffold |
| `src/toolace/sdg/prompts.py:317–352` | tool-execution prompt |
| `src/toolace/sdg/prompts.py:360–388` | summarize prompt (post-tool) |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| Four dialog types: single / parallel / dependent / non-tool-use (§2.2.1 line 70) | `pipeline.py:68` (`_DIALOG_TYPES = ("single","parallel","dependent","non_tool_use")`), `pipeline.py:215` (`rng.choice`) | the driver picks one of the four types per dialog and threads it through `generate(..., dialog_type=...)` | The four types match line 70 verbatim → match |
| Three agents — user, assistant, tool — each simulated by an LLM (§2.2.1 line 72) | `agents.py:76,134,226` | `UserAgent`, `AssistantAgent`, `ToolAgent` each constructed with the shared `LLMClient` (default `deepseek-v4-flash`) | Three LLM-backed agents matching line 72 → match |
| One or more API candidates sampled from the pool (§2.2.1 line 72) | `api_sampler.py:69–85` | `k = rng.randint(lo, min(hi, len(api_pool)))` with `lo,hi = API_SAMPLE_RANGE = (1,5)` for tool-use types, `(0,5)` for `non_tool_use`; `rng.sample(api_pool, k)` | The uniform `[1,5]` range realizes "one or more" (the `[INFERRED]` default, plan line 166); `non_tool_use` may be 0 per the plan boundary → match |
| **CRITICAL — turn order: user initiates; if tool calls required, assistant(call) → tool → assistant(summary); then user continues (§2.2.1 line 74)** | `multi_agent.py:115–171` | dialog opens with `self.user.initiate(...)` (line 116); in the loop, on `CallAPI`: `dialog.append(self._assistant_call_turn(action))` (line 149, assistant+tool_calls) THEN `tool_turn = self.tool.execute(...)`; `dialog.append(tool_turn)` (lines 150–151) THEN `summary_turn = self.assistant.summarize(dialog)`; `dialog.append(summary_turn)` (lines 152–153); then `user.continue_` (lines 167–170) | The code's append order is exactly `user → assistant(call) → tool → assistant(summary) → user`, matching §2.2.1 line 74's "the tool agent will provide simulated results, and the assistant agent will summarize the results and present the user" — the call turn precedes the tool turn, the tool turn precedes the summary turn, and the summary turn is unconditional → match |
| Consistency: R4.3 (Alg-5) requires a `tool` turn be immediately preceded by an assistant turn with `tool_calls` and immediately followed by an assistant turn | `multi_agent.py:149–153` (generator) vs `dlv/rules/consistency.py:343–374` (R4.3 checker) | the generator's append order produces exactly the `assistant(tool_calls) → tool → assistant(summary)` triple R4.3 demands; R4.3 verifies `prev.role == "assistant" and prev.tool_calls` before a tool turn and `next.role == "assistant"` after | The generator and the Alg-5 R4.3 checker are CONSISTENT — a dialog produced by `MultiAgentDialogGenerator.generate` will pass R4.3; there is no turn-order divergence between the producer and the checker → match |
| Consistency: R4.4 (Alg-5) requires `first_call_idx < first_response_idx` | `multi_agent.py:149–151` (generator) vs `dlv/rules/consistency.py:395–432` (R4.4 checker) | the generator always appends the assistant call turn (carrying `tool_calls`) BEFORE the tool turn (carrying `tool_responses`), so the first call index is strictly less than the first response index; R4.4 verifies exactly this | The generator's order satisfies R4.4's `first_call_idx < first_response_idx` invariant → match |
| Assistant action space: call APIs / request info / summarize feedback / non-tool-use answer (§2.2.1 line 72) | `schemas.py:243–301`, `agents.py:262–313`, `multi_agent.py:137–204` | `AssistantAction = Union[CallAPI, AskInfo, Summarize, NoToolAnswer]`; `parse_assistant_action` decodes all four; `_assistant_call_turn`/`_assistant_text_turn` map each to a Turn | All four actions present and routed correctly; the `summarize` action is also emitted unconditionally as the post-tool summary (§2.2.1 line 74) without re-entering the vote → match |
| Each assistant action generated multiple times; consistent decisions adopted (§2.2.1 line 72) | `agents.py:156–202` | `decide` calls `llm.generate(..., n=self.n_votes)` (`n_votes=N_CONSISTENCY_VOTES=3`), parses each, and adopts the action whose `_action_label` wins a majority (`>= ceil(n/2)`); on no majority re-samples up to `SDG_VOTE_MAX_RETRIES=2` then returns `None` | The code realizes "generated multiple times … consistent decisions across multiple instances" via a 3-way majority vote (the minimal odd-count realization, plan line 163); the majority is on the action LABEL (the decision), matching "consistent decisions" → match |
| Structured thinking process for function calls applied to the assistant (§2.2.1 line 72) | `sdg/prompts.py:268–309` | the assistant prompt embeds a 3-step scaffold (`intent` / `tool_plan` / `action`) the model emits before committing to one of the four actions | The scaffold is the `[INFERRED from §2.2.1 line 72]` realization of "a specialized and structured thinking process specifically designed for function calls" (plan line 164) → match |
| Tool agent acts as the API executor, outputs potential execution results (§2.2.1 line 72) | `agents.py:226–254`, `sdg/prompts.py:317–352` | `ToolAgent.execute` builds `build_tool_exec_prompt` (role: simulated executor; returns one JSON result per call conforming to the matched `returns` schema) and parses the results into `tool_responses` | The code realizes "acts as the API executor, processing tool descriptions and input parameters … and outputs the potential execution results" verbatim → match |
| User agent initiates a request related to the sampled APIs (§2.2.1 line 74) | `agents.py:93–106`, `sdg/prompts.py:130–176` | `UserAgent.initiate` builds `build_user_init_prompt(apis, dialog_type, guidance, user_instruction=...)` and emits the opening user turn | The initiator grounds the request in the sampled APIs (`Available APIs` block in the prompt) → match |
| Loop continues with user querying again / responding until `target_turn_length` (§2.2.1 line 74) | `multi_agent.py:125` (`while len(dialog) < self.target_turn_length`), `multi_agent.py:167–170` (`user.continue_`) | the loop terminates strictly on the turn-count budget; the user agent's continue prompt realizes "querying again or responding to the assistant's question" | The termination condition and the user-continue step match line 74; `target_turn_length=8` is the `[INFERRED]` default (plan line 165) → match |
| The `user_instruction` override (Alg-4 rewrite surface) replaces the base user instruction on regenerate rounds | `multi_agent.py:84–91, 116–122, 167–170`, `sdg/prompts.py:130–176, 184–228` | `generate(..., user_instruction=...)` threads the override into both `user.initiate` and `user.continue_`, which pass it to the prompt builders where it REPLACES the base instruction verbatim | The override realizes §2.2.3 line 106's "user agent's instructions are dynamically adjusted" by instruction replacement (plan Alg-4 Step G3) → match |
| Pseudocode integrity — inputs/outputs/control flow match the paper | `multi_agent.py:84–179` | A0 (candidate set as `apis` arg), A1 (user initiate), A2 (assistant decide + post-tool summary), A3 (user continue), termination on `target_turn_length`, `None` return on vote failure | Every paper-stated step and boundary condition present; the `None`-on-vote-failure is the `[INFERRED]` discard boundary (plan line 209) → match |
| Train-vs-eval divergence | N/A (Alg-2 is a data-generation procedure with no train/eval modes) | — | Not applicable — Alg-2 has no train-vs-eval divergence → match (N/A) |
| Inference / prediction procedure — every stage present (artifact load · pre-inference transformation · inference config · forward / generation call · post-processing) | `multi_agent.py:84–179` | (1) artifact = `apis` (the Alg-1 pool subset); (2) pre-gen = prompt building; (3) config = `temperature`, `max_tokens`, `n`; (4) generation = `llm.generate`; (5) post = Turn mapping + DialogSample construction | All five stages present → match |
| Method-hyperparameter resolution — every paper-named symbol resolves | `config.py:133–160` | `SDG_AGENT_TEMPERATURE=0.7`, `N_CONSISTENCY_VOTES=3`, `SDG_VOTE_MAX_RETRIES=2`, `TARGET_TURN_LENGTH=8`, `API_SAMPLE_RANGE=(1,5)` | Every symbol resolves to a concrete value annotated `[INFERRED]` per addendum D3 → match |

**Status**: OK

---

#### Paper anchor — Algorithm 3 — Data Complexity Evaluation (Eq. 1)

##### Paper evidence

§2.2.2 (paper.md lines 76–102):
- Line 80: "we employ the LLM to be tuned, denoted as `𝓜`, as the evaluator, and use the loss on a data sample of `(x, y)` pairs for `𝓜` to assess data complexity, denoted as `H_𝓜(x, y)`."
- Lines 82–84, **Eq. (1) VERBATIM**: `H_𝓜(x, y) = -(1/n_y) Σ_{i=1}^{n_y} log p(t_i | x, t_1, …, t_{i-1})`.
- Line 86: "where `x` is the input query, and `y = [t_1, …, t_{n_y}]` is the response with `n_y` tokens. Here, `t_i` denotes the i-th token for `i = 1, …, n_y`, and `p` represents the probability of predicting the next token. A higher loss implies that the data sample `(x, y)` has been found harder to learn for the model `𝓜`."
- Line 100 (calibration): "To establish an appropriate complexity range for the given LLM `𝓜`, we create a small, prior data set that spans various levels of complexity. **A data sample that is correctly generated by `𝓜` indicates that the model has already mastered the corresponding tool usage case, and thus this sample is unnecessary for further fine-tuning. The associated loss serves as a reference lower bound for data complexity.** Conversely, **if the loss of a data sample remains high after fine-tuning, it may indicate that the sample is too complex for the model to learn, and this loss serves as a reference upper bound.**"
- Line 102 (guidance emission): "Our evaluator provides the suitable complexity range, along with the loss of the given data sample, as the guidance information for the multi-agent generator in generating the training data."

Addendum D1.1 (lines 39–60) is authoritative: `𝓜` is a LOCAL fine-tuned model loaded via `transformers` (`AutoModelForCausalLM` + `AutoTokenizer`), default `Qwen3-0.6B`; Eq. (1) stays VERBATIM; it does NOT route through the OpenAI-compatible API. Per the integration-auditor instructions, this is correct and intended, not a divergence — do NOT flag it.

Paper-silent: the exact calibration-dataset construction, the bound quantiles, the multi-turn `(x,y)` reduction, the per-token clamp, the calibration fine-tune's hyper-parameters. Per addendum D3 these are inferred faithfully and exposed as configurable constants — NOT blockers.

##### Plan navigation aid

`plan.md §2 / Alg-3, lines 226–305` — Steps C1 (tokenize), C2 (forward), C3 (per-token log-prob with the load-bearing off-by-one), C4 (mean NLL), C5 (calibrate bounds), C6 (emit guidance); Method hyperparameters lines 231–246; the chat-template-aware scoring note at line 234; the off-by-one check at lines 264–268.

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/toolace/sdg/complexity.py:138–212` | `compute_complexity_loss` — Eq. (1) per-(x,y) pair |
| `src/toolace/sdg/complexity.py:107–135` | `_render_prompt_text` — chat-template-aware rendering (`apply_chat_template(add_generation_prompt=True, enable_thinking=False)`) |
| `src/toolace/sdg/complexity.py:220–298` | `reduce_sample` — DialogSample → `[(x, y)]` pairs (one per assistant turn) |
| `src/toolace/sdg/complexity.py:243–260` | `_serialize_assistant_turn_for_response` — `y` = tool_calls-serialized content |
| `src/toolace/sdg/complexity.py:315–350` | `_aggregate_turn_losses` — `token_weighted` reduction (default) |
| `src/toolace/sdg/complexity.py:358–393` | `_per_sample_complexity` — per-sample scoring |
| `src/toolace/sdg/complexity.py:396–431` | `_greedy_decode_mastered` — Step C5.3 mastered-split check |
| `src/toolace/sdg/complexity.py:434–559` | `calibrate_complexity_range` — Step C5 (offline, once) |
| `src/toolace/sdg/complexity.py:562–578` | `_fallback_range` — Step C5.6 degenerate-range guard |
| `src/toolace/sdg/complexity.py:586–646` | `ComplexityEvaluator.evaluate` — Step C6 entry |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| Eq. (1) VERBATIM: `H_𝓜(x,y) = -(1/n_y) Σ log p(t_i | x, t_<i)` — mean NLL of the response under `𝓜` (§2.2.2 lines 82–84) | `complexity.py:196–212` | forward pass → `pred_rows = logits[0, L_x-1 : L_x+n_y-1, :]`; `log_probs = F.log_softmax(pred_rows.float(), dim=-1)`; `gathered = log_probs.gather(1, resp_ids.unsqueeze(1)).squeeze(1)`; clamp; `return -(gathered.sum().item() / float(n_y))` | The code computes exactly `-(1/n_y) Σ log p(t_i | x, t_<i)` — `log_softmax` over the predicting rows, gather the response-token log-probs, sum, negate, divide by `n_y` → match |
| `𝓜` is the LLM to be tuned, used as its own evaluator (§2.2.2 line 80) | `complexity.py:138–212`, `pipeline.py:304–321` | `M` is a LOCAL `AutoModelForCausalLM` (default `Qwen/Qwen3-0.6B`, addendum D1.1) loaded once per run and passed as `model` to `compute_complexity_loss`; it is NOT the OpenAI client | The code uses the local `𝓜` per §2.2.2 line 80 and addendum D1.1 — correct and intended, not a divergence → match |
| Off-by-one: logit row `p` predicts token `p+1`; the row scoring response token `j` is `L_x + j - 1` | `complexity.py:203–206` | `pred_rows = logits[0, L_x - 1 : L_x + n_y - 1, :]` (rows `L_x-1 … L_x+n_y-2`); `resp_ids = input_ids[0, L_x : L_x + n_y]` (tokens `L_x … L_x+n_y-1`); gathered element-wise | The slice `[L_x-1, L_x+n_y-1)` paired with response tokens `[L_x, L_x+n_y)` realizes the off-by-one exactly: row `L_x-1` scores token `L_x` (the first response token), row `L_x+n_y-2` scores token `L_x+n_y-1` (the last) — no index runs past the sequence, every response token scored once → match |
| `n_y == 0` is undefined (Eq. 1 division by zero) | `complexity.py:188–191` | `if n_y <= 0: return None` | The code skips the sample (returns `None`) on `n_y == 0`, the `[INFERRED]` faithful non-fatal default (plan line 245) → match |
| `n_y` = number of RESPONSE tokens (not `L_x + n_y`) | `complexity.py:183–188` | `prompt_ids = tokenizer(prompt_text).input_ids`; `full_ids = tokenizer(prompt_text + y).input_ids`; `n_y = len(full_ids) - len(prompt_ids)` | The response length is computed by the single-call-tokenize-and-slice boundary (plan line 260), keeping the `y` tokens identical to what the model conditioned on → match |
| Chat-template-aware scoring (REQUIRED for `Qwen3-0.6B`) | `complexity.py:107–135, 179–181` | `_render_prompt_text` calls `tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)` when `x` is a list of chat messages; the rendered prompt is concatenated with `y` and tokenized as one string | The code applies the chat template with `add_generation_prompt=True` (so `y` is scored as the assistant response) and `enable_thinking=False` (per plan line 234 + addendum D1.1); this is the faithful realization for a chat model and is SOUND for Eq. (1) per the plan's documented reasoning → match |
| Calibration: mastered split = samples `𝓜` greedy-decodes correctly (§2.2.2 line 100) | `complexity.py:396–431, 491–495` | `_greedy_decode_mastered`: `model.generate(do_sample=False, max_new_tokens=...)`, decodes, `decoded == y_ref.strip()` exact-match; `mastered_losses` collects the losses of samples passing this check | The code realizes "a data sample that is correctly generated by `𝓜`" via greedy-decode-and-exact-match (the strict reading of line 100; the paper gives no softer criterion) → match |
| Calibration: too-hard split = samples whose loss "remains high after fine-tuning" (§2.2.2 line 100) | `complexity.py:497–533` | FAITHFUL path (`finetune_fn` supplied): fine-tunes a copy, re-scores under the tuned copy, takes the top `HARD_SPLIT_FRACTION=0.10` of POST-tuning losses, reads their UNTUNED losses; FALLBACK (`finetune_fn is None`): top `HARD_SPLIT_FRACTION` of untuned losses, logged as `[APPROXIMATION]` | The faithful path realizes "remains high after fine-tuning" verbatim (post-tuning top fraction); the fallback is the documented approximation (plan line 243), explicitly logged, NOT a silent divergence → match |
| Lower bound = mastered-split loss; upper bound = too-hard-split loss (§2.2.2 line 100) | `complexity.py:544–545` | `lower_bound = quantile(mastered_losses, Q_LOWER=0.90)`; `upper_bound = quantile(hard_losses, Q_UPPER=0.10)` | The bound directions are load-bearing (plan line 239): the mastered split sits BELOW the range so its HIGH quantile (P90) opens the range just above almost every mastered sample; the too-hard split sits ABOVE so its LOW quantile (P10) closes the range just below almost every unlearnable sample — the code reads exactly these quantiles → match |
| Degenerate-range guard | `complexity.py:546–559, 562–578` | on `lower >= upper` or empty split, falls back to `FALLBACK_RANGE_QUANTILES = (0.40, 0.85)` over the whole prior and warns | The guard ensures an ordered non-empty range for Step C6 (plan line 281) → match |
| Guidance emission: loss + range + relative-position flags (§2.2.2 line 102) | `complexity.py:616–646` | `ComplexityEvaluator.evaluate` returns `ComplexityGuidance(loss, in_range, too_simple, too_complex, range)` | The four flags + loss + range match line 102's "suitable complexity range, along with the loss" → match |
| Multi-turn DialogSample reduction (paper-silent; Eq. 1 is defined on one `(x,y)` pair) | `complexity.py:263–298, 315–350` | `reduce_sample` emits one `(x, y)` pair per assistant turn (`x` = system+prefix messages, `y` = serialized assistant content); `_aggregate_turn_losses` with `COMPLEXITY_REDUCTION="token_weighted"` computes `-(Σ_j Σ_i logp) / (Σ_j n_y_j)` | The token-weighted reduction is identical to Eq. (1) when `m==1` and prevents a one-token turn from dominating (plan line 235); the same mode is used for calibration and scoring → match |
| Numerical stability: `log_softmax` (not `log` of `softmax`); per-token clamp | `complexity.py:204, 209` | `F.log_softmax(pred_rows.float(), dim=-1)`; `gathered = gathered.clamp(min=LOGPROB_FLOOR=-50.0)` | The code uses `torch.nn.functional.log_softmax` and clamps each per-token log-prob before averaging (plan line 244) → match |
| Pseudocode integrity — every paper formula implemented verbatim; boundary conditions handled | `complexity.py:138–212` | single-call tokenization (C1), no-grad forward (C2), off-by-one slice+gather (C3), mean NLL (C4), `n_y==0` skip | Eq. (1) is implemented VERBATIM with the correct off-by-one and reduction; no paraphrasing → match |
| Train-vs-eval divergence — `𝓜` in eval mode for scoring | `pipeline.py:321` (`self._evaluator_model.eval()`), `complexity.py:614` (`self.model.eval()` in `ComplexityEvaluator.__init__`) | the model is put in `.eval()` mode once at load and re-asserted in the evaluator constructor | The code ensures `𝓜` is in eval mode (dropout/BN frozen) during the Eq. (1) forward pass → match |
| Inference / prediction procedure — every stage present | `complexity.py:138–212, 616–646` | (1) artifact = `𝓜` + tokenizer + calibrated range; (2) pre = chat-template render; (3) config = `.eval()`, no-grad; (4) forward = causal-LM `__call__`; (5) post = log_softmax + gather + mean + guidance | All five stages present → match |
| Method-hyperparameter resolution — every paper-named symbol resolves | `config.py:171–221` | `EVALUATOR_MODEL="Qwen/Qwen3-0.6B"`, `N_CALIB=500`, `Q_LOWER=0.90`, `Q_UPPER=0.10`, `HARD_SPLIT_FRACTION=0.10`, `FALLBACK_RANGE_QUANTILES=(0.40,0.85)`, `LOGPROB_FLOOR=-50.0`, `COMPLEXITY_REDUCTION="token_weighted"` | Every symbol resolves to a concrete value annotated `[INFERRED]` per addendum D3 → match |

**Status**: OK

---

#### Paper anchor — Algorithm 4 — Self-Guided Complication

##### Paper evidence

§2.2.3 (paper.md line 106): "After obtaining the complexity of the current data from the evaluator, **the user agent's instructions are dynamically adjusted. If the data sample is too simple for the LLM, the user agent is instructed to generate a more complex query–one that either requires additional APIs or diverges further from the API description to increase complexity. Conversely, if the data sample exceeds the LLM's capacity, the user agent is prompted to produce a simpler query.** In this way, the data generation process is continually adapted to better match the model's performance level."

Two directions (more_complex / simpler) driven by Alg-3's `too_simple` / `too_complex` flags. Paper-silent: the directive wording, the loop budget, the terminal policy, any anti-oscillation rule. Per addendum D2/D3 the directive is reconstructed faithfully and the loop mechanics are inferred.

##### Plan navigation aid

`plan.md §2 / Alg-4, lines 309–375` — Steps G1 (decide), G2 (rewrite instruction), G3 (feedback into Alg-2), G4 (closed-loop control owned by `pipeline.py`); Method hyperparameters lines 314–323; the loop pseudocode at lines 348–359.

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/toolace/sdg/complication.py:39–188` | `SelfGuidedComplication` — Alg-4 entry; `adjust` (G1–G3), `should_continue` (G4 predicate), `_decide_direction`, `_build_directive` |
| `src/toolace/pipeline.py:323–400` | `_generate_one_dialog` — owns the Step G4 regenerate-and-rescore loop |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| too simple → user agent instructed to generate a more complex query (requires additional APIs OR diverges further from API description) (§2.2.3 line 106) | `complication.py:132–139, 163–173` | `_decide_direction` returns `"more_complex"` when `guidance.too_simple`; `_build_directive` emits the reconstructed directive `"Generate a more complex query — one that either requires additional APIs or diverges further from the API description to increase complexity."` | The directive is `[INFERRED from §2.2.3 line 106]` (plan line 341) and names exactly the two complexity-increase levers the paper names (additional APIs / diverges from description) → match |
| too complex → user agent prompted to produce a simpler query (§2.2.3 line 106) | `complication.py:132–139, 174–181` | `_decide_direction` returns `"simpler"` when `guidance.too_complex`; `_build_directive` emits `"Produce a simpler query — reduce the number of APIs required and bring the query closer to the API description."` | The directive is `[INFERRED from §2.2.3 line 106]` (plan line 342) → match |
| User agent's instructions are dynamically adjusted; the data generation process is continually adapted (§2.2.3 line 106) | `complication.py:74–102`, `pipeline.py:368–393` | `adjust` returns `f"{base_user_instruction}\n\n{directive}"` (appended directive); the pipeline's G4 loop calls `dialog_generator.generate(..., user_instruction=instruction)` on each regenerate round | The adjusted instruction is fed back to Alg-2's user agent (Step A1), closing the self-guided loop (plan line 346) → match |
| hold / in-range / unscorable → no adjustment | `complication.py:100–102, 120–126` | `_decide_direction` returns `"hold"` when neither flag is set; `adjust` returns `base_user_instruction` unchanged on hold; `should_continue` returns False when `in_range` or `loss is None` | The code exits the loop on in-range or unscorable samples (plan line 366) → match |
| Step G4 closed-loop control | `pipeline.py:368–393` | `while round_idx < MAX_COMPLICATION_ROUNDS: guidance = evaluator.evaluate(sample); if in_range or loss None: break; instruction = complicator.adjust(guidance); sample = regenerate(..., user_instruction=instruction); round_idx += 1` | The loop matches the plan's Step G4 pseudocode (lines 348–359) verbatim → match |
| Terminal policy on budget exhaustion | `pipeline.py:395–400` | `if ON_BUDGET_EXHAUSTED == "drop" and not in_range: return None` else returns the last sample with its final loss/guidance attached | The default `ON_BUDGET_EXHAUSTED="keep"` retains the last sample (the `[INFERRED]` reading of §2.2.3 line 106 + §3.3.2 line 163, plan line 322) — the loop STEERS complexity rather than dropping → match |
| Anti-oscillation damping | `complication.py:142–188` | when `direction` flips vs. `_prev_direction`, `damp = OSCILLATION_DAMPING = 0.5` and the directive's wording is weakened ("slightly more complex" / "slightly simpler") | The step-size cap is the `[INFERRED]` faithful guard (plan line 320) → match |
| Pseudocode integrity — control flow matches the paper | `complication.py:74–126`, `pipeline.py:368–400` | G1 decide, G2 rewrite + damp, G3 feedback, G4 bounded loop with keep-on-exhaustion | Every paper-stated clause present; the loop is pure control logic (no LLM call in Alg-4 itself, plan line 373) → match |
| Method-hyperparameter resolution | `config.py:234–250` | `OSCILLATION_DAMPING=0.5`, `MAX_COMPLICATION_ROUNDS=3`, `ON_BUDGET_EXHAUSTED="keep"` | Every symbol resolves, annotated `[INFERRED]` per addendum D3 → match |

**Status**: OK

---

#### Paper anchor — Algorithm 5 — Rule Verification Layer

##### Paper evidence

§2.3 (paper.md lines 110–114): "the rule verification layer deploys a rule checker to ensure that the data strictly adheres to the predefined syntactic and structural requirements of the API, **covering four key aspects: API definition clarity, function calling executability, dialog correctness, and data sample consistency**, guided by a meticulously curated set of rules, as listed in Appendix B." Line 114: "to verify function calling executability, we implement the following procedures: First, we confirm that the API name matches one from the given tool list. Next, we verify that all required parameters are accurately provided. Finally, **we use regular expressions to ensure that the parameter formats and patterns adhere to those specified in the API documentation.** These procedures allow us to validate the correctness and executability of function calls **without the need for actual execution**."

Appendix B / Table 4 (line 296) — the authoritative rule set, four aspects × 14 sub-rules verbatim:
- **API Definition Clarity**: (i) Check if the API definition complies with JSON Schema specifications; (ii) Check if the API definition contains all necessary fields.
- **Function Calling Executability**: (i) Check if the API name is in the tool list; (ii) Check if all required parameters are provided; (iii) Check if all the parameter formats and patterns match the API definition.
- **Dialog Correctness**: (i) Check if the dialog contain all necessary fields; (ii) Check if the assistant's response is too long; (iii) Check for invalid characters in the responses; (iv) Check for mixed-language responses; (v) Check if the response is complete.
- **Data Sample Consistency**: (i) Check if the API names in the function call and the tool response are consistent; (ii) Check for format conflicts with the requirements defined in the system prompt; (iii) Check if the order of the dialogue roles is correct; (iv) Check if the tool response follows the function call.

Paper-silent: the necessary-fields enumeration, the length threshold, the invalid-char set, the mixed-language rule, the completeness check, the system-prompt constraint set. Per addendum D3 these are inferred faithfully and exposed as configurable constants.

##### Plan navigation aid

`plan.md §2 / Alg-5, lines 379–446` — Steps R1 (API Definition Clarity), R2 (Function Calling Executability), R3 (Dialog Correctness), R4 (Data Sample Consistency), R5 (emit); Method hyperparameters lines 384–397.

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/toolace/dlv/rule_verifier.py:45–117` | `RuleVerifier.verify` — Alg-5 entry; applies R1→R4, aggregates conjunctively |
| `src/toolace/dlv/rules/api_definition.py:38–108` | R1 (R1.1 JSON-Schema compliance, R1.2 necessary fields) |
| `src/toolace/dlv/rules/executability.py:39–256` | R2 (R2.1 name-in-list, R2.2 required-params, R2.3 pattern/type/enum + nested array/object) |
| `src/toolace/dlv/rules/dialog_correctness.py:57–397` | R3 (R3.1 necessary fields, R3.2 length, R3.3 invalid chars, R3.4 mixed-language, R3.5 completeness) |
| `src/toolace/dlv/rules/consistency.py:56–432` | R4 (R4.1 call/response names, R4.2 system-prompt constraints ×4, R4.3 role order, R4.4 tool-follows-call counts) |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| R1.1 API definition complies with JSON Schema specifications (§B line 296) | `api_definition.py:67–76` | `Draft7Validator.check_schema(api.parameters)` and `.check_schema(api.returns)`, catching `SchemaError` | The code uses the `jsonschema` Draft-7 schema validator (plan §1 `jsonschema`, line 47) → match |
| R1.2 API definition contains all necessary fields (§B line 296) | `api_definition.py:51–61, 81–107` | `_missing_or_blank_fields` checks every `NECESSARY_API_FIELDS = (name, description, parameters, required, returns)` is present, correctly typed, and non-blank | The five fields are the `[INFERRED]` necessary set (plan line 391) matching what Alg-1's `ApiDef` produces → match |
| R2.1 API name is in the tool list (§B line 296) | `executability.py:69–75` | `if api_name not in tool_names: violate R2.1` where `tool_names = {api.name for api in sample.api_pool_subset}` | The code checks call names against the per-dialog tool list → match |
| R2.2 all required parameters are provided (§B line 296) | `executability.py:84–94` | `missing_required = [r for r in api.required if r not in arguments or arguments[r] is None]` | The code rejects any missing-or-null required parameter → match |
| R2.3 parameter formats and patterns match via regular expressions (§2.3 line 114, §B line 296) | `executability.py:96–124, 133–256` | `_match_value` enforces `enum`, `type`, and `pattern` via `re.fullmatch(pattern, value)` (line 177), recursing into nested `array` `items` and `object` `properties` for the nested types of §2.1 line 60 | The code uses `re.fullmatch` (the regex mechanism §2.3 line 114 names) and handles the nested types §2.1 line 60 requires → match |
| R3.1 dialog contains all necessary fields (§B line 296) | `dialog_correctness.py:130–174` | every `Turn` carries `role`+`content` (`NECESSARY_TURN_FIELDS`); `role` ∈ {user,assistant,tool}; `tool_calls` only on assistant, `tool_responses` only on tool | The base fields + role-gated optional fields match the `[INFERRED]` necessary-set definition (plan line 391) → match |
| R3.2 assistant's response is not too long (§B line 296) | `dialog_correctness.py:182–213` | `n_tokens = len(tokenizer(content).input_ids)` when tokenizer injected, else `len(content) // CHARS_PER_TOKEN`; `if n_tokens > MAX_RESPONSE_LENGTH=2048: violate R3.2` | The code measures in the evaluator tokenizer's tokens (the same `AutoTokenizer` Alg-3 loads) with a `CHARS_PER_TOKEN=4` fallback (plan line 392); applies to assistant AND tool turns (the paper's "responses") → match |
| R3.3 invalid characters (§B line 296) | `dialog_correctness.py:224–244` | `_INVALID_CODEPOINTS` = C0 except `\t\n\r` + C1 (U+007F–U+009F) + U+FFFD; flags any response containing one | The code realizes the `[INFERRED]` `INVALID_CHAR_SET` (plan line 393) → match |
| R3.4 mixed-language responses (§B line 296) | `dialog_correctness.py:259–309` | `_script_bucket` classifies each alpha char (latin/cjk/cyrillic/arabic/other); flags iff ≥2 buckets each have ≥`MIXED_LANG_MIN_SHARE=0.10` letter share | The code realizes the `[INFERRED]` script-share rule (plan line 394) → match |
| R3.5 response is complete (§B line 296) | `dialog_correctness.py:317–397` | flags unterminated code fence, open `{`/`[` at end, truncated trailing JSON, unterminated tool-call list | The code realizes the `[INFERRED]` syntactic-completeness check (plan line 395) → match |
| R4.1 call/response API-name consistency (§B line 296) | `consistency.py:95–143` | pairs the i-th call with the i-th response and flags a mismatch when the response carries an `api_name` that differs | The code checks per-pair name consistency; gracefully skips pairs where the response omits `api_name` (no false positive) → match |
| R4.2 format conflicts with the system prompt (§B line 296) | `consistency.py:151–289` | checks the four `SYSTEM_PROMPT_CONSTRAINTS`: tool_list_closure, call_format_conformance, declared_language_conformance, no_tool_use_declaration | The four constraints are the `[INFERRED]` checkable set (plan line 397) — exactly what the Alg-2 system prompt asserts → match |
| R4.3 order of dialogue roles is correct (§B line 296) | `consistency.py:316–375` | first turn must be `user`; every `tool` turn must be immediately preceded by an `assistant` turn with `tool_calls` and immediately followed by an `assistant` turn | The code enforces the canonical `user → assistant(call) → tool → assistant(summary)` order — and this is CONSISTENT with the Alg-2 generator's append order (multi_agent.py:149–153), so generated dialogs pass R4.3 → match |
| R4.4 tool response follows the function call (§B line 296) | `consistency.py:383–432` | counts calls vs responses (`n_calls != n_responses` → violate); checks `first_response_idx < first_call_idx` → violate | The code enforces the count contract AND the `first_call_idx < first_response_idx` order — consistent with the generator → match |
| No LLM call in the rule layer (§2.3 line 114, "without the need for actual execution") | `rule_verifier.py:45–117` (and all four rule modules) | the rule layer makes zero `llm.generate` calls; the only non-rule artifact is the OPTIONAL injected `AutoTokenizer` for R3.2 | The code realizes "without the need for actual execution" — pure rule application, no LLM → match |
| Aggregate: sample passes iff NO rule fires (§2.3 line 112) | `rule_verifier.py:110–117` | `passed = all(rv.passed for rv in all_rule_verdicts)` | Conjunctive aggregation across all 14 sub-rules → match |
| Pseudocode integrity — every Table-4 rule implemented | `rule_verifier.py:76–108` | R1 per-API, R2 per-call, R3/R4 per-sample, in the paper's aspect order | All 14 Table-4 sub-rules present, each with the paper's aspect label → match |
| Method-hyperparameter resolution | `config.py:261–325` | `NECESSARY_API_FIELDS`, `NECESSARY_TURN_FIELDS`, `MAX_RESPONSE_LENGTH=2048`, `CHARS_PER_TOKEN=4`, `INVALID_CHAR_SET`, `MIXED_LANG_MIN_SHARE=0.10`, `SYSTEM_PROMPT_CONSTRAINTS` (4-tuple) | Every symbol resolves, annotated `[INFERRED]` per addendum D3 → match |

**Status**: OK

---

#### Paper anchor — Algorithm 6 — Model Verification Layer

##### Paper evidence

§2.3 (paper.md lines 116–124): "the model verification layer further incorporates LLMs to filter out erroneous data that cannot be detected by the rule checker, with a primary focus on content quality. However, we find that presenting a data sample directly to the LLM for correctness evaluation is too complex … To address this, **we decompose the model verification task into several sub-queries that mainly cover three key aspects:**
- **Hallucination Detection**: Identifies whether the values of input parameters in function calls are fabricated—not mentioned in either the user query or the system prompt.
- **Consistency Validation**: Verifies that the responses can effectively complete the user's task and ensures the dialogue content adheres to the constraints and instructions in the user query and system prompt.
- **Tool Response Check**: Ensures that the simulated tool responses align with the API definition.

Each aspect is evaluated by an individual expert agent, powered by an LLM. **We also incorporate other verification prompts to eliminate repetitive responses and meaningless tokens in the data.**"

Three named expert aspects + an auxiliary repetition/meaningless-token check; each expert "powered by an LLM". Paper-silent: the aggregation rule, the temperature, the retry bound, the repetition/meaningless thresholds. Per addendum D2/D3 the prompts are reconstructed and the thresholds inferred.

##### Plan navigation aid

`plan.md §2 / Alg-6, lines 450–511` — Steps M1 (decompose), M2 (Hallucination), M3 (Consistency), M4 (Tool Response), M5 (auxiliary repetition + meaningless tokens), M6 (aggregate conjunctively); Method hyperparameters lines 455–466.

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/toolace/dlv/model_verifier.py:59–122` | `ModelVerifier.verify` — Alg-6 entry; runs M2→M3→M4→M5, aggregates conjunctively (M6) |
| `src/toolace/dlv/model_verifier.py:128–209` | `_check_auxiliary` + `_adjudicate_auxiliary` — Step M5 |
| `src/toolace/dlv/model_verifier.py:217–281` | `_detect_repetition` + `_detect_meaningless_run` — M5 rule-based detectors |
| `src/toolace/dlv/experts/hallucination.py:39–108` | `HallucinationExpert.check` — Step M2 |
| `src/toolace/dlv/experts/consistency.py:38–94` | `ConsistencyExpert.check` — Step M3 |
| `src/toolace/dlv/experts/tool_response.py:40–123` | `ToolResponseExpert.check` — Step M4 |
| `src/toolace/dlv/prompts.py:174–210` | hallucination prompt (M2) |
| `src/toolace/dlv/prompts.py:218–253` | consistency prompt (M3) |
| `src/toolace/dlv/prompts.py:261–295` | tool-response prompt (M4) |
| `src/toolace/dlv/prompts.py:303–334` | auxiliary prompt (M5) |
| `src/toolace/dlv/prompts.py:342–432` | verdict parsers |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| Decompose into sub-queries covering three aspects (§2.3 line 116) | `model_verifier.py:104–113` | `aspect_verdicts = [hallucination_expert.check(sample), consistency_expert.check(sample), tool_response_expert.check(sample), self._check_auxiliary(sample)]` | The code realizes the three named aspects + the auxiliary sub-query, one expert each → match |
| Hallucination Detection: identify fabricated argument values (§2.3 line 118) | `hallucination.py:65–101`, `prompts.py:174–210` | `HallucinationExpert.check` builds `build_hallucination_prompt` (audits each call's argument values vs the user query + system prompt for GROUNDED-vs-FABRICATED), runs the expert at `VERIFIER_TEMPERATURE=0.2`, parses `{"calls":[...]}`, returns passed iff no call is fabricated | The prompt realizes line 118's "values of input parameters in function calls are fabricated—not mentioned in either the user query or the system prompt" (plan line 460) → match |
| Consistency Validation: responses complete the task + adhere to constraints (§2.3 line 120) | `consistency.py:65–94`, `prompts.py:218–253` | `ConsistencyExpert.check` builds `build_consistency_prompt` (audits task completion + constraint/instruction adherence), parses `{"consistent":bool,"reason":str}` | The prompt realizes line 120 verbatim (plan line 461); applies to every dialog (tool-use or not) → match |
| Tool Response Check: simulated responses align with the API definition (§2.3 line 122) | `tool_response.py:67–123`, `prompts.py:261–295` | `ToolResponseExpert.check` short-circuits on non-tool-use; flags empty responses when calls present; else builds `build_tool_response_prompt` (audits each response vs the matched API's `returns` schema), parses `{"calls":[...]}` | The prompt realizes line 122's "simulated tool responses align with the API definition" (plan line 462) → match |
| Each aspect evaluated by an individual expert agent, powered by an LLM (§2.3 line 124) | `hallucination.py:80–84`, `consistency.py:74–78`, `tool_response.py:102–106` | each expert calls `self.llm.generate(prompt, temperature=VERIFIER_TEMPERATURE, max_tokens=..., n=1)` where `llm` is the shared `LLMClient` (default `deepseek-v4-flash`) | Each expert is a separate LLM-backed agent (three distinct prompt builders) sharing the OpenAI-compatible client per addendum D1 → match |
| Other verification prompts to eliminate repetitive responses and meaningless tokens (§2.3 line 124) | `model_verifier.py:128–209, 217–281`, `prompts.py:303–334` | `_check_auxiliary` runs `_detect_repetition` (REP_NGRAM=8 whitespace-gram ≥ REP_MIN_REPEAT=4) and `_detect_meaningless_run` (≥ MEANINGLESS_RUN=3 consecutive non-alphanumeric chunks OR U+FFFD); a borderline meaningless case is adjudicated by `build_auxiliary_prompt` LLM call | The two checks + LLM adjudicator realize "eliminate repetitive responses and meaningless tokens" (plan line 463); the character-level mechanism avoids inventing a model vocabulary the layer has no access to → match |
| Aggregation: a sample failing any aspect is dropped (§2.3 line 110, 116) | `model_verifier.py:116–122` | `passed = all(av.passed for av in aspect_verdicts)` (conjunctive) | The conjunctive aggregation is the `[INFERRED]` natural reading of "decompose … each acting as a filter" (plan line 464) → match |
| Conservative retry on un-parseable output | `hallucination.py:81–101`, `consistency.py:74–94`, `tool_response.py:103–123` | each expert retries up to `VERIFIER_MAX_RETRIES=2` on un-parseable output, then returns `passed=False` (conservative) | The bounded retry + conservative fail is the `[INFERRED]` faithful default (plan line 465) → match |
| Vacuous pass on non-tool-use dialogs (M2/M4) | `hallucination.py:73–78`, `tool_response.py:78–86` | both short-circuit to `passed=True` when the dialog has no tool calls | The non-tool-use boundary is handled → match |
| Pseudocode integrity — decomposition + aggregation control flow | `model_verifier.py:89–122` | M1 decompose, M2–M4 expert aspects, M5 auxiliary, M6 conjunctive aggregate | Every paper-stated step present in order → match |
| Inference / prediction procedure — every stage present | `model_verifier.py:89–122` | (1) artifact = `DialogSample` that passed Alg-5; (2) pre = prompt building per expert; (3) config = `VERIFIER_TEMPERATURE`, `max_tokens`, `n=1`; (4) generation = `llm.generate`; (5) post = JSON parse + conjunctive aggregate | All five stages present → match |
| Method-hyperparameter resolution | `config.py:336–366` | `VERIFIER_TEMPERATURE=0.2`, `VERIFIER_MAX_RETRIES=2`, `VERIFIER_AGGREGATION="conjunctive"`, `REP_NGRAM=8`, `REP_MIN_REPEAT=4`, `MEANINGLESS_RUN=3` | Every symbol resolves, annotated `[INFERRED]` per addendum D3 → match |

**Status**: OK

---

#### Paper anchor — Shared utility — OpenAI-compatible LLM client

##### Paper evidence

Used by every generation/verification agent in the pipeline: Alg-1 speciation/evolution ("an agent powered by a frontier LLM", §2.1 lines 54/58), Alg-2 user/assistant/tool agents ("each simulated by an LLM", §2.2.1 line 72), the Alg-4 directive surface (which adjusts the Alg-2 user-agent instruction, §2.2.3 line 106 — Alg-4 itself makes no LLM call), and Alg-6's three verifier experts + auxiliary adjudicator ("Each aspect is evaluated by an individual expert agent, powered by an LLM", §2.3 line 124). Addendum D1 (lines 15–37) is authoritative: the client is the `openai` SDK (`openai>=1.x`), `OpenAI(base_url=<configurable>, api_key=<configurable>)`, exposing `chat.completions.create`; default model id **`deepseek-v4-flash`**; the interface is `LLMClient.generate(prompt, *, temperature, max_tokens, n, logprobs=None)` with `n>1` mapping to the API's `n` parameter (used by Alg-2's consistency vote). Addendum D1.1: this client does NOT compute Eq. (1) — that is the separate LOCAL evaluator.

##### Plan navigation aid

`plan.md §1 / openai, lines 17–27` — version pin, API usage summary including the `n>1` fallback (REQUIRED) at line 24; `plan.md §2 / Alg-2, line 191` for the `n_votes` usage.

##### Code sites

- **Definition site**: `src/toolace/llm_client.py:61–292` — `LLMClient` class
- **Call sites**:

| Call site (file:line) | Calling algorithm / context |
|---|---|
| `tss/speciation.py:83–88` | Alg-1 Step S1 speciation agent |
| `tss/evolution.py:97–102` | Alg-1 Step S3 evolution agent |
| `tss/evolution.py:184–189` | Alg-1 Step S3.3 indicator-rewrite agent |
| `sdg/agents.py:123–125` (`UserAgent._generate`) | Alg-2 Step A1/A3 user agent |
| `sdg/agents.py:172–177` (`AssistantAgent.decide`, `n=n_votes`) | Alg-2 Step A2 assistant consistency vote (the `n>1` consumer) |
| `sdg/agents.py:212–217` (`AssistantAgent.summarize`) | Alg-2 Step A2.4.4 post-tool summary |
| `sdg/agents.py:247–252` (`ToolAgent.execute`) | Alg-2 Step A2.4 tool agent |
| `dlv/experts/hallucination.py:82–84` | Alg-6 Step M2 hallucination expert |
| `dlv/experts/consistency.py:75–77` | Alg-6 Step M3 consistency expert |
| `dlv/experts/tool_response.py:104–106` | Alg-6 Step M4 tool-response expert |
| `dlv/model_verifier.py:199–204` | Alg-6 Step M5 auxiliary adjudicator |

##### Match check

| Paper says | Caller | Call site | Code does | Check (with reason) |
|---|---|---|---|---|
| Single OpenAI-compatible client shared by every generation/verification agent (addendum D1) | Caller: all | `pipeline.py:101–106` (constructs ONE `LLMClient`, threads it into every agent) | `self.gen_llm = LLMClient(model=cfg.model, base_url=cfg.base_url, api_key=cfg.api_key, supports_n=cfg.supports_n)`; passed to TSS, the three SDG agents, and the three Alg-6 experts | One shared client instance backs every generation/verification call site → match |
| Default model id `deepseek-v4-flash` (addendum D1 line 26) | Caller: all | `config.py:32` (`DEFAULT_MODEL = "deepseek-v4-flash"`) | `LLMClient.__init__(model: str = DEFAULT_MODEL, ...)` | The default model id matches addendum D1 line 26 verbatim → match |
| `generate(prompt, *, temperature, max_tokens, n, logprobs=None)` interface (addendum D1 line 30) | Caller: all | `llm_client.py:89–156` | `generate(self, prompt, *, temperature, max_tokens, n=1, logprobs=False, top_logprobs=None)` | The signature matches the addendum-D1 contract; `logprobs` is a bool on the chat endpoint (not the legacy `int`), with `top_logprobs: int` as the count — matches the API-shape note at plan line 23 → match |
| `n>1` maps to the API's `n` parameter; used by Alg-2's consistency vote (addendum D1 line 31) | Caller: Alg-2 | `llm_client.py:124–156`, `agents.py:172–177` | `generate` attempts server-side `n=k` once; Alg-2's `AssistantAgent.decide` calls `generate(..., n=self.n_votes)` with `n_votes=3` | The `n>1` path is present and consumed by Alg-2's vote exactly as addendum D1 line 31 specifies → match |
| `n>1` fallback (REQUIRED) when the endpoint rejects or short-returns (addendum D1, plan line 24) | Caller: Alg-2 | `llm_client.py:133–156` | on `supports_n is False`, or a raised exception, or a short return, falls back to `_generate_sequential` (`k` independent single-sample calls at the same temperature) and caches `supports_n = False` | The fallback realizes `k` independent samples regardless of the endpoint's `n` support (plan line 24) → match |
| Chat-completions `messages=[{"role":"user","content":prompt}]` (addendum D1 line 25) | Definition | `llm_client.py:171–173` | `kwargs["messages"] = [{"role": "user", "content": prompt}]` | The single-user-message chat shape matches → match |
| `choice.message.content` may be `None`/empty — normalize | Definition | `llm_client.py:263–268` | `_choice_to_result` maps `None` content to `""` | The normalization guards every consumer against a refusing/empty model response → match |
| Optional log-probs surface (diagnostic only; no algorithm reads it) | Definition | `llm_client.py:270–292` | `_extract_sampled_logprobs` reads `choice.logprobs.content[].logprob`; `GenerationResult.sampled_logprobs` carries them when requested | The log-prob surface is exposed but, per the module docstring (lines 16–17) and addendum D1.1, NOT used by any algorithm step — Eq. (1) uses the LOCAL evaluator, not this client → match |
| Definition integrity — uniform interface, no silent framework defaults that contradict the paper | Definition | `llm_client.py:160–184` | `_create` always passes `model`, `messages`, `temperature`, `max_tokens`, `n`, `logprobs` explicitly; `top_logprobs` only with `logprobs=True` | No silent defaults — every parameter the paper/addendum names is passed explicitly; the SDK's own defaults for unspecified params (e.g. `top_p`) are paper-silent and do not affect generation/verification correctness → match |
| Suspect silent framework defaults — none contradict the paper | Definition | `llm_client.py:171–184` | `temperature` is always caller-supplied (no default at the `_create` layer); `max_tokens` likewise; `n` defaults to 1 only at the public `generate` layer | No `reduction='mean'`/`dim=-1`/`eps`-type silent defaults here (those are torch concerns, audited under Alg-3) → match |

**Status**: OK

---

#### Paper anchor — Shared utility — LOCAL transformers evaluator forward-pass (Eq. 1)

##### Paper evidence

This utility is the LOCAL evaluator `𝓜` loaded via `transformers` and used for (a) Eq. (1)'s per-token log-prob forward pass (Alg-3, §2.2.2 lines 82–86) and (b) the Alg-5 R3.2 length rule's token-count unit (§B line 296 "the assistant's response is too long", measured in `𝓜`'s tokens per plan line 392). Addendum D1.1 (lines 39–60) is authoritative: `𝓜` is loaded with `AutoModelForCausalLM.from_pretrained` + `AutoTokenizer.from_pretrained`; default `Qwen3-0.6B`; a forward pass over `x ++ y` yields logits → `log_softmax` → the per-token log-prob of the `y` span; Eq. (1) stays VERBATIM and LOCAL. Per the integration-auditor instructions this is correct and intended — do NOT flag it as a divergence.

##### Plan navigation aid

`plan.md §1 / transformers (+torch), lines 29–40` — `AutoModelForCausalLM` + `AutoTokenizer`, `log_softmax`, `torch.quantile`; `plan.md §2 / Alg-3, lines 232–305` for the Eq. (1) forward pass and calibration; `plan.md §2 / Alg-5, line 392` for the R3.2 token-length injection.

##### Code sites

- **Definition site (load)**: `src/toolace/pipeline.py:304–321` (`_load_evaluator` — `AutoModelForCausalLM.from_pretrained` + `AutoTokenizer.from_pretrained` + `.eval()`)
- **Definition site (forward pass)**: `src/toolace/sdg/complexity.py:138–212` (`compute_complexity_loss` — the Eq. (1) per-token log-prob forward pass)
- **Definition site (calibration quantiles)**: `src/toolace/sdg/complexity.py:434–578` (`calibrate_complexity_range` using `torch.quantile` + `torch.topk`)
- **Call sites**:

| Call site (file:line) | Calling algorithm / context |
|---|---|
| `sdg/complexity.py:196–197` (`model(input_ids=...).logits`) | Alg-3 Step C2 — Eq. (1) forward pass |
| `sdg/complexity.py:422–428` (`model.generate(do_sample=False, ...)` for greedy decode) | Alg-3 Step C5.3 — mastered-split check |
| `sdg/complexity.py:198` (`tokenizer(prompt_text + y).input_ids`) | Alg-3 Step C1 — single-call tokenization |
| `sdg/complexity.py:125–130` (`tokenizer.apply_chat_template(...)`) | Alg-3 chat-template-aware scoring |
| `dlv/rules/dialog_correctness.py:198` (`len(tokenizer(content).input_ids)`) | Alg-5 R3.2 — length rule token count (the shared tokenizer injected via `RuleVerifier(tokenizer=...)` at `pipeline.py:208`) |

##### Match check

| Paper says | Caller | Call site | Code does | Check (with reason) |
|---|---|---|---|---|
| `𝓜` loaded via `transformers`, LOCAL (not the API) (addendum D1.1 lines 41–60) | Alg-3 | `pipeline.py:315–321` | `from transformers import AutoModelForCausalLM, AutoTokenizer`; `AutoTokenizer.from_pretrained(model_id)`; `AutoModelForCausalLM.from_pretrained(model_id)`; `.eval()` | The code loads `𝓜` locally via the two `from_pretrained` calls per addendum D1.1 — correct and intended → match |
| Default `𝓜 = Qwen3-0.6B` (addendum D1.1 line 47) | Alg-3 | `config.py:38` (`EVALUATOR_MODEL = "Qwen/Qwen3-0.6B"`) | `model_id = self.cfg.evaluator_model or EVALUATOR_MODEL` | The default matches addendum D1.1 line 47 verbatim → match |
| Forward pass over `x ++ y` → logits → `log_softmax` → per-token log-prob of `y` (addendum D1.1 line 51) | Alg-3 | `complexity.py:196–206` | `logits = model(input_ids=input_ids).logits`; `log_probs = F.log_softmax(pred_rows.float(), dim=-1)`; `gathered = log_probs.gather(1, resp_ids.unsqueeze(1)).squeeze(1)` | The forward → log_softmax → gather sequence matches addendum D1.1 line 51 → match |
| Shared with Alg-5 R3.2 as the token-count unit (plan line 392) | Alg-5 | `pipeline.py:208` (`self.rule_verifier = RuleVerifier(tokenizer=self._evaluator_tokenizer)`), `dialog_correctness.py:198` | the same `AutoTokenizer` Alg-3 loads is injected into the rule verifier so R3.2 measures response length in `𝓜`'s tokens | The shared tokenizer realizes the plan's measurement contract → match |
| `log_softmax` (not `log` of `softmax`) for numerical stability (plan line 37) | Alg-3 | `complexity.py:204` | `F.log_softmax(pred_rows.float(), dim=-1)` | The code uses `torch.nn.functional.log_softmax` → match |
| `torch.quantile` for the calibration bounds (plan line 38) | Alg-3 | `complexity.py:544–545, 571–572` | `torch.quantile(torch.tensor(mastered_losses, ...), Q_LOWER)` etc. | The calibration quantiles use `torch.quantile` → match |
| `𝓜` in `.eval()` mode during the forward pass | Alg-3 | `pipeline.py:321`, `complexity.py:614` | `self._evaluator_model.eval()` at load; `self.model.eval()` re-asserted in `ComplexityEvaluator.__init__` | The model is in eval mode (dropout/BN frozen) for every Eq. (1) forward pass → match |
| No-grad forward pass | Alg-3 | `complexity.py:196` | `with torch.no_grad(): logits = model(...).logits` | The forward is under `torch.no_grad()` (inference only, no gradient) → match |
| Definition integrity — the forward pass realizes Eq. (1)'s log p(t_i | x, t_<i) exactly | Alg-3 | `complexity.py:196–212` | the off-by-one slice + gather + clamp + mean-NLL formula | The forward-pass utility is faithful to Eq. (1) at the operation level → match |
| Suspect silent framework defaults — `dim`, `dtype`, `keepdim` | Alg-3 | `complexity.py:204–206` | `F.log_softmax(..., dim=-1)` (explicit dim); `.float()` upcast before log_softmax (dtype explicit); `gather(...).squeeze(1)` (explicit shape) | The `dim=-1` is correct (vocab axis); the float upcast avoids half-precision log_softmax underflow; no silent default contradicts the paper → match |

**Status**: OK

---

#### Paper anchor — Shared utility — Typed schemas + API-pool persistence

##### Paper evidence

This utility is the in-memory representation flowing between all six algorithms: `ApiDef` (Alg-1 output, consumed by Alg-2/5/6), `ToolCall` (Alg-2, checked by Alg-5 R2 / Alg-6 M2/M4), `Turn` (Alg-2, checked by Alg-5 R3/R4), `DialogSample` (Alg-2 output, Alg-3 input, Alg-5/6 input, carrying `guidance`), `ComplexityGuidance` (Alg-3 output, Alg-4 input), `AssistantAction` (the 4-action Alg-2 decision space, §2.2.1 line 72), and the verdict types (Alg-5/6 output). These are pure data (the schemas realize no algorithm) but they encode the paper-stated field sets (e.g. the 4 actions of §2.2.1 line 72, the role enum of §B line 296) and round-trip through JSON for API-pool persistence (the `api_pool` Alg-2 samples from, §2.2.1 line 72).

##### Plan navigation aid

`plan.md §2 / Alg-1, line 97` (`ApiDef` fields); `plan.md §2 / Alg-2, lines 159–160, 179` (4 dialog types, 4 assistant actions, `Turn` shape); `plan.md §2 / Alg-5, line 391` (necessary-fields sets). The schemas module itself is not a separate plan §2 entry — it is shared infrastructure.

##### Code sites

- **Definition site**: `src/toolace/schemas.py:41–431` — all dataclasses + `to_json`/`from_json`
- **Persistence site**: `src/toolace/api_pool_io.py:39–83` — `load_api_pool` / `save_api_pool` / `load_context_tree` / `save_context_tree`
- **Call sites**: every algorithm module imports from `schemas`; `pipeline.py:263, 294` calls `load_api_pool`/`save_api_pool`.

##### Match check

| Paper says | Caller | Call site | Code does | Check (with reason) |
|---|---|---|---|---|
| `ApiDef` fields = `{name, description, parameters, required, returns}` (Alg-1 output, R1 necessary set) | Alg-1/5/6 | `schemas.py:41–75` | `ApiDef` dataclass with exactly those 5 fields + optional `diversity_level`; `to_json`/`from_json` round-trip | The field set matches the R1 necessary-fields set (plan line 391) → match |
| 4 assistant actions: call APIs / request info / summarize feedback / non-tool-use answer (§2.2.1 line 72) | Alg-2 | `schemas.py:242–301` | `CallAPI`, `AskInfo`, `Summarize`, `NoToolAnswer`; `AssistantAction = Union[...]`; `action_to_json`/`action_from_json` dispatch on the `action` tag | All four actions present as the closed union matching §2.2.1 line 72 → match |
| Turn roles ∈ {user, assistant, tool}; `tool_calls` on assistant call turns, `tool_responses` on tool turns (§2.2.1 line 72, §B line 296) | Alg-2/5/6 | `schemas.py:105–144` | `Turn(role, content, tool_calls=None, tool_responses=None)`; round-trip preserves the optional fields | The role + content + optional tool_calls/tool_responses shape matches the Alg-2 generator's output and the R3.1/R4.3/R4.4 rule checks → match |
| `DialogSample` carries the per-dialog tool list + system prompt + dialog + type + guidance | Alg-2/3/5/6 | `schemas.py:147–187` | `DialogSample(api_pool_subset, system_prompt, dialog, dialog_type, guidance=None)` | All five slots present; `guidance` carries Alg-3's `ComplexityGuidance` for downstream stratification → match |
| `ComplexityGuidance` = loss + range + relative-position flags (§2.2.2 line 102) | Alg-3/4 | `schemas.py:195–234` | `ComplexityGuidance(loss, in_range, too_simple, too_complex, range)` | The fields match line 102's "suitable complexity range, along with the loss" + the Alg-4 direction flags → match |
| Verdict types: aggregate `passed` + per-rule / per-aspect lists | Alg-5/6 | `schemas.py:328–415` | `RuleVerdict`, `AspectVerdict`, `Verdict(passed, rule_verdicts, aspect_verdicts)` | The verdict shape carries the full violation list for logging → match |
| API-pool persistence: round-trip the pool + tree as JSON | Alg-1/2 | `api_pool_io.py:39–83` | `load_api_pool`/`save_api_pool` use `ApiDef.from_json`/`to_json`; `load_context_tree`/`save_context_tree` use the tree's `to_json`/`from_json` | The pool and tree persist as JSON so SDG/DLV can resume without re-running TSS (plan line 145) → match |
| Definition integrity — schemas are pure data, realize no algorithm | all | `schemas.py:1–431` | every class is a `dataclass` with `to_json`/`from_json`; no logic beyond serialization | The module realizes no algorithm — it only encodes the paper-stated field sets → match |
| Suspect silent framework defaults — none (pure data) | all | `schemas.py` | no torch/numpy/jsonschema defaults at this layer | N/A → match |

**Status**: OK

---

### Blocker summary

Every Match-check row across the 9 walk-list items resolved to `match` (with N/A recorded where the paper genuinely does not apply, e.g. train-vs-eval divergence for the data-generation algorithms). No `mismatch (gap #N)` and no `missing-in-code (gap #N)` verdicts were recorded.

Key adversarial findings that were CHECKED and found faithful (not blockers):
- **Alg-2 turn order vs Alg-5 R4.3/R4.4**: the `MultiAgentDialogGenerator.generate` CallAPI branch (`multi_agent.py:149–153`) appends `assistant(call+tool_calls) → tool → assistant(summary)` in exactly the order §2.2.1 line 74 mandates, and this order satisfies both R4.3 (tool turn's predecessor is an assistant turn with `tool_calls`, successor is assistant) and R4.4 (`first_call_idx < first_response_idx`). The generator and the rule checker are CONSISTENT — a dialog produced by Alg-2 will pass Alg-5's role-order rules.
- **Eq. (1) off-by-one**: the slice `logits[0, L_x-1 : L_x+n_y-1, :]` paired with response tokens `input_ids[0, L_x : L_x+n_y]` scores every response token exactly once with the correct predicting row; no index runs past the sequence.
- **Eq. (1) bound direction**: `lower_bound = quantile(mastered_losses, 0.90)` (high quantile of the below-range split) and `upper_bound = quantile(hard_losses, 0.10)` (low quantile of the above-range split) — the load-bearing directions are correct; taking them the other way would render Alg-4 permanently inert.
- **`𝓜` LOCAL, not API**: per addendum D1.1, Eq. (1) uses a LOCAL `transformers` model; the code loads `𝓜` via `AutoModelForCausalLM.from_pretrained` and the OpenAI-compatible client is NOT used for Eq. (1). Correct and intended — not a divergence.
- **Appendix B / Table 4 rule set**: all 14 sub-rules across the 4 aspects are implemented (R1.1/R1.2, R2.1/R2.2/R2.3 with nested type recursion, R3.1–R3.5, R4.1/R4.2 ×4/R4.3/R4.4).
- **Alg-6 three expert aspects + auxiliary**: Hallucination / Consistency / Tool-Response experts + the repetition/meaningless-token auxiliary check are all present, each a separate LLM-backed agent, aggregated conjunctively.

| # | Category | Type | Plan position | Code site | Paper cite | Description |
|---|---|---|---|---|---|---|
| — | — | — | — | — | — | No blockers recorded. |

**Orphan findings** (no code-site row — recorded but do not block):

| Code site | Description |
|---|---|
| (none) | No orphan algorithms or plan-extra anchors were found. Every paper-stated algorithm (Alg-1 through Alg-6) has an implementing code path; every plan §2 entry maps to a walk-list item. |

**Blocker count**: 0

---

`VERDICT: PASS — no blockers found; the implemented method is faithful to the paper`
