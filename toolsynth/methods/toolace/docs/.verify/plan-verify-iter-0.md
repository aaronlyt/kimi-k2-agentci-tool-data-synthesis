# Plan-verify audit — ToolACE (iteration 0)

## Plan-verify audit — algorithm & method-component fidelity

**Expected algorithm count** (re-enumerated from the full paper — main body + appendices; every algorithm box / formula block / numbered method step / named method component): 6
- Alg-1 — Tool Self-Evolution Synthesis (TSS): Speciation → Adaptation → Evolution (§2.1, lines 48–60; Appendix A / Figure 9 lines 285–288)
- Alg-2 — Multi-Agent Dialog Generation: user / assistant / tool (§2.2.1, lines 68–74)
- Alg-3 — Data Complexity Evaluation, Eq. 1 (§2.2.2, lines 76–102; Eq. 1 at lines 82–84)
- Alg-4 — Self-Guided Complication (§2.2.3, lines 104–106)
- Alg-5 — Rule Verification Layer (§2.3 lines 110–114; Appendix B / Table 4 line 296)
- Alg-6 — Model Verification Layer (§2.3 lines 116–124)

**§2 algorithm count in plan**: 6 (Alg-1 through Alg-6, plan §2 lines 54–432).

> **Scope note.** This audit covers the paper's METHOD only. §3 (experiments), §3.3 (ablations), §C.1 (benchmark details), and Table 5 / §C.2 (training hyper-parameters: LR, warmup, scheduler, batch size, epochs, LoRA rank/alpha) are explicitly OUT OF SCOPE and were not enumerated. The plan correctly excludes them (plan lines 1–6). Appendix F ("PROMPTING TEMPLATES", paper line 390) is in scope as a named building-block locus — but its body actually contains benchmark examples (Figures 13–14) and case studies (Figures 15–16), NOT generation/verifier agent prompts; this title-vs-content mismatch is material to several `[UNRESOLVED]` advisory slots below.

**Walk list (6 items + §5 aggregate = 7 mini-sections)**: Alg-1 · Alg-2 · Alg-3 · Alg-4 · Alg-5 · Alg-6 · §5 — Algorithm-implementing files.

---

### Walkthrough

#### Paper anchor — Algorithm 1 — Tool Self-Evolution Synthesis (TSS): Speciation → Adaptation → Evolution

##### Paper evidence

§2.1 (lines 48–60). The paper defines TSS as three named steps:

- **Speciation** (lines 52–54): "we propose to create a hierarchical API context tree to guide the synthesis process with possible API domains and functionalities." Source corpus: "API-related raw documents from the pretraining data (e.g., technical manuals, API documentation, product specifications, user guides, and tutorials)" (line 54). Mechanism: "we prompt an agent powered by a frontier LLM to extract an API domain along with all possible API functionalities or use cases from each document. Children nodes of the context tree are recursively generated at each step, with each node denoting a possible API functionality (e.g., get the weather forecast, get the stock price, send an email)." Example: Appendix A / Figure 9 (lines 285–288) — subtree under Entertainment.
- **Adaptation** (line 56): "we specify the domain and diversity level of each API. We sample a subtree and obtain unique functionalities from the API context tree for each individual API, so that different APIs possess distinct functionalities." Diversity-level semantics: "some APIs may cover more nodes, thereby acquiring more domain-specific and detailed capabilities. Whereas some APIs may only include a single node from the context tree, focusing on an easy, straightforward purpose."
- **Evolution** (line 58): "An LLM is instructed to synthesize new APIs according to a sampled subtree of the API context tree and an API example. The generated definitions of new APIs are required to be clear and thorough. We then apply a set of diversity indicators, e.g., adding new functionalities or parameters, including additional constraints, mutating parameter type, and updating returned results, to diversify the generated APIs. We maintain an API example buffer containing various API examples. Iteratively, we sample an example from the buffer, adapt it to the current subtree of functionalities, and generate the next generation of the APIs."

Verbatim numeric targets: API pool **26,507**; domain coverage **390** (Abstract line 9; Table 1 line 21). Nested type support: "nested types including lists of lists or lists of dictionaries" (line 60). Overall TSS framing also at §1 line 27 ("speciation-adaptation-evolution process").

The paper does NOT state: the identity of the "frontier LLM" (line 54); any speciation/evolution prompt template (Appendix F line 390 is titled "Prompting Templates" but its body, paper lines 392–398, describes only BFCL / API-Bank benchmark examples and finetune-vs-ICL cases — Figures 13–16); the API-example-buffer size, eviction, or sampling distribution; the subtree-sampling distribution; any sampling temperature; a retry bound for invalid generations.

##### Plan entry

`plan.md §2 / Alg-1`, lines 54–122. Plan steps S0 (init), S1 (Speciation), S2 (Adaptation), S3 (Evolution); Inputs/Outputs declared; Method hyperparameters field at lines 59–69; Inference procedure at lines 114–120; Appendix cross-check at line 122.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Speciation creates hierarchical API context tree from pretraining raw docs via frontier-LLM agent; recursively generates child functionality nodes (§2.1 lines 52–54) | Step S1 (lines 86–91): per-doc speciation prompt → `frontier_llm.generate` → parse `{domain, functionalities}` → insert/merge into `api_context_tree`; recursive child generation until LLM yields no new distinct functionality — paper-silent termination operationalized reasonably → `match` |
| Adaptation samples subtree, collects unique functionalities, sets per-API diversity level by node count (§2.1 line 56) | Step S2 (lines 93–97): `sample_subtree` → `unique_functionalities` → diversity level = number of nodes covered; paper language "easy, straightforward purpose" / "more domain-specific and detailed capabilities" quoted verbatim → `match` |
| Evolution: synthesize clear/thorough new API from subtree + example; apply diversity-indicator set {add functionality, add parameter, add constraint, mutate parameter type, update returned result}; maintain API example buffer; iterate (§2.1 line 58) | Step S3 (lines 99–106): sample example from buffer → evolution prompt → `frontier_llm.generate` → parse candidate → apply diversity-indicator set quoted verbatim from line 58 → JSON-Schema validate → append to pool and buffer; loop → `match` |
| Nested types supported: lists of lists, lists of dictionaries (§2.1 line 60) | Boundary condition line 111: parameter JSON Schema MUST permit `type: array` whose `items` may be `array` or `object`; Output `ApiDef.parameters: JSONSchema` line 79 carries this → `match` |
| API pool target 26,507; domain coverage 390 (Abstract line 9; Table 1 line 21) | `target_api_count = 26507` lines 75, 503; `#Domain coverage = 390` line 61; inference procedure sets `target_api_count = 26507` line 116 → `match` |
| Raw-doc sources {technical manuals, API documentation, product specifications, user guides, tutorials} (§2.1 line 54) | Enumerated verbatim in Inputs line 73 and Method hyperparameters line 63 → `match` |
| Frontier LLM is the speciation/evolution agent (§2.1 line 54) — paper names no model id | `frontier_llm: LLMClient`, model id `[UNRESOLVED — search target: paper §2.1 line 54 says "a frontier LLM" but names no model id]` (lines 74, 64) — paper genuinely silent, marker with concrete search target present → `acknowledged (advisory #1)` |
| Speciation / evolution agent prompt templates — paper Appendix F (line 390) titled "Prompting Templates" but body contains only benchmark examples, not generation prompts | Plan marks prompt text `[UNRESOLVED — Appendix F gives no template]` (lines 88, 101) AND raises the Appendix F mismatch as an explicit `[NOTE: Appendix F does not contain the generation-agent prompts despite its title]` (line 122) — paper silence correctly flagged, not invented → `acknowledged (advisory #2)` |
| API example buffer maintained (§2.1 line 58) — no size / eviction / sampling policy stated | `api_example_buffer` Input line 76 with initial contents `[UNRESOLVED]`; Method hyperparameters line 67 flags policy as `[UNRESOLVED — search target: paper §2.1 line 58 ... gives no buffer size, eviction, or sampling distribution]` → `acknowledged (advisory #3)` |
| Subtree-sampling distribution (§2.1 line 56) — not stated | Step S2.1 line 95 flags `[UNRESOLVED — search target: paper §2.1 line 56 does not give the subtree-sampling distribution]` → `acknowledged (advisory #4)` |
| Speciation/evolution sampling temperature — not stated | Lines 69, 89, 102, 116: `temperature = [UNRESOLVED]` with search target §2.1 + Appendix F → `acknowledged (advisory #5)` |
| Pseudocode integrity — paper gives prose-only description (no formula block); numbered steps with explicit control flow and tensor/data ops required | Plan supplies numbered steps S0–S3 with explicit control flow (while-loops, recursive expansion termination, validation retry), typed Inputs/Outputs with shapes (line 79 `ApiDef` schema), and verbatim-quoted paper phrases for every paper-stated operation → `match` |
| Inference / prediction procedure — TSS "inference" is the synthesis run itself; stages the paper names: load raw docs + seed examples, run speciation once to build tree, adaptation/evolution loop to target count, post-process (validate, persist) | Plan lines 114–120 enumerate exactly these stages (artifact/state load → pre-run config → speciation run → adaptation+evolution loop → post-processing with `jsonschema` validation per §B line 296 and JSON persistence for SDG/DLV), each citing the paper sentence → `match` |
| Method hyperparameters — every §2 symbol resolves to a value or `[UNRESOLVED — search target]` | All hyperparameters at lines 59–69 either carry a paper-cited value (26507, 390, nested-type flag, raw-doc set, diversity-indicator set) or an `[UNRESOLVED — search target: ...]` marker; no symbol left dangling → `match` |
| Cross-refs resolve: `File / function` → §5 entry; `Implemented in` ↔ §5 `Plan references` symmetry; `Paper citation (§ + lines)` present | `File / function` line 56 → `§5 / src/toolace/tss/synthesis.py::ToolSelfEvolutionSynthesis`; `Implemented in` line 57 lists 6 TSS files; each appears in §5 (lines 467–507) with `Plan references: §2 / Alg-1`; `synthesis.py` declared "Implemented-in owner" (line 507); `Paper citation` line 58 cites §2.1 + Appendix A + §1 — all resolve → `match` |

**Status**: OK

---

#### Paper anchor — Algorithm 2 — Multi-Agent Dialog Generation (user / assistant / tool)

##### Paper evidence

§2.2.1 (lines 68–74). The paper defines a three-agent role-play framework producing four dialog types.

- Four dialog types (line 70): "single function calls, parallel function calls, dependent function calls, and non-tool-use dialogs."
- Three agents, each an LLM (line 72): "The data generator includes three agents—user, assistant, and tool—each simulated by an LLM."
- API sampling (line 72): "One or more API candidates are sampled from our curated API pool and present the sampled APIs to the agents."
- Role-play protocol (line 72): "Dialogs are then generated through role-playing among the three agents, each agent is provided with a necessary role assignment and detailed task description to continue the conversation. The user agent mainly makes requests or provides additional information to the assistant, with a self-guided complication process to adjust the dialog complexity. The assistant agent addresses the user's queries equipped with the given APIs."
- Assistant action space (line 72, verbatim): "The action space of the assistant agent includes: calling the APIs, requesting further information, summarizing the tool feedback, and providing non-tool-use answers."
- Consistency vote (line 72): "each assistant action is generated multiple times, and only responses with consistent decisions across multiple instances are adopted." (No count, no agreement threshold.)
- Structured thinking (line 72): "A specialized and structured thinking process specifically designed for function calls is also applied to enhance the assistant's tool-calling decisions." (No template given.)
- Tool agent (line 72): "The tool agent acts as the API executor, processing tool descriptions and input parameters provided by the assistant, and outputs the potential execution results."
- Turn-by-turn flow + termination (line 74): "For each function-calling dialog, the user agent initiates a request related to the given sampled APIs. The assistant agent reviews the request and decides whether to call an API or ask for additional information. If tool calls are required, the tool agent will provide simulated results, and the assistant agent will summarize the results and present the user. The generation process continues with the user agent querying again or responding to the assistant's question until the target turn length is reached." (No `target_turn_length` value.)

The paper does NOT state: which LLM powers each agent; sampling temperature; per-dialog candidate-API count/distribution; the consistency-vote count or agreement rule; the structured-thinking template; `target_turn_length`; any agent prompt template (Appendix F's title notwithstanding, its body shows only benchmark examples — paper lines 392–398).

##### Plan entry

`plan.md §2 / Alg-2`, lines 126–192. Plan steps A0 (sample APIs), A1 (user initiates), A2 (assistant decides with consistency vote + 4-action decode), A3 (user continues); Inputs/Outputs declared; Method hyperparameters at lines 131–141; Inference procedure at lines 184–190; Appendix cross-check at line 192.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Four dialog types {single, parallel, dependent, non-tool-use} (§2.2.1 line 70) | Method hyperparameters line 132 lists the four verbatim; Inputs line 146 `dialog_type ∈ {single, parallel, dependent, non_tool_use}` → `match` |
| Three agents user/assistant/tool, each an LLM (§2.2.1 line 72) | Method hyperparameters line 133 "#agents (3): user, assistant, tool"; Inputs line 148 declares three `LLMClient` instances → `match` |
| Assistant action space (4 actions, verbatim §2.2.1 line 72) | Method hyperparameters line 134 lists the 4 actions verbatim; Step A2.3 decodes into the same 4 (`CallAPI` / `AskInfo` / `Summarize` / `NoToolAnswer`) — paper language quoted → `match` |
| "each assistant action is generated multiple times, … consistent decisions across multiple instances" (§2.2.1 line 72) | Step A2.2 implements `n_consistency_votes`-way generation with agreement-gated adoption; Method hyperparameters line 135 marks both count and agreement threshold `[UNRESOLVED — search target: paper §2.2.1 line 72 … gives no count or agreement threshold]` — paper silence flagged → `acknowledged (advisory #6)` |
| Structured thinking process applied to assistant (§2.2.1 line 72) — no template given | Method hyperparameters line 136 flags structure `[UNRESOLVED — search target: paper §2.2.1 line 72 + Appendix F; no template given]`; Step A2.1 references the scaffold → `acknowledged (advisory #7)` |
| Tool agent = API executor, processes tool descriptions + input params, outputs simulated results (§2.2.1 line 72) | Step A2.4.1 `tool_llm.generate(tool_exec_prompt(...))`, paper language quoted verbatim at line 170 → `match` |
| User initiates, assistant decides, tool executes when called, assistant summarizes, loop to `target_turn_length` (§2.2.1 line 74) | Steps A1, A2 (with A2.4 tool branch + A2.4.3 summarization), A3 mirror line 74 turn-by-turn; termination at `target_turn_length` line 178 quotes paper → `match` |
| `target_turn_length` value — not stated | Method hyperparameters line 137 + Input line 149 + boundary line 178: `target_turn_length = [UNRESOLVED]` with search target §2.2.1 line 74 → `acknowledged (advisory #8)` |
| #candidate APIs sampled per dialog — "one or more" (§2.2.1 line 72), no distribution | Method hyperparameters line 138 flags `[UNRESOLVED]`, correctly noting Figure 2(a)/(b) shows these are variable knobs — paper silence → `acknowledged (advisory #9)` |
| LLM id per agent — "each simulated by an LLM" (§2.2.1 line 72), no model named | Method hyperparameters line 139 `[UNRESOLVED]` with search target → `acknowledged (advisory #10)` |
| Sampling temperature — not stated | Line 140 `[UNRESOLVED — search target: paper §2.2 + Appendix F]` → `acknowledged (advisory #11)` |
| Agent prompt templates — Appendix F title-only | Line 141 `[UNRESOLVED — search target: paper Appendix F line 390; only benchmark prompts shown]`; Appendix cross-check line 192 raises the Appendix F mismatch as `[NOTE: agent prompts are unspecified]` → `acknowledged (advisory #12)` |
| Pseudocode integrity — paper is prose-only; numbered steps + explicit control flow required | Plan supplies numbered steps A0–A3 with explicit control flow (loop predicate, 4-way action decode, parallel-vs-dependent branch at line 181, non-tool-use branch at line 180, consistency-failure retry at line 179), typed Inputs/Outputs with `Turn`/`ToolCall` shapes (lines 153, 165) → `match` |
| Inference / prediction procedure — stages: load api_pool, choose dialog_type + bind LLM clients, sample APIs, role-play loop, post-process (emit structured dialog, hand off to Alg-3 / Alg-5/6) | Plan lines 184–190 enumerate exactly these 5 stages, each citing the paper sentence (§2.2.1 lines 70–74) → `match` |
| Method hyperparameters — every §2 symbol resolves to a value or `[UNRESOLVED — search target]` | Lines 131–141: dialog-type set, agent count, action space, consistency-vote, structured-thinking, turn length, candidate-API count, agent LLM ids, temperatures, prompt templates — every slot either paper-cited or `[UNRESOLVED — search target]`; no dangling symbol → `match` |
| Cross-refs resolve: `File / function` → §5; `Implemented in` ↔ §5 symmetry; `Paper citation` present | `File / function` line 128 → `§5 / src/toolace/sdg/multi_agent.py::MultiAgentDialogGenerator`; `Implemented in` line 129 lists sdg/{multi_agent,agents,prompts,api_sampler}.py; each appears in §5 (lines 511–540) with `Plan references: §2 / Alg-2`; `multi_agent.py` is "Implemented-in owner" (line 540); `Paper citation` line 130 cites §2.2.1 + §2.2 + §1 — all resolve → `match` |

**Status**: OK

---

#### Paper anchor — Algorithm 3 — Data Complexity Evaluation (Eq. 1)

##### Paper evidence

§2.2.2 (lines 76–102). The paper uses the to-be-tuned LLM `𝓜` as evaluator and defines complexity as a mean negative-log-likelihood.

- Evaluator (line 80): "we employ the LLM to be tuned, denoted as 𝓜, as the evaluator, and use the loss on a data sample of (x, y) pairs for 𝓜 to assess data complexity, denoted as H_𝓜(x, y)."
- **Eq. (1)** (lines 82–84), verbatim formula block:

  $$H_{\mathcal{M}}(x, y) = - \frac{1}{n_y} \sum_{i=1}^{n_y} \log p(t_i \mid x, t_1, \dots, t_{i-1})$$

- Symbol definitions (line 86): "where x is the input query, and y = [t_1, …, t_{n_y}] is the response with n_y tokens. Here, t_i denotes the i-th token for i = 1, …, n_y, and p represents the probability of predicting the next token. A higher loss implies that the data sample (x, y) has been found harder to learn for the model 𝓜."
- Empirical correlates (line 98 / Figure 2): loss is positively correlated with (1) number of candidate APIs, (2) number of APIs utilized, (3) dissimilarity between user query and API descriptions. (Used to interpret, not to compute, complexity.)
- Range calibration (line 100): "To establish an appropriate complexity range for the given LLM M, we create a small, prior data set that spans various levels of complexity. A data sample that is correctly generated by M indicates that the model has already mastered the corresponding tool usage case, and thus this sample is unnecessary for further fine-tuning. The associated loss serves as a reference lower bound for data complexity. Conversely, if the loss of a data sample remains high after fine-tuning, it may indicate that the sample is too complex for the model to learn, and this loss serves as a reference upper bound."
- Guidance emission (line 102): "Our evaluator provides the suitable complexity range, along with the loss of the given data sample, as the guidance information for the multi-agent generator in generating the training data."

The paper does NOT state: a specific model id for `𝓜` (the ablation Table 8 confirms `𝓜` IS the learner, but no concrete id); the size or construction of the "small, prior data set"; behavior at `n_y = 0`; a numerical-stability clamp; Eq. 1 is defined only for `n_y ≥ 1`.

##### Plan entry

`plan.md §2 / Alg-3`, lines 196–256. Steps C1 (tokenize), C2 (forward), C3 (per-token log-prob), C4 (mean NLL — Eq. 1), C5 (calibrate bounds), C6 (emit guidance); Inputs/Outputs declared; Method hyperparameters at lines 201–207; Inference procedure at lines 248–254; Appendix cross-check at line 256.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Evaluator = the to-be-tuned LLM `𝓜` (§2.2.2 line 80) | Method hyperparameters line 202: `Evaluator model 𝓜 = "the LLM to be tuned" (§2.2.2 line 80)`, with concrete id `[UNRESOLVED — search target: … names the role, not a specific id]` — role faithful, id correctly flagged as paper-silent, reinforced by Table 8 ablation reference → `match` |
| **Eq. (1)** verbatim (§2.2.2 lines 82–84): `H_𝓜(x,y) = -(1/n_y) Σ_{i=1}^{n_y} log p(t_i | x, t_1,…,t_{i-1})` | Method hyperparameters line 203 copies the formula in LaTeX verbatim; Step C3 line 228 defines `logp_i = log p(t_i | x, t_1, …, t_{i-1})`; Step C4 line 230 writes `H_M(x, y) = - (1/n_y) * Σ_{i=1}^{n_y} logp_i` — formula copied verbatim, NOT paraphrased as prose → `match` |
| Symbol defs: x = input query; y = [t_1,…,t_{n_y}]; n_y = #tokens; t_i = i-th token; p = next-token probability; higher loss = harder (§2.2.2 line 86) | Inputs line 212 declares `x` input query, `y = [t_1, …, t_{n_y}]`, `n_y = len(y)`; Step C3 line 228 realizes the per-token conditional; no symbol dropped → `match` |
| Three complexity correlates (§2.2.2 line 98 / Figure 2) — interpretive, not computational | Method hyperparameters line 207 lists the three factors and explicitly says "used to *interpret*, not compute, complexity" — correctly scoped → `match` |
| Lower bound = loss on samples `𝓜` already generates correctly; upper bound = loss on samples whose loss stays high after fine-tuning (§2.2.2 line 100) | Step C5 lines 232–236: `lower_bound` from samples `𝓜` generates correctly, `upper_bound` from samples whose loss "remains high after fine-tuning" — paper language quoted verbatim at lines 234–235 → `match` |
| "small, prior data set that spans various levels of complexity" (§2.2.2 line 100) — no size / construction detail | Step C5.1 line 233 + Method hyperparameters line 206 flag `[UNRESOLVED — search target: … line 100 gives no size or construction detail]` — paper silence flagged → `acknowledged (advisory #13)` |
| Guidance = suitable range + sample loss, fed to multi-agent generator (§2.2.2 line 102) | Step C6 lines 238–241 emits `guidance = {loss, in_range, too_simple, too_complex, range}`; Output line 217 + Inference step 5 line 253 route it to Alg-4 / Alg-2 → `match` |
| Eq. 1 defined only for n_y ≥ 1 — n_y = 0 unspecified | Step C4 line 230 boundary: `if n_y == 0, return [UNRESOLVED — paper defines Eq. 1 only for n_y ≥ 1; n_y = 0 unspecified]` — paper silence flagged, not invented → `acknowledged (advisory #14)` |
| Numerical stability — paper silent | Step C3 line 228 uses `log_softmax` (not `log(softmax)`) — sound default; boundary line 244 flags the -inf clamp `[UNRESOLVED]` — paper silence → `acknowledged (advisory #15)` |
| Pseudocode integrity — paper gives a formula block (Eq. 1); must be copied verbatim, not paraphrased | Plan reproduces Eq. 1 in LaTeX (line 203) and as explicit per-token ops with shapes (lines 221–230): `input_ids: (L_x,) int64`, `resp_ids: (n_y,) int64`, `logits: (1, L_x+n_y, V) float32`, `next_token_logit: (V,)` — math is verbatim, shapes/dtypes declared, control flow explicit → `match` |
| Inference / prediction procedure — stages: load `𝓜` + tokenizer + calibrated range; set eval mode; forward over `x ++ y`; compute Eq. 1; emit guidance | Plan lines 248–254 enumerate exactly these 5 stages, each citing the paper sentence; tokenization-boundary note at line 246 guards `tok(x) ++ tok(y) == tok(x+y)` → `match` |
| Method hyperparameters — every §2 symbol resolves | Lines 201–207: `𝓜` (role + `[UNRESOLVED]` id), Eq. 1 formula (verbatim), lower/upper bound rules, prior dataset (`[UNRESOLVED]`), three correlates — all resolve or carry `[UNRESOLVED — search target]` → `match` |
| Cross-refs resolve: `File / function` → §5; `Implemented in` ↔ §5 symmetry; `Paper citation` present; appendix/main-body conflict note if any | `File / function` line 198 → `§5 / src/toolace/sdg/complexity.py::ComplexityEvaluator`; `Implemented in` line 199 lists `complexity.py`; §5 `complexity.py` (lines 542–550) `Plan references: §2 / Alg-3 (Implemented-in owner)`; `Paper citation` line 200 cites §2.2.2 lines 76–102; Appendix cross-check line 256 correctly excludes §C.2/Table 5 as out-of-scope training knobs — all resolve → `match` |

**Status**: OK

---

#### Paper anchor — Algorithm 4 — Self-Guided Complication

##### Paper evidence

§2.2.3 (lines 104–106). The paper dynamically adjusts the user-agent instructions based on evaluator output.

- Line 106 (verbatim): "After obtaining the complexity of the current data from the evaluator, the user agent's instructions are dynamically adjusted. If the data sample is too simple for the LLM, the user agent is instructed to generate a more complex query–one that either requires additional APIs or diverges further from the API description to increase complexity. Conversely, if the data sample exceeds the LLM's capacity, the user agent is prompted to produce a simpler query. In this way, the data generation process is continually adapted to better match the model's performance level."

The paper does NOT state: the complication prompt template (Appendix F body has no generation prompts); any anti-oscillation / damping rule; a step-size cap.

##### Plan entry

`plan.md §2 / Alg-4`, lines 260–307. Steps G1 (decide direction), G2 (rewrite instruction), G3 (feedback into Alg-2); Inputs/Outputs declared; Method hyperparameters at lines 265–270; Inference procedure at lines 300–305; Appendix cross-check at line 307.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| too simple → more complex query (additional APIs OR diverges further from API description) (§2.2.3 line 106) | Step G1 line 283 `too_simple → "more_complex"`; Step G2 line 288 appends directive to "require additional APIs or diverges further from the API description" — paper language quoted verbatim; ties to correlates (2)/(3) of §2.2.2 line 98 → `match` |
| exceeds capacity → simpler query (§2.2.3 line 106) | Step G1 line 284 `too_complex → "simpler"`; Step G2 line 289 appends "produce a simpler query" — quoted → `match` |
| Decision source = evaluator guidance (§2.2.2 line 102 ↔ §2.2.3 line 106) | Method hyperparameters line 269 names the `guidance` dict from Alg-3 (`too_simple` / `too_complex`); Step G1 reads exactly those flags → `match` |
| Process continually adapted to match model's performance level (§2.2.3 line 106) | Step G3 line 294 returns adjusted instruction; Inference step 4 line 304 closes the loop, paper language quoted → `match` |
| Complication prompt template — not in paper (Appendix F body has no generation prompts) | Step G2 line 292 `[UNRESOLVED — Appendix F gives no template]`; Method hyperparameters line 270 flags `[UNRESOLVED — search target: paper §2.2.3 line 106 + Appendix F; no template given]` → `acknowledged (advisory #16)` |
| Anti-oscillation / damping — paper silent | Boundary line 298 flags `[UNRESOLVED — search target: paper §2.2.3 line 106 gives no anti-oscillation rule]`, permits an implementer step-size cap marked `[UNRESOLVED]` until sourced — paper silence, not invention → `acknowledged (advisory #17)` |
| Pseudocode integrity — paper is prose-only | Plan supplies numbered steps G1–G3 with explicit control flow (3-way decision, hold-branch, first-generation fallback at line 297), typed Inputs/Outputs → `match` |
| Inference / prediction procedure — stages: load calibrated range + latest guidance; decide direction; rewrite instruction; feedback to Alg-2 | Plan lines 300–305 enumerate exactly these 4 stages, each citing §2.2.3; correctly notes no model forward pass is needed (pure control logic) → `match` |
| Method hyperparameters — every §2 symbol resolves | Lines 265–270: adjustment policy (paper-cited, verbatim), decision source (paper-cited), complication template (`[UNRESOLVED — search target]`) — all resolve → `match` |
| Cross-refs resolve: `File / function` → §5; `Implemented in` ↔ §5 symmetry; `Paper citation` present | `File / function` line 262 → `§5 / src/toolace/sdg/complication.py::SelfGuidedComplication`; `Implemented in` line 263 lists `complication.py`; §5 `complication.py` (lines 552–557) `Plan references: §2 / Alg-4 (Implemented-in owner)`; `Paper citation` line 264 cites §2.2.3 lines 104–106 — all resolve → `match` |

**Status**: OK

---

#### Paper anchor — Algorithm 5 — Rule Verification Layer

##### Paper evidence

§2.3 (lines 110–114) + Appendix B (Table 4, line 296).

- §2.3 line 112 (Rule Verification Layer): "deploys a rule checker to ensure that the data strictly adheres to the predefined syntactic and structural requirements of the API, covering four key aspects: API definition clarity, function calling executability, dialog correctness, and data sample consistency, guided by a meticulously curated set of rules, as listed in Appendix B."
- §2.3 line 114 (example, explicitly marked "For instance"): to verify executability — (1) confirm API name matches one from the tool list; (2) verify all required parameters accurately provided; (3) use regular expressions to ensure parameter formats and patterns adhere to API documentation. "These procedures allow us to validate the correctness and executability of function calls without the need for actual execution."
- Appendix B / Table 4 (line 296) — verbatim rule list, four aspects:
  - **API Definition Clarity**: Check if the API definition complies with JSON Schema specifications. Check if the API definition contains all necessary fields.
  - **Function Calling Executability**: Check if the API name is in the tool list. Check if all required parameters are provided. Check if all the parameter formats and patterns match the API definition.
  - **Dialog Correctness**: Check if the dialog contain all necessary fields. Check if the assistant's response is too long. Check for invalid characters in the responses. Check for mixed-language responses. Check if the response is complete.
  - **Data Sample Consistency**: Check if the API names in the function call and the tool response are consistent. Check for format conflicts with the requirements defined in the system prompt. Check if the order of the dialogue roles is correct. Check if the tool response follows the function call.

The paper does NOT state: a char/token threshold for "too long"; the set of "invalid characters"; a mixed-language detection rule; the enumeration of "necessary fields"; the regex dialect for parameter patterns.

##### Plan entry

`plan.md §2 / Alg-5`, lines 311–376. Steps R1 (API Definition Clarity), R2 (Function Calling Executability), R3 (Dialog Correctness), R4 (Data Sample Consistency), R5 (emit); Inputs/Outputs declared; Method hyperparameters at lines 316–327; Inference procedure at lines 369–374; Appendix cross-check at line 376.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Four rule aspects (fixed, §2.3 line 112 + §B line 296) | Method hyperparameters line 317 lists the four verbatim; Steps R1–R4 one-per-aspect → `match` |
| API Definition Clarity: JSON-Schema compliance + all necessary fields (§B line 296) | Step R1 line 340 `Draft7Checker.check_schema(api.parameters)`; R1.2 verifies necessary fields, with the exact set `[UNRESOLVED]` — operation faithful, paper-silent slot flagged → `match` (R1.2 necessary-set slot: `acknowledged (advisory #18)`) |
| Function Calling Executability: name-in-tool-list, required-params-present, parameter pattern/format match via regex (§2.3 line 114 + §B line 296) | Step R2 lines 344–346: R2.1 name-in-tool-list, R2.2 required-params-present, R2.3 `re.fullmatch(pattern, str(value))` against schema `"pattern"` + type/enum/format enforcement incl. nested recursion — verbatim from §2.3 line 114 + §B line 296 → `match` |
| Dialog Correctness: necessary fields, not-too-long, no invalid chars, no mixed-language, complete (§B line 296) | Step R3 lines 348–353 enumerates all 5 sub-checks in the paper's order, each quoting Table 4 — paper-silent thresholds each carry `[UNRESOLVED — search target: paper §B line 296 ...]` → `match` (sub-thresholds: `acknowledged (advisory #19)` for length, `#20` invalid-chars, `#21` mixed-language, `#22` necessary-fields, `#23` completeness- heuristic) |
| Data Sample Consistency: call/response API-name match, no system-prompt format conflicts, role order, tool-response-follows-call (§B line 296) | Step R4 lines 355–359: R4.1 name match, R4.2 system-prompt conflicts, R4.3 role order `user → assistant → (tool → assistant)*`, R4.4 tool-response-follows-call — verbatim from §B line 296 → `match` |
| Validation without actual execution (§2.3 line 114) | Inference step 2 line 371 "pure rule logic, no LLM call — §2.3 line 114 explicitly: 'without the need for actual execution'" → `match` |
| Regex dialect for parameter patterns — not stated | Method hyperparameters line 327 flags `[UNRESOLVED — search target: … the API schema's "pattern" field is the regex source, but no dialect is named]`; §1 pins stdlib `re` as sufficient — paper silence → `acknowledged (advisory #24)` |
| Pseudocode integrity — Appendix B gives a rule list (prose, not pseudocode); §2.3 marks its list as example ("For instance") | Plan reproduces Table 4 rules verbatim in Method hyperparameters (lines 318–322) AND operationalizes each as numbered check steps (R1–R4) with explicit per-rule control flow and a short-circuit-and-collect policy (line 372); Appendix cross-check line 376 explicitly notes §2.3 line 114 is an example subset and §B Table 4 is the fuller source → `match` |
| Inference / prediction procedure — stages: load rule set + candidate sample; no pre-check config (pure rule logic); apply R1–R4; emit pass/fail | Plan lines 369–374 enumerate exactly these stages, each citing §2.3 lines 112–114 + §B Table 4 line 296 → `match` |
| Method hyperparameters — every §2 symbol resolves | Lines 316–327: the 4 aspects and the full Table 4 rule set are paper-cited verbatim; every threshold the paper omits carries `[UNRESOLVED — search target: paper §B line 296 ...]` — no dangling symbol → `match` |
| Cross-refs resolve: `File / function` → §5; `Implemented in` ↔ §5 symmetry; `Paper citation`; main-body/appendix conflict note | `File / function` line 313 → `§5 / src/toolace/dlv/rule_verifier.py::RuleVerifier`; `Implemented in` line 314 lists `rule_verifier.py` + 4 `rules/*.py`; §5 (lines 561–594) shows each rules file with `Plan references: §2 / Alg-5` and `rule_verifier.py` as "Implemented-in owner" (line 594); `Paper citation` line 315 cites §2.3 + §B Table 4; Appendix cross-check line 376 raises the §2.3-example-vs-§B-fuller relationship as `[NOTE: §2.3 line 114 explicitly says ... ("For instance"); the full rule set is in §B Table 4 line 296]` — conflict resolved explicitly → `match` |

**Status**: OK

---

#### Paper anchor — Algorithm 6 — Model Verification Layer

##### Paper evidence

§2.3 (lines 116–124).

- Line 116 (decomposition rationale): "we decompose the model verification task into several sub-queries that mainly cover three key aspects."
- Lines 118–122 (the three aspects, verbatim bullet definitions):
  - **Hallucination Detection**: "Identifies whether the values of input parameters in function calls are fabricated—not mentioned in either the user query or the system prompt."
  - **Consistency Validation**: "Verifies that the responses can effectively complete the user's task and ensures the dialogue content adheres to the constraints and instructions in the user query and system prompt."
  - **Tool Response Check**: "Ensures that the simulated tool responses align with the API definition."
- Line 124: "Each aspect is evaluated by an individual expert agent, powered by an LLM. We also incorporate other verification prompts to eliminate repetitive responses and meaningless tokens in the data."

The paper does NOT state: which LLM powers the expert agents; the per-aspect prompt templates (Appendix F body has only benchmark examples); the aggregation rule combining the three verdicts; sampling temperature; the "other verification prompts" contents; a retry bound.

##### Plan entry

`plan.md §2 / Alg-6`, lines 380–431. Steps M1 (decompose), M2 (Hallucination), M3 (Consistency), M4 (Tool Response), M5 (auxiliary), M6 (aggregate); Inputs/Outputs declared; Method hyperparameters at lines 385–392; Inference procedure at lines 423–429; Appendix cross-check at line 431.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Decompose into several sub-queries covering three aspects (§2.3 line 116) | Step M1 line 405 builds 3 sub-queries one per aspect; Method hyperparameters line 392 states decomposition granularity = the three aspects → `match` |
| Hallucination Detection — fabricated input-parameter values (§2.3 line 118) | Step M2 line 407 task quoted verbatim ("Identify whether the values of input parameters in function calls are fabricated — not mentioned in either the user query or the system prompt"); per `(tool_call, param_value)` return → `match` |
| Consistency Validation — responses complete the task; adhere to constraints/instructions (§2.3 line 120) | Step M3 line 409 task quoted verbatim ("Verifies that the responses can effectively complete the user's task …") → `match` |
| Tool Response Check — simulated tool responses align with API definition (§2.3 line 122) | Step M4 line 411 task quoted verbatim ("Ensures that the simulated tool responses align with the API definition"); per `(api, tool_response)` return → `match` |
| Each aspect evaluated by an individual expert agent powered by an LLM (§2.3 line 124) | Inputs line 397 declares three expert LLM clients; §5 experts `{hallucination,consistency,tool_response}.py` each wrap an `LLMClient` (lines 603–622) → `match` |
| "Other verification prompts to eliminate repetitive responses and meaningless tokens" (§2.3 line 124) | Step M5 line 413 runs repetition / meaningless-token detectors; Method hyperparameters line 388 flags exact mechanism `[UNRESOLVED — search target: paper §2.3 line 124 + Appendix F; none given]` → `match` (mechanism slot: `acknowledged (advisory #25)`) |
| Expert LLM id — "powered by an LLM" (§2.3 line 124), no model named | Method hyperparameters line 387 `[UNRESOLVED — search target: paper §2.3 line 124 names no verifier model]` → `acknowledged (advisory #26)` |
| Per-aspect prompt templates — not in paper (Appendix F body has only benchmark prompts) | Method hyperparameters line 389 + Steps M2–M4 each mark `[UNRESOLVED — search target: paper §2.3 lines 118–122 + Appendix F line 390; only benchmark prompts are shown in Appendix F]`; Appendix cross-check line 431 raises the mismatch as `[NOTE: Appendix F does not contain verifier prompts despite its title]` → `acknowledged (advisory #27)` |
| Aggregation rule combining three verdicts — not stated | Method hyperparameters line 390 + Step M6 line 415 flag `[UNRESOLVED — search target: paper §2.3 line 116–124; no aggregation rule stated]`; plan adopts the natural conjunctive reading `pass = hallucination_ok ∧ consistency_ok ∧ tool_response_ok ∧ auxiliary_ok` but explicitly marks it `[UNRESOLVED] pending a source` — paper silence, default flagged not asserted as paper-grounded → `acknowledged (advisory #28)` |
| Sampling temperature — not stated | Method hyperparameters line 391 `[UNRESOLVED — search target: paper §2.3 + Appendix F]` → `acknowledged (advisory #29)` |
| Human-expert oversight (§2.3 line 110) | Inference step 5 line 428 notes "human oversight is out of scope for automation" — correctly excluded, not invented → `match` |
| Pseudocode integrity — paper is prose + bullet definitions; numbered steps required | Plan supplies numbered steps M1–M6 with explicit per-aspect expert calls, auxiliary branch, aggregation, and non-tool-use / empty-response / disagreement boundary conditions (lines 417–420); typed Inputs/Outputs with `AspectVerdict` shapes → `match` |
| Inference / prediction procedure — stages: load expert LLM clients + rule-passing sample; set temperatures; sub-query calls (M2–M4) + auxiliary (M5); aggregate (M6); post-process (emit surviving dataset) | Plan lines 423–429 enumerate exactly these 5 stages, each citing §2.3 lines 116–124 → `match` |
| Method hyperparameters — every §2 symbol resolves | Lines 385–392: the 3 aspects (paper-cited), per-aspect expert (id `[UNRESOLVED]`), auxiliary prompts (`[UNRESOLVED]`), per-aspect templates (`[UNRESOLVED]`), aggregation rule (`[UNRESOLVED]`), temperature (`[UNRESOLVED]`), decomposition granularity (paper-cited) — every slot resolves or carries `[UNRESOLVED — search target]` → `match` |
| Cross-refs resolve: `File / function` → §5; `Implemented in` ↔ §5 symmetry; `Paper citation`; Appendix F conflict note | `File / function` line 382 → `§5 / src/toolace/dlv/model_verifier.py::ModelVerifier`; `Implemented in` line 383 lists `model_verifier.py` + 3 `experts/*.py` + `dlv/prompts.py`; §5 (lines 596–629) shows each file with `Plan references: §2 / Alg-6` and `model_verifier.py` as "Implemented-in owner" (line 629); `Paper citation` line 384 cites §2.3 lines 116–124; Appendix cross-check line 431 raises the Appendix-F-title-vs-body mismatch as `[NOTE: …]` — all resolve → `match` |

**Status**: OK

---

#### §5 — Algorithm-implementing files

##### Paper evidence

The paper does not name implementation files directly; it names the six algorithms (re-enumerated above). The reference set for this aggregate is the union of each algorithm's `File / function` and `Implemented in` declarations recorded in plan §2. The §5 file list per algorithm:

- Alg-1: `src/toolace/tss/{synthesis,speciation,adaptation,evolution,api_context_tree,prompts}.py` (entry `synthesize_api_pool`)
- Alg-2: `src/toolace/sdg/{multi_agent,agents,prompts,api_sampler}.py` (entry `MultiAgentDialogGenerator`)
- Alg-3: `src/toolace/sdg/complexity.py` (entry `ComplexityEvaluator`)
- Alg-4: `src/toolace/sdg/complication.py` (entry `SelfGuidedComplication`)
- Alg-5: `src/toolace/dlv/rule_verifier.py` + `src/toolace/dlv/rules/{api_definition,executability,dialog_correctness,consistency}.py`
- Alg-6: `src/toolace/dlv/model_verifier.py` + `src/toolace/dlv/experts/{hallucination,consistency,tool_response}.py` + `src/toolace/dlv/prompts.py`

Shared infrastructure (declared by the plan as not realizing any single algorithm, by the symmetry rule): `src/toolace/llm_client.py`, `src/toolace/schemas.py`, `src/toolace/api_pool_io.py`, `src/toolace/pipeline.py`.

##### Plan entry

Plan §5 (lines 435–636), grouped into 4 phases: Phase 1 shared infra (lines 439–463); Phase 2 TSS / Alg-1 (lines 465–507); Phase 3 SDG / Alg-2/3/4 (lines 509–557); Phase 4 DLV / Alg-5/6 + driver (lines 559–636).

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Alg-1 entry resolves to a §5 file | §5 `src/toolace/tss/synthesis.py` (lines 502–507), `class ToolSelfEvolutionSynthesis`, entry `synthesize_api_pool(...)` matches Alg-1 `File / function` line 56 → `match` |
| Alg-2 entry resolves to a §5 file | §5 `src/toolace/sdg/multi_agent.py` (lines 535–540), `class MultiAgentDialogGenerator` matches Alg-2 `File / function` line 128 → `match` |
| Alg-3 entry resolves to a §5 file | §5 `src/toolace/sdg/complexity.py` (lines 542–550), `class ComplexityEvaluator` + `compute_complexity_loss` + `calibrate_complexity_range` match Alg-3 `File / function` line 198 → `match` |
| Alg-4 entry resolves to a §5 file | §5 `src/toolace/sdg/complication.py` (lines 552–557), `class SelfGuidedComplication` matches Alg-4 `File / function` line 262 → `match` |
| Alg-5 entry resolves to a §5 file | §5 `src/toolace/dlv/rule_verifier.py` (lines 589–594), `class RuleVerifier` matches Alg-5 `File / function` line 313 → `match` |
| Alg-6 entry resolves to a §5 file | §5 `src/toolace/dlv/model_verifier.py` (lines 624–629), `class ModelVerifier` matches Alg-6 `File / function` line 382 → `match` |
| Per-file integrity — required §5 fields (`Purpose`, `Public interface`, `Depends on`, `Consumed by`, `Plan references`) filled; `Plan references` includes a `§2 / Alg-X` pointer for algorithm-realizing files; `Depends on` entries appear earlier in §5 (DAG); `Public interface` consistent with `Consumed by` callers | Every §5 file subsection (lines 441–636) carries all 5 required fields; every algorithm-realizing file's `Plan references` names its `§2 / Alg-X`; shared-infra files (`llm_client.py`, `schemas.py`, `api_pool_io.py`, `pipeline.py`) explicitly state "no `Alg-X` is named here, by the symmetry rule" with rationale; DAG ordering holds (Phase 1 → 2 → 3 → 4; within each phase, dependencies listed earlier, e.g. `agents.py` depends on `llm_client.py` / `prompts.py` / `schemas.py` which all appear in Phase 1 or earlier in Phase 3); `Public interface` signatures (e.g. `LLMClient.generate`) match the callers named in `Consumed by` → `match` |
| Aggregate resolution — every §2 algorithm's `File / function` resolves to a §5 entry; every §2 algorithm named inside another algorithm's pseudocode exists in §2; every §5 file's `§2 / Alg-X` resolves to an existing §2 algorithm (symmetry with each algorithm's `Implemented in`) | All 6 algorithms' `File / function` resolve (verified above); cross-algorithm references in pseudocode (Alg-2 references Alg-1 output `api_pool`, Alg-3 references Alg-2 dialogs, Alg-4 consumes Alg-3 `guidance`, Alg-5/6 consume Alg-2 samples) all point to existing §2 algorithms; reverse symmetry: each §5 algorithm-realizing file's `Plan references: §2 / Alg-X` is matched by that Alg-X's `Implemented in` listing the file back (Alg-1↔tss/*, Alg-2↔sdg/{multi_agent,agents,prompts,api_sampler}, Alg-3↔complexity, Alg-4↔complication, Alg-5↔rule_verifier+rules/*, Alg-6↔model_verifier+experts/*+dlv/prompts) — symmetry holds for all 6 → `match` |
| Appendix F (paper line 390) — does NOT actually contain the generation/verifier agent prompts its title implies; §5 `prompts.py` files must not pretend to source them | §5 `src/toolace/tss/prompts.py` (line 475), `src/toolace/sdg/prompts.py` (line 519), `src/toolace/dlv/prompts.py` (line 597) each declare templates `[UNRESOLVED]` and expose slot-builders for later population — the plan does not fabricate prompt text → `match` |

**Status**: OK

---

### Blocker summary

No `mismatch`, `missing-in-plan`, or `unverifiable` verdicts were recorded in any Comparison table. Every paper-stated algorithm / method component (Alg-1 through Alg-6) is covered in plan §2 with paper-faithful detail: Eq. 1 is reproduced verbatim (not paraphrased), all Table 4 rules are copied verbatim, every paper-stated numeric target / operation / role is carried into the pseudocode with the paper's own wording, and every paper-silent slot the plan must fill is marked `[UNRESOLVED — search target: ...]` rather than invented or silently dropped. The §5 ↔ §2 symmetry rule holds for all 6 algorithms, and the Appendix F title-vs-body mismatch (paper §F line 390 is labelled "Prompting Templates" but contains only benchmark examples) is explicitly flagged in the relevant `[NOTE: ...]` lines rather than papered over.

All 29 advisory slots are genuine paper silences (model ids, sampling temperatures, prompt templates, count/threshold values, retry bounds, aggregation rule, anti-oscillation rule, buffer/sampling policies, n_y=0 / -inf clamp behavior) — each carries a concrete search target. None is a value the paper actually states that the plan omits or mis-states.

**Blockers**: 0 · **Advisories**: 29

---

VERDICT: PASS — plan covers every paper-stated algorithm / method component with paper-faithful detail
