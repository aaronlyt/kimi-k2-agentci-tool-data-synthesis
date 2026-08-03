# Plan-verify audit — ToolACE — iteration 1

Fresh, full re-audit of the rewritten `plan.md` against `paper.md` + `addendum.md` (METHOD scope only; §3 / ablations / §C.1 / Table 5 / §C.2 are out of scope per the task directive). Addendum-authorized values (`deepseek-v4-flash`, local `Qwen3-0.6B`, `[INFERRED …]` prompts / thresholds) are authoritative ground truth for paper-silent slots and are flagged as blockers ONLY if they contradict the paper, drop/weaken an algorithm/formula/rule, or are internally inconsistent (broken §2↔§5 ref, fabricated `[INFERRED]` citation, Eq.1 error).

## Plan-verify audit — algorithm & method-component fidelity

**Expected algorithm count** (re-enumerated from `paper.md` main body §2 + Appendix B + `addendum.md`): 6 — Alg-1 TSS (§2.1), Alg-2 Multi-Agent Dialog Generation (§2.2.1), Alg-3 Data Complexity Evaluation / Eq. 1 (§2.2.2), Alg-4 Self-Guided Complication (§2.2.3), Alg-5 Rule Verification Layer (§2.3 + Appendix B Table 4), Alg-6 Model Verification Layer (§2.3, three expert sub-queries + auxiliary).
**§2 algorithm count in plan**: 6.

**Walk list (7 items)**: Alg-1 · Alg-2 · Alg-3 · Alg-4 · Alg-5 · Alg-6 · §5 — Algorithm-implementing files.

---

### Walkthrough

#### Paper anchor — Algorithm 1 — Tool Self-Evolution Synthesis (TSS): Speciation → Adaptation → Evolution

##### Paper evidence

§2.1 (paper.md lines 48–60). Three named steps:

- **Speciation** (lines 52–54): "we propose to create a hierarchical API context tree to guide the synthesis process with possible API domains and functionalities." Source = "API-related raw documents from the pretraining data (e.g., technical manuals, API documentation, product specifications, user guides, and tutorials)" (line 54). Agent: "we prompt an agent powered by a frontier LLM to extract an API domain along with all possible API functionalities or use cases from each document" (line 54). "Children nodes of the context tree are recursively generated at each step, with each node denoting a possible API functionality (e.g., get the weather forecast, get the stock price, send an email)" (line 54).
- **Adaptation** (line 56): "we specify the domain and diversity level of each API. We sample a subtree and obtain unique functionalities from the API context tree for each individual API, so that different APIs possess distinct functionalities." Diversity-level examples: "some APIs may cover more nodes … more domain-specific and detailed capabilities. Whereas some APIs may only include a single node from the context tree, focusing on an easy, straightforward purpose" (line 56).
- **Evolution** (line 58): "An LLM is instructed to synthesize new APIs according to a sampled subtree of the API context tree and an API example. The generated definitions of new APIs are required to be clear and thorough. We then apply a set of diversity indicators, e.g., adding new functionalities or parameters, including additional constraints, mutating parameter type, and updating returned results, to diversify the generated APIs. We maintain an API example buffer containing various API examples. Iteratively, we sample an example from the buffer, adapt it to the current subtree of functionalities, and generate the next generation of the APIs."
- Line 60 (capability): "nested types including lists of lists or lists of dictionaries."
- Pool size 26,507 APIs / 390 domains — Abstract line 9, Table 1 line 21.

Paper-silent slots the plan must fill: sampling temperature, buffer size / sampling policy, diversity-indicator selector, subtree-sampling distribution, retry bound. → `addendum.md` D3 authorizes `[INFERRED — basis, §X line Y]` annotations for these.

Addendum D1 (lines 15–37): the speciation/evolution agent uses the OpenAI-compatible client, default `deepseek-v4-flash` (line 26). Addendum D2 (lines 64–88): speciation & evolution prompts reconstructed `[INFERRED from §2.1, line 54/58 — "<quote>"]`.

##### Plan entry

`plan.md §2 / Alg-1`, lines 58–129 (pseudocode + hyperparameters + inference + appendix cross-check); §5 files at lines 486–529 (`api_context_tree.py`, `prompts.py`, `speciation.py`, `adaptation.py`, `evolution.py`, `synthesis.py`).

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Speciation step creates hierarchical context tree from pretraining raw docs via a frontier-LLM agent (line 52–54); documents enumerated (line 54) | Plan Step S1 (lines 92–97) enumerates the exact document types verbatim ("technical manuals, API docs, product specs, user guides, tutorials", line 79) and reproduces "create a hierarchical API context tree" with recursive child generation until no new functionality (lines 96, 116) → matches paper line 52–54 verbatim | `match` |
| Adaptation samples subtree + unique functionalities, diversity level by node count (line 56) | Plan Step S2 (lines 99–103): `sample_subtree` (uniform-over-nodes root, `[INFERRED, §2.1 line 56]`), `unique_functionalities`, diversity-level = node-count distinction ("single node → easy" vs "more nodes → detailed", line 103 quoting line 56) → plan reproduces both paper clauses; sampling distribution is a faithful paper-silent inference per D3 | plan value matches paper clauses verbatim; inferred distribution anchored on real §2.1 line 56 quote → `match` |
| Evolution: LLM synthesizes from subtree+example, "clear and thorough", diversity indicators {add functionality, add parameter, add constraint, mutate type, update returned result}, API example buffer with iterative sampling (line 58) | Plan Step S3 (lines 105–113): `build_evolution_prompt` with verbatim `[INFERRED from §2.1, line 58 — "<exact quote>"]`, diversity-indicator set listed verbatim {add new functionality, add new parameter, add additional constraint, mutate parameter type, update returned result} (line 110), buffer `API_BUFFER_SIZE=512` FIFO with uniform sampling (`[INFERRED, §2.1 line 58]`, line 72) → all paper elements present; inferred defaults anchored on real line-58 quote | plan reproduces every paper element of line 58; inferred buffer policy is paper-silent per D3 with faithful basis → `match` |
| Nested types "lists of lists or lists of dictionaries" (line 60) | Plan §2.1 line 60 cited (lines 66, 85, 118); pseudocode Step S3.2 requires schema permit nested `array` items that are themselves `array`/`object` (line 107); boundary condition repeats (line 118) → verbatim | `match` |
| Pool size 26,507 / 390 domains (Abstract line 9, Table 1 line 21) | Plan sets `target_api_count = 26507` (lines 64, 81, 123, 525) and `#Domain coverage = 390` (line 65) → verbatim | `match` |
| Pseudocode integrity — numbered steps, explicit control flow, boundary conditions | Plan has Steps S0–S3 with sub-numbering, explicit `while len(api_pool) < target_api_count` loop, retry loop `for attempt in 1..EVOLUTION_MAX_RETRIES`, boundary conditions section (lines 115–119) covering recursive-speciation termination, retry exhaustion, nested types, distinctness → integrity holds | `match` |
| Inference procedure — TSS "inference" is the synthesis run; stages: load raw_docs + seed buffer, configure, speciation run, adaptation+evolution loop, post-process (validate + persist) | Plan inference (lines 121–127) lists exactly: artifact/state load, pre-run config, speciation run, adaptation+evolution loop, post-processing with `jsonschema` validation + persistence; each cites the §2.1 line range → covers every stage the algorithm needs | `match` |
| Method hyperparameters — every §2 symbol resolves | `TSS_TEMPERATURE=0.8`, `API_BUFFER_SIZE=512`, `EVOLUTION_MAX_RETRIES=4`, `target_api_count=26507` all resolve with `[INFERRED — §2.1 line 54/58]` annotations (lines 69, 72, 75, 64) → no unresolved symbol | `match` |
| Cross-refs: `File / function` → §5; `Implemented in` symmetry; paper citation present; appendix conflict resolution | `File / function` → `§5 / src/toolace/tss/synthesis.py::ToolSelfEvolutionSynthesis` (line 60); `Implemented in` lists all 6 TSS files (line 61); each of those §5 files' `Plan references` names `§2 / Alg-1` (lines 491, 501, 508, 515, 522, 529); Appendix A / Figure 9 cross-check resolves no conflict (line 129) → symmetry holds, citations present | `match` |

**Status**: OK

---

#### Paper anchor — Algorithm 2 — Multi-Agent Dialog Generation (user / assistant / tool)

##### Paper evidence

§2.2.1 (paper.md lines 68–74).

- Three agents "each simulated by an LLM": user, assistant, tool (line 72).
- Four dialog types: "single function calls, parallel function calls, dependent function calls, and non-tool-use dialogs" (line 70).
- Assistant action space (line 72): "calling the APIs, requesting further information, summarizing the tool feedback, and providing non-tool-use answers."
- Consistency vote (line 72): "each assistant action is generated multiple times, and only responses with consistent decisions across multiple instances are adopted."
- Structured thinking (line 72): "A specialized and structured thinking process specifically designed for function calls is also applied to enhance the assistant's tool-calling decisions."
- Tool agent (line 72): "acts as the API executor, processing tool descriptions and input parameters provided by the assistant, and outputs the potential execution results."
- API sampling (line 72): "One or more API candidates are sampled from our curated API pool and presented to the agents."
- Loop (line 74): "the user agent initiates a request related to the given sampled APIs. The assistant agent reviews the request and decides whether to call an API or ask for additional information. If tool calls are required, the tool agent will provide simulated results, and the assistant agent will summarize the results and present the user. The generation process continues with the user agent querying again or responding to the assistant's question until the target turn length is reached."

Paper-silent: consistency-vote count & threshold, `target_turn_length` value, k (API candidates per dialog), agent sampling temperature. → D3-authorizable.

Addendum D1: three agents use OpenAI-compatible client (`deepseek-v4-flash`, line 26). D2: user/assistant/tool prompts reconstructed `[INFERRED from §2.2.1, line 72/74 — "<quote>"]`.

##### Plan entry

`plan.md §2 / Alg-2`, lines 133–200; §5 files lines 533–566 (`api_sampler.py`, `prompts.py`, `agents.py`, `multi_agent.py`).

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Three agents user/assistant/tool each an LLM (line 72) | Plan (lines 139–142, 155): three agents, each `deepseek-v4-flash` via the shared OpenAI-compatible client (addendum D1 line 26 cited) → verbatim | `match` |
| Four dialog types (line 70) | Plan (line 139, 153): `{single, parallel, dependent, non_tool_use}` verbatim | `match` |
| Assistant action space = 4 actions (line 72) | Plan (line 141): `{call the APIs, request further information, summarize the tool feedback, provide non-tool-use answer}` verbatim; Step A2.3 decodes each (lines 171–175) | `match` |
| Consistency vote across multiple instances (line 72) | Plan (line 144, Step A2.2 lines 170): `N_CONSISTENCY_VOTES=3` with majority (`≥ ceil(n/2)`) agreement, `[INFERRED — §2.2.1 line 72]` — minimal odd-count faithful realization of "multiple instances … consistent decisions"; bounded retries `SDG_VOTE_MAX_RETRIES=2` then discard → paper-silent count/threshold faithfully inferred per D3 | plan realizes "multiple instances + consistent decisions" with a faithful minimal odd-count; paper gives no number so D3 inference is authoritative → `match` |
| Structured thinking for function calls (line 72) | Plan (line 145, Step A2.1 line 169): 3-step scaffold `intent`/`tool_plan`/`action` with `[INFERRED from §2.2.1, line 72 — "<exact quote of structured-thinking sentence>"]` → paper states existence + purpose; structure is faithful inference per D2 | `match` |
| Tool agent = API executor producing results (line 72) | Plan Step A2.4.1 (line 177): `build_tool_exec_prompt` with `[INFERRED from §2.2.1, line 72 — "<exact quote of tool-agent sentence>"]` → verbatim-quote anchor | `match` |
| One or more API candidates sampled (line 72); loop until target turn length (line 74) | Plan Step A0 (line 164) `k ∈ [1,5]` uniform (`[INFERRED, §2.2.1 line 72]`); `TARGET_TURN_LENGTH=8` turns (line 146, `[INFERRED — §2.2.1 line 74]`) — both paper-silent, faithfully inferred per D3 | `match` |
| Loop body: user initiates → assistant decides → tool executes → summarize → user continues (line 74) | Plan Steps A1/A2/A3 (lines 166–183) reproduce the full role-play sequence verbatim, with `build_user_init_prompt` / `build_assistant_prompt` / `build_tool_exec_prompt` / `build_user_continue_prompt` each annotated `[INFERRED from §2.2.1, line 74/72 — "<quote>"]` → every loop role + transition present | `match` |
| Pseudocode integrity — explicit control flow, boundary conditions | Plan has Steps A0–A3 with sub-numbering; boundary conditions (lines 185–190): termination, consistency failure, non-tool-use, parallel-vs-dependent, empty-API edge cases → integrity holds | `match` |
| Inference procedure — load api_pool, configure (dialog_type, client, target_turn_length, n_votes), sample APIs, role-play loop, post-process | Plan inference (lines 192–198) lists all five stages, each citing §2.2.1 line range → covers every stage | `match` |
| Method hyperparameters — every §2 symbol resolves | `SDG_AGENT_TEMPERATURE=0.7`, `N_CONSISTENCY_VOTES=3`, `TARGET_TURN_LENGTH=8`, `k∈[1,5]`, `SDG_VOTE_MAX_RETRIES=2` all resolve with `[INFERRED — §2.2.1 line 72/74]` (lines 143–147, 187) → no unresolved symbol | `match` |
| Cross-refs: `File / function` → §5; symmetry; citation; appendix cross-check | `File / function` → `§5 / src/toolace/sdg/multi_agent.py::MultiAgentDialogGenerator` (line 135); `Implemented in` lists 4 SDG files (line 136); each §5 file's `Plan references` names `§2 / Alg-2` (lines 538, 549, 559, 566); Appendix D/F cross-check (line 200) → symmetry holds | `match` |

**Status**: OK

---

#### Paper anchor — Algorithm 3 — Data Complexity Evaluation (Eq. 1) — LOCAL via `transformers`

##### Paper evidence

§2.2.2 (paper.md lines 76–102).

- Evaluator (line 80): "we employ the LLM to be tuned, denoted as $\mathcal{M}$, as the evaluator."
- Eq. (1) (lines 82–84), VERBATIM:
  $$H_{\mathcal{M}}(x, y) = - \frac{1}{n_y} \sum_{i=1}^{n_y} \log p(t_i \mid x, t_1, \dots, t_{i-1})$$
- Definitions (line 86): "$x$ is the input query, and $y = [t_1, \dots, t_{n_y}]$ is the response with $n_y$ tokens … $p$ represents the probability of predicting the next token. A higher loss implies that the data sample $(x, y)$ has been found harder to learn for the model $\mathcal{M}$."
- Three complexity correlates (line 98 / Figure 2): (1) number of candidate APIs, (2) number of APIs utilized, (3) dissimilarity between user query and API descriptions.
- Calibration (line 100): "we create a small, prior data set that spans various levels of complexity. A data sample that is correctly generated by $\mathcal{M}$ indicates that the model has already mastered the corresponding tool usage case … The associated loss serves as a reference lower bound … if the loss of a data sample remains high after fine-tuning … this loss serves as a reference upper bound."
- Guidance emission (line 102): "Our evaluator provides the suitable complexity range, along with the loss of the given data sample, as the guidance information for the multi-agent generator."

**Addendum D1.1 (AUTHORITATIVE)**: `𝓜` is a LOCAL fine-tuned model loaded via `transformers` (`AutoModelForCausalLM` + `AutoTokenizer`), default `Qwen3-0.6B` (lines 39–60, default at line 47). Eq. (1) stays VERBATIM and is computed by a local forward pass over `x ++ y` → logits → `log_softmax` → per-token log-prob of the `y` span (lines 49–53). "Alg-3 does NOT switch to the API." Only Alg-1/2/6 use the OpenAI-compatible API.

Paper-silent: prior-dataset size/construction, quantile choice for bounds, log-prob floor, `n_y=0` handling. → D3-authorizable.

##### Plan entry

`plan.md §2 / Alg-3`, lines 204–267; §5 file `src/toolace/sdg/complexity.py` at lines 568–576.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Evaluator = LLM to be tuned `𝓜` (line 80) | Plan (line 210): `𝓜` = LOCAL fine-tuned LLM, default `Qwen3-0.6B`, "the paper's LLM to be tuned (§2.2.2 line 80)" + addendum D1.1 line 47 cited → verbatim | `match` |
| Eq. (1) VERBATIM (lines 82–84) | Plan (line 211): reproduces Eq. (1) VERBATIM in LaTeX `$H_{\mathcal{M}}(x, y) = - \frac{1}{n_y} \sum_{i=1}^{n_y} \log p(t_i \mid x, t_1, \dots, t_{i-1})$`; Step C4 (line 240) computes `- (1.0/n_y) * Σ logp_i` → exact symbol-for-symbol match, not paraphrased as prose | plan copies Eq. (1) verbatim in pseudocode header AND implements it symbol-for-symbol in Step C4 → `match` |
| `x`=input query, `y=[t_1,…,t_{n_y}]` response, `n_y` tokens, `p`=next-token prob (line 86) | Plan Inputs (lines 222–223): `x`=input query (str), `y=[t_1,…,t_{n_y}]`=response token sequence, `n_y=len(y)`, citing §2.2.2 line 86 → verbatim | `match` |
| Three complexity correlates (line 98) | Plan (line 217): lists all three verbatim with §2.2.2 line 98 / Figure 2 citation; used to *interpret* not compute → matches paper's framing | `match` |
| Lower bound = loss on samples `𝓜` already generates correctly; upper bound = loss on samples still hard after fine-tuning (line 100) | Plan (lines 212–213, Step C5 lines 242–247): `correct_split` = samples `𝓜` greedy-decodes correctly (line 244 quoting "model has already mastered"); `hard_split` = top fraction "remains high after fine-tuning" (line 245 quoting line 100); `lower_bound=quantile(correct_split, 0.25)`, `upper_bound=quantile(hard_split, 0.90)` with `[INFERRED — §2.2.2 line 100]` → faithful realization; quantile-vs-min/max is a paper-silent robustness inference per D3 | plan realizes both bound definitions verbatim from line 100; quantile choice is faithful D3 inference → `match` |
| Evaluator emits suitable range + loss as guidance (line 102) | Plan Step C6 (lines 249–252): emits `{loss, in_range, too_simple, too_complex, range=(lower, upper)}` to Alg-4/Alg-2, citing §2.2.2 line 102 → matches "suitable complexity range, along with the loss … guidance information" | `match` |
| **D1.1 split — Alg-3 uses LOCAL `transformers` evaluator, NOT the API** | Plan is explicit and consistent: §1 header (line 7), `transformers` §1 package (lines 24–34), Method hyperparameters (line 210 "does NOT route through the OpenAI-compatible API"), Inputs (line 221 "NOT the OpenAI-compatible client"), Step C2 (line 233 `𝓜(input_ids=…).logits`), inference procedure (line 260 "LOCAL model — not the OpenAI-compatible client, addendum D1.1 lines 41–60"), §5 `complexity.py` Depends on `transformers`+`torch` NOT `openai` (line 574) → D1.1 split is faithfully enforced everywhere | plan correctly routes Eq.1 through local `transformers` forward pass and explicitly excludes the API at every site → `match` |
| Pseudocode integrity — explicit tensor ops, shapes, control flow | Plan Steps C1–C6 with sub-numbering; Step C1 (line 231) documents the single-call tokenization + response-span slicing with shape `(1, L_x+n_y, V)`; Step C2 forward with `torch.no_grad()`; Step C3 per-token `log_softmax` + gather; Step C4 mean NLL; Step C5 calibration sub-procedure; Step C6 guidance emission → math integrity holds, Eq.1 not paraphrased | `match` |
| Inference procedure — load `𝓜`+tokenizer via `transformers` + calibrated range; `𝓜.eval()`; forward over `x++y`; compute Eq.1; emit guidance | Plan inference (lines 259–265) lists all five stages, each citing §2.2.2 line range + addendum D1.1 lines 41–60 → covers every stage, LOCAL-only | `match` |
| Method hyperparameters — every §2 symbol resolves | `N_CALIB=500`, `Q_LOWER=0.25`, `Q_UPPER=0.90`, `LOGPROB_FLOOR=-50.0`, `n_y=0` skip — all resolve with `[INFERRED — §2.2.2 lines 82–86/98–100]` (lines 214–216) → no unresolved symbol | `match` |
| Cross-refs: `File / function` → §5; symmetry; citation; appendix cross-check | `File / function` → `§5 / src/toolace/sdg/complexity.py::ComplexityEvaluator` (line 206); `Implemented in` (line 207); §5 `complexity.py` `Plan references` = `§1 / transformers; §2 / Alg-3 (Implemented-in owner)` (line 576) → symmetry holds; Appendix C.2/Table-5 cross-check (line 267) correctly marks training hyper-params OUT OF SCOPE | `match` |

**Status**: OK

---

#### Paper anchor — Algorithm 4 — Self-Guided Complication (dynamic user-agent instruction adjustment)

##### Paper evidence

§2.2.3 (paper.md line 106), the sole source:

"After obtaining the complexity of the current data from the evaluator, the user agent's instructions are dynamically adjusted. If the data sample is too simple for the LLM, the user agent is instructed to generate a more complex query–one that either requires additional APIs or diverges further from the API description to increase complexity. Conversely, if the data sample exceeds the LLM's capacity, the user agent is prompted to produce a simpler query. In this way, the data generation process is continually adapted to better match the model's performance level."

Inputs: `guidance` from Alg-3 (§2.2.2 line 102). Output: adjusted user-agent instruction fed back to Alg-2.

Paper-silent: anti-oscillation rule. → D3-authorizable.

Addendum D2 (lines 80–84): complication directive reconstructed `[INFERRED from §2.2.3, line 106 — "<paper quote>"]`.

##### Plan entry

`plan.md §2 / Alg-4`, lines 271–318; §5 file `src/toolace/sdg/complication.py` at lines 578–583.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| too simple → more complex query (more APIs OR diverges further from API description); too complex → simpler query (line 106) | Plan Method hyperparameters (lines 277–279) + Step G1 (lines 294–297) + Step G2 (lines 299–302): both branches reproduced with `[INFERRED from §2.2.3, line 106 — "<exact quote>"]` annotations; `more_complex` directive text quotes "requires additional APIs or diverges further from the API description"; `simpler` directive quotes "produce a simpler query" → verbatim | `match` |
| Decision source = `guidance` from evaluator (line 106 ↔ line 102) | Plan (line 280): "Decision source — the `guidance` dict from Alg-3 (`too_simple`/`too_complex` flags, §2.2.3 line 106 ↔ §2.2.2 line 102)" → cross-ref correct | `match` |
| Process continually adapted, feedback into generator (line 106) | Plan Step G3 (line 305): returns adjusted instruction to Alg-2 Step A1, quoting "continually adapted to better match the model's performance level" → verbatim | `match` |
| Pseudocode integrity | Plan Steps G1/G2/G3 with explicit `if/elif/else` on `guidance.too_simple/too_complex/in_range`; `hold` branch returns unchanged instruction → integrity holds | `match` |
| Inference procedure — load calibrated range + latest guidance; decide; rewrite; feedback | Plan inference (lines 311–316) lists all four stages; explicitly notes "no model forward pass is needed here (pure control logic driven by Alg-3's output)" and "the directive is plain text appended to the user-agent instruction; it does NOT itself call `gen_llm`" → correct: Alg-4 is control logic, not an LLM agent | `match` |
| Method hyperparameters — every §2 symbol resolves | `OSCILLATION_DAMPING=0.5` with `[INFERRED — §2.2.3 line 106]` (line 282) — paper-silent anti-oscillation guard faithfully inferred per D3 → no unresolved symbol | `match` |
| Cross-refs: `File / function` → §5; symmetry; citation; appendix cross-check | `File / function` → `§5 / src/toolace/sdg/complication.py::SelfGuidedComplication` (line 273); `Implemented in` (line 274); §5 `complication.py` `Plan references` = `§2 / Alg-4 (Implemented-in owner)` (line 583); no appendix expands §2.2.3 (line 318) → symmetry holds | `match` |

**Status**: OK

---

#### Paper anchor — Algorithm 5 — Rule Verification Layer (rule checker, Appendix B Table 4)

##### Paper evidence

§2.3 (paper.md lines 110–114) + Appendix B Table 4 (paper.md line 296).

- §2.3 line 112: rule checker covers "four key aspects: API definition clarity, function calling executability, dialog correctness, and data sample consistency, guided by a meticulously curated set of rules, as listed in Appendix B."
- §2.3 line 114 (example procedures for executability): "First, we confirm that the API name matches one from the given tool list. Next, we verify that all required parameters are accurately provided. Finally, we use regular expressions to ensure that the parameter formats and patterns adhere to those specified in the API documentation." — explicitly an EXAMPLE ("For instance", line 114).
- §2.3 line 114: "validate the correctness and executability of function calls without the need for actual execution."
- Appendix B Table 4 (line 296) — the AUTHORITATIVE rule set, four aspects × rules:
  - **API Definition Clarity**: "Check if the API definition complies with JSON Schema specifications. Check if the API definition contains all necessary fields."
  - **Function Calling Executability**: "Check if the API name is in the tool list. Check if all required parameters are provided. Check if all the parameter formats and patterns match the API definition."
  - **Dialog Correctness**: "Check if the dialog contain all necessary fields. Check if the assistant's response is too long. Check for invalid characters in the responses. Check for mixed-language responses. Check if the response is complete."
  - **Data Sample Consistency**: "Check if the API names in the function call and the tool response are consistent. Check for format conflicts with the requirements defined in the system prompt. Check if the order of the dialogue roles is correct. Check if the tool response follows the function call."

Paper-silent: "necessary fields" enumeration, length threshold, invalid-char set, mixed-language rule, completeness rule. → D3-authorizable.

##### Plan entry

`plan.md §2 / Alg-5`, lines 322–388; §5 files lines 587–620 (`rules/api_definition.py`, `rules/executability.py`, `rules/dialog_correctness.py`, `rules/consistency.py`, `rule_verifier.py`).

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Four aspects (line 112 + Table 4 line 296) | Plan (line 328): `{API Definition Clarity, Function Calling Executability, Dialog Correctness, Data Sample Consistency}` verbatim | `match` |
| API Definition Clarity rules (Table 4 line 296) | Plan (line 330): "(i) API definition complies with JSON Schema specifications; (ii) API definition contains all necessary fields" — verbatim; Step R1 (lines 351–353) implements `Draft7Checker.check_schema` + necessary-fields subset check → verbatim | `match` |
| Function Calling Executability rules (Table 4 line 296 + §2.3 line 114) | Plan (line 331): "(i) API name is in the tool list; (ii) all required parameters are provided; (iii) all parameter formats and patterns match the API definition (via regular expressions)" — verbatim; Step R2 (lines 355–358) implements all three with `re.fullmatch` on the schema `pattern` → verbatim | `match` |
| Dialog Correctness rules (Table 4 line 296) — 5 rules | Plan (line 332): all 5 verbatim — (i) necessary fields, (ii) not too long, (iii) no invalid chars, (iv) no mixed-language, (v) complete; Step R3 (lines 360–365) implements each → verbatim | `match` |
| Data Sample Consistency rules (Table 4 line 296) — 4 rules | Plan (line 333): all 4 verbatim — (i) call/response API-name consistent, (ii) no system-prompt format conflicts, (iii) role order correct, (iv) tool response follows function call; Step R4 (lines 367–371) implements each → verbatim | `match` |
| "without the need for actual execution" (§2.3 line 114) — pure rule logic, no LLM call | Plan inference (line 383): "none (pure rule logic, no LLM call — §2.3 line 114 explicitly: 'without the need for actual execution')"; §5 `rule_verifier.py` Depends on only rule modules + schemas (line 618), no `llm_client.py` → faithfully enforced | `match` |
| Pseudocode integrity — each rule a numbered step, control flow, boundary conditions | Plan Steps R1–R5 with sub-numbering; boundary conditions (lines 375–379): non-tool-use skip, nested-type recursion, optional params, multiple parallel/dependent calls → integrity holds | `match` |
| Inference procedure — load rule set + candidate sample; rule application R1–R4; decision R5 | Plan inference (lines 381–386) lists all four stages, citing §2.3 lines 112–114 + §B Table 4 line 296 → covers every stage | `match` |
| Method hyperparameters — every §2 symbol resolves | `NECESSARY_API_FIELDS`, `NECESSARY_TURN_FIELDS`, `MAX_RESPONSE_LENGTH=2048`, `INVALID_CHAR_SET`, `MIXED_LANG_MIN_SHARE=0.10`, completeness rule all resolve with `[INFERRED — §B line 296]` (lines 334–338) → every paper-silent threshold faithfully inferred per D3, none unresolved | `match` |
| Cross-refs: `File / function` → §5; symmetry; citation; appendix conflict resolution | `File / function` → `§5 / src/toolace/dlv/rule_verifier.py::RuleVerifier` (line 324); `Implemented in` lists 5 DLV files (line 325); each §5 rule file's `Plan references` names `§2 / Alg-5` (lines 592, 599, 606, 613, 620); Appendix-B conflict resolved with explicit `[NOTE: §2.3 line 114 explicitly says the procedures it lists are an example; the full rule set is in §B Table 4 line 296]` (line 388) → symmetry holds, conflict flagged | `match` |

**Status**: OK

---

#### Paper anchor — Algorithm 6 — Model Verification Layer (three expert sub-queries + auxiliary)

##### Paper evidence

§2.3 (paper.md lines 116–124).

- Decomposition rationale (line 116): "we decompose the model verification task into several sub-queries that mainly cover three key aspects."
- Hallucination Detection (line 118): "Identifies whether the values of input parameters in function calls are fabricated—not mentioned in either the user query or the system prompt."
- Consistency Validation (line 120): "Verifies that the responses can effectively complete the user's task and ensures the dialogue content adheres to the constraints and instructions in the user query and system prompt."
- Tool Response Check (line 122): "Ensures that the simulated tool responses align with the API definition."
- Per-aspect expert agent (line 124): "Each aspect is evaluated by an individual expert agent, powered by an LLM."
- Auxiliary (line 124): "We also incorporate other verification prompts to eliminate repetitive responses and meaningless tokens in the data."
- DLV filters data (line 110): the layer catches errors "that cannot be detected by the rule checker" (i.e. runs after Alg-5).

Paper-silent: expert sampling temperature, aggregation rule, retry bound, auxiliary mechanism/thresholds. → D3-authorizable.

Addendum D1: Alg-6's three verifier experts use the OpenAI-compatible client (`deepseek-v4-flash`, line 18–22). D2: expert prompts reconstructed `[INFERRED from §2.3, line 118/120/122/124 — "<quote>"]`.

##### Plan entry

`plan.md §2 / Alg-6`, lines 392–450; §5 files lines 622–659 (`prompts.py`, `experts/hallucination.py`, `experts/consistency.py`, `experts/tool_response.py`, `model_verifier.py`).

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Decompose into several sub-queries over three aspects (line 116) | Plan Step M1 (line 421): "decompose the model verification task into several sub-queries (§2.3 line 116). Build four sub-queries, one per aspect + the auxiliary check" → verbatim | `match` |
| Hallucination Detection (line 118) | Plan Method hyperparameter (line 402) + Step M2 (line 423): `build_hallucination_prompt` with `[INFERRED from §2.3, line 118 — "<exact quote>"]`; role/task realizes "fabricated—not mentioned in user query or system prompt" → verbatim | `match` |
| Consistency Validation (line 120) | Plan (line 403) + Step M3 (line 425): `build_consistency_prompt` with `[INFERRED from §2.3, line 120 — "<exact quote>"]` → verbatim | `match` |
| Tool Response Check (line 122) | Plan (line 404) + Step M4 (line 427): `build_tool_response_prompt` with `[INFERRED from §2.3, line 122 — "<exact quote>"]` → verbatim | `match` |
| Per-aspect expert agent powered by an LLM (line 124) | Plan (line 399): all three experts use OpenAI-compatible client with `deepseek-v4-flash` (addendum D1 line 26 cited); each expert is a separate class in `experts/*.py` (§5 lines 633–652) → matches "individual expert agent, powered by an LLM" | plan correctly uses the API client for Alg-6 (the generation/verification side of the D1.1 split) → `match` |
| Auxiliary prompts for repetitive responses & meaningless tokens (line 124) | Plan (line 405) + Step M5 (lines 429–432): `build_auxiliary_prompt` with `[INFERRED from §2.3, line 124 — "<exact quote>"]`; two checks (repetition n-gram + meaningless-token run) with thresholds `REP_NGRAM=8`, `REP_MIN_REPEAT=4`, `MEANINGLESS_RUN=3` all `[INFERRED — §2.3 line 124]` → paper-silent mechanism faithfully inferred per D3 | `match` |
| Layer runs after rule checker, filters data (line 110, 116) | Plan Inputs (line 412): "a sample that already passed Alg-5 (rule verification) (§2.3 line 116: this layer catches errors 'that cannot be detected by the rule checker')"; Step M6 drops failing samples (line 434, citing §2.3 line 110) → ordering + filter behavior correct | `match` |
| Pseudocode integrity — numbered steps, control flow, boundary conditions | Plan Steps M1–M6 with sub-numbering; boundary conditions (lines 436–440): non-tool-use vacuity, empty tool response, ambiguous expert output, repetition threshold → integrity holds | `match` |
| Inference procedure — load client + post-rule sample; configure temperature; sub-query calls M2–M4 + M5; aggregate; post-process | Plan inference (lines 442–448) lists all five stages, citing §2.3 lines 116–124 → covers every stage | `match` |
| Method hyperparameters — every §2 symbol resolves | `VERIFIER_TEMPERATURE=0.2`, `VERIFIER_MAX_RETRIES=2`, `REP_NGRAM=8`, `REP_MIN_REPEAT=4`, `MEANINGLESS_RUN=3`, `VERIFIER_AGGREGATION="conjunctive"` all resolve with `[INFERRED — §2.3 lines 116–124]` (lines 400–407) → every paper-silent scalar faithfully inferred per D3, none unresolved | `match` |
| Cross-refs: `File / function` → §5; symmetry; citation; appendix cross-check | `File / function` → `§5 / src/toolace/dlv/model_verifier.py::ModelVerifier` (line 394); `Implemented in` lists 5 DLV files (line 395); each §5 expert/prompts file's `Plan references` names `§2 / Alg-6` (lines 631, 638, 645, 652, 659); Appendix-F absence noted (line 450) → symmetry holds | `match` |

**Status**: OK

---

#### §5 — Algorithm-implementing files

##### Paper evidence

The paper does not name files directly; what it names is the set of algorithms (Alg-1 … Alg-6) that need an implementing site. The reference set here is the union of `File / function` declarations recorded in each §2 algorithm entry. No additional paper material needed beyond the per-algorithm Paper evidence.

##### Plan entry

Every §5 file subsection grouped into Phases 1–4 (lines 458–666). Phase 1 shared infra (`llm_client.py`, `schemas.py`, `api_pool_io.py`); Phase 2 TSS (6 files); Phase 3 SDG (`api_sampler.py`, `prompts.py`, `agents.py`, `multi_agent.py`, `complexity.py`, `complication.py`); Phase 4 DLV + driver (rule files, expert files, `model_verifier.py`, `pipeline.py`).

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Alg-1 `File / function` → §5 TSS files | §5 has `api_context_tree.py`, `prompts.py`, `speciation.py`, `adaptation.py`, `evolution.py`, `synthesis.py` (lines 486–529) all present and naming `§2 / Alg-1` → resolves | `match` |
| Alg-2 `File / function` → §5 SDG files | §5 has `api_sampler.py`, `prompts.py`, `agents.py`, `multi_agent.py` (lines 533–566) all naming `§2 / Alg-2` → resolves | `match` |
| Alg-3 `File / function` → §5 `complexity.py` | §5 `complexity.py` (lines 568–576) present, Depends on `transformers`+`torch` NOT `openai` (line 574) — D1.1 LOCAL split enforced at the dependency level, naming `§2 / Alg-3 (Implemented-in owner)` → resolves | `match` |
| Alg-4 `File / function` → §5 `complication.py` | §5 `complication.py` (lines 578–583) present, naming `§2 / Alg-4 (Implemented-in owner)` → resolves | `match` |
| Alg-5 `File / function` → §5 DLV rule files | §5 has `rules/api_definition.py`, `rules/executability.py`, `rules/dialog_correctness.py`, `rules/consistency.py`, `rule_verifier.py` (lines 587–620) all naming `§2 / Alg-5`; `rule_verifier.py` is Implemented-in owner → resolves | `match` |
| Alg-6 `File / function` → §5 DLV expert files | §5 has `dlv/prompts.py`, `experts/hallucination.py`, `experts/consistency.py`, `experts/tool_response.py`, `model_verifier.py` (lines 622–659) all naming `§2 / Alg-6`; `model_verifier.py` is Implemented-in owner → resolves | `match` |
| Per-file integrity — `Purpose` / `Public interface` / `Depends on` / `Consumed by` / `Plan references` filled; `Plan references` includes `§2 / Alg-X`; DAG holds (Depends-on earlier in §5); `Public interface` consistent with `Consumed by` | Every §5 file carries all five fields; every algorithm-implementing file names its `§2 / Alg-X`; `Depends on` entries are upstream within the same or earlier phase (e.g. `multi_agent.py` depends on `agents.py`, both Phase 3; `experts/*` depend on `llm_client.py` from Phase 1); `Public interface` signatures (e.g. `LLMClient.generate`, `RuleVerifier.verify`, `ComplexityEvaluator.evaluate`) match the call sites in their `Consumed by` lists → integrity holds | `match` |
| Aggregate resolution — every §2 `File / function` resolves to a §5 entry; every §2 algorithm named inside another algorithm's pseudocode exists in §2; every §5 `§2 / Alg-X` pointer resolves to an existing §2 algorithm (symmetry) | All six §2 algorithms' `Implemented in` lists are reciprocated by `Plan references: §2 / Alg-X` in their §5 files; cross-algorithm references (Alg-2 consumes Alg-1 output, Alg-4 consumes Alg-3 guidance, Alg-6 runs after Alg-5) all resolve to existing §2 entries; shared-infra files (`llm_client.py`, `schemas.py`, `api_pool_io.py`, `pipeline.py`) explicitly carry no `Alg-X` pointer with a stated symmetry-rule rationale (lines 468, 475, 482, 666) → aggregate symmetry holds | `match` |

**Status**: OK

---

### Blocker summary

No non-`match` verdicts were recorded across the seven mini-sections.

| # | Plan location | Paper § + lines | Gap type | Description |
|---|---|---|---|---|
| — | — | — | — | No blockers. All six algorithms (Alg-1 … Alg-6) are present in §2 with paper-faithful pseudocode (Eq. 1 verbatim, Appendix-B rule set verbatim, all `[INFERRED]` annotations anchored on real paper quotes at the cited lines), correct inference procedures, fully resolved method hyperparameters, and reciprocal §2↔§5 cross-refs. The D1.1 split is enforced everywhere: Alg-3 routes Eq. 1 through the LOCAL `transformers` evaluator (`Qwen3-0.6B`) and explicitly excludes the OpenAI-compatible API; Alg-1/2/6 use the OpenAI-compatible client (`deepseek-v4-flash`). |

**Blockers**: 0 · **Advisories**: 0

---

VERDICT: PASS — plan covers every paper-stated algorithm / method component (Alg-1 TSS, Alg-2 Multi-Agent Dialog Generation, Alg-3 Eq.-1 Complexity Evaluation, Alg-4 Self-Guided Complication, Alg-5 Rule Verification Layer incl. Appendix-B rule set, Alg-6 Model Verification Layer) with paper-faithful detail; Eq. 1 verbatim and LOCAL per addendum D1.1; all `[INFERRED]` citations verified against the cited paper lines; §2↔§5 symmetry holds.
