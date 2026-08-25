# Plan — ToolACE

> Plan for the METHOD of ToolACE (arXiv 2409.00920). ToolACE is a **data-generation pipeline** for synthetic tool-calling / function-calling training data — NOT a model-architecture paper. The method lives in §2 (TSS, SDG, DLV) and Appendix B (rule set). Experiment-only material (§3, ablations, BFCL/API-Bank benchmarks of §C.1, training hyper-parameters of Table 5) is OUT OF SCOPE and does not appear here.
>
> **Two method components are in scope but not automatable, and are called out where they occur rather than silently dropped:** (a) the human expert oversight of the DLV outputs (§2.3 line 110, "these results are all overseen by human experts") — realized as a manual review pass over the persisted dataset, see `pipeline.py`; (b) the calibration fine-tune behind the complexity upper bound (§2.2.2 line 100, "remains high after fine-tuning") — implemented as an optional `finetune_fn` hook with an explicitly labelled `[APPROXIMATION]` fallback, see Alg-3 Step C5. Neither is the experiment-loop SFT of Table 5.
>
> Paper § + line citations below reference `papers/ToolACE/paper.md`. Paths in `File / function` and `Implemented in` are relative to the paper directory `papers/ToolACE/`.
>
> **Section numbering.** This plan has §1 (Packages), §2 (Algorithms), §5 (Implementation order). §3 (Models) and §4 (Datasets/metrics) are intentionally empty: ToolACE defines no model architecture of its own — the only models are the off-the-shelf generation client (addendum D1) and the off-the-shelf local evaluator `𝓜` (D1.1), both covered in §1/§2 — and its datasets are the pipeline's own OUTPUT rather than an input, while the benchmark datasets (BFCL, API-Bank, §C.1) are experiment-scope and excluded.
>
> **Engine backends (authoritative per `addendum.md` D1 / D1.1).** Every **generation / verification** LLM call — Alg-1 speciation/evolution, Alg-2 user/assistant/tool, Alg-4 complication, Alg-6 three verifier experts + auxiliary checks — goes through ONE OpenAI-compatible API client (`openai` SDK, default model `deepseek-v4-flash`). The Alg-3 **complexity-evaluator model `𝓜` is a SEPARATE LOCAL fine-tuned model** loaded via `transformers` (default `Qwen3-0.6B`) — Eq. (1) is computed by a local forward pass, NOT via the API. Per `addendum.md` D2, agent prompts are reconstructed faithfully from the paper's own prose (Appendix F contains no agent prompts — only benchmark examples); each reconstructed template is annotated `[INFERRED from §X, line Y — "<paper quote>"]`. Per D3, the remaining paper-silent scalars are either inferred from the paper's described behavior (annotated `[INFERRED — <basis>, §X line Y]`) or exposed as a named configurable constant with a documented default; bare `[UNRESOLVED]` is reserved for items the paper genuinely cannot answer even by inference.

---

## §1 — Packages

### `openai` — version pin: `openai>=1.0.0` (OpenAI-compatible chat-completions client)

- **Version pin** — `openai>=1.0.0` (any 1.x release exposing the `chat.completions` interface). `[INFERRED — the `openai` Python SDK is the canonical client for OpenAI-compatible endpoints and the only one supporting `n`, `logprobs`, and `temperature` uniformly across providers; addendum D1 line 24 mandates `openai>=1.x`, §1 packages]`.
- **Usage in paper** — provides the single OpenAI-compatible API client used by **every generation / verification agent** in the pipeline: the Alg-1 speciation & evolution agents ("an agent powered by a frontier LLM", §2.1 line 54; "An LLM is instructed to synthesize new APIs", §2.1 line 58), the Alg-2 user / assistant / tool agents ("each simulated by an LLM", §2.2.1 line 72), the Alg-4 complication rewrite (which adjusts the Alg-2 user-agent instruction, §2.2.3 line 106), and the Alg-6 three verifier expert agents + auxiliary repetition / meaningless-token prompts ("Each aspect is evaluated by an individual expert agent, powered by an LLM", §2.3 line 124). Default model id **`deepseek-v4-flash`** per addendum D1 line 26.
- **API usage summary** —
  - `OpenAI(base_url=<configurable>, api_key=<configurable>)` → client; `base_url` / `api_key` configurable so any OpenAI-compatible endpoint can serve `deepseek-v4-flash`.
  - `client.chat.completions.create(model="deepseek-v4-flash", messages=[{"role":"user","content":prompt}], temperature=…, max_tokens=…, n=…, logprobs=<bool>, top_logprobs=<int>)` → `ChatCompletion`. **API-shape note:** on the *chat*-completions endpoint `logprobs` is a **boolean** and the count of alternatives is `top_logprobs: int` (0–20); the `logprobs: int` form belongs to the legacy `completions` endpoint. The Phase-1 `src/toolace/llm_client.py::LLMClient.generate(prompt, *, temperature, max_tokens, n, logprobs=False, top_logprobs=None)` wraps the chat form.
  - **`n>1` fallback (REQUIRED).** `n>1` is used by Alg-2's consistency vote (§2.2.1 line 72). Many OpenAI-*compatible* endpoints — DeepSeek-compatible ones included — reject or silently ignore server-side `n`. `LLMClient.generate` therefore attempts `n=k` once and, on rejection or on receiving fewer than `k` choices, falls back to `k` sequential single-sample calls at the same temperature. Controlled by `LLM_SUPPORTS_N: bool | None = None` (None = probe once, then cache). `[INFERRED — engineering guard on the addendum-D1 client contract; the paper's method only requires k independent samples, not a specific transport, §2.2.1 line 72]`.
  - The wrapper returns `list[GenerationResult]` (one per `n`); each `GenerationResult` carries `text` and (optionally) sampled-token log-probs. The wrapper does NOT compute Eq. (1) — Eq. (1) lives in the LOCAL `transformers` evaluator (Alg-3, see D1.1). Log-probs from this client are NOT used by any algorithm step in the current plan (Alg-6 experts return parsed JSON verdicts, not confidence scores); `logprobs` / `top_logprobs` are exposed only as an optional diagnostic surface.
- **Paper / addendum citation** — §2.1 line 54 (frontier-LLM agent); §2.1 line 58 (LLM-instructed synthesis); §2.2.1 line 72 (three agents each an LLM); §2.3 line 124 (expert agents powered by an LLM); **addendum D1 lines 15–37** (mandates the OpenAI-compatible client, default `deepseek-v4-flash`, and the `LLMClient.generate(prompt, *, temperature, max_tokens, n, logprobs=None)` interface).
- **Source** — `openai` Python SDK reference (chat-completions endpoint, `n` and `logprobs` request fields); API details to be confirmed via `context7` (`/openai/openai-python`) at implementation time.

### `transformers` (+ `torch`) — version pin: `transformers>=4.40` / `torch>=2.1` (LOCAL evaluator model `𝓜`)

- **Version pin** — `transformers>=4.40` / `torch>=2.1`; pin at build time against the chosen evaluator checkpoint. `[INFERRED — `transformers` Auto* loaders and `log_softmax` are the standard way to obtain exact per-token log-probs of an arbitrary fixed continuation; addendum D1.1 lines 39–60 mandates `AutoModelForCausalLM` + `AutoTokenizer`, §1 packages]`.
- **Usage in paper** — loads the LOCAL evaluator model `𝓜` ("the LLM to be tuned", §2.2.2 line 80) used by Alg-3 to compute Eq. (1) `H_𝓜(x,y) = -(1/n_y) Σ log p(t_i | x, t_<i)` (§2.2.2 lines 82–84). The same local `𝓜` is used for the complexity-range calibration (§2.2.2 line 100). **`𝓜` does NOT route through the OpenAI-compatible API** — Eq. (1) requires exact per-token log-probs of the response span under the model, which is obtained reliably only from a local forward pass (addendum D1.1 lines 41–60). Default evaluator `𝓜 = Qwen3-0.6B` (e.g. `Qwen/Qwen3-0.6B`).
- **API usage summary** —
  - `AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=torch.float16)` → causal-LM module. (`torch_dtype=` is the older spelling of the same argument and still works at the `>=4.40` pin, but is deprecated in favour of `dtype=` in recent releases — confirm the accepted keyword against the pinned version at implementation time.)
  - `AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")` → tokenizer. The SAME tokenizer instance is injected into the Alg-5 rule checker for the token-length rule (`MAX_RESPONSE_LENGTH`, §B line 296) so that "too long" is measured in the evaluator's tokens rather than an ad-hoc unit; see `src/toolace/dlv/rules/dialog_correctness.py`.
  - `model(input_ids=…, attention_mask=…).logits` → token logits over the concatenated `x ++ y`; then `torch.log_softmax(logits, dim=-1)` gathers the per-token log-prob of the `y` span, realizing Eq. (1) `log p(t_i | x, t_1,…,t_{i-1})` (§2.2.2 lines 82–84).
  - `torch.nn.functional.log_softmax` is used (not `log` of `softmax`) for numerical stability.
  - `torch.quantile(tensor, q)` supplies the calibration quantiles of Alg-3 Step C5 (no additional statistics dependency is needed).
- **Paper / addendum citation** — §2.2.2 lines 80–86 (evaluator `𝓜`, Eq. 1); §2.2.2 line 100 (calibration uses the same `𝓜`); **addendum D1.1 lines 39–60** (mandates local `transformers` forward pass, default `Qwen3-0.6B`, Eq. 1 VERBATIM, do NOT use the API).
- **Source** — HuggingFace `transformers` docs (causal-LM forward, `AutoModelForCausalLM`, `AutoTokenizer`); to be confirmed via `context7` (`/huggingface/transformers`) at implementation time. (`vllm` is dropped from §1 per addendum D1 line 36 — it is not needed to serve the local evaluator, which Alg-3 loads directly via `transformers`.)

### `jsonschema` — version pin: `jsonschema>=4.0` (rule-checker JSON-Schema validation)

- **Version pin** — `jsonschema>=4.0`. `[INFERRED — `jsonschema` is the canonical Python library for validating against JSON-Schema dialects (Draft 7+); the paper's rule "Check if the API definition complies with JSON Schema specifications" (§B line 296) requires exactly this, §1 packages]`.
- **Usage in paper** — used by the Alg-5 rule verification layer to validate that synthesized API definitions and parameter values comply with the JSON Schema specified by each API (§2.3 lines 112–114; Appendix B, "API Definition Clarity" + "Function Calling Executability", §B line 296). Also used by Alg-1 Step S3.5 to validate each generated `ApiDef` before appending to the pool.
- **API usage summary** —
  - `jsonschema.Draft7Validator.check_schema(api_schema)` → validates a schema document; raises `SchemaError` when the document is not a legal Draft-7 schema. (**Name note:** the validator class is `Draft7Validator` — exported as `jsonschema.Draft7Validator` / `jsonschema.validators.Draft7Validator`. There is no `Draft7Checker`.)
  - `jsonschema.validate(instance=params, schema=api_schema)` → raises `ValidationError` on a non-conforming parameter object; used for "parameter formats and patterns match the API definition" (§B line 296).
- **Paper / addendum citation** — §2.3 lines 112–114; Appendix B line 296.
- **Source** — `jsonschema` library docs (`python-jsonschema/jsonschema`).

### `regex` / stdlib `re` — version pin: stdlib `re` (sufficient); `regex` optional

- **Version pin** — stdlib `re` is sufficient; `regex==2024.x` only if extended patterns are needed. `[INFERRED — the API schema's `"pattern"` field is a regex string; stdlib `re` covers the JSON-Schema Draft-7 regex subset, §1 packages]`.
- **Usage in paper** — the rule verification layer "use[s] regular expressions to ensure that the parameter formats and patterns adhere to those specified in the API documentation" (§2.3 line 114; §B "Function Calling Executability" line 296).
- **API usage summary** — `re.fullmatch(pattern, value)` against each parameter's documented `"pattern"` regex; returns `None` on mismatch → reject sample.
- **Paper / addendum citation** — §2.3 line 114; §B line 296.
- **Source** — Python stdlib `re` docs.

---

## §2 — Algorithms

### §2 / Alg-1 — Tool Self-Evolution Synthesis (TSS): Speciation → Adaptation → Evolution

- **File / function** — → `§5 / src/toolace/tss/synthesis.py::ToolSelfEvolutionSynthesis` (entry: `synthesize_api_pool(...)`); supporting sub-modules `speciation.py`, `adaptation.py`, `evolution.py`, `api_context_tree.py`, `prompts.py`.
- **Implemented in** — `src/toolace/tss/synthesis.py`; `src/toolace/tss/speciation.py`; `src/toolace/tss/adaptation.py`; `src/toolace/tss/evolution.py`; `src/toolace/tss/api_context_tree.py`; `src/toolace/tss/prompts.py`.
- **Paper citation** — §2.1 lines 48–60 (pool = real + synthesized APIs, line 50; Speciation 52–54; Adaptation 56; Evolution 58); §2.1 line 60 (nested types: "lists of lists or lists of dictionaries"); §1 line 27 (speciation-adaptation-evolution); Appendix A / Figure 9 (example subtree, lines 285–288).
- **Method hyperparameters** —
  - `#API pool size = 26,507` — §Abstract line 9; Table 1 line 21. **This is the size of the FULL pool, which the paper states contains BOTH real and synthesized APIs** ("ToolACE has established a comprehensive API pool … incorporating both real and synthesized APIs. Beyond collecting real API data, we developed a Tool Self-Evolution Synthesis (TSS) module", §2.1 line 50). TSS therefore synthesizes `target_api_count - len(real_apis)` definitions, not all 26,507 — see Step S0' below.
  - Real / synthesized split of the 26,507 — `[UNRESOLVED — search target: the paper states the pool mixes real and synthesized APIs (§2.1 line 50) but never gives the split, nor the source of the real APIs. Implementation exposes `real_apis: list[ApiDef]` as a caller-supplied input (default `[]`, in which case TSS synthesizes the full target and the deviation is logged).]`
  - `#Domain coverage = 390` — Table 1 line 21.
  - Nested parameter types supported (lists of lists, lists of dictionaries) — §2.1 line 60.
  - Domain raw-document sources = {technical manuals, API documentation, product specifications, user guides, tutorials} — §2.1 line 54.
  - Concrete `raw_docs` corpus — `[UNRESOLVED — search target: §2.1 line 54 sources the documents from "the pretraining data for LLMs", which is not a released artifact; the paper names only the document *genres*, never a dataset. Speciation cannot run without a substitute. Implementation takes `raw_docs: list[str]` as a caller-supplied input and documents a public stand-in (any API-documentation corpus matching the five named genres) as the reproduction path; the substitution is a KNOWN DEVIATION from §2.1 line 54 and must be logged in the run manifest.]`
  - Seed `api_example_buffer` contents — seeded from `real_apis` when supplied (§2.1 line 50 + line 58: "an API example buffer containing various API examples"); otherwise `[UNRESOLVED — search target: the paper does not say what seeds the buffer before the first evolved API exists]`, and the implementation falls back to a small hand-written set of ApiDefs covering the nested-type cases of §2.1 line 60.
  - Speciation recursion depth cap = `MAX_TREE_DEPTH = 4` levels below the domain node, and `MAX_CHILDREN_PER_NODE = 16` — `[INFERRED — §2.1 line 54 says children are "recursively generated at each step" with no cap; an uncapped recursion that terminates only when the LLM stops proposing new functionalities does not terminate in practice against a chatty model. Figure 9 (Appendix A, line 288) shows a shallow entertainment subtree, consistent with a small depth. Configurable constants, §2.1 line 54]`.
  - Frontier LLM used as the speciation/evolution agent — **`deepseek-v4-flash`** via the OpenAI-compatible client (§2.1 line 54 names "a frontier LLM"; model id per **addendum D1 line 26**).
  - Speciation/evolution sampling temperature = `0.8` — `[INFERRED — the speciation/evolution task is open-ended generation where diversity is the explicit goal ("diversify the generated APIs", §2.1 line 58); a moderately high temperature is the standard setting for diverse open-ended synthesis. Configurable constant `TSS_TEMPERATURE` in `src/toolace/tss/synthesis.py`, §2.1 line 58]`.
  - Speciation agent prompt template — `[INFERRED from §2.1, line 54 — "we prompt an agent powered by a frontier LLM to extract an API domain along with all possible API functionalities or use cases from each document"]` (full reconstructed template in `src/toolace/tss/prompts.py::build_speciation_prompt`).
  - Evolution agent prompt template — `[INFERRED from §2.1, line 58 — "An LLM is instructed to synthesize new APIs according to a sampled subtree of the API context tree and an API example. The generated definitions of new APIs are required to be clear and thorough"]` (full reconstructed template in `src/toolace/tss/prompts.py::build_evolution_prompt`).
  - API example buffer maintenance policy — FIFO buffer of `API_BUFFER_SIZE = 512` examples, uniform sampling over the buffer; `[INFERRED — §2.1 line 58 says "we maintain an API example buffer containing various API examples. Iteratively, we sample an example from the buffer"; a bounded FIFO with uniform sampling realizes "various API examples" while bounding memory. Configurable constant `API_BUFFER_SIZE`, §2.1 line 58]`.
  - Diversity-indicator set (the operations applied to mutate APIs): {add new functionality, add new parameter, add new constraint, mutate parameter type, update returned result} — §2.1 line 58. Selector among indicators = uniform random choice of ≥1 indicator per evolved API — `[INFERRED — the paper lists the indicator set as the diversification mechanism ("e.g., adding new functionalities or parameters, including additional constraints, mutating parameter type, and updating returned results", §2.1 line 58) but not the selector; uniform random choice over the named set is the faithful default. Configurable in `evolution.py`, §2.1 line 58]`.
  - **Indicator APPLICATION is an LLM rewrite, not a programmatic edit.** The indicators are *selected* programmatically (uniform choice, above) and then *applied* by a second `gen_llm` pass over the candidate `ApiDef` (Step S3.3). `[INFERRED — §2.1 line 58 says "We then apply a set of diversity indicators … to diversify the generated APIs" without naming the actor, but three of the five indicators ("adding new functionalities", "including additional constraints", "updating returned results") are semantic operations that cannot be realized by mutating a JSON dict: a bolted-on parameter whose name/description/`returns` are not co-revised produces a definition that later fails Alg-6's Tool Response Check (§2.3 line 122). The whole §2.1 pipeline is agentic, so an LLM rewrite is the faithful reading. Configurable `INDICATOR_APPLICATION ∈ {"llm", "programmatic"}` (default `"llm"`) in `evolution.py`, §2.1 line 58]`.
  - Subtree-sampling distribution = uniform over tree nodes, then take the subtree rooted at the sampled node — `[INFERRED — §2.1 line 56 says "we sample a subtree and obtain unique functionalities from the API context tree for each individual API"; uniform root-node sampling is the faithful default that yields both single-node (small) and multi-node (large) subtrees, matching the paper's "easy, straightforward purpose" vs "more domain-specific and detailed capabilities" distinction (§2.1 line 56). Configurable in `adaptation.py`, §2.1 line 56]`.
  - Evolution retry bound = `EVOLUTION_MAX_RETRIES = 4` re-samples on JSON-Schema validation failure before discarding the candidate — `[INFERRED — §2.1 line 58 mandates "clear and thorough" definitions that must JSON-Schema-validate; a small bounded retry is the faithful default. Configurable constant `EVOLUTION_MAX_RETRIES`, §2.1 line 58]`.
- **Implementation-ready pseudocode (REQUIRED)** —

  Inputs:
  - `raw_docs: list[str]` — API-related raw documents from pretraining corpus (technical manuals, API docs, product specs, user guides, tutorials; §2.1 line 54). Corpus identity is `[UNRESOLVED]` — see Method hyperparameters.
  - `real_apis: list[ApiDef]` — collected real API definitions that form part of the pool alongside the synthesized ones (§2.1 line 50). Default `[]`.
  - `gen_llm: LLMClient` — the OpenAI-compatible generation client (default model `deepseek-v4-flash`, addendum D1 line 26) used as the speciation & evolution agent (§2.1 line 54).
  - `target_api_count: int = 26507` — total pool size, §Abstract line 9 / Table 1 line 21 (real + synthesized, §2.1 line 50).
  - `api_example_buffer: collections.deque[ApiDef]` — bounded FIFO of capacity `API_BUFFER_SIZE = 512`, seeded with `real_apis` (truncated to capacity) or, when empty, with `seed_examples` (§2.1 lines 50 + 58).

  Outputs:
  - `api_pool: list[ApiDef]` — the full API pool = `real_apis ++ synthesized`, each entry with `name: str`, `description: str`, `parameters: JSONSchema` (may include nested types: list-of-lists / list-of-dicts, §2.1 line 60), `required: list[str]`, `returns: JSONSchema`. Target cardinality 26,507 (§2.1 line 50).
  - `api_context_tree: ContextTree` — hierarchical tree of domain → functionality nodes (Figure 9 / Appendix A, §2.1 line 52).

  Numbered steps (Collection → Speciation → Adaptation → Evolution):

  **Step S0 (initialize)** — `api_context_tree = ContextTree(root="domains")`; `api_pool = []`; `api_example_buffer = deque(maxlen=API_BUFFER_SIZE)`.

  **Step S0' — Real-API collection (§2.1 line 50, "incorporating both real and synthesized APIs … Beyond collecting real API data"):**
  1. Validate every `api ∈ real_apis` with the Step S3.4 schema check; drop invalid entries.
  2. `api_pool.extend(real_apis)`; `api_example_buffer.extend(real_apis[-API_BUFFER_SIZE:])` — real APIs are the natural seed for the "API example buffer containing various API examples" (§2.1 line 58).
  3. `n_to_synthesize = max(0, target_api_count - len(api_pool))`. When `real_apis == []`, `n_to_synthesize == target_api_count` and the run is logged as deviating from §2.1 line 50 (the paper's pool is mixed; the split is `[UNRESOLVED]`).

  **Step S1 — Speciation (§2.1 line 52–54, "create a hierarchical API context tree"):**
  1. For each `doc` in `raw_docs`:
     1. `speciation_prompt = build_speciation_prompt(doc)` — reconstructed template `[INFERRED from §2.1, line 54 — "we prompt an agent powered by a frontier LLM to extract an API domain along with all possible API functionalities or use cases from each document"]`. Role: an API-domain extractor. Task: read the document and return JSON `{"domain": <str>, "functionalities": [<str>, …]}` covering all possible API functionalities / use cases mentioned.
     2. `resp = gen_llm.generate(speciation_prompt, temperature=TSS_TEMPERATURE, max_tokens=1024, n=1)` → parse JSON `{domain: str, functionalities: list[str]}`.
     3. Insert / merge into `api_context_tree`: ensure node `api_context_tree/domains/<domain>` exists; for each functionality, recursively generate child nodes denoting a possible API functionality (e.g., "get the weather forecast", "get the stock price", "send an email", §2.1 line 54). Children are "recursively generated at each step" (§2.1 line 54) — repeat subtree expansion (one `gen_llm.generate` per node asking for child functionalities of that node) until EITHER the LLM yields no new distinct functionality for a node, OR the node is at `MAX_TREE_DEPTH = 4` below its domain, OR the node already has `MAX_CHILDREN_PER_NODE = 16` children (`[INFERRED]`, see Method hyperparameters).
  2. Result: `api_context_tree` with `#domain = 390` leaves-of-interest (Table 1 line 21) covering all extracted domains / functionalities.

  **Step S2 — Adaptation (§2.1 line 56, "specify the domain and diversity level of each API"):**
  1. While `len(api_pool) < target_api_count`:
     1. `subtree = sample_subtree(api_context_tree)` — sample a root node uniformly over all tree nodes, then take the subtree rooted at that node (subtree-sampling distribution `[INFERRED, §2.1 line 56]`, see Method hyperparameters).
     2. `functionalities = unique_functionalities(subtree)` — collect the unique functionality nodes in the subtree, so that "different APIs possess distinct functionalities" (§2.1 line 56).
     3. `diversity_level = len(functionalities)` — the number of context-tree nodes this API covers (a single node → "easy, straightforward purpose"; more nodes → "more domain-specific and detailed capabilities", §2.1 line 56). `diversity_level` is **passed into `build_evolution_prompt` at Step S3.2** and steers the requested breadth of the synthesized definition (1 node → one focused operation with a minimal parameter set; k>1 nodes → an API whose description and parameters span all k functionalities). It is also recorded on the emitted `ApiDef` for the diversity stratification the pool must support.

  **Step S3 — Evolution (§2.1 line 58, "synthesize new APIs … continually improve and adapt"):**
  1. `example = random.choice(api_example_buffer)` — sample one API example from the buffer uniformly (§2.1 line 58).
  2. `evolution_prompt = build_evolution_prompt(functionalities, diversity_level, example)` — reconstructed template `[INFERRED from §2.1, line 58 — "An LLM is instructed to synthesize new APIs according to a sampled subtree of the API context tree and an API example. The generated definitions of new APIs are required to be clear and thorough"]`. Role: an API-definition synthesizer. Task: emit a JSON `ApiDef` (`name`, `description`, `parameters` as JSON Schema, `required`, `returns`) that (a) realizes the given functionalities at the given `diversity_level`, (b) is clear and thorough, (c) is adapted to the given `example`'s style. The schema MUST permit nested `type: array` items that are themselves `array` / `object` (§2.1 line 60).
  3. For `attempt` in `1..EVOLUTION_MAX_RETRIES`:
     1. `resp = gen_llm.generate(evolution_prompt, temperature=TSS_TEMPERATURE, max_tokens=2048, n=1)` → parse a candidate `ApiDef`.
     2. `indicators = rng.sample({add new functionality, add new parameter, add additional constraint, mutate parameter type, update returned result}, k≥1)` (§2.1 line 58) — programmatic *selection*.
     3. `candidate = apply_diversity_indicators(parsed, indicators, gen_llm, rng)` — a SECOND `gen_llm.generate` pass (`build_indicator_prompt(parsed, indicators)`) that rewrites the definition so the selected indicators are realized coherently across `description`, `parameters`, `required`, and `returns` (`INDICATOR_APPLICATION = "llm"`, `[INFERRED, §2.1 line 58]` — see Method hyperparameters). The `"programmatic"` mode is retained as a configurable fallback for the two purely-structural indicators (mutate parameter type, add parameter).
     4. Validate `candidate` with `jsonschema.Draft7Validator.check_schema(candidate.parameters)` (§B line 296 "complies with JSON Schema specifications") and confirm `NECESSARY_API_FIELDS ⊆ candidate.keys()` ("contains all necessary fields"). On success, break; on failure, retry.
  4. If all retries fail, discard the candidate and continue the S2 loop.
  5. Else: append `candidate` to `api_pool`; `api_example_buffer.append(candidate)` (FIFO evicts the oldest when at capacity); continue the S2 loop until `len(api_pool) == target_api_count`.

  Boundary conditions / special states:
  - Recursive speciation termination (Step S1.1.3): stop on no-new-functionality, at `MAX_TREE_DEPTH`, or at `MAX_CHILDREN_PER_NODE` — the depth/branching caps are what actually guarantee termination (`[INFERRED]`, see Method hyperparameters).
  - Evolution retry exhaustion: `EVOLUTION_MAX_RETRIES = 4` re-samples before discarding (see Method hyperparameters).
  - Nested types: the parameter JSON Schema MUST permit `type: array` whose `items` may themselves be `array` or `object` (lists of lists / lists of dictionaries, §2.1 line 60).
  - Distinctness: Step S2.2 enforces unique functionality sets across APIs (§2.1 line 56) — dedupe by functionality-set signature before appending in Step S3.5.

- **Inference / prediction procedure (REQUIRED)** — TSS is a data-generation procedure, not a trained model; its "inference" is the synthesis run itself:
  1. **Artifact / state load** — load pretraining-derived `raw_docs` (§2.1 line 54, corpus `[UNRESOLVED]`) and any collected `real_apis` (§2.1 line 50), which seed the `api_example_buffer` (§2.1 line 58).
  2. **Pre-run configuration** — set `target_api_count = 26507` for the FULL pool (§Abstract line 9; real + synthesized per §2.1 line 50); configure the OpenAI-compatible client (`model="deepseek-v4-flash"`, `TSS_TEMPERATURE = 0.8`, addendum D1 line 26 + D3 inference).
  3. **Real-API collection** — Step S0': validate and admit `real_apis`, then compute `n_to_synthesize` (§2.1 line 50).
  4. **Speciation run** — execute Step S1 once to build the full `api_context_tree` (§2.1 line 52); the tree is then frozen for the Adaptation/Evolution loop.
  5. **Adaptation + Evolution loop** — run Steps S2–S3 until the pool reaches `target_api_count`; emit one validated `ApiDef` per iteration.
  6. **Post-processing** — validate every emitted `ApiDef` with `jsonschema.Draft7Validator` (§B line 296, "API definition complies with JSON Schema specifications" + "contains all necessary fields"); drop invalid definitions; persist `api_pool` and `api_context_tree` to disk (JSON) for downstream SDG (Alg-2/3/4) and DLV (Alg-5/6).
  Each stage follows §2.1 lines 52–60 verbatim; the LLM API call is `gen_llm.generate(...)` (the OpenAI-compatible client at `deepseek-v4-flash`).

- **Appendix cross-check** — main body §2.1 lines 48–60 carry the full TSS procedure; Appendix A / Figure 9 (lines 285–288) only shows an example subtree (Entertainment). No conflict. The exact agent prompts are NOT in Appendix F (line 390 — its body shows only benchmark examples, paper lines 392–398); per addendum D2 they are reconstructed faithfully in `src/toolace/tss/prompts.py` and annotated `[INFERRED from §2.1, line 54/58 — "<quote>"]`.

---

### §2 / Alg-2 — Multi-Agent Dialog Generation (user / assistant / tool)

- **File / function** — → `§5 / src/toolace/sdg/multi_agent.py::MultiAgentDialogGenerator`; supporting `agents.py` (UserAgent / AssistantAgent / ToolAgent), `prompts.py`, `api_sampler.py`.
- **Implemented in** — `src/toolace/sdg/multi_agent.py`; `src/toolace/sdg/agents.py`; `src/toolace/sdg/prompts.py`; `src/toolace/sdg/api_sampler.py`; (consumes Alg-1 output via `src/toolace/tss/...`).
- **Paper citation** — §2.2.1 lines 68–74; §2.2 lines 62–66 (SDG overview); §1 line 29 (self-guided dialog generation).
- **Method hyperparameters** —
  - Dialog types generated (4): {single function call, parallel function call, dependent function call, non-tool-use} — §2.2.1 line 70.
  - Number of agents (3): user, assistant, tool — §2.2.1 line 72.
  - Assistant action space (4 actions): {call the APIs, request further information, summarize the tool feedback, provide non-tool-use answer} — §2.2.1 line 72.
  - LLM used for each of the three agents — **`deepseek-v4-flash`** via the OpenAI-compatible client (§2.2.1 line 72 says "each simulated by an LLM"; model id per **addendum D1 line 26**).
  - Sampling temperature for the three agents = `0.7` — `[INFERRED — the dialog agents role-play natural, varied user queries and assistant behaviors; a moderately high temperature supports the diversity the pipeline targets ("accurate, complex, and diverse", §1 line 25). Configurable constant `SDG_AGENT_TEMPERATURE` in `src/toolace/sdg/agents.py`, §2.2.1 line 72]`.
  - Consistency-vote count for each assistant action = `n_consistency_votes = 3` generations; adopt the action iff a majority (≥2 of 3) of generations agree on the action label — `[INFERRED — §2.2.1 line 72 says "each assistant action is generated multiple times, and only responses with consistent decisions across multiple instances are adopted" but gives no count or threshold; 3-way with majority agreement is the minimal odd-count setting that realizes "consistent decisions across multiple instances". Configurable constant `N_CONSISTENCY_VOTES`, §2.2.1 line 72]`.
  - Structured thinking process for function calls applied to the assistant — §2.2.1 line 72 (existence stated); the structure itself = a 3-step scaffold emitted before the final action: (1) `intent` — restate the user's goal, (2) `tool_plan` — which API(s) and parameter bindings, if any, (3) `action` — one of the 4 actions. `[INFERRED from §2.2.1, line 72 — "A specialized and structured thinking process specifically designed for function calls is also applied to enhance the assistant's tool-calling decisions"]`. Full reconstructed scaffold in `src/toolace/sdg/prompts.py::build_assistant_prompt`.
  - `target_turn_length` (loop termination turn count) = `8` turns (counting user + assistant + tool + assistant-summary turns) — `[INFERRED — §2.2.1 line 74 says "until the target turn length is reached" but gives no value; 8 turns (≈2–3 user/assistant/tool/summary cycles) is the faithful default that yields genuine multi-turn dialogs while bounding cost. Configurable constant `TARGET_TURN_LENGTH`, §2.2.1 line 74]`.
  - Number of API candidates sampled per dialog = `k ∈ [1, 5]` drawn uniformly per dialog (the count of *utilized* APIs is then ≤ k, decided by the assistant) — `[INFERRED — §2.2.1 line 72 says "one or more API candidates are sampled"; Figure 2(a)/(b) confirms the candidate/utilized counts are variable knobs, not constants; a uniform range realizes "one or more". Configurable in `src/toolace/sdg/api_sampler.py`, §2.2.1 line 72]`.
  - User-agent / assistant-agent / tool-agent prompt templates — reconstructed in `src/toolace/sdg/prompts.py` (see D2 annotations below in the pseudocode).
- **Implementation-ready pseudocode (REQUIRED)** —

  Inputs:
  - `api_pool: list[ApiDef]` — output of Alg-1 (§2.2.1 line 72: "sampled from our curated API pool").
  - `dialog_type ∈ {single, parallel, dependent, non_tool_use}` — §2.2.1 line 70.
  - `complexity_guidance: ComplexityGuidance | None` — output of Alg-3/Alg-4 (loss + suitable range); `None` on the first turn before the evaluator has spoken (§2.2 line 66, §2.2.3 line 106).
  - `gen_llm: LLMClient` — the single OpenAI-compatible generation client shared by user / assistant / tool (default model `deepseek-v4-flash`, addendum D1 line 26). Internally the three agents may pass different system prompts but share the client.
  - `target_turn_length: int = TARGET_TURN_LENGTH = 8`.
  - `n_consistency_votes: int = N_CONSISTENCY_VOTES = 3`.

  Outputs:
  - `dialog: list[Turn]` where `Turn = {role: "user"|"assistant"|"tool", content: str, tool_calls: list[ToolCall] | None}`. The dialog realizes one of the four `dialog_type`s.

  Numbered steps (per §2.2.1 lines 72–74):

  **Step A0 (sample APIs)** — `candidate_apis = sample_apis(api_pool, dialog_type, rng)` — "One or more API candidates are sampled from our curated API pool and presented to the agents" (§2.2.1 line 72); the count `k ∈ [1,5]` is drawn uniformly (`[INFERRED]`, see Method hyperparameters). For the `non_tool_use` type, `k` may be 0. These define the dialog's tool list.

  **Step A1 (user initiates)** — `user_init_prompt = build_user_init_prompt(candidate_apis, dialog_type, complexity_guidance)` — reconstructed template `[INFERRED from §2.2.1, line 74 — "the user agent initiates a request related to the given sampled APIs"]` (role: a user with a need; task: emit one realistic user request that the given APIs could address, calibrated to `complexity_guidance` if present). `turn_0 = gen_llm.generate(user_init_prompt, temperature=SDG_AGENT_TEMPERATURE, max_tokens=512, n=1)`. If `complexity_guidance` is present, it steers query difficulty per Alg-4 (§2.2.3).

  **Steps A2–A3 form ONE loop**, not two: `while len(dialog) < target_turn_length: A2 (assistant, plus a tool turn + summary when it calls APIs); if len(dialog) < target_turn_length: A3 (user)`. A2 and A3 are written out separately below only for readability.

  **Step A2 (assistant decides)** — one iteration of the loop:
  1. `assistant_prompt = build_assistant_prompt(candidate_apis, dialog, complexity_guidance)` — reconstructed template `[INFERRED from §2.2.1, line 72 — "The assistant agent addresses the user's queries equipped with the given APIs"]`. Role: a tool-augmented assistant. Task: produce the structured-thinking scaffold (`intent` / `tool_plan` / `action`, `[INFERRED from §2.2.1, line 72 — "A specialized and structured thinking process specifically designed for function calls is also applied to enhance the assistant's tool-calling decisions"`) and then exactly one of the 4 actions.
  2. Generate the assistant action `n_consistency_votes` times: `votes = gen_llm.generate(assistant_prompt, temperature=SDG_AGENT_TEMPERATURE, max_tokens=768, n=n_consistency_votes)`. Decode each vote's `action` label. "Only responses with consistent decisions across multiple instances are adopted" (§2.2.1 line 72): adopt the action iff a majority (`≥ ceil(n_consistency_votes/2)`) of votes agree on the action label; the canonical output is the majority-label vote's full content. On no majority, re-sample up to `SDG_VOTE_MAX_RETRIES = 2` rounds; if still no majority, discard the candidate dialog.
  3. Decode the adopted assistant decision into one of the 4 actions (§2.2.1 line 72):
     - **call the APIs** → emit `tool_calls` (a list of `ToolCall(api_name, params)`); the call set may be single / parallel / dependent depending on `dialog_type`.
     - **request further information** → emit a user-facing clarifying question.
     - **summarize the tool feedback** → (reached only after a tool turn) produce a natural-language summary of the tool result.
     - **provide non-tool-use answer** → emit a final answer with no tool call.
  4. If action == **call the APIs**:
     1. Append the assistant's tool-calling turn (role: assistant, carries `tool_calls`) to `dialog` FIRST — the call must precede the tool-result turn per §2.2.1 line 74 ("If tool calls are required, the tool agent will provide simulated results"). The canonical function-calling turn order is `assistant(call) → tool → assistant(summary)` (Appendix D Figures 10–11); placing the call turn first also satisfies Alg-5 R4.3 (a `tool` turn's immediate predecessor must be an `assistant` turn with `tool_calls`) and R4.4 (`first_call_idx < first_response_idx`).
     2. `tool_exec_prompt = build_tool_exec_prompt(candidate_apis, tool_calls)` — reconstructed template `[INFERRED from §2.2.1, line 72 — "The tool agent acts as the API executor, processing tool descriptions and input parameters provided by the assistant, and outputs the potential execution results"]`. Role: a simulated API executor. Task: emit a plausible JSON execution result for each `ToolCall`, conforming to the matched API's `returns` schema.
     3. `tool_turn = gen_llm.generate(tool_exec_prompt, temperature=SDG_AGENT_TEMPERATURE, max_tokens=768, n=1)`.
     4. Append `tool_turn` to `dialog` (immediately after the assistant call turn that triggered it).
     5. Append the assistant's follow-up summarization turn (action == **summarize the tool feedback**) via a `summarize` sub-prompt. This turn is emitted unconditionally rather than re-entering the 4-action vote, because §2.2.1 line 74 fixes the control flow at this point: "the tool agent will provide simulated results, **and the assistant agent will summarize the results and present the user**".
  5. For the non-call actions (`ask_info` / `no_tool_answer`), append the assistant text turn to `dialog`; the `summarize` action is only ever emitted as the post-tool summary in step A2.4.5 above, never as a fresh 4-action vote.

  **Step A3 (user continues)** — "The generation process continues with the user agent querying again or responding to the assistant's question until the target turn length is reached" (§2.2.1 line 74). `user_continue_prompt = build_user_continue_prompt(dialog, complexity_guidance)` — reconstructed template `[INFERRED from §2.2.1, line 74 — "The generation process continues with the user agent querying again or responding to the assistant's question"]`. Append the new user turn to `dialog` and continue the loop at A2.

  Boundary conditions / special states:
  - **Termination**: loop ends when `len(dialog) >= target_turn_length` (§2.2.1 line 74).
  - **Consistency failure** (Step A2.2): bounded retries `SDG_VOTE_MAX_RETRIES = 2`; if still inconsistent, discard the candidate dialog.
  - **Non-tool-use dialogs**: the assistant must take the "provide non-tool-use answer" path at least once; for this `dialog_type` no tool turn is ever emitted.
  - **Parallel vs dependent**: in the parallel case all `tool_calls` are emitted in one assistant turn with independent parameter bindings; in the dependent case, a later `tool_call`'s parameters may reference an earlier `tool_turn`'s result (control-flow constraint, not a separate algorithm).
  - **Empty candidate APIs**: not permitted for tool-use types — Step A0 always samples ≥1 API; the `non_tool_use` type may run with 0.

- **Inference / prediction procedure (REQUIRED)** — Multi-agent generation is itself the "inference" of this component:
  1. **Artifact / state load** — load the `api_pool` produced by Alg-1 (§2.2.1 line 72).
  2. **Pre-run configuration** — choose `dialog_type` (one of four, §2.2.1 line 70), bind the shared OpenAI-compatible generation client (`model="deepseek-v4-flash"`, `SDG_AGENT_TEMPERATURE = 0.7`, addendum D1 line 26 + D3 inference), set `target_turn_length = 8` and `n_consistency_votes = 3` (`[INFERRED]`).
  3. **Sample APIs** (Step A0) — build the per-dialog tool list.
  4. **Role-play loop** (Steps A1–A3) — user initiates, assistant decides with `n_consistency_votes`-way majority-vote consistency, tool executes when called, until `target_turn_length`.
  5. **Post-processing** — emit the multi-turn `dialog` as a structured list of `Turn`s; hand off to Alg-3 (complexity evaluation) and Alg-5/Alg-6 (verification).
  Each stage follows §2.2.1 lines 70–74; the LLM calls are `gen_llm.generate(...)`.

- **Appendix cross-check** — main body §2.2.1 carries the full procedure. Appendix D (Case Study, lines 334–348) shows example *outputs* (parallel, multiple, irrelevance cases) but not the agent prompts. `[NOTE: Appendix D labels Figure 11 "multiple function calling" (line 340) — choosing among ≥2 distinct APIs in one turn — which is not one of the four types named in §2.2.1 line 70. It is realized here as the `single` / `parallel` types run with `k>1` sampled candidate APIs (Step A0), not as a fifth `dialog_type`; §2.2.1 line 70 remains authoritative for the type enum. Figure 12 (line 358) likewise realizes the "request further information" and "provide non-tool-use answer" actions of §2.2.1 line 72, not new types.]` Appendix F (line 390) does not contain the agent prompts despite its title; per addendum D2 the prompts are reconstructed faithfully in `src/toolace/sdg/prompts.py` and annotated `[INFERRED from §2.2.1, line 72/74 — "<quote>"]`.

---

### §2 / Alg-3 — Data Complexity Evaluation (loss-based complexity, Eq. 1) — LOCAL via `transformers`

- **File / function** — → `§5 / src/toolace/sdg/complexity.py::ComplexityEvaluator`; helpers `compute_complexity_loss(...)`, `reduce_sample(...)` (DialogSample → `(x, y)` pairs), and `calibrate_complexity_range(...)`.
- **Implemented in** — `src/toolace/sdg/complexity.py`; (consumes dialogs from Alg-2; emits guidance consumed by Alg-4 and Alg-2).
- **Paper citation** — §2.2.2 lines 76–102 (Eq. 1 at lines 82–84; lower/upper bound calibration at line 100; guidance emission at line 102).
- **Method hyperparameters** —
  - Evaluator model `𝓜` = a LOCAL fine-tuned LLM loaded via `transformers`; default **`Qwen3-0.6B`** (e.g. `Qwen/Qwen3-0.6B`). `𝓜` is the paper's "LLM to be tuned" (§2.2.2 line 80) — i.e. the eventual fine-tuning target, used as its own evaluator (cf. ablation Table 8 lines 378–380 where the evaluator IS the learner). Per **addendum D1.1 line 47**, `𝓜 = Qwen3-0.6B` is the authoritative default; it is loaded with `AutoModelForCausalLM.from_pretrained` + `AutoTokenizer.from_pretrained` and **does NOT route through the OpenAI-compatible API**.
  - `H_𝓜(x, y)` formula — Eq. (1) lines 82–84, VERBATIM: $H_{\mathcal{M}}(x, y) = - \frac{1}{n_y} \sum_{i=1}^{n_y} \log p(t_i \mid x, t_1, \dots, t_{i-1})$.
  - **Chat-template-aware scoring (REQUIRED — `𝓜 = Qwen3-0.6B` is an instruct/chat model).** Raw-string tokenization of `x + y` bypasses the chat template and skews every response log-prob. The scored prompt is therefore rendered with the tokenizer's chat template: `apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)` (confirmed against the `transformers` chat-templating docs and the Qwen3 model card — `enable_thinking=False` is the documented Qwen3 reasoning-mode toggle, suppressing reasoning CONTENT so the greedy-decoded `𝓜(x)` of Step C5.3 is a direct answer comparable to the reference action / tool-call). The rendered prompt is then concatenated with the assistant response `y`, tokenized as ONE string, and ONLY the response-token span is scored (Eq. 1's `n_y` is the response length, NOT `L_x + n_y`). `[NOTE: on transformers>=5.x + Qwen3-0.6B the enable_thinking=False path still emits an EMPTY <think></think> block (no reasoning CONTENT) as part of the rendered prompt -- the documented Qwen3 behaviour and SOUND for Eq. 1 because the empty block is a fixed prefix identical across calibration (Step C5) and scoring (Step C6), so it cancels in the range comparison; the scored y tokens are exactly the post-think-block answer tokens, which is the distribution Eq. 1 targets. The multi-turn prefix is passed as a system message + serialized prior-turn text (NOT as completed assistant-role messages), so Qwen3's known enable_thinking=False multi-turn bug — applying thinking tokens to subsequent assistant messages — does not bite: only the final assistant turn is "open" via add_generation_prompt=True. Source: transformers chat-templating docs (context7 /huggingface/transformers) + Qwen3 model card (Qwen/Qwen3-0.6B) + QwenLM/Qwen3#1300 + verified end-to-end against transformers 5.6.2 / Qwen3-0.6B, §2.2.2 lines 82–86]`.
  - **`DialogSample → (x, y)` reduction (REQUIRED; Eq. 1 is defined on a single pair, Alg-2 emits a multi-turn dialog).** For a dialog with assistant turns `a_1 … a_m`, form one `(x_j, y_j)` pair per assistant turn: `x_j` = the rendered prefix (system prompt ++ serialized tool list ++ all turns before `a_j`) and `y_j` = the serialized content of `a_j` (its `tool_calls` when it calls APIs, else its text). The sample-level complexity is the **token-weighted mean** over the assistant turns: `H(sample) = -(Σ_j Σ_i logp_{j,i}) / (Σ_j n_{y_j})` — `[INFERRED — §2.2.2 lines 80–86 define Eq. 1 on "a data sample of (x, y) pairs" (plural "pairs" for one sample) with `x` the "input query" and `y` the "response", which for a tool-calling dialog is exactly the assistant's turns conditioned on everything preceding them; token-weighting keeps the result identical to Eq. 1 when `m = 1` and prevents a one-token turn from counting as much as a long tool-call turn. An UNWEIGHTED per-turn mean is the configurable alternative (`COMPLEXITY_REDUCTION ∈ {"token_weighted", "turn_mean", "last_turn"}`, default `"token_weighted"`), §2.2.2 lines 80–86]`. The same reduction MUST be used for the calibration set (Step C5) and for scoring generated data (Step C6), or the bounds are not comparable to the scores.
  - Reference **lower bound** = loss on samples that `𝓜` already generates correctly (§2.2.2 line 100) — such samples are "unnecessary for further fine-tuning", so the suitable range must start **above** them.
  - Reference **upper bound** = loss on samples whose loss "remains high after fine-tuning" (§2.2.2 line 100) — such samples are too complex to learn, so the suitable range must end **below** them.
  - "Small, prior data set that spans various levels of complexity" used to set the bounds — §2.2.2 line 100. Construction: `N_CALIB = 500` samples stratified over the three complexity correlates of §2.2.2 line 98 (number of candidate APIs, number of APIs utilized, query/description dissimilarity) — `[INFERRED — §2.2.2 line 100 gives no size or construction; stratifying a few-hundred-sample prior over the three correlates the paper itself names (Figure 2) realizes "spans various levels of complexity". Configurable constant `N_CALIB`, §2.2.2 lines 98–100]`.
  - **Bound quantiles — direction is load-bearing.** `lower_bound = quantile(H_𝓜 over the mastered split, Q_LOWER = 0.90)`; `upper_bound = quantile(H_𝓜 over the too-hard split, Q_UPPER = 0.10)` — `[INFERRED — §2.2.2 line 100 calls each bound "the associated loss" of a whole split, so a quantile (robust to outliers) stands in for the split's edge; the edge that matters is the one facing the suitable range. The mastered split lies BELOW the range, so its bound is a HIGH quantile (P90 — the range opens just above almost every already-mastered sample); the too-hard split lies ABOVE the range, so its bound is a LOW quantile (P10 — the range closes just below almost every unlearnable sample). Taking a low quantile of the mastered split (or a high quantile of the hard split) would widen the range to cover nearly the entire loss distribution and render `too_simple` / `too_complex` — and therefore the whole Alg-4 self-guided loop of §2.2.3 — permanently inert. Configurable `Q_LOWER` / `Q_UPPER`, §2.2.2 line 100]`.
  - **Degenerate-range guard**: if `lower_bound >= upper_bound` (the two splits overlap), fall back to `(P40, P85)` of `H_𝓜` over the whole prior set and emit a warning — `[INFERRED — §2.2.2 line 100 assumes the two reference losses are separated and gives no tie-break; an ordered non-empty range is required for Step C6 to be well-defined. Configurable `FALLBACK_RANGE_QUANTILES = (0.40, 0.85)`, §2.2.2 line 100]`.
  - **Calibration fine-tune (§2.2.2 line 100, "remains high after fine-tuning").** The upper bound is defined by the paper on *post*-fine-tuning losses, so `calibrate_complexity_range` takes an optional `finetune_fn: Callable[[Model, Dataset], Model]`:
    - **Faithful path (default when `finetune_fn` is supplied)** — briefly fine-tune a COPY of `𝓜` on `prior_dataset`, recompute `H` under the tuned copy, and define the too-hard split as the samples whose loss is still in the top `HARD_SPLIT_FRACTION = 0.10` after tuning. Bounds are then measured with the ORIGINAL (untuned) `𝓜`, since Step C6 scores generated data with the untuned model. Calibration-finetune hyper-parameters are `[UNRESOLVED — search target: §2.2.2 line 100 gives none, and Table 5 / §C.2 are the experiment-loop SFT settings (out of scope), not calibration settings. Default: 1 epoch, LR 1e-4, LoRA r=16 — borrowed from Table 5 only as a documented placeholder.]`
    - **Fallback path (when `finetune_fn is None`)** — approximate the too-hard split as the top `HARD_SPLIT_FRACTION = 0.10` of `H_𝓜` on the *untuned* model. `[APPROXIMATION — NOT what §2.2.2 line 100 specifies: it substitutes a pre-fine-tuning quantile for a post-fine-tuning one, so samples that are merely unfamiliar are not distinguished from samples that are unlearnable. Recorded as a known deviation in the run manifest.]`
  - Per-token log-prob clamp: `logp_i` clamped to `≥ -50.0` (a large negative floor) before averaging — `[INFERRED — §2.2.2 lines 82–86 define Eq. 1 only as the mean over per-token log-probs and give no -inf handling; a finite clamp on `log_softmax` outputs is the standard guard against a single OOV/very-low-prob token dominating the mean. Configurable constant `LOGPROB_FLOOR`, §2.2.2 line 86]`.
  - `n_y = 0` behavior: skip the sample (return `loss = None`, mark `in_range = False`) — `[INFERRED — Eq. 1 is undefined for `n_y = 0` (division by zero); skipping the empty-response sample is the faithful non-fatal default. Configurable, §2.2.2 lines 82–84]`.
  - Three complexity-correlated factors (used to *interpret*, not compute, complexity): (1) number of candidate APIs, (2) number of APIs utilized, (3) dissimilarity between user query and API descriptions — §2.2.2 line 98 / Figure 2.
- **Implementation-ready pseudocode (REQUIRED)** —

  Inputs:
  - `𝓜` — a LOCAL causal LM (the model to be tuned, default `Qwen/Qwen3-0.6B`), via `transformers.AutoModelForCausalLM` + tokenizer (Alg-3 §1 dependency). NOT the OpenAI-compatible client.
  - `sample (x, y)`: `x` = input query (str), `y = [t_1, …, t_{n_y}]` = the response token sequence (§2.2.2 line 86). `n_y = len(y)`. A multi-turn `DialogSample` is first reduced to one or more `(x, y)` pairs by the reduction rule in Method hyperparameters.
  - `complexity_range: tuple[float, float] = (lower_bound, upper_bound)` — calibrated offline by Step C5.

  Outputs:
  - `H_M(x, y): float | None` — per-sample complexity (mean negative-log-likelihood of the response under `𝓜`), or `None` when `n_y = 0`.
  - `guidance: {"loss": float | None, "in_range": bool, "too_simple": bool, "too_complex": bool, "range": (lower, upper)}` — passed back to the generator (§2.2.2 line 102).

  Numbered steps (Eq. 1, §2.2.2 lines 82–102):

  **Step C1 (tokenize, single-call boundary)** — `full_ids = tokenizer(x + y).input_ids`; `x_ids = tokenizer(x).input_ids`; `L_x = len(x_ids)`; `n_y = len(full_ids) - L_x` — tokenizing `x + y` in one call and slicing the response span keeps the `y` tokens identical to what the model would have conditioned on (the response occupies positions `L_x … L_x + n_y - 1`). Shapes: `full_ids: (L_x + n_y,) int64`; add the batch dimension before the forward pass: `full_ids = full_ids.unsqueeze(0)` → `(1, L_x + n_y)`.

  **Step C2 (forward)** — `with torch.no_grad(): logits = 𝓜(input_ids=full_ids).logits` — shape `(1, L_x + n_y, V)` float16/float32, `V` = vocab size of `Qwen3-0.6B`.

  **Step C3 (per-token log-prob of the response)** — the logit row at position `p` predicts the token at position `p+1`, so the row that predicts response token `j` (0-indexed within `y`, i.e. `full_ids[0, L_x + j]`) is `logits[0, L_x + j - 1, :]`. For `j = 0 … n_y - 1`:
  - `next_token_logprobs = torch.log_softmax(logits[0, L_x + j - 1, :], dim=-1)` — shape `(V,)`.
  - `logp_j = max(next_token_logprobs[full_ids[0, L_x + j]].item(), LOGPROB_FLOOR)` — scalar float.
  - This is `log p(t_{j+1} | x, t_1, …, t_j)` in the paper's 1-indexed notation (Eq. 1, §2.2.2 lines 82–84).
  - **Off-by-one check**: `j = 0` reads `logits[0, L_x - 1, :]` — the last prompt position, which predicts the FIRST response token; `j = n_y - 1` reads `logits[0, L_x + n_y - 2, :]` and targets `full_ids[0, L_x + n_y - 1]`, the last valid index. Every response token is scored exactly once and no index runs past the sequence. (Vectorized equivalent: `gather(log_softmax(logits[0, L_x-1 : L_x+n_y-1, :], -1), 1, full_ids[0, L_x : L_x+n_y].unsqueeze(1))`.)
  - Requires `L_x >= 1`; a non-empty `x` always holds because the prefix includes the system prompt and tool list.

  **Step C4 (mean NLL — Eq. 1)** — if `n_y == 0`: return `H_M = None`, `guidance.in_range = False`. Else `H_M(x, y) = - (1.0 / n_y) * Σ_{j=0}^{n_y-1} logp_j`. For a multi-turn sample, aggregate across assistant turns with the token-weighted reduction of the Method hyperparameters.

  **Step C5 (calibrate bounds — offline, once)** — `calibrate_complexity_range(𝓜, tokenizer, prior_dataset, *, finetune_fn=None)`:
  1. Build the prior dataset of `N_CALIB = 500` samples stratified over the three complexity correlates of §2.2.2 line 98 (number of candidate APIs, number of APIs utilized, query/description dissimilarity) — construction `[INFERRED, §2.2.2 line 100]` (see Method hyperparameters).
  2. Score every sample with Steps C1–C4 under the untuned `𝓜`, using the SAME `DialogSample → (x, y)` reduction that Step C6 will use.
  3. `mastered_split` = samples that `𝓜` itself generates correctly (greedy-decode `𝓜(x)`, compare to reference `y` by exact-match on the action / tool-call level) — §2.2.2 line 100: "the model has already mastered the corresponding tool usage case". These sit BELOW the suitable range.
  4. `hard_split` — §2.2.2 line 100, "the loss of a data sample remains high after fine-tuning". These sit ABOVE the suitable range.
     - **Faithful path** (`finetune_fn` supplied): `𝓜' = finetune_fn(copy(𝓜), prior_dataset)`; rescore the prior set under `𝓜'`; `hard_split` = samples in the top `HARD_SPLIT_FRACTION = 0.10` of the POST-tuning losses. Their bound is then read off their UNTUNED losses from Step C5.2 (Step C6 scores generated data with the untuned `𝓜`, so both sides of the comparison must come from the same model).
     - **Fallback path** (`finetune_fn is None`): `hard_split` = top `HARD_SPLIT_FRACTION = 0.10` of the untuned losses. `[APPROXIMATION — see Method hyperparameters; logged as a known deviation from §2.2.2 line 100.]`
  5. `lower_bound = quantile({H_𝓜(s) : s ∈ mastered_split}, Q_LOWER = 0.90)` — just above almost every already-mastered sample; `upper_bound = quantile({H_𝓜(s) : s ∈ hard_split}, Q_UPPER = 0.10)` — just below almost every unlearnable sample (`[INFERRED, §2.2.2 line 100]`, see Method hyperparameters for why the direction of each quantile matters).
  6. Guard: if either split is empty, or `lower_bound >= upper_bound`, set `(lower_bound, upper_bound) = quantiles(all H_𝓜, FALLBACK_RANGE_QUANTILES = (0.40, 0.85))` and warn (`[INFERRED, §2.2.2 line 100]`).
  7. Persist `(lower_bound, upper_bound)` — plus the reduction mode and the faithful/fallback flag, since bounds are only valid for the configuration that produced them — as the suitable complexity range for `𝓜`.

  **Step C6 (emit guidance)** — for a generated sample `(x, y)`:
  - `loss = H_M(x, y)`.
  - `too_simple = (loss is not None) and (loss < lower_bound)`; `too_complex = (loss is not None) and (loss > upper_bound)`; `in_range = (loss is not None) and (lower_bound ≤ loss ≤ upper_bound)`.
  - Return `{loss, in_range, too_simple, too_complex, range=(lower_bound, upper_bound)}` to Alg-4 (§2.2.2 line 102).

  Boundary conditions / special states:
  - **Numerical stability** (Step C3): `log_softmax` (not `log` of `softmax`) to avoid underflow; per-token log-prob clamped to `LOGPROB_FLOOR = -50.0` (`[INFERRED]`, see Method hyperparameters).
  - **Division by zero** (Step C4): `n_y == 0` is skipped (`[INFERRED]`, see Method hyperparameters).
  - **Tokenization boundary** (Step C1): single-call tokenization of `x + y` with response-span slicing.
  - **Index alignment** (Step C3): logit row `L_x + j - 1` scores response token `L_x + j`; the first response token is scored from the last prompt position and the loop stops at `j = n_y - 1`. Off-by-one here silently changes every complexity value, so it is covered by a unit test against a hand-computed 3-token example.
  - **Degenerate calibration range** (Step C5.6): empty split or `lower >= upper` → fall back to `FALLBACK_RANGE_QUANTILES` over the full prior set and warn.
  - **Multi-turn samples** (Steps C4/C5/C6): reduced per `COMPLEXITY_REDUCTION`; the same mode must be used for calibration and for scoring.

- **Inference / prediction procedure (REQUIRED)** —
  1. **Artifact / state load** — load `𝓜` (the to-be-tuned LLM, default `Qwen/Qwen3-0.6B`) and its tokenizer via `transformers`; load the calibrated `(lower_bound, upper_bound)` together with the reduction mode and faithful/fallback flag they were produced under (Step C5.7). This is a LOCAL model — **not** the OpenAI-compatible client (addendum D1.1 lines 41–60).
  2. **Pre-inference configuration** — set `𝓜.eval()`; configure batched forward passes if evaluating many samples; assert the sample's reduction mode matches the calibration's.
  3. **Reduce + forward** — reduce the `DialogSample` to its `(x, y)` pair(s); Step C2 over each concatenated `x ++ y`; extract per-response-token log-probs (Step C3).
  4. **Compute complexity** — Eq. 1 mean NLL (Step C4).
  5. **Post-processing** — emit the `guidance` dict (Step C6) consumed by Alg-4 / Alg-2 to steer self-guided complication.
  Stages follow §2.2.2 lines 82–102; the "model" call is the LOCAL causal-LM forward via `transformers` (Eq. 1 computed locally, not via the API).

- **Appendix cross-check** — main body §2.2.2 is the only source; Appendix C.2 (Table 5) lists *training* hyper-parameters (LR, batch size, epochs, LoRA) which are EXPERIMENT-loop knobs and are explicitly OUT OF SCOPE — they do not enter Eq. 1. No conflict. `[NOTE: the calibration fine-tune of Step C5.4 is a METHOD step (§2.2.2 line 100, "remains high after fine-tuning"), distinct from the out-of-scope experiment-loop SFT of Table 5; its own hyper-parameters are `[UNRESOLVED]` and Table 5's values are borrowed only as a labelled placeholder.]` Appendix E.3 / Table 8 (lines 378–384) confirms the evaluator is the learner itself, which is why `𝓜` is the local to-be-tuned model. Addendum D1.1 is explicit: Eq. (1) stays VERBATIM and stays LOCAL.

---

### §2 / Alg-4 — Self-Guided Complication (dynamic user-agent instruction adjustment)

- **File / function** — → `§5 / src/toolace/sdg/complication.py::SelfGuidedComplication`.
- **Implemented in** — `src/toolace/sdg/complication.py`; (consumes `guidance` from Alg-3; rewrites the user-agent instruction consumed by Alg-2 Step A1).
- **Paper citation** — §2.2.3 lines 104–106.
- **Method hyperparameters** —
  - Adjustment policy — §2.2.3 line 106:
    - if sample is **too simple** for the LLM → instruct the user agent to generate a more complex query (requires additional APIs OR diverges further from the API description).
    - if sample **exceeds the LLM's capacity** → instruct the user agent to produce a simpler query.
  - Decision source — the `guidance` dict from Alg-3 (`too_simple` / `too_complex` flags, §2.2.3 line 106 ↔ §2.2.2 line 102).
  - Complication directive template — reconstructed in `src/toolace/sdg/complication.py::SelfGuidedComplication.adjust` — `[INFERRED from §2.2.3, line 106 — "If the data sample is too simple for the LLM, the user agent is instructed to generate a more complex query–one that either requires additional APIs or diverges further from the API description to increase complexity. Conversely, if the data sample exceeds the LLM's capacity, the user agent is prompted to produce a simpler query"]`. The directive is appended to `base_user_instruction`.
  - Anti-oscillation damping — if `direction` flips between `more_complex` and `simpler` across two consecutive rounds without the loss entering the range, halve the magnitude of the next directive (a step-size cap) — `[INFERRED — §2.2.3 line 106 gives no anti-oscillation rule; a step-size cap on consecutive flips is the faithful guard that keeps the loop converging toward the suitable range. Configurable constant `OSCILLATION_DAMPING = 0.5`, §2.2.3 line 106]`.
  - **Loop budget `MAX_COMPLICATION_ROUNDS = 3`** — the number of regenerate-and-rescore rounds attempted for one dialog before the loop gives up on steering it — `[INFERRED — §2.2.3 line 106 describes the adjustment but never bounds the loop, and an unbounded "regenerate until in range" loop does not terminate for a query the generator cannot place in the range. Three rounds lets the directive act at full strength, then at damped strength, then settle. Configurable constant `MAX_COMPLICATION_ROUNDS`, §2.2.3 line 106]`.
  - **Terminal policy on budget exhaustion = KEEP the last sample** (do not discard) — `[INFERRED — §2.2.3 line 106 says the generation process is "continually adapted to better match the model's performance level", i.e. the loop STEERS complexity; it never says out-of-range samples are dropped. §3.3.2 line 163 corroborates this: the released dataset still contains samples across the whole complexity spectrum ("we compute and sort the complexity for each data sample using Eq. (1), and select the bottom, middle, and top 60,000 instances"), which is only possible if out-of-range samples were retained. Every sample is therefore emitted with its final `loss` / `in_range` fields attached, so downstream stratification is possible. Configurable `ON_BUDGET_EXHAUSTED ∈ {"keep", "drop"}`, default `"keep"`, §2.2.3 line 106]`.
  - **Loop exit on success** — a round whose guidance reports `in_range` ends the loop immediately (direction `hold`).
- **Implementation-ready pseudocode (REQUIRED)** —

  Inputs:
  - `guidance: ComplexityGuidance` — from Alg-3 Step C6.
  - `base_user_instruction: str` — the default user-agent role/task instruction from Alg-2's `build_user_init_prompt`.

  Outputs:
  - `adjusted_user_instruction: str` — the new user-agent instruction for the next generation round.

  Numbered steps (§2.2.3 line 106):

  **Step G1 (decide)** —
  - if `guidance.too_simple`: `direction = "more_complex"`.
  - elif `guidance.too_complex`: `direction = "simpler"`.
  - else (`in_range` or `loss is None`): `direction = "hold"`.

  **Step G2 (rewrite instruction)** — append a directive to `base_user_instruction`:
  - `more_complex`: directive = `"Your previous query was too simple for the model. Generate a more complex query — one that either requires additional APIs or diverges further from the API description to increase complexity."` — `[INFERRED from §2.2.3, line 106 — "the user agent is instructed to generate a more complex query–one that either requires additional APIs or diverges further from the API description to increase complexity"]`. Concretely: bump the target number of utilized APIs (correlated factor (2) of §2.2.2 line 98) and/or increase query/API-description dissimilarity (factor (3)).
  - `simpler`: directive = `"Your previous query exceeded the model's capacity. Produce a simpler query — reduce the number of APIs required and bring the query closer to the API description."` — `[INFERRED from §2.2.3, line 106 — "the user agent is prompted to produce a simpler query"]`.
  - `hold`: return `base_user_instruction` unchanged.
  If `direction` flipped vs. the previous round, scale the directive's wording by `OSCILLATION_DAMPING = 0.5` (e.g. "slightly more complex" / "slightly simpler") to damp oscillation (`[INFERRED]`, see Method hyperparameters).

  **Step G3 (feedback into Alg-2)** — return `adjusted_user_instruction`; the next call to Alg-2 Step A1 uses it. "The data generation process is continually adapted to better match the model's performance level" (§2.2.3 line 106).

  **Step G4 (closed-loop control — owned by `pipeline.py`, specified here)** — the Alg-2 → Alg-3 → Alg-4 cycle for ONE dialog:
  ```
  guidance = None; round = 0; sample = MultiAgentDialogGenerator.generate(apis, dialog_type, guidance=None)
  while round < MAX_COMPLICATION_ROUNDS:
      guidance = ComplexityEvaluator.evaluate(sample)          # Alg-3, Steps C1–C6
      if guidance.in_range or guidance.loss is None: break     # settled (or unscorable)
      instruction = SelfGuidedComplication.adjust(guidance)    # Alg-4, Steps G1–G3
      sample = MultiAgentDialogGenerator.generate(apis, dialog_type, guidance=guidance,
                                                 user_instruction=instruction)
      round += 1
  emit(sample, loss=guidance.loss, in_range=guidance.in_range) # ON_BUDGET_EXHAUSTED = "keep"
  ```
  The emitted sample then enters DLV (Alg-5 → Alg-6). Note the loop regenerates the dialog rather than editing it: §2.2.3 line 106 adjusts *the user agent's instructions*, and the user query is turn 0, so a new query implies a new dialog.

  Boundary conditions / special states:
  - **No guidance yet**: on the very first generation of a dialog, `guidance` is unavailable (the evaluator has not seen a sample); use `base_user_instruction` (direction `hold`). Once Alg-3 has scored a draft, G1–G3 engage.
  - **Oscillation**: damped per Method hyperparameters.
  - **Budget exhaustion**: after `MAX_COMPLICATION_ROUNDS` the last sample is KEPT with its final loss recorded (`ON_BUDGET_EXHAUSTED = "keep"`, `[INFERRED]`, see Method hyperparameters).
  - **Unscorable sample** (`guidance.loss is None`, i.e. `n_y = 0`): exit the loop immediately; there is nothing to steer toward.

- **Inference / prediction procedure (REQUIRED)** —
  1. **Artifact / state load** — load the calibrated complexity range and the latest `guidance` from Alg-3.
  2. **Decision** — Step G1 maps the loss-relative-to-range into a `direction`.
  3. **Instruction rewrite** — Step G2 produces the adjusted user-agent instruction (directive reconstructed `[INFERRED from §2.2.3, line 106]`).
  4. **Feedback** — Step G3 returns the instruction to Alg-2, closing the self-guided loop (§2.2 line 66, §2.2.3 line 106); Step G4 bounds that loop at `MAX_COMPLICATION_ROUNDS` and keeps the final sample regardless of whether it landed in range.
  Each stage follows §2.2.3 line 106; no model forward pass is needed here (it is pure control logic driven by Alg-3's output). Note: the directive is plain text appended to the user-agent instruction; it does NOT itself call `gen_llm`.

- **Appendix cross-check** — main body §2.2.3 is the sole source. No appendix expands it. No conflict. Per addendum D2 the directive template is reconstructed faithfully and annotated `[INFERRED from §2.2.3, line 106 — "<quote>"]`.

---

### §2 / Alg-5 — Rule Verification Layer (rule checker)

- **File / function** — → `§5 / src/toolace/dlv/rule_verifier.py::RuleVerifier`; rule modules `rules/api_definition.py`, `rules/executability.py`, `rules/dialog_correctness.py`, `rules/consistency.py`.
- **Implemented in** — `src/toolace/dlv/rule_verifier.py`; `src/toolace/dlv/rules/api_definition.py`; `src/toolace/dlv/rules/executability.py`; `src/toolace/dlv/rules/dialog_correctness.py`; `src/toolace/dlv/rules/consistency.py`.
- **Paper citation** — §2.3 lines 110–114; §B (Table 4, line 296) — the four aspects and their rules.
- **Method hyperparameters** —
  - Four rule aspects (fixed): {API Definition Clarity, Function Calling Executability, Dialog Correctness, Data Sample Consistency} — §2.3 line 112, §B line 296.
  - Rule set (verbatim from Table 4, §B line 296):
    - **API Definition Clarity**: (i) API definition complies with JSON Schema specifications; (ii) API definition contains all necessary fields.
    - **Function Calling Executability**: (i) API name is in the tool list; (ii) all required parameters are provided; (iii) all parameter formats and patterns match the API definition (via regular expressions).
    - **Dialog Correctness**: (i) dialog contains all necessary fields; (ii) assistant's response is not too long; (iii) no invalid characters in responses; (iv) no mixed-language responses; (v) response is complete.
    - **Data Sample Consistency**: (i) API names in the function call and the tool response are consistent; (ii) no format conflicts with the requirements defined in the system prompt; (iii) order of dialogue roles is correct; (iv) tool response follows the function call.
  - "Necessary fields" of an API definition = `{name, description, parameters, required, returns}`; of a dialog turn = `{role, content}` plus `tool_calls` for assistant turns that call tools and `tool_responses` for tool turns — `[INFERRED — §B line 296 says "contains all necessary fields" without enumerating them; the five API fields and the three turn-field families are exactly what Alg-1's `ApiDef` schema and Alg-2's `Turn` shape produce, so they are the necessary set. Configurable `NECESSARY_API_FIELDS` / `NECESSARY_TURN_FIELDS`, §B line 296]`.
  - Length threshold for "assistant's response is too long" = `MAX_RESPONSE_LENGTH = 2048` tokens — `[INFERRED — §B line 296 gives no char/token threshold; 2048 tokens is the faithful default ceiling for a single assistant turn in a function-calling dialog (well beyond natural summaries, well below truncation risk). Configurable constant `MAX_RESPONSE_LENGTH`, §B line 296]`. **Measurement**: `RuleVerifier` takes an optional `tokenizer` (the same `AutoTokenizer` instance Alg-3 loads for `𝓜`, §1 `transformers`) and counts `len(tokenizer(content).input_ids)`; when `tokenizer is None` it falls back to `len(content) / CHARS_PER_TOKEN` with `CHARS_PER_TOKEN = 4` and logs the approximation. Without this injection the rule has no unit — `dlv/rules/dialog_correctness.py` otherwise has no tokenizer available.
  - "Invalid characters" set = control characters excluding `\t\n\r` (i.e. any code point in the C0/C1 control ranges other than tab/newline/CR) plus the Unicode replacement character U+FFFD — `[INFERRED — §B line 296 does not enumerate invalid characters; rejecting non-printable control characters (while keeping the whitespace newlines that dialogs naturally contain) is the faithful realization of "invalid characters in the responses". Configurable `INVALID_CHAR_SET`, §B line 296]`.
  - "Mixed-language" rule = a response is mixed-language iff it contains ≥2 different primary scripts (e.g. Latin + CJK) at ≥10% character share each — `[INFERRED — §B line 296 does not give a language-detection rule; a script-share threshold (≥2 scripts each ≥10%) catches the dialog-contaminating cases the paper targets (e.g. a mostly-English response with stray CJK spans). Configurable `MIXED_LANG_MIN_SHARE = 0.10`, §B line 296]`.
  - "Response is complete" rule = the response is not truncated — checked by absence of an EOS-truncated tail (no mid-JSON, no unterminated code block, ends with the assistant's natural closing punctuation or a complete tool-call list) — `[INFERRED — §B line 296 says only "Check if the response is complete"; a syntactic-completeness check over the assistant turn is the faithful default. Configurable in `rules/dialog_correctness.py`, §B line 296]`.
  - Regex dialect for "parameter formats and patterns" = Python stdlib `re` (JSON-Schema Draft-7 `pattern` subset) — `[INFERRED — §2.3 line 114 + §B line 296; the API schema's `"pattern"` field is the regex source; stdlib `re` covers the Draft-7 subset. Configurable, §2.3 line 114]`.
  - "Format conflicts with the requirements defined in the system prompt" (R4.2) — operationalized as the set of machine-checkable constraints the system prompt declares over the dialog, since the system prompt is generated by this pipeline and therefore has a known shape: (i) **tool-list closure** — the system prompt enumerates the available APIs; any `tool_call` naming an API outside that enumeration is a conflict (this is the system-prompt-side twin of R2.1, which checks against `api_pool_subset`); (ii) **call-format conformance** — assistant tool calls are emitted in the exact serialization the system prompt prescribes (JSON object with `name` / `arguments` keys by default), not prose or a different encoding; (iii) **declared-language conformance** — if the system prompt fixes a response language, the assistant turns match it (reuses the R3.4 script detector); (iv) **no-tool-use declaration** — if the system prompt states no tools are available, no turn carries `tool_calls`. — `[INFERRED — §B line 296 states the rule ("Check for format conflicts with the requirements defined in the system prompt") without enumerating the requirements, because they depend on the system-prompt template; these four are exactly the constraints the Alg-2 system prompt asserts, so they are the checkable set. Configurable `SYSTEM_PROMPT_CONSTRAINTS` in `rules/consistency.py`, §B line 296]`.
- **Implementation-ready pseudocode (REQUIRED)** —

  Inputs:
  - `sample: DialogSample` — contains `api_pool_subset: list[ApiDef]` (the tool list for this dialog), `system_prompt: str`, `dialog: list[Turn]` (with `tool_calls` and `tool_responses`).
  - `rule_set: dict[Aspect, list[Rule]]` — loaded verbatim from Table 4 / §B line 296.

  Outputs:
  - `verdict: {"pass": bool, "violations": list[(Aspect, Rule, detail)]}`.

  Numbered steps (§2.3 lines 112–114 + §B Table 4 line 296). Each rule is applied in sequence; the sample passes only if NO rule fires.

  **Step R1 — API Definition Clarity** (for each `api` in `api_pool_subset`):
  1. `jsonschema.Draft7Validator.check_schema(api.parameters)` — must not raise `SchemaError` (Table 4, §B line 296: "complies with JSON Schema specifications").
  2. Verify `set(NECESSARY_API_FIELDS).issubset(api.keys())` where `NECESSARY_API_FIELDS = {name, description, parameters, required, returns}` — `[INFERRED, §B line 296 "contains all necessary fields"]`.

  **Step R2 — Function Calling Executability** (for each assistant `tool_call` in `dialog`):
  1. `api_name ∈ {a.name for a in api_pool_subset}` — else violate "API name is in the tool list" (§B line 296).
  2. For the matched `api`, every `r ∈ api.required` is present in `tool_call.params` with a non-null value — else violate "all required parameters are provided" (§B line 296).
  3. For each `(param_name, value)` in `tool_call.params`: if `api.parameters.properties[param_name]` has a `"pattern"`, run `re.fullmatch(pattern, str(value))`; if `None`, violate "all parameter formats and patterns match the API definition" (§2.3 line 114, §B line 296). Also enforce `type` (including nested list-of-lists / list-of-dicts, Alg-1 §2.1 line 60) and `enum`/`format` if present.

  **Step R3 — Dialog Correctness** (over `dialog` + `system_prompt`):
  1. Each `Turn` has all necessary fields: assistant turns carry `{role, content, tool_calls?}`; tool turns carry `{role, content, tool_responses?}` (`[INFERRED]`, §B line 296: "dialog contains all necessary fields").
  2. `token_len(assistant_turn.content) <= MAX_RESPONSE_LENGTH = 2048`, where `token_len` uses the injected `AutoTokenizer` or the `CHARS_PER_TOKEN = 4` fallback (`[INFERRED]`, §B line 296: "assistant's response is not too long"; see Method hyperparameters for the measurement contract).
  3. Scan content for invalid characters — any code point in the C0/C1 control ranges other than `\t\n\r`, or U+FFFD (`[INFERRED]`, §B line 296: "Check for invalid characters in the responses").
  4. Reject mixed-language responses — flag iff ≥2 primary scripts each have ≥`MIXED_LANG_MIN_SHARE = 0.10` character share (`[INFERRED]`, §B line 296: "Check for mixed-language responses").
  5. Each response is complete (not truncated) — syntactic completeness over the assistant turn (`[INFERRED]`, §B line 296: "Check if the response is complete").

  **Step R4 — Data Sample Consistency**:
  1. For each (function_call, tool_response) pair, the `api_name` matches (§B line 296: "API names in the function call and the tool response are consistent").
  2. No format conflicts between the dialog and `system_prompt` constraints — check the four `SYSTEM_PROMPT_CONSTRAINTS` of the Method hyperparameters: tool-list closure, call-format conformance, declared-language conformance, and the no-tool-use declaration (§B line 296: "Check for format conflicts with the requirements defined in the system prompt").
  3. The role order is valid: `user → assistant → (tool → assistant)* → user → …` (i.e., a tool turn must be immediately preceded by an assistant turn with `tool_calls` and immediately followed by an assistant summarization turn) — §B line 296: "order of the dialogue roles is correct".
  4. Each tool_response turn immediately follows the assistant tool_call turn it answers — §B line 296: "tool response follows the function call".

  **Step R5 (emit)** — return `verdict` with the full violation list. A sample with any violation is dropped from the dataset (§2.3 line 110, DLV filters the data).

  Boundary conditions / special states:
  - **No tool calls in the dialog** (non-tool-use type): skip R2 and R4.1/R4.4; still apply R1, R3, R4.2/R4.3.
  - **Nested parameter types** (Alg-1 §2.1 line 60): R2.3 must recurse into `array`/`object` items when validating nested values against their sub-schemas.
  - **Missing optional parameters**: permitted — R2.2 only enforces `required` parameters.
  - **Multiple tool calls in one assistant turn** (parallel / dependent): apply R2 to each call independently; R4.4 checks that each call has a corresponding tool_response.

- **Inference / prediction procedure (REQUIRED)** —
  1. **Artifact / state load** — load the rule set (Table 4, §B line 296); load the candidate `DialogSample` produced by Alg-2.
  2. **Pre-check configuration** — inject the optional `AutoTokenizer` for the R3.2 length rule (or accept the `CHARS_PER_TOKEN` fallback) and the `SYSTEM_PROMPT_CONSTRAINTS` set for R4.2. No LLM call is made — §2.3 line 114 explicitly: "without the need for actual execution".
  3. **Rule application** — Steps R1–R4 in order; first violation short-circuits the aspect (but the full violation list is collected for logging).
  4. **Decision** — Step R5 emits pass/fail; failing samples are removed before the model verification layer (Alg-6).
  Each stage follows §2.3 lines 112–114 and §B Table 4 line 296.

- **Appendix cross-check** — Appendix B (Table 4, line 296) is the authoritative rule list; main body §2.3 lines 112–114 names only a subset ("for instance …", §2.3 line 114). `[NOTE: §2.3 line 114 explicitly says the procedures it lists are an example ("For instance"); the full rule set is in §B Table 4 line 296]`. Pseudocode follows §B Table 4 line 296 (the fuller source); no conflict between the two — the main body is a strict subset. Per addendum D3 the paper-silent thresholds (length, invalid-char set, mixed-language rule, necessary-fields set, completeness rule) are inferred faithfully and exposed as configurable constants.

---

### §2 / Alg-6 — Model Verification Layer (LLM-based, three sub-query experts)

- **File / function** — → `§5 / src/toolace/dlv/model_verifier.py::ModelVerifier`; expert agents `experts/hallucination.py`, `experts/consistency.py`, `experts/tool_response.py`.
- **Implemented in** — `src/toolace/dlv/model_verifier.py`; `src/toolace/dlv/experts/hallucination.py`; `src/toolace/dlv/experts/consistency.py`; `src/toolace/dlv/experts/tool_response.py`; `src/toolace/dlv/prompts.py`.
- **Paper citation** — §2.3 lines 116–124 (decomposition rationale line 116; three aspects lines 118–122; per-aspect expert agent line 124; "other verification prompts" line 124).
- **Method hyperparameters** —
  - Three model-verification aspects (fixed): {Hallucination Detection, Consistency Validation, Tool Response Check} — §2.3 lines 118–122.
  - Per-aspect expert agent — each "powered by an LLM" (§2.3 line 124); all three experts use the OpenAI-compatible client with default model **`deepseek-v4-flash`** (addendum D1 line 26 — Alg-6 is a generation/verification set of agents).
  - Expert sampling temperature = `0.2` — `[INFERRED — §2.3 line 116–124 gives no temperature; the verifier experts make factual binary judgments (fabricated? consistent? aligned?), where low temperature is the standard setting for deterministic, repeatable checking. Configurable constant `VERIFIER_TEMPERATURE` in `src/toolace/dlv/model_verifier.py`, §2.3 line 124]`.
  - Per-aspect prompt templates (Hallucination / Consistency / Tool Response) — reconstructed in `src/toolace/dlv/prompts.py`:
    - Hallucination template — `[INFERRED from §2.3, line 118 — "Identifies whether the values of input parameters in function calls are fabricated—not mentioned in either the user query or the system prompt"]`.
    - Consistency template — `[INFERRED from §2.3, line 120 — "Verifies that the responses can effectively complete the user's task and ensures the dialogue content adheres to the constraints and instructions in the user query and system prompt"]`.
    - Tool Response template — `[INFERRED from §2.3, line 122 — "Ensures that the simulated tool responses align with the API definition"]`.
  - Auxiliary repetition / meaningless-token prompt — reconstructed in `src/toolace/dlv/prompts.py::build_auxiliary_prompt` — `[INFERRED from §2.3, line 124 — "We also incorporate other verification prompts to eliminate repetitive responses and meaningless tokens in the data"]`. Two checks: (a) repetition — flag any response containing a single whitespace-delimited `REP_NGRAM = 8`-gram that occurs ≥`REP_MIN_REPEAT = 4` times; (b) meaningless tokens — flag any response containing a run of ≥`MEANINGLESS_RUN = 3` consecutive whitespace-delimited chunks that carry no alphanumeric character (punctuation/symbol noise) or that contain the Unicode replacement character U+FFFD. Both checks operate on **whitespace/character chunks, not model tokens**, so the experts need no tokenizer or vocabulary (`dlv/experts/*` depends only on `llm_client`, `prompts`, `schemas`); when the rule is borderline an LLM call adjudicates. `[INFERRED — §2.3 line 124 gives no mechanism or thresholds; an n-gram repetition threshold and a run-length noise threshold are the faithful defaults, and a character-level definition avoids inventing a "model vocabulary" the layer has no access to. Configurable in `src/toolace/dlv/experts/*`, §2.3 line 124]`.
  - Verifier decision aggregation rule = conjunctive: `pass = hallucination_ok ∧ consistency_ok ∧ tool_response_ok ∧ auxiliary_ok` — `[INFERRED — §2.3 line 116–124 states no aggregation rule; the natural reading of "decompose … into several sub-queries" with each aspect acting as a filter (each catches errors the others miss) is conjunctive — a sample must pass ALL aspects. Configurable `VERIFIER_AGGREGATION = "conjunctive"`, §2.3 line 116]`.
  - Verifier retry bound = `VERIFIER_MAX_RETRIES = 2` re-runs on ambiguous / un-parseable expert output before treating the aspect as fail (conservative) — `[INFERRED — §2.3 line 124 gives no retry bound; a small bounded retry handles stochastic LLM parsing failures. Configurable constant `VERIFIER_MAX_RETRIES`, §2.3 line 124]`.
  - Input decomposition: "decompose the model verification task into several sub-queries" (§2.3 line 116) — the decomposition granularity is the three aspects (one sub-query per aspect, §2.3 lines 118–122) plus the auxiliary sub-query.
- **Implementation-ready pseudocode (REQUIRED)** —

  Inputs:
  - `sample: DialogSample` — a sample that already passed Alg-5 (rule verification) (§2.3 line 116: this layer catches errors "that cannot be detected by the rule checker").
  - `gen_llm: LLMClient` — the single OpenAI-compatible generation client (default `deepseek-v4-flash`, addendum D1 line 26) shared by all three expert agents.
  - `system_prompt: str`, `api_pool_subset: list[ApiDef]`.

  Outputs:
  - `verdict: {"pass": bool, "aspect_verdicts": {Hallucination: bool, Consistency: bool, ToolResponse: bool, Auxiliary: bool}, "notes": list[str]}`.

  Numbered steps (§2.3 lines 116–124):

  **Step M1 (decompose)** — "decompose the model verification task into several sub-queries" (§2.3 line 116). Build four sub-queries, one per aspect + the auxiliary check.

  **Step M2 (Hallucination Detection)** — `hallucination_prompt = build_hallucination_prompt(sample)` — reconstructed template `[INFERRED from §2.3, line 118]`. Role: a hallucination auditor. Task: for each `(tool_call, param_value)`, decide whether the value is fabricated (not mentioned in the user query or system prompt); emit JSON `{"fabricated": bool, "reason": str}` per call. `resp = gen_llm.generate(hallucination_prompt, temperature=VERIFIER_TEMPERATURE, max_tokens=512, n=1)`; on un-parseable output, retry up to `VERIFIER_MAX_RETRIES = 2`, else treat as fail.

  **Step M3 (Consistency Validation)** — `consistency_prompt = build_consistency_prompt(sample)` — reconstructed template `[INFERRED from §2.3, line 120]`. Role: a task-completion auditor. Task: decide whether the responses effectively complete the user's task and adhere to the constraints/instructions in the user query and system prompt; emit JSON `{"consistent": bool, "reason": str}`. Same call/retry pattern as M2.

  **Step M4 (Tool Response Check)** — `tool_response_prompt = build_tool_response_prompt(sample)` — reconstructed template `[INFERRED from §2.3, line 122]`. Role: a tool-response auditor. Task: for each `(api, tool_response)`, decide whether the simulated response aligns with the API definition (returns schema, value plausibility); emit JSON `{"aligned": bool, "reason": str}` per pair. Same call/retry pattern.

  **Step M5 (auxiliary checks)** — "incorporate other verification prompts to eliminate repetitive responses and meaningless tokens in the data" (§2.3 line 124).
  1. Repetition check (rule-based, character level): flag any response containing a whitespace-delimited `REP_NGRAM = 8`-gram that occurs ≥`REP_MIN_REPEAT = 4` times.
  2. Meaningless-token check (rule + LLM, character level — no tokenizer required): flag any response containing a run of ≥`MEANINGLESS_RUN = 3` consecutive whitespace-delimited chunks with no alphanumeric character, or containing U+FFFD; if the rule is borderline, call `gen_llm.generate(build_auxiliary_prompt(sample), temperature=VERIFIER_TEMPERATURE, max_tokens=128, n=1)` for a final meaningless-vs-not verdict (`[INFERRED from §2.3, line 124]`).
  Emit `auxiliary_ok = not flagged`.

  **Step M6 (aggregate)** — combine the aspect verdicts conjunctively: `pass = hallucination_ok ∧ consistency_ok ∧ tool_response_ok ∧ auxiliary_ok` (`[INFERRED]`, see Method hyperparameters). Failing samples are dropped (§2.3 line 110, DLV filters).

  Boundary conditions / special states:
  - **Non-tool-use dialogs**: M2 and M4 are vacuous (no tool calls / responses to check) — return `hallucination_ok = True`, `tool_response_ok = True`; only M3 and M5 apply.
  - **Empty tool response** (tool agent returned nothing): M4 flags mis-alignment.
  - **Expert disagreement / ambiguous LLM output**: re-run the expert up to `VERIFIER_MAX_RETRIES = 2`; if still ambiguous, treat as fail (conservative).
  - **Repetition detector threshold** (M5): `REP_NGRAM = 8`, `REP_MIN_REPEAT = 4`, both over whitespace-delimited chunks.

- **Inference / prediction procedure (REQUIRED)** —
  1. **Artifact / state load** — load the OpenAI-compatible generation client (`model="deepseek-v4-flash"`, addendum D1 line 26); load the `DialogSample` that passed Alg-5.
  2. **Pre-inference configuration** — set `VERIFIER_TEMPERATURE = 0.2` (`[INFERRED]`).
  3. **Sub-query calls** — Steps M2–M4 (one `gen_llm.generate` call per aspect, per the decomposition in §2.3 line 116); M5 for auxiliary checks.
  4. **Aggregation** — Step M6 combines aspect verdicts conjunctively; failing samples are dropped (§2.3 line 110).
  5. **Post-processing** — emit the surviving dataset; "these results are all overseen by human experts" (§2.3 line 110) — human oversight is out of scope for automation.
  Each stage follows §2.3 lines 116–124.

- **Appendix cross-check** — main body §2.3 lines 116–124 is the sole source for this layer; no appendix expands it. The expert prompts are NOT in Appendix F (line 390 — its body shows only benchmark examples); per addendum D2 the templates are reconstructed faithfully in `src/toolace/dlv/prompts.py` and annotated `[INFERRED from §2.3, line 118/120/122/124 — "<quote>"]`.

---

## §5 — Implementation order

> Build order groups the pipeline into 4 phases. Files within a phase are ordered by dependency. Every `§2 / Alg-X` named in `Plan references` appears in that algorithm's `Implemented in` list, and vice-versa (symmetry rule). Per addendum D1, `src/toolace/llm_client.py` (Phase 1) wraps the `openai` SDK; per D1.1, `src/toolace/sdg/complexity.py` (Phase 3) depends on `transformers`+`torch` for the LOCAL evaluator `𝓜 = Qwen3-0.6B`.

#### Phase 1 — Shared infrastructure: config, OpenAI-compatible LLM client, data schemas, API pool I/O

`src/toolace/config.py`
- **Purpose** — single home for every paper-silent constant that addendum D3 requires to be "a named, configurable constant with a documented default", plus the `PipelineConfig` dataclass that `pipeline.py` consumes. Centralizing them keeps the ~25 inferred knobs auditable against the paper instead of scattered across 15 modules; each constant carries its `[INFERRED — …, §X line Y]` annotation as a comment at its definition site.
- **Public interface** —
  - TSS: `TSS_TEMPERATURE = 0.8`, `API_BUFFER_SIZE = 512`, `EVOLUTION_MAX_RETRIES = 4`, `MAX_TREE_DEPTH = 4`, `MAX_CHILDREN_PER_NODE = 16`, `INDICATOR_APPLICATION = "llm"`, `TARGET_API_COUNT = 26507`.
  - SDG: `SDG_AGENT_TEMPERATURE = 0.7`, `N_CONSISTENCY_VOTES = 3`, `SDG_VOTE_MAX_RETRIES = 2`, `TARGET_TURN_LENGTH = 8`, `API_SAMPLE_RANGE = (1, 5)`.
  - Complexity: `N_CALIB = 500`, `Q_LOWER = 0.90`, `Q_UPPER = 0.10`, `HARD_SPLIT_FRACTION = 0.10`, `FALLBACK_RANGE_QUANTILES = (0.40, 0.85)`, `LOGPROB_FLOOR = -50.0`, `COMPLEXITY_REDUCTION = "token_weighted"`.
  - Complication: `OSCILLATION_DAMPING = 0.5`, `MAX_COMPLICATION_ROUNDS = 3`, `ON_BUDGET_EXHAUSTED = "keep"`.
  - DLV: `NECESSARY_API_FIELDS`, `NECESSARY_TURN_FIELDS`, `MAX_RESPONSE_LENGTH = 2048`, `CHARS_PER_TOKEN = 4`, `INVALID_CHAR_SET`, `MIXED_LANG_MIN_SHARE = 0.10`, `SYSTEM_PROMPT_CONSTRAINTS`, `VERIFIER_TEMPERATURE = 0.2`, `VERIFIER_MAX_RETRIES = 2`, `VERIFIER_AGGREGATION = "conjunctive"`, `REP_NGRAM = 8`, `REP_MIN_REPEAT = 4`, `MEANINGLESS_RUN = 3`.
  - Client: `DEFAULT_MODEL = "deepseek-v4-flash"` (addendum D1 line 26), `LLM_SUPPORTS_N = None`, `EVALUATOR_MODEL = "Qwen/Qwen3-0.6B"` (addendum D1.1 line 47).
  - `@dataclass class PipelineConfig` — bundles the above, plus runtime paths (`raw_docs_path`, `real_apis_path`, `api_pool_path`, `out_path`), `base_url` / `api_key`, and the `finetune_fn` hook for Alg-3 Step C5.
- **Depends on** — none.
- **Consumed by** — every module (each imports its own constants from here rather than defining them locally).
- **Plan references** — —. (Constant/config module; realizes no algorithm, by the symmetry rule. Values and their `[INFERRED]` bases live with the algorithms in §2.)

`src/toolace/llm_client.py`
- **Purpose** — thin wrapper over the `openai` Python SDK exposing a uniform `LLMClient.generate(prompt, *, temperature, max_tokens, n, logprobs=None) -> list[GenerationResult]` used by EVERY generation / verification agent in the pipeline (Alg-1, Alg-2, Alg-4 directive surface, Alg-6). Per addendum D1, default model `deepseek-v4-flash`; the client is OpenAI-compatible (`base_url` / `api_key` configurable). It does NOT compute Eq. (1) — Eq. (1) lives in the LOCAL `transformers` evaluator (`src/toolace/sdg/complexity.py`).
- **Public interface** —
  - `class LLMClient: __init__(self, model: str = "deepseek-v4-flash", base_url: str | None = None, api_key: str | None = None, supports_n: bool | None = None)` — internally constructs `openai.OpenAI(base_url=base_url, api_key=api_key)`.
  - `generate(self, prompt: str, *, temperature: float, max_tokens: int, n: int = 1, logprobs: bool = False, top_logprobs: int | None = None) -> list[GenerationResult]` — maps to `client.chat.completions.create(model=self.model, messages=[{"role":"user","content":prompt}], temperature=temperature, max_tokens=max_tokens, n=n, logprobs=logprobs, top_logprobs=top_logprobs)`; returns one `GenerationResult` per requested sample. **`logprobs` is a bool on the chat endpoint** (`top_logprobs: int` carries the count) — the `logprobs: int` form belongs to the legacy completions endpoint.
  - **`n>1` fallback** — when `supports_n is False`, or when a first `n=k` request errors or returns `< k` choices, `generate` issues `k` sequential single-sample requests instead and caches the result in `supports_n`. Required because most OpenAI-compatible (non-OpenAI) endpoints do not honour server-side `n`, and Alg-2's consistency vote (§2.2.1 line 72) depends on getting `k` independent samples.
  - `@dataclass class GenerationResult: text: str; sampled_logprobs: list[float] | None`.
- **Depends on** — `openai` (§1); `src/toolace/config.py`.
- **Consumed by** — `src/toolace/tss/*`; `src/toolace/sdg/multi_agent.py`; `src/toolace/sdg/agents.py`; `src/toolace/dlv/model_verifier.py`; `src/toolace/dlv/experts/*`.
- **Plan references** — §1 / openai. (Shared infrastructure: used by every generation/verification §2 algorithm's LLM-invoking step, but does not itself realize any single algorithm — hence no `Alg-X` is named here, by the symmetry rule.)

`src/toolace/schemas.py`
- **Purpose** — typed data containers shared across the pipeline: `ApiDef` (name, description, parameters as JSON Schema, required, returns), `ToolCall`, `Turn`, `DialogSample`, `ComplexityGuidance`, `Verdict`, `AspectVerdict`.
- **Public interface** — `@dataclass ApiDef`, `@dataclass ToolCall`, `@dataclass Turn`, `@dataclass DialogSample`, `@dataclass ComplexityGuidance`, `@dataclass Verdict`, `@dataclass AspectVerdict`. JSON (de)serialization helpers `to_json` / `from_json`.
- **Depends on** — none.
- **Consumed by** — every other module (TSS, SDG, DLV).
- **Plan references** — —. (Shared data-container module: every §2 algorithm reads/writes these types, but the module does not realize any single algorithm — hence no `Alg-X` is named here, by the symmetry rule.)

`src/toolace/api_pool_io.py`
- **Purpose** — load / save the synthesized `api_pool` (list of `ApiDef`) and the `api_context_tree` produced by TSS, so SDG and DLV can consume them without re-running TSS.
- **Public interface** — `load_api_pool(path: str) -> list[ApiDef]`; `save_api_pool(api_pool, path: str) -> None`; `load_context_tree(path) -> ContextTree`; `save_context_tree(tree, path) -> None`.
- **Depends on** — `src/toolace/schemas.py`.
- **Consumed by** — `src/toolace/tss/synthesis.py` (writer); `src/toolace/sdg/api_sampler.py` (reader).
- **Plan references** — —. (Persistence helper for Alg-1's output consumed by Alg-2; does not itself realize either algorithm, by the symmetry rule.)

#### Phase 2 — TSS module (Alg-1): synthesize the API pool

`src/toolace/tss/api_context_tree.py`
- **Purpose** — the hierarchical API context tree (domain → functionality nodes) used to guide synthesis (§2.1 line 52; Appendix A / Figure 9).
- **Public interface** — `class ContextTree: insert_domain(name) -> Node`; `add_functionality(domain_node, name) -> Node`; `can_expand(node) -> bool` (enforces `MAX_TREE_DEPTH = 4` / `MAX_CHILDREN_PER_NODE = 16`, `[INFERRED, §2.1 line 54]`); `sample_subtree(rng) -> Subtree` (uniform-over-nodes root sampling, `[INFERRED, §2.1 line 56]`); `unique_functionalities(subtree) -> list[str]`; `Subtree.diversity_level -> int` (node count, §2.1 line 56).
- **Depends on** — `src/toolace/schemas.py`; `src/toolace/config.py`.
- **Consumed by** — `src/toolace/tss/speciation.py`; `src/toolace/tss/adaptation.py`.
- **Plan references** — §2 / Alg-1.

`src/toolace/tss/prompts.py`
- **Purpose** — holds the speciation & evolution prompt builders. Templates are reconstructed faithfully from the paper's prose per addendum D2 and annotated `[INFERRED from §2.1, line 54/58 — "<quote>"]` — NOT empty stubs.
- **Public interface** —
  - `build_speciation_prompt(doc: str) -> str` — `[INFERRED from §2.1, line 54 — "we prompt an agent powered by a frontier LLM to extract an API domain along with all possible API functionalities or use cases from each document"]`. Emits a role+task template that returns JSON `{"domain": str, "functionalities": list[str]}`.
  - `build_evolution_prompt(functionalities: list[str], diversity_level: int, example: ApiDef) -> str` — `[INFERRED from §2.1, line 58 — "An LLM is instructed to synthesize new APIs according to a sampled subtree of the API context tree and an API example. The generated definitions of new APIs are required to be clear and thorough"]`. Emits a role+task template that returns a JSON `ApiDef` realizing the functionalities at the requested breadth (`diversity_level`, §2.1 line 56), adapted to the example, with nested-type-permitting JSON Schema.
  - `build_indicator_prompt(api: ApiDef, indicators: list[str]) -> str` — `[INFERRED from §2.1, line 58 — "We then apply a set of diversity indicators, e.g., adding new functionalities or parameters, including additional constraints, mutating parameter type, and updating returned results, to diversify the generated APIs"]`. Emits a rewrite template that applies the named indicators coherently across `description` / `parameters` / `required` / `returns`.
  - `build_speciation_expansion_prompt(domain_name, parent_path) -> str` — `[INFERRED from §2.1, line 54 — "Children nodes of the context tree are recursively generated at each step"]`. Emits the per-node recursive-expansion prompt used by Step S1.1.3 to ask the LLM for child functionalities of an existing node; returns JSON `{"functionalities": list[str]}`.
  - `parse_api_def_json(text) -> ApiDef | None` / `parse_domain_functionalities(text) -> tuple[str | None, list[str]]` — defensive JSON extractors (strip code fences, find outermost `{...}`) used by `speciation.py` / `evolution.py` to recover the agent's JSON object from a possibly-fenced / prose-surrounded response.
- **Depends on** — `src/toolace/schemas.py`.
- **Consumed by** — `src/toolace/tss/speciation.py`; `src/toolace/tss/evolution.py`.
- **Plan references** — §2 / Alg-1.

`src/toolace/tss/speciation.py`
- **Purpose** — TSS Step S1: extract domains and functionalities from pretraining raw docs via the OpenAI-compatible client (`deepseek-v4-flash`); build the context tree (§2.1 lines 52–54).
- **Public interface** — `run_speciation(raw_docs: list[str], llm: LLMClient, temperature: float = TSS_TEMPERATURE) -> ContextTree`.
- **Depends on** — `src/toolace/llm_client.py`; `src/toolace/tss/api_context_tree.py`; `src/toolace/tss/prompts.py`; `src/toolace/schemas.py`.
- **Consumed by** — `src/toolace/tss/synthesis.py`.
- **Plan references** — §1 / openai; §2 / Alg-1.

`src/toolace/tss/adaptation.py`
- **Purpose** — TSS Step S2: sample a subtree and extract unique functionalities to define each API's domain and diversity level (§2.1 line 56). Subtree sampling = uniform-over-nodes root (`[INFERRED, §2.1 line 56]`).
- **Public interface** — `sample_adaptation(tree: ContextTree, rng) -> Subtree`.
- **Depends on** — `src/toolace/tss/api_context_tree.py`.
- **Consumed by** — `src/toolace/tss/synthesis.py`.
- **Plan references** — §2 / Alg-1.

`src/toolace/tss/evolution.py`
- **Purpose** — TSS Step S3: synthesize one new API from a sampled subtree + an example (via the OpenAI-compatible client at `deepseek-v4-flash`), apply the selected diversity indicators via a SECOND LLM rewrite pass (`INDICATOR_APPLICATION = "llm"`, `[INFERRED, §2.1 line 58]`), validate with `jsonschema.Draft7Validator.check_schema` under bounded retries `EVOLUTION_MAX_RETRIES = 4` (§2.1 line 58).
- **Public interface** — `evolve_one_api(subtree: Subtree, example_buffer: collections.deque[ApiDef], llm: LLMClient, temperature: float = TSS_TEMPERATURE, rng) -> ApiDef | None`; `apply_diversity_indicators(api: ApiDef, indicators: list[str], llm: LLMClient, rng) -> ApiDef` (LLM rewrite; `"programmatic"` mode retained as a configurable fallback for the two purely structural indicators).
- **Depends on** — `src/toolace/llm_client.py`; `src/toolace/tss/prompts.py`; `src/toolace/schemas.py`; `jsonschema` (§1).
- **Consumed by** — `src/toolace/tss/synthesis.py`.
- **Plan references** — §1 / openai; §1 / jsonschema; §2 / Alg-1.

`src/toolace/tss/synthesis.py`
- **Purpose** — TSS entry point: admit the collected `real_apis` (Step S0', §2.1 line 50), then orchestrate Speciation → (Adaptation → Evolution)* until the FULL pool reaches `target_api_count = 26507` (§Abstract line 9; §2.1 lines 48–60). Reads its constants from `config.py`.
- **Public interface** — `class ToolSelfEvolutionSynthesis: __init__(self, gen_llm: LLMClient, target_api_count: int = TARGET_API_COUNT, temperature: float = TSS_TEMPERATURE)`; `synthesize_api_pool(self, raw_docs: list[str], real_apis: list[ApiDef] = (), seed_examples: list[ApiDef] = ()) -> tuple[list[ApiDef], ContextTree]` — synthesizes `target_api_count - len(real_apis)` definitions and returns the merged pool; logs a deviation notice when `real_apis` is empty (§2.1 line 50 describes a mixed pool; the split is `[UNRESOLVED]`).
- **Depends on** — `src/toolace/tss/speciation.py`; `src/toolace/tss/adaptation.py`; `src/toolace/tss/evolution.py`; `src/toolace/tss/api_context_tree.py`; `src/toolace/schemas.py`; `src/toolace/api_pool_io.py`.
- **Consumed by** — the pipeline driver (`src/toolace/pipeline.py`, Phase 4).
- **Plan references** — §1 / openai; §1 / jsonschema; §2 / Alg-1 (Implemented-in owner).

#### Phase 3 — SDG module (Alg-2 / Alg-3 / Alg-4): generate complexity-guided dialogs

`src/toolace/sdg/api_sampler.py`
- **Purpose** — sample `k ∈ [1,5]` candidate APIs uniformly per dialog (§2.2.1 line 72; range `[INFERRED, §2.2.1 line 72]`).
- **Public interface** — `sample_apis(api_pool: list[ApiDef], dialog_type: str, rng) -> list[ApiDef]`.
- **Depends on** — `src/toolace/schemas.py`; `src/toolace/api_pool_io.py`.
- **Consumed by** — `src/toolace/sdg/multi_agent.py`.
- **Plan references** — §2 / Alg-2.

`src/toolace/sdg/prompts.py`
- **Purpose** — builders for the user / assistant / tool agent prompts and the structured-thinking scaffold (§2.2.1 line 72). Templates reconstructed faithfully per addendum D2 and annotated `[INFERRED from §2.2.1, line 72/74 — "<quote>"]` — NOT empty stubs.
- **Public interface** —
  - `build_user_init_prompt(apis, dialog_type, guidance) -> str` — `[INFERRED from §2.2.1, line 74 — "the user agent initiates a request related to the given sampled APIs"]`.
  - `build_user_continue_prompt(dialog, guidance) -> str` — `[INFERRED from §2.2.1, line 74 — "The generation process continues with the user agent querying again or responding to the assistant's question"]`.
  - `build_assistant_prompt(apis, dialog, complexity_guidance) -> str` — `[INFERRED from §2.2.1, line 72 — "The assistant agent addresses the user's queries equipped with the given APIs"]` + structured-thinking scaffold (`intent` / `tool_plan` / `action`) `[INFERRED from §2.2.1, line 72 — "A specialized and structured thinking process specifically designed for function calls is also applied to enhance the assistant's tool-calling decisions"]`.
  - `build_tool_exec_prompt(apis, tool_calls) -> str` — `[INFERRED from §2.2.1, line 72 — "The tool agent acts as the API executor, processing tool descriptions and input parameters provided by the assistant, and outputs the potential execution results"]`.
- **Depends on** — `src/toolace/schemas.py`.
- **Consumed by** — `src/toolace/sdg/agents.py`; `src/toolace/sdg/multi_agent.py`; `src/toolace/sdg/complication.py` (complication rewrites the user-agent instruction built here, realizing Alg-4 in `complication.py`).
- **Plan references** — §2 / Alg-2. (The user-agent prompt slot is also the surface Alg-4 rewrites, but the rewrite logic lives in `src/toolace/sdg/complication.py` — Alg-4's Implemented-in owner.)

`src/toolace/sdg/agents.py`
- **Purpose** — the three role-playing agents (UserAgent / AssistantAgent / ToolAgent), each wrapping the shared `LLMClient` (default `deepseek-v4-flash`, §2.2.1 line 72). AssistantAgent runs the `N_CONSISTENCY_VOTES = 3`-way majority-vote consistency check (`[INFERRED, §2.2.1 line 72]`) and decodes the 4-action decision space.
- **Public interface** —
  - `class UserAgent: __init__(llm, temperature = SDG_AGENT_TEMPERATURE)`; `initiate(apis, dialog_type, guidance) -> Turn`; `continue_(dialog, guidance) -> Turn`.
  - `class AssistantAgent: __init__(llm, temperature = SDG_AGENT_TEMPERATURE, n_votes = N_CONSISTENCY_VOTES)`; `decide(apis, dialog, guidance) -> AssistantAction` where `AssistantAction ∈ {CallAPI(tool_calls), AskInfo(question), Summarize(text), NoToolAnswer(text)}`.
  - `class ToolAgent: __init__(llm, temperature = SDG_AGENT_TEMPERATURE)`; `execute(apis, tool_calls) -> Turn` (the simulated tool response).
- **Depends on** — `src/toolace/llm_client.py`; `src/toolace/sdg/prompts.py`; `src/toolace/schemas.py`.
- **Consumed by** — `src/toolace/sdg/multi_agent.py`.
- **Plan references** — §1 / openai; §2 / Alg-2.

`src/toolace/sdg/multi_agent.py`
- **Purpose** — SDG entry for one dialog: drive the user → assistant → tool role-play loop until `TARGET_TURN_LENGTH = 8` (`[INFERRED, §2.2.1 line 74]`), producing one of the four dialog types (§2.2.1 lines 68–74). Owns `SDG_VOTE_MAX_RETRIES = 2`.
- **Public interface** — `class MultiAgentDialogGenerator: __init__(user, assistant, tool, target_turn_length = TARGET_TURN_LENGTH)`; `generate(self, apis, dialog_type, guidance=None, user_instruction: str | None = None) -> DialogSample` — `user_instruction` is the Alg-4 rewrite (Step G3) that replaces the base user-agent instruction on regeneration rounds; `None` on the first round.
- **Depends on** — `src/toolace/sdg/agents.py`; `src/toolace/sdg/api_sampler.py`; `src/toolace/sdg/prompts.py`; `src/toolace/schemas.py`.
- **Consumed by** — `src/toolace/pipeline.py` (Phase 4).
- **Plan references** — §1 / openai; §2 / Alg-2 (Implemented-in owner). (Consumes Alg-4's adjusted instruction via `src/toolace/sdg/complication.py`, but does not itself realize Alg-4.)

`src/toolace/sdg/complexity.py`
- **Purpose** — Alg-3: compute Eq. 1 mean-NLL complexity under the LOCAL evaluator `𝓜` (default `Qwen3-0.6B`, loaded via `transformers` — NOT the OpenAI-compatible API), calibrate `(lower_bound, upper_bound)`, emit `ComplexityGuidance` (§2.2.2 lines 80–102; addendum D1.1). Constants from `config.py`: `N_CALIB`, `Q_LOWER = 0.90` (high quantile of the MASTERED split), `Q_UPPER = 0.10` (low quantile of the TOO-HARD split), `HARD_SPLIT_FRACTION`, `FALLBACK_RANGE_QUANTILES`, `LOGPROB_FLOOR`, `COMPLEXITY_REDUCTION`.
- **Public interface** —
  - `compute_complexity_loss(model, tokenizer, x: str, y: str) -> float | None` (Eq. 1, VERBATIM; logit row `L_x + j - 1` scores response token `L_x + j` for `j = 0 … n_y-1` — see Alg-3 Step C3).
  - `reduce_sample(sample: DialogSample) -> list[tuple[str, str]]` — the `DialogSample → (x, y)` reduction (one pair per assistant turn), `[INFERRED, §2.2.2 lines 80–86]`.
  - `calibrate_complexity_range(model, tokenizer, prior_dataset, *, finetune_fn=None) -> tuple[float, float]` — faithful path fine-tunes a copy of `𝓜` to identify the "remains high after fine-tuning" split (§2.2.2 line 100); `finetune_fn=None` selects the documented `[APPROXIMATION]` fallback. Returns the range plus the reduction mode / path flag it was produced under.
  - `class ComplexityEvaluator: __init__(model, tokenizer, complexity_range, reduction=COMPLEXITY_REDUCTION)`; `evaluate(self, sample: DialogSample) -> ComplexityGuidance`.
- **Depends on** — `transformers` + `torch` (§1, the LOCAL evaluator — NOT `openai`; `torch.quantile` supplies the calibration quantiles); `src/toolace/schemas.py`; `src/toolace/config.py`.
- **Consumed by** — `src/toolace/sdg/complication.py`; `src/toolace/pipeline.py`.
- **Plan references** — §1 / transformers; §2 / Alg-3 (Implemented-in owner).

`src/toolace/sdg/complication.py`
- **Purpose** — Alg-4: rewrite the user-agent instruction based on the latest `ComplexityGuidance` (too simple → more complex; too complex → simpler) (§2.2.3 line 106). The appended directive is reconstructed `[INFERRED from §2.2.3, line 106 — "<quote>"]`. Constants from `config.py`: `OSCILLATION_DAMPING`, `MAX_COMPLICATION_ROUNDS = 3`, `ON_BUDGET_EXHAUSTED = "keep"`.
- **Public interface** — `class SelfGuidedComplication: __init__(base_user_instruction: str)`; `adjust(self, guidance: ComplexityGuidance) -> str` (Steps G1–G3, tracks the previous direction for the oscillation damping); `should_continue(self, guidance, round: int) -> bool` (the Step G4 loop predicate: `round < MAX_COMPLICATION_ROUNDS and not guidance.in_range and guidance.loss is not None`).
- **Depends on** — `src/toolace/schemas.py`; `src/toolace/config.py`; `src/toolace/sdg/prompts.py` (reads the base user-init prompt).
- **Consumed by** — `src/toolace/sdg/multi_agent.py` (UserAgent uses the adjusted instruction); `src/toolace/pipeline.py`.
- **Plan references** — §2 / Alg-4 (Implemented-in owner). (Output is consumed by Alg-2's user agent, but `complication.py` is not an Alg-2 realizer.)

#### Phase 4 — DLV module (Alg-5 / Alg-6) and pipeline driver

`src/toolace/dlv/rules/api_definition.py`
- **Purpose** — Rule R1 (API Definition Clarity): JSON-Schema compliance via `jsonschema.Draft7Validator.check_schema` + necessary-fields check (`NECESSARY_API_FIELDS = {name, description, parameters, required, returns}`, `[INFERRED, §B line 296]`) (§B line 296).
- **Public interface** — `check(api: ApiDef) -> RuleVerdict`.
- **Depends on** — `jsonschema` (§1); `src/toolace/schemas.py`; `src/toolace/config.py`.
- **Consumed by** — `src/toolace/dlv/rule_verifier.py`.
- **Plan references** — §1 / jsonschema; §2 / Alg-5.

`src/toolace/dlv/rules/executability.py`
- **Purpose** — Rule R2 (Function Calling Executability): API-name-in-tool-list, required-params-present, parameter pattern/type/enum match (incl. nested types) (§2.3 line 114; §B line 296).
- **Public interface** — `check(sample: DialogSample) -> RuleVerdict`.
- **Depends on** — `regex` / `re` (§1); `src/toolace/schemas.py`.
- **Consumed by** — `src/toolace/dlv/rule_verifier.py`.
- **Plan references** — §1 / regex; §2 / Alg-5.

`src/toolace/dlv/rules/dialog_correctness.py`
- **Purpose** — Rule R3 (Dialog Correctness): necessary-fields, response-length (`MAX_RESPONSE_LENGTH = 2048` **tokens**, `[INFERRED, §B line 296]`), invalid-chars (`INVALID_CHAR_SET`, `[INFERRED, §B line 296]`), mixed-language (`MIXED_LANG_MIN_SHARE = 0.10`, script shares via stdlib `unicodedata`, `[INFERRED, §B line 296]`), completeness (§B line 296).
- **Public interface** — `check(sample: DialogSample, *, max_response_length: int = MAX_RESPONSE_LENGTH, tokenizer=None) -> RuleVerdict` — `tokenizer` is the `AutoTokenizer` instance Alg-3 already loads for `𝓜`; when `None`, the length rule degrades to `len(content) / CHARS_PER_TOKEN` and records the approximation in the verdict (this module has no tokenizer of its own, so the injection is what gives `MAX_RESPONSE_LENGTH` a unit).
- **Depends on** — `src/toolace/schemas.py`; `src/toolace/config.py`; stdlib `unicodedata`; (optional, injected) `transformers.AutoTokenizer` (§1).
- **Consumed by** — `src/toolace/dlv/rule_verifier.py`.
- **Plan references** — §2 / Alg-5.

`src/toolace/dlv/rules/consistency.py`
- **Purpose** — Rule R4 (Data Sample Consistency): call/response API-name match, system-prompt format conflicts (the four `SYSTEM_PROMPT_CONSTRAINTS`: tool-list closure, call-format conformance, declared-language conformance, no-tool-use declaration — `[INFERRED, §B line 296]`), role ordering, tool-response-follows-call (§B line 296).
- **Public interface** — `check(sample: DialogSample, *, constraints = SYSTEM_PROMPT_CONSTRAINTS) -> RuleVerdict`.
- **Depends on** — `src/toolace/schemas.py`; `src/toolace/config.py`.
- **Consumed by** — `src/toolace/dlv/rule_verifier.py`.
- **Plan references** — §2 / Alg-5.

`src/toolace/dlv/rule_verifier.py`
- **Purpose** — Alg-5 entry: apply R1–R4 in sequence to each candidate `DialogSample`; drop samples with any violation (§2.3 lines 112–114; §B Table 4 line 296). Pure rule logic — no LLM call (§2.3 line 114).
- **Public interface** — `class RuleVerifier: __init__(max_response_length: int = MAX_RESPONSE_LENGTH, tokenizer=None, constraints = SYSTEM_PROMPT_CONSTRAINTS)`; `verify(self, sample: DialogSample) -> Verdict`. The `tokenizer` is passed straight through to the R3.2 length rule.
- **Depends on** — `src/toolace/dlv/rules/{api_definition,executability,dialog_correctness,consistency}.py`; `src/toolace/schemas.py`; `src/toolace/config.py`.
- **Consumed by** — `src/toolace/pipeline.py`.
- **Plan references** — §2 / Alg-5 (Implemented-in owner); §1 / jsonschema; §1 / regex.

`src/toolace/dlv/prompts.py`
- **Purpose** — builders for the three model-verifier expert prompts (Hallucination / Consistency / Tool Response) and the auxiliary repetition / meaningless-token prompt (§2.3 lines 118–124). Templates reconstructed faithfully per addendum D2 and annotated `[INFERRED from §2.3, line 118/120/122/124 — "<quote>"]` — NOT empty stubs.
- **Public interface** —
  - `build_hallucination_prompt(sample) -> str` — `[INFERRED from §2.3, line 118 — "Identifies whether the values of input parameters in function calls are fabricated—not mentioned in either the user query or the system prompt"]`.
  - `build_consistency_prompt(sample) -> str` — `[INFERRED from §2.3, line 120 — "Verifies that the responses can effectively complete the user's task and ensures the dialogue content adheres to the constraints and instructions in the user query and system prompt"]`.
  - `build_tool_response_prompt(sample) -> str` — `[INFERRED from §2.3, line 122 — "Ensures that the simulated tool responses align with the API definition"]`.
  - `build_auxiliary_prompt(sample) -> str` — `[INFERRED from §2.3, line 124 — "We also incorporate other verification prompts to eliminate repetitive responses and meaningless tokens in the data"]`.
- **Depends on** — `src/toolace/schemas.py`.
- **Consumed by** — `src/toolace/dlv/experts/*`; `src/toolace/dlv/model_verifier.py`.
- **Plan references** — §2 / Alg-6.

`src/toolace/dlv/experts/hallucination.py`
- **Purpose** — Alg-6 Step M2: Hallucination Detection expert agent (§2.3 line 118). Calls the OpenAI-compatible client (`deepseek-v4-flash`) with `VERIFIER_TEMPERATURE = 0.2` and `VERIFIER_MAX_RETRIES = 2`.
- **Public interface** — `class HallucinationExpert: __init__(llm, temperature = VERIFIER_TEMPERATURE)`; `check(sample) -> AspectVerdict`.
- **Depends on** — `src/toolace/llm_client.py`; `src/toolace/dlv/prompts.py`; `src/toolace/schemas.py`.
- **Consumed by** — `src/toolace/dlv/model_verifier.py`.
- **Plan references** — §1 / openai; §2 / Alg-6.

`src/toolace/dlv/experts/consistency.py`
- **Purpose** — Alg-6 Step M3: Consistency Validation expert agent (§2.3 line 120). Same client/temperature/retry as M2.
- **Public interface** — `class ConsistencyExpert: __init__(llm, temperature = VERIFIER_TEMPERATURE)`; `check(sample) -> AspectVerdict`.
- **Depends on** — `src/toolace/llm_client.py`; `src/toolace/dlv/prompts.py`; `src/toolace/schemas.py`.
- **Consumed by** — `src/toolace/dlv/model_verifier.py`.
- **Plan references** — §1 / openai; §2 / Alg-6.

`src/toolace/dlv/experts/tool_response.py`
- **Purpose** — Alg-6 Step M4: Tool Response Check expert agent (§2.3 line 122). Same client/temperature/retry as M2.
- **Public interface** — `class ToolResponseExpert: __init__(llm, temperature = VERIFIER_TEMPERATURE)`; `check(sample) -> AspectVerdict`.
- **Depends on** — `src/toolace/llm_client.py`; `src/toolace/dlv/prompts.py`; `src/toolace/schemas.py`.
- **Consumed by** — `src/toolace/dlv/model_verifier.py`.
- **Plan references** — §1 / openai; §2 / Alg-6.

`src/toolace/dlv/model_verifier.py`
- **Purpose** — Alg-6 entry: decompose verification into the three sub-queries (Steps M2–M4) + auxiliary checks (M5), aggregate verdicts conjunctively (M6) (§2.3 lines 116–124). Constants from `config.py`: `VERIFIER_TEMPERATURE = 0.2`, `VERIFIER_MAX_RETRIES = 2`, `REP_NGRAM = 8`, `REP_MIN_REPEAT = 4`, `MEANINGLESS_RUN = 3`, `VERIFIER_AGGREGATION = "conjunctive"` (all `[INFERRED, §2.3 lines 116–124]`). The M5 auxiliary checks operate on whitespace/character chunks, so no tokenizer is required anywhere in this layer.
- **Public interface** — `class ModelVerifier: __init__(hallucination_expert, consistency_expert, tool_response_expert)`; `verify(self, sample: DialogSample) -> Verdict`.
- **Depends on** — `src/toolace/dlv/experts/{hallucination,consistency,tool_response}.py`; `src/toolace/dlv/prompts.py`; `src/toolace/schemas.py`; `src/toolace/config.py`.
- **Consumed by** — `src/toolace/pipeline.py`.
- **Plan references** — §2 / Alg-6 (Implemented-in owner); §1 / openai.

`src/toolace/pipeline.py`
- **Purpose** — the end-to-end ToolACE driver: TSS (Alg-1) → SDG (the bounded Alg-2 → Alg-3 → Alg-4 cycle of Step G4) → DLV (Alg-5 then Alg-6). It wires the modules together and owns the Step G4 control flow (loop budget `MAX_COMPLICATION_ROUNDS`, `ON_BUDGET_EXHAUSTED = "keep"`), but contains no new algorithm of its own.
- **Public interface** — `class ToolACEPipeline: __init__(self, cfg: PipelineConfig)` (`PipelineConfig` is defined in `src/toolace/config.py`); `run(self) -> Dataset` where `Dataset` is the verified list of `DialogSample`, each carrying its final `loss` / `in_range` fields so downstream complexity stratification is possible.
- **Run order** — (1) `synthesize_api_pool(raw_docs, real_apis)` or load a cached pool; (2) `calibrate_complexity_range(𝓜, tokenizer, prior_dataset, finetune_fn=cfg.finetune_fn)` once; (3) per dialog, the Step G4 loop; (4) `RuleVerifier.verify` then `ModelVerifier.verify`, dropping violators; (5) persist. Human expert oversight (§2.3 line 110) is out of automation scope and is left as a manual review pass over the persisted output.
- **Depends on** — `src/toolace/config.py`; `src/toolace/tss/synthesis.py`; `src/toolace/sdg/multi_agent.py`; `src/toolace/sdg/complexity.py`; `src/toolace/sdg/complication.py`; `src/toolace/dlv/rule_verifier.py`; `src/toolace/dlv/model_verifier.py`; `src/toolace/api_pool_io.py`; `src/toolace/schemas.py`.
- **Consumed by** — the CLI entry point (`src/toolace/__main__.py`, optional).
- **Plan references** — —. (Pure orchestration: calls every §2 algorithm in order TSS → SDG → DLV, but realizes no algorithm itself — by the symmetry rule it names no `Alg-X`.)
