# Integration Review Log — `ToolACE` — Iteration 1

Fresh integration audit (iteration 1) of the implemented ToolACE method against
the paper. Ground truth: `paper.md` main body + `addendum.md` (USER REPRODUCTION
DIRECTIVE, authoritative) + the paper's full appendices (Appendix B = rule set /
Table 4; Appendix F = "Prompting Templates" containing only benchmark examples,
so agent prompts are reconstructed per addendum D2). Plan (`plan.md`) is a
navigation aid only; verdicts are decided by code-vs-paper, never code-vs-plan.

Scope: the paper's **method** (§2 + Appendix B). §3 Experiments, ablations,
benchmarks (Appendix C.1), training hyper-parameters (Table 5 / Appendix C.2),
evaluation metrics, baselines, and results tables are **out of scope** and are
NOT enumerated.

## Integration audit — algorithm & formula fidelity

**Expected algorithm count** (re-enumerated from the full in-scope paper source):
6 — Alg-1 TSS (§2.1), Alg-2 Multi-Agent Dialog Generation (§2.2.1), Alg-3 Data
Complexity Evaluation with Eq. (1) (§2.2.2), Alg-4 Self-Guided Complication
(§2.2.3), Alg-5 Rule Verification Layer (§2.3 + Appendix B / Table 4), Alg-6
Model Verification Layer (§2.3, three LLM expert agents + auxiliary checks).

**Expected shared-utility count** (re-enumerated from the full in-scope paper
source): 2 — (U1) the single OpenAI-compatible LLM client consumed by every
generation / verification agent (addendum D1, default `deepseek-v4-flash`); (U2)
the LOCAL `transformers` evaluator forward-pass that computes Eq. (1) per-token
log-probs (addendum D1.1, default `Qwen3-0.6B`). Both are consumed by ≥2
algorithms / call sites (U1 by Alg-1/2/4/6; U2 by Alg-3 scoring + Alg-3
calibration + the Alg-5 R3.2 token-length rule via the shared `AutoTokenizer`).

**Walk list (8 items)**: Alg-1 · Alg-2 · Alg-3 · Alg-4 · Alg-5 · Alg-6 · U1 (LLM
client) · U2 (local evaluator forward-pass).

### Enumeration completeness — common-miss list (MANDATORY scan)

Algorithm anchors — scanned all listed locations across main body + addendum +
appendices:
- §Method numbered steps / named components — §2.1 Speciation/Adaptation/Evolution
  (3 named steps → 1 algorithm, Alg-1); §2.2.1 three-agent role-play + 4-action
  space + consistency vote + structured thinking + turn loop (Alg-2); §2.2.2 Eq.
  (1) complexity evaluator + calibration (Alg-3); §2.2.3 dynamic instruction
  adjustment (Alg-4); §2.3 rule layer + model layer (Alg-5, Alg-6). **All hit,
  all walk-listed.**
- Appendix B / Table 4 — the full rule set (4 aspects × 14 rules). In scope as
  part of Alg-5; enumerated inside the Alg-5 mini-section. **Hit.**
- Appendix F — contains NO agent prompts (only BFCL/API-Bank benchmark examples,
  §F line 390 + paper lines 392–398); agent prompts reconstructed per addendum
  D2 and MUST NOT be flagged as gaps. **Acknowledged.**
- Borrowed algorithms — none (no "we use the X of [cite]" in §2). **N/A.**
- Footnotes defining operations/constants — none beyond what §2.2.2 already
  covers. **N/A.**
- Inference/training-loop recipes presented as method — the calibration
  fine-tune of §2.2.2 line 100 ("remains high after fine-tuning") IS part of the
  method (Alg-3 Step C5); it is NOT the experiment-loop SFT of Table 5
  (out-of-scope). **Covered inside Alg-3.**

Formula anchors — scanned:
- Numbered Eq. (1) (§2.2.2 lines 82–84) — the mean-NLL complexity. **Hit,
  walk-listed inside Alg-3.**
- Unnumbered inline equations — the bound definitions ("the associated loss
  serves as a reference lower/upper bound", §2.2.2 line 100). **Covered inside
  Alg-3 calibration.**
- Recursive/inline operator definitions — the diversity-indicator set
  (§2.1 line 58) and the 4 aspects × 14 rules (§B line 296). **Covered inside
  Alg-1 and Alg-5 respectively.**
- Equations inside table captions / figure captions — Figure 2's three
  complexity correlates are interpretation axes (not computed by the method);
  noted inside Alg-3 as "used to interpret, not compute". **Acknowledged.**

Cross-walk the plan: every `plan.md §2 / Alg-X` (Alg-1 through Alg-6) and every
plan-stated formula (Eq. 1 inside Alg-3; the 14 rules inside Alg-5; the
diversity indicators inside Alg-1) maps 1-to-1 to a walk-list item. No
`plan-extra` Orphan — the plan invents no anchor the paper does not state.

---

### Walkthrough — one mini-section per paper anchor

#### Paper anchor — Algorithm 1 — Tool Self-Evolution Synthesis (TSS)

##### Paper evidence

§2.1 lines 48–60. Three steps:
- **Speciation** (lines 52–54): "create a hierarchical API context tree to
  guide the synthesis process with possible API domains and functionalities";
  "we prompt an agent powered by a frontier LLM to extract an API domain along
  with all possible API functionalities or use cases from each document";
  **"Children nodes of the context tree are recursively generated at each step,
  with each node denoting a possible API functionality"**.
- **Adaptation** (line 56): "we sample a subtree and obtain unique functionalities
  from the API context tree for each individual API, so that different APIs
  possess distinct functionalities" — single node → easy purpose; more nodes →
  more domain-specific capabilities.
- **Evolution** (line 58): "An LLM is instructed to synthesize new APIs
  according to a sampled subtree of the API context tree and an API example.
  The generated definitions of new APIs are required to be clear and thorough.
  We then apply a set of diversity indicators, e.g., adding new functionalities
  or parameters, including additional constraints, mutating parameter type, and
  updating returned results, to diversify the generated APIs. We maintain an API
  example buffer containing various API examples. Iteratively, we sample an
  example from the buffer, adapt it to the current subtree of functionalities,
  and generate the next generation of the APIs."
- Pool composition (line 50): "incorporating both real and synthesized APIs.
  Beyond collecting real API data, we developed a Tool Self-Evolution Synthesis
  (TSS) module…" → real APIs admitted directly; TSS fills the rest. Pool size
  26,507 (Abstract line 9; Table 1 line 21).
- Nested types (line 60): "nested types including lists of lists or lists of
  dictionaries".
- Appendix A / Figure 9 (lines 285–288): example Entertainment subtree —
  illustrative only, no extra rule.

Paper-silent slots: real/synthesized split (line 50 states mixed, no ratio);
raw-docs corpus identity (line 54 sources from pretraining data, not released);
speciation recursion termination; example-buffer capacity; evolution retry
bound; indicator-application actor. All resolved per addendum D3 as configurable
constants with documented defaults and `[INFERRED]` annotations — not blockers.

##### Plan navigation aid

`plan.md §2 / Alg-1, lines 64–148` — full Speciation/Adaptation/Evolution
pseudocode (S0' real-API admission at 104–107; S1 speciation+recursive expansion
at 109–114; S2 subtree sampling at 116–120; S3 evolution with diversity
indicators + jsonschema retry at 122–136); `[INFERRED]` hyperparameters at 69–86.

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/toolace/tss/synthesis.py:77–200` | primary orchestrator (S0' + S2/S3 loop) |
| `src/toolace/tss/speciation.py:50–73, 104–145` | S1 speciation driver + `_expand_functionality` recursive expansion |
| `src/toolace/tss/adaptation.py:29–37` | S2 subtree sampling (delegates to `ContextTree.sample_subtree`) |
| `src/toolace/tss/evolution.py:68–141, 262–306` | S3 evolution + indicator application + `_is_valid_api_def` jsonschema validation |
| `src/toolace/tss/api_context_tree.py:193–209, 211–223, 94–109` | `sample_subtree` (uniform over nodes), `unique_functionalities`, `diversity_level` property |
| `src/toolace/tss/prompts.py:35–73, 76–112, 120–199, 207–274` | speciation / expansion / evolution / indicator prompt builders |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| Speciation recursively expands children (line 54) | `speciation.py:104–145` | `_expand_functionality` calls itself at line 142 for each newly proposed child after the LLM proposes sub-functionalities via `build_speciation_expansion_prompt`; `can_expand` enforces `MAX_TREE_DEPTH`/`MAX_CHILDREN_PER_NODE` (inferred, paper-silent) → recursion is genuine multi-level, not one-level → `match` |
| Speciation uses a frontier-LLM agent per document (line 54) | `speciation.py:82–88` | `llm.generate(build_speciation_prompt(doc), …)` extracts `{domain, functionalities}` per doc → `match` |
| Adaptation samples a subtree + unique functionalities (line 56) | `adaptation.py:29–37`; `api_context_tree.py:193–223` | `sample_subtree` picks a root uniformly over all nodes and returns the subtree rooted there; `unique_functionalities` deduplicates; `diversity_level` counts functionality nodes and is passed into the evolution prompt → `match` |
| Evolution synthesizes clear-and-thorough APIs from subtree + example (line 58) | `evolution.py:90–113`; `prompts.py:120–199` | `build_evolution_prompt(func_names, diversity_level, example)` instructs a JSON `ApiDef` realizing the functionalities at the requested breadth, adapted to the example, with nested-type-permitting JSON Schema; `rng.choice(list(example_buffer))` samples the example uniformly → `match` |
| Diversity indicators {new functionality, new parameter, new constraint, mutate type, update returns} applied (line 58) | `evolution.py:117–141, 149–162, 170–194`; `config.py:115–121` | `DIVERSITY_INDICATORS` is the verbatim 5-element tuple; `_select_indicators` picks `k≥1` uniformly; `apply_diversity_indicators` routes through `_apply_indicators_llm` (a SECOND `gen_llm.generate` pass via `build_indicator_prompt`) by default (`INDICATOR_APPLICATION="llm"`) → `match` |
| API example buffer maintained, sampled iteratively (line 58) | `synthesis.py:111, 198`; `evolution.py:93` | `deque(maxlen=API_BUFFER_SIZE)` (FIFO, capacity 512 inferred) seeded from `real_apis`/`seed_examples`; `rng.choice(list(example_buffer))` per iteration → `match` |
| Pool mixes real + synthesized APIs (line 50); target 26,507 | `synthesis.py:113–143, 80` | Step S0' schema-validates and admits `real_apis`, then computes `n_to_synthesize = max(0, target_api_count - len(api_pool))`; `target_api_count` defaults to `TARGET_API_COUNT = 26507` (`config.py:61`); deviation logged when `real_apis == []` → `match` |
| Nested types supported (line 60) | `evolution.py:177–187` (prompt); `dlv/rules/executability.py:189–211` (validation recurses into `array`/`object` items) | The evolution prompt mandates at least one `array`-of-`array`/`object` parameter; the R2.3 type check recurses into nested items → `match` |
| Pseudocode integrity — every paper formula implemented verbatim | `synthesis.py:163–198`; `evolution.py:96–114` | S2→S3 loop runs `while len(api_pool) < target_api_count and example_buffer`, with per-candidate validation and `EVOLUTION_MAX_RETRIES = 4` re-samples before discard (`config.py:83`); candidate name-deduped before append (`synthesis.py:192–193`) → `match` |
| Train-vs-eval divergence | N/A | TSS is a data-generation procedure, not a trained model; no train/eval flag applies → `match` (vacuous) |
| Inference / prediction procedure | `synthesis.py:89–200` | Stages present: artifact load (raw_docs + real_apis at line 113–143) → pre-run config (target count, temperature) → speciation run once → adaptation+evolution loop → post-processing (`jsonschema.Draft7Validator.check_schema` validation inside `_is_valid_api_def`, persist via `save_api_pool`) → `match` |
| Method-hyperparameter resolution | `config.py:61–121` | Every paper-named symbol (target count, indicator set) or paper-silent slot (recursion caps, buffer capacity, retry bound, indicator-application mode) resolves to a concrete value with `[INFERRED — …, §2.1 line X]` annotation → `match` |

**Status**: OK

---

#### Paper anchor — Algorithm 2 — Multi-Agent Dialog Generation

##### Paper evidence

§2.2.1 lines 68–74. Three agents (user, assistant, tool), each simulated by an
LLM. "One or more API candidates are sampled from our curated API pool and
present to the agents." Four dialog types (line 70): single, parallel,
dependent, non-tool-use. Assistant action space (line 72): {call the APIs,
request further information, summarize the tool feedback, provide non-tool-use
answer}. "each assistant action is generated multiple times, and only responses
with consistent decisions across multiple instances are adopted" (line 72). "A
specialized and structured thinking process specifically designed for function
calls is also applied to enhance the assistant's tool-calling decisions" (line
72). Tool agent "acts as the API executor, processing tool descriptions and
input parameters provided by the assistant, and outputs the potential execution
results" (line 72).

Loop (line 74): "the user agent initiates a request related to the given sampled
APIs. The assistant agent reviews the request and decides whether to call an API
or ask for additional information. If tool calls are required, the tool agent
will provide simulated results, **and the assistant agent will summarize the
results and present the user**. The generation process continues with the user
agent querying again or responding to the assistant's question until the target
turn length is reached."

The canonical function-calling turn order implied by line 74 is:
**assistant(call) → tool(results) → assistant(summary)** — the assistant first
emits the tool call, then the tool agent returns simulated results, then the
assistant summarizes those results for the user. (Appendix D / Figures 10–11,
paper lines 342–348, corroborate: each case lists `User → Assistant[tool_calls]`
as a single assistant turn carrying the calls, preceding any tool feedback.)

##### Plan navigation aid

`plan.md §2 / Alg-2, lines 152–221` — Steps A0 (sample APIs, 183), A1 (user
initiates, 185), A2 (assistant decides with `n_consistency_votes`-way majority
vote, 189–204), A2.4 (tool executes + unconditional summary turn, 197–201), A3
(user continues, 204); boundary conditions at 206–211; turn-termination at
`TARGET_TURN_LENGTH = 8` (165).

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/toolace/sdg/multi_agent.py:59–172` | Alg-2 entry; the role-play loop |
| `src/toolace/sdg/agents.py:76–127, 134–218, 226–254` | UserAgent / AssistantAgent (consistency vote + summarize) / ToolAgent |
| `src/toolace/sdg/api_sampler.py:30–85` | Step A0 sampler |
| `src/toolace/sdg/prompts.py:130–176, 184–228, 236–309, 317–352, 360–388` | user-init / user-continue / assistant(+scaffold) / tool-exec / summarize prompt builders |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| Three agents user/assistant/tool, each an LLM (line 72) | `agents.py:76, 134, 226` | All three classes present, each wrapping the shared `LLMClient` (default `deepseek-v4-flash`) → `match` |
| One or more API candidates sampled (line 72) | `api_sampler.py:69–85` | `k = rng.randint(API_SAMPLE_RANGE[0], …)` with `API_SAMPLE_RANGE = (1, 5)`; `non_tool_use` may draw `k=0` → `match` |
| Four dialog types (line 70) | `pipeline.py:68, 215` | `_DIALOG_TYPES = ("single", "parallel", "dependent", "non_tool_use")`; `rng.choice(_DIALOG_TYPES)` per dialog → `match` |
| Assistant action space = 4 actions (line 72) | `agents.py:262–313`; `schemas.py` `AssistantAction` union | `parse_assistant_action` decodes `call_api`/`ask_info`/`summarize`/`no_tool_answer` into `CallAPI`/`AskInfo`/`Summarize`/`NoToolAnswer` → `match` |
| Consistency vote: each action generated multiple times, consistent decisions adopted (line 72) | `agents.py:156–202` | `self.llm.generate(prompt, n=self.n_votes)` with `n_votes = N_CONSISTENCY_VOTES = 3`; majority threshold `ceil(n_votes/2)`; up to `SDG_VOTE_MAX_RETRIES = 2` re-sample rounds; returns `None` (discard dialog) on persistent disagreement → `match` |
| Structured thinking process for function calls (line 72) | `prompts.py:273–309` | `build_assistant_prompt` emits the `intent`/`tool_plan`/`action` scaffold `[INFERRED from §2.2.1, line 72]` BEFORE the action, matching "specialized and structured thinking process specifically designed for function calls" → `match` |
| Tool agent = API executor producing simulated results (line 72) | `agents.py:226–254`; `prompts.py:317–352` | `ToolAgent.execute` runs `build_tool_exec_prompt` and returns `Turn(role="tool", content=…, tool_responses=parse_tool_results(text))` → `match` |
| Loop until target turn length (line 74) | `multi_agent.py:125` | `while len(dialog) < self.target_turn_length` (`TARGET_TURN_LENGTH = 8`) → `match` |
| Tool turn order: assistant calls → tool provides results → assistant summarizes (line 74) | `multi_agent.py:137–148` | **Code emits `tool_turn` (line 142) BEFORE `assistant(call)` (line 144) and BEFORE `assistant(summary)` (line 146)**, producing the order `… → tool → assistant(call) → assistant(summary) → …`; the paper-required order (and the standard function-calling order corroborated by Appendix D Figures 10–11) is `assistant(call) → tool → assistant(summary)`; the code's order places the tool turn before the assistant tool-call turn that triggered it AND emits two consecutive assistant turns → `mismatch (gap #1)` |
| Non-tool-use path: assistant action turn IS the action text | `multi_agent.py:149–154` | `ask_info`/`summarize`/`no_tool_answer` map to a single assistant turn via `_assistant_text_turn` → `match` |
| User continues each loop iteration (line 74) | `multi_agent.py:160–164` | `self.user.continue_(dialog, guidance, user_instruction=…)` appended unless turn budget exhausted → `match` |
| Pseudocode integrity — paper-stated control flow implemented verbatim | `multi_agent.py:125–164` | Loop predicate, consistency-vote discard, unconditional summary emission, and user-continue are all present; ONLY the tool-turn ordering diverges (gap #1 above) → `mismatch (gap #1)` (same root cause) |
| Train-vs-eval divergence | N/A | Alg-2 is a data-generation procedure; no train/eval flag applies → `match` (vacuous) |
| Inference / prediction procedure | `multi_agent.py:84–172` | Stages present: artifact load (api_pool passed in) → pre-run config (dialog_type, temperatures, n_votes, target_turn_length) → sample APIs (caller-side) → role-play loop → emit `DialogSample` → `match` |
| Method-hyperparameter resolution | `config.py:128–160` | Every paper-named slot (4 dialog types, 3 agents, 4 actions) resolves directly; every paper-silent slot (SDG temperatures, vote count, retry bound, target turn length, API-sample range) resolves to a `[INFERRED — …, §2.2.1 line X]` annotated constant → `match` |

**Status**: FAIL

---

#### Paper anchor — Algorithm 3 — Data Complexity Evaluation (Eq. 1)

##### Paper evidence

§2.2.2 lines 76–102. Eq. (1) verbatim (lines 82–84):

> H_𝓜(x, y) = -(1/n_y) Σ_{i=1}^{n_y} log p(t_i | x, t_1, …, t_{i-1})

where `x` is the input query and `y = [t_1, …, t_{n_y}]` is the response with
`n_y` tokens (line 86). `𝓜` is "the LLM to be tuned" (line 80). "A higher loss
implies that the data sample (x, y) has been found harder to learn for the model
𝓜" (line 86).

Calibration (line 100): "we create a small, prior data set that spans various
levels of complexity. A data sample that is correctly generated by 𝓜 indicates
that the model has already mastered the corresponding tool usage case, and thus
this sample is unnecessary for further fine-tuning. The associated loss serves
as a reference lower bound for data complexity. Conversely, if the loss of a
data sample remains high after fine-tuning, it may indicate that the sample is
too complex for the model to learn, and this loss serves as a reference upper
bound."

Guidance emission (line 102): "Our evaluator provides the suitable complexity
range, along with the loss of the given data sample, as the guidance
information for the multi-agent generator."

Addendum D1.1 (authoritative): Eq. (1) stays VERBATIM; `𝓜` is a LOCAL
fine-tuned model loaded via `transformers` (`AutoModelForCausalLM` +
`AutoTokenizer`), default `Qwen3-0.6B`; Eq. (1) is computed by a LOCAL forward
pass and MUST NOT route through the OpenAI-compatible API.

##### Plan navigation aid

`plan.md §2 / Alg-3, lines 225–304` — Steps C1–C6 with verbatim Eq. (1)
pseudocode (C1 tokenize single-call boundary at 259; C2 forward at 261; C3
per-token log-prob with explicit off-by-one at 263–267; C4 mean NLL at 270; C5
calibrate bounds at 272–281; C6 emit guidance at 283–286); chat-template-aware
scoring note at 233; `DialogSample → (x, y)` reduction at 234; bound-quantile
direction at 238.

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/toolace/sdg/complexity.py:138–212` | `compute_complexity_loss` — Eq. (1) per-(x, y) pair |
| `src/toolace/sdg/complexity.py:263–298` | `reduce_sample` — `DialogSample → [(x, y), …]` one pair per assistant turn |
| `src/toolace/sdg/complexity.py:315–350` | `_aggregate_turn_losses` — token-weighted reduction (default) |
| `src/toolace/sdg/complexity.py:434–559` | `calibrate_complexity_range` — Step C5 (lower/upper bounds) |
| `src/toolace/sdg/complexity.py:586–646` | `ComplexityEvaluator` — Step C6 entry emitting `ComplexityGuidance` |
| `src/toolace/sdg/complexity.py:107–135` | `_render_prompt_text` — chat-template-aware prompt rendering with `enable_thinking=False` |
| `src/toolace/sdg/complexity.py:396–431` | `_greedy_decode_mastered` — Step C5.3 mastered-split check |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| Eq. (1): mean NLL of response tokens under 𝓜 (lines 82–84) | `complexity.py:138–212` | `compute_complexity_loss` tokenizes rendered `x + y` in one call, slices `n_y = full_len - L_x`, forward pass, takes `log_softmax` of rows `L_x-1 : L_x+n_y-1` and gathers log-probs of response tokens `L_x : L_x+n_y`, clamps each to `LOGPROB_FLOOR = -50.0`, returns `-(gathered.sum()/n_y)` — verbatim Eq. (1) → `match` |
| Off-by-one: row `p` predicts token `p+1`, so response token `L_x+j` is scored by row `L_x+j-1` | `complexity.py:203–206` | `pred_rows = logits[0, L_x - 1 : L_x + n_y - 1, :]` then `gather(1, resp_ids.unsqueeze(1))` with `resp_ids = input_ids[0, L_x : L_x + n_y]` — `j=0` reads the last prompt position predicting the first response token; `j=n_y-1` targets the last valid response index; no index runs past the sequence → `match` |
| Numerical stability: log_softmax (not log of softmax) | `complexity.py:204` | `F.log_softmax(pred_rows.float(), dim=-1)` → `match` |
| `n_y == 0` undefined → skip | `complexity.py:189–191` | returns `None` when `n_y <= 0` → `match` |
| 𝓜 = local fine-tuned model, NOT the API (addendum D1.1) | `complexity.py:138–212`; `pipeline.py:304–321` | `model` is the local `AutoModelForCausalLM` loaded via `transformers` in `pipeline._load_evaluator`; no OpenAI-client call anywhere in the Eq. (1) path → `match` |
| 𝓜 default `Qwen3-0.6B` (addendum D1.1 line 47) | `config.py:38`; `pipeline.py:317–320` | `EVALUATOR_MODEL = "Qwen/Qwen3-0.6B"`; `AutoModelForCausalLM.from_pretrained(model_id)` → `match` |
| Chat-template-aware scoring (𝓜 is a chat model) | `complexity.py:107–135, 179–181` | `_render_prompt_text` calls `tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)` when `x` is a list of chat messages; the rendered prompt is concatenated with `y` and tokenized as one string; only the response-token span is scored → `match` |
| `DialogSample → (x, y)` reduction (Eq. 1 defined on "a data sample of (x, y) pairs", line 80) | `complexity.py:263–298` | `reduce_sample` emits one `(x, y)` pair per assistant turn: `x` = system message + serialized prior turns (rendered as chat messages for `apply_chat_template`), `y` = serialized assistant-turn content (its `tool_calls` when calling APIs, else its text) → `match` |
| Token-weighted multi-turn aggregation | `complexity.py:315–342` | `_aggregate_turn_losses` (default `token_weighted`) computes `Σ_j(loss_j * n_y_j) / Σ_j n_y_j` — identical to Eq. (1) when `m=1`; same mode used for calibration (C5) and scoring (C6) → `match` |
| Calibration: mastered split = samples 𝓜 greedy-decodes correctly (line 100) | `complexity.py:396–431, 491–495` | `_greedy_decode_mastered` greedy-decodes 𝓜(x) with `do_sample=False` and exact-matches against `y`; `mastered_losses` collects the UNTUNED losses of those samples → `match` |
| Calibration: too-hard split = "remains high after fine-tuning" (line 100) — faithful path | `complexity.py:498–520` | When `finetune_fn` is supplied, briefly fine-tunes a COPY of 𝓜, re-scores the prior under the tuned copy, takes the top `HARD_SPLIT_FRACTION = 0.10` of POST-tuning losses, reads their bound off the UNTUNED losses (Step C6 uses untuned 𝓜) → `match` |
| Calibration: too-hard split — documented approximation fallback | `complexity.py:521–533` | When `finetune_fn is None`, substitutes top `HARD_SPLIT_FRACTION` of UNTUNED losses; logged as `[APPROXIMATION — NOT what Sec. 2.2.2 line 100 specifies]` — addendum-authorized documented deviation, not a blocker → `match` |
| Bound direction: range opens above mastered, closes below too-hard | `complexity.py:544–545` | `lower_bound = quantile(mastered_losses, Q_LOWER = 0.90)` (high quantile of the below-range split); `upper_bound = quantile(hard_losses, Q_UPPER = 0.10)` (low quantile of the above-range split); `lower >= upper` or empty split falls back to `FALLBACK_RANGE_QUANTILES = (0.40, 0.85)` and warns → `match` |
| Guidance emission (line 102) | `complexity.py:616–646` | `ComplexityEvaluator.evaluate` returns `ComplexityGuidance(loss, in_range, too_simple, too_complex, range)` consumed by Alg-4 and Alg-2 → `match` |
| Three complexity correlates (Figure 2) — interpretation axes, not computed | (none) | Paper states they are correlates validated by Figure 2 to justify using loss as the complexity measure; the method does not compute them — code does not compute them either → `match` (correctly not implemented) |
| Pseudocode integrity — every paper formula implemented verbatim | `complexity.py:138–212` | Eq. (1) reproduced verbatim with correct off-by-one, log_softmax, clamp, and `n_y`-denominator; no paraphrasing → `match` |
| Train-vs-eval divergence | `complexity.py:614`; `pipeline.py:321` | 𝓜 set to `.eval()` once on `ComplexityEvaluator` construction and in `_load_evaluator`; no dropout/BN divergence applies to a forward-pass-only evaluator → `match` |
| Inference / prediction procedure | `complexity.py:586–646, 138–212` | Stages present: artifact load (𝓜 + tokenizer + calibrated range) → pre-inference config (`.eval()`) → reduce + forward → Eq. (1) → emit guidance → `match` |
| Method-hyperparameter resolution | `config.py:166–221` | Every paper-named symbol (`n_y`, 𝓜) or paper-silent slot (`N_CALIB`, `Q_LOWER`, `Q_UPPER`, `HARD_SPLIT_FRACTION`, `FALLBACK_RANGE_QUANTILES`, `LOGPROB_FLOOR`, `COMPLEXITY_REDUCTION`) resolves to a `[INFERRED — …, §2.2.2 line X]` annotated constant; bound-direction choice documented → `match` |

**Status**: OK

---

#### Paper anchor — Algorithm 4 — Self-Guided Complication

##### Paper evidence

§2.2.3 lines 104–106. "After obtaining the complexity of the current data from
the evaluator, the user agent's instructions are dynamically adjusted. If the
data sample is too simple for the LLM, the user agent is instructed to generate
a more complex query — one that either requires additional APIs or diverges
further from the API description to increase complexity. Conversely, if the data
sample exceeds the LLM's capacity, the user agent is prompted to produce a
simpler query. In this way, the data generation process is continually adapted
to better match the model's performance level."

##### Plan navigation aid

`plan.md §2 / Alg-4, lines 308–374` — Steps G1 (decide direction, 334–337), G2
(rewrite instruction, 339–343), G3 (feedback into Alg-2, 345), G4 (closed-loop
control owned by `pipeline.py`, 347–358); `MAX_COMPLICATION_ROUNDS = 3`,
`ON_BUDGET_EXHAUSTED = "keep"`, `OSCILLATION_DAMPING = 0.5` (319–321).

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/toolace/sdg/complication.py:39–188` | `SelfGuidedComplication.adjust` (G1–G3) + `should_continue` (G4 predicate) |
| `src/toolace/pipeline.py:323–400` | `_generate_one_dialog` — owns the Step G4 loop wiring Alg-2 ↔ Alg-3 ↔ Alg-4 |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| too simple → user agent instructed to generate a more complex query (additional APIs or diverges further from API description) (line 106) | `complication.py:163–173` | When `guidance.too_simple`, `_decide_direction` returns `more_complex` and `_build_directive` returns "Generate a more complex query — one that either requires additional APIs or diverges further from the API description to increase complexity" `[INFERRED from §2.2.3, line 106]` → `match` |
| too complex → user agent prompted to produce a simpler query (line 106) | `complication.py:174–181` | When `guidance.too_complex`, direction `simpler`; directive "Produce a simpler query — reduce the number of APIs required and bring the query closer to the API description" `[INFERRED from §2.2.3, line 106]` → `match` |
| in range / unscorable → no adjustment | `complication.py:100–102, 122–125, 133–139` | `_decide_direction` returns `hold` when neither too_simple nor too_complex; `should_continue` returns False when `guidance.in_range` or `guidance.loss is None`; `adjust` returns `base_user_instruction` unchanged on `hold` → `match` |
| Continually adapted (line 106) — closed-loop control | `pipeline.py:368–393`; `complication.py:104–126` | The pipeline runs `sample = Alg-2.generate(...)` → `while round_idx < MAX_COMPLICATION_ROUNDS: guidance = evaluator.evaluate(sample); if in_range or loss None: break; instruction = complicator.adjust(guidance); sample = Alg-2.generate(..., user_instruction=instruction); round_idx += 1` — the loop regenerates the dialog (paper line 106 adjusts the user instruction, and the user query is turn 0) → `match` |
| Terminal policy: keep the last sample (inferred from line 106 + §3.3.2 line 163) | `pipeline.py:395–400` | `ON_BUDGET_EXHAUSTED = "keep"` retains the last sample with its final `loss`/`in_range` attached; `drop` would return `None` → `match` |
| Anti-oscillation damping (inferred) | `complication.py:154–162, 182–188` | When direction flips vs. previous round, directive wording is weakened by `OSCILLATION_DAMPING = 0.5` ("slightly more complex" / "slightly simpler") → `match` |
| Loop budget (inferred) | `pipeline.py:370`; `complication.py:120` | `MAX_COMPLICATION_ROUNDS = 3` bounds the regenerate-and-rescore rounds → `match` |
| Pseudocode integrity | `complication.py:74–102, 104–126`; `pipeline.py:370–393` | G1–G4 control flow matches the plan pseudocode; the directive is plain text appended to the base instruction, no LLM call inside Alg-4 → `match` |
| Train-vs-eval divergence | N/A | Alg-4 is pure control logic driven by Alg-3's output; no train/eval flag applies → `match` (vacuous) |
| Inference / prediction procedure | `pipeline.py:323–400` | Stages present: load calibrated range → decide direction → instruction rewrite → feedback to Alg-2 → `match` |
| Method-hyperparameter resolution | `config.py:228–250` | `OSCILLATION_DAMPING`, `MAX_COMPLICATION_ROUNDS`, `ON_BUDGET_EXHAUSTED` each carry `[INFERRED — …, §2.2.3 line 106]` annotation → `match` |

**Status**: OK

---

#### Paper anchor — Algorithm 5 — Rule Verification Layer

##### Paper evidence

§2.3 lines 110–114 + Appendix B / Table 4 (paper line 296). Four aspects:

- **API Definition Clarity** — (i) API definition complies with JSON Schema
  specifications; (ii) API definition contains all necessary fields.
- **Function Calling Executability** — (i) API name is in the tool list;
  (ii) all required parameters are provided; (iii) all the parameter formats
  and patterns match the API definition (via regular expressions, §2.3 line
  114).
- **Dialog Correctness** — (i) dialog contains all necessary fields;
  (ii) assistant's response is too long; (iii) invalid characters in responses;
  (iv) mixed-language responses; (v) response is complete.
- **Data Sample Consistency** — (i) API names in function call and tool
  response are consistent; (ii) format conflicts with the requirements defined
  in the system prompt; (iii) order of the dialogue roles is correct;
  (iv) tool response follows the function call.

§2.3 line 110: "these results are all overseen by human experts" (the human
oversight is out of automation scope per the plan). §2.3 line 114: "without the
need for actual execution" (the rule layer makes no LLM call).

##### Plan navigation aid

`plan.md §2 / Alg-5, lines 378–445` — Steps R1 (API Definition Clarity,
408–410), R2 (Function Calling Executability, 412–415), R3 (Dialog Correctness,
417–422), R4 (Data Sample Consistency, 424–428), R5 (emit verdict, 430);
necessary-fields set at 390; length threshold + tokenizer injection at 391;
invalid-char set at 392; mixed-language threshold at 393; completeness rule at
394; system-prompt-constraints set at 396.

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/toolace/dlv/rule_verifier.py:76–117` | Alg-5 entry; sequential R1→R2→R3→R4 application |
| `src/toolace/dlv/rules/api_definition.py:67–107` | R1.1 (Draft7Validator.check_schema) + R1.2 (necessary fields) |
| `src/toolace/dlv/rules/executability.py:68–116, 133–213` | R2.1 (API name in tool list) + R2.2 (required params present) + R2.3 (pattern/type/enum/nested match) |
| `src/toolace/dlv/rules/dialog_correctness.py:130–174, 182–213, 231–244, 282–309, 317–397` | R3.1–R3.5 (fields, length, invalid chars, mixed-language, completeness) |
| `src/toolace/dlv/rules/consistency.py:95–143, 151–242, 316–375, 383–432` | R4.1–R4.4 (call/response name match, system-prompt conflicts, role ordering, tool-response-follows-call) |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| R1.1 API definition complies with JSON Schema (Table 4) | `api_definition.py:67–76` | `Draft7Validator.check_schema(api.parameters)` AND `check_schema(api.returns)`; raises `SchemaError` → violation → `match` |
| R1.2 API definition contains all necessary fields (Table 4) | `api_definition.py:81–107` | `_missing_or_blank_fields` checks every name in `NECESSARY_API_FIELDS = (name, description, parameters, required, returns)` with type-awareness → `match` |
| R2.1 API name in the tool list (Table 4) | `executability.py:68–75` | `if api_name not in tool_names: violation` → `match` |
| R2.2 all required parameters provided (Table 4) | `executability.py:81–94` | `missing_required = [r for r in api.required if r not in arguments or arguments[r] is None]` → `match` |
| R2.3 parameter formats and patterns match the API definition (Table 4 + §2.3 line 114) | `executability.py:96–116, 174–187` | `re.fullmatch(pattern, value)` against each parameter's declared `pattern`; also enforces `type` (incl. nested array/object recursion at 189–211), `enum` (151–155) → `match` |
| R3.1 dialog contains all necessary fields (Table 4) | `dialog_correctness.py:130–174` | `_check_necessary_fields` validates `role` + `content` per turn; `tool_calls` only on assistant call turns; `tool_responses` only on tool turns → `match` |
| R3.2 assistant's response not too long (Table 4) | `dialog_correctness.py:182–213` | `_check_length` measures `len(tokenizer(content).input_ids)` when the evaluator tokenizer is injected, falling back to `len(content)/CHARS_PER_TOKEN = 4` otherwise; threshold `MAX_RESPONSE_LENGTH = 2048` → `match` |
| R3.3 no invalid characters (Table 4) | `dialog_correctness.py:231–244` | `_check_invalid_chars` flags C0/C1 control chars except `\t\n\r` plus U+FFFD → `match` |
| R3.4 no mixed-language responses (Table 4) | `dialog_correctness.py:282–309` | `_check_mixed_language` uses `unicodedata` to bucket primary scripts; flags iff ≥2 scripts each ≥`MIXED_LANG_MIN_SHARE = 0.10` share → `match` |
| R3.5 response is complete (Table 4) | `dialog_correctness.py:317–397` | `_check_completeness` flags unterminated code fence (odd count of ```), unterminated JSON/object (`last in "{["`), unterminated tool-call list (tail ending in `(,`) → `match` |
| R4.1 API names consistent between function call and tool response (Table 4) | `consistency.py:95–143` | `_check_call_response_names` matches each (call, response) pair by `api_name` → `match` |
| R4.2 no format conflicts with system-prompt requirements (Table 4) | `consistency.py:151–242` | `_check_system_prompt_conflicts` enforces the four `SYSTEM_PROMPT_CONSTRAINTS`: tool-list closure, call-format conformance, declared-language conformance, no-tool-use declaration → `match` |
| R4.3 order of dialogue roles is correct (Table 4) | `consistency.py:316–375` | `_check_role_order` requires first turn `user`; each `tool` turn immediately preceded by an `assistant` turn WITH `tool_calls` and immediately followed by an `assistant` turn → `match` (the rule itself is correct; note it will REJECT every tool-calling dialog Alg-2 currently emits because of gap #1, but the rule faithfully realizes the paper) |
| R4.4 tool response follows the function call (Table 4) | `consistency.py:383–432` | `_check_tool_response_follows_call` counts calls vs responses; flags if `n_calls != n_responses` OR `first_response_idx < first_call_idx` → `match` (rule itself is correct; same gap-#1 note) |
| Sequential application, drop on any violation (§2.3 line 110) | `rule_verifier.py:76–117` | Applies R1→R2→R3→R4, collects ALL verdicts (no short-circuit), `passed = all(rv.passed for rv in all_rule_verdicts)` (conjunctive); pipeline drops on `not passed` (`pipeline.py:233–235`) → `match` |
| No LLM call in the rule layer (§2.3 line 114) | `rule_verifier.py`; `rules/*.py` | Pure rule logic — no `gen_llm.generate` call anywhere in the rule modules → `match` |
| Pseudocode integrity — every paper rule implemented | (all R1.1–R4.4 sites above) | All 14 Table-4 rules map 1-to-1 to a code check; the Alg-5 entry is a faithful sequential realizer → `match` |
| Train-vs-eval divergence | N/A | Alg-5 is a rule checker; no train/eval flag applies → `match` (vacuous) |
| Inference / prediction procedure | `rule_verifier.py:76–117` | Stages present: load rule set + candidate sample → inject optional tokenizer → apply R1–R4 → emit pass/fail → `match` |
| Method-hyperparameter resolution | `config.py:257–325` | `NECESSARY_API_FIELDS`, `MAX_RESPONSE_LENGTH`, `CHARS_PER_TOKEN`, `INVALID_CHAR_SET`, `MIXED_LANG_MIN_SHARE`, `SYSTEM_PROMPT_CONSTRAINTS` each carry `[INFERRED — …, §B line 296]` annotation → `match` |

**Status**: OK

---

#### Paper anchor — Algorithm 6 — Model Verification Layer

##### Paper evidence

§2.3 lines 116–124. "we decompose the model verification task into several
sub-queries" (line 116). Three aspects (lines 118–122):
- **Hallucination Detection**: "Identifies whether the values of input
  parameters in function calls are fabricated — not mentioned in either the
  user query or the system prompt."
- **Consistency Validation**: "Verifies that the responses can effectively
  complete the user's task and ensures the dialogue content adheres to the
  constraints and instructions in the user query and system prompt."
- **Tool Response Check**: "Ensures that the simulated tool responses align
  with the API definition."
- "Each aspect is evaluated by an individual expert agent, powered by an LLM"
  (line 124). "We also incorporate other verification prompts to eliminate
  repetitive responses and meaningless tokens in the data" (line 124).

##### Plan navigation aid

`plan.md §2 / Alg-6, lines 449–507` — Steps M1 (decompose, 478), M2 Hallucination
(480), M3 Consistency (482), M4 Tool Response (484), M5 auxiliary repetition +
meaningless-token checks (486–489), M6 conjunctive aggregation (491); expert
temperature 0.2, retry bound 2, `REP_NGRAM = 8`, `REP_MIN_REPEAT = 4`,
`MEANINGLESS_RUN = 3` (457, 462, 497).

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/toolace/dlv/model_verifier.py:80–122` | Alg-6 entry; M2–M4 + M5 + M6 |
| `src/toolace/dlv/model_verifier.py:128–209` | `_check_auxiliary` + `_adjudicate_auxiliary` (M5) |
| `src/toolace/dlv/model_verifier.py:217–270` (per explore) | `_detect_repetition` + `_detect_meaningless_run` (rule-based, character-level) |
| `src/toolace/dlv/experts/hallucination.py:39–101` | M2 HallucinationExpert |
| `src/toolace/dlv/experts/consistency.py:38–82` | M3 ConsistencyExpert |
| `src/toolace/dlv/experts/tool_response.py:40–111` | M4 ToolResponseExpert |
| `src/toolace/dlv/prompts.py:174–210, 218–253, 261–295, 303–334` | hallucination / consistency / tool_response / auxiliary prompt builders |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| Decompose into several sub-queries (line 116) | `model_verifier.py:99–113` | Builds one sub-query per aspect (hallucination / consistency / tool_response) plus the auxiliary check → `match` |
| Hallucination Detection expert (line 118) | `hallucination.py:80–101`; `prompts.py:174–210` | `HallucinationExpert.check` runs `build_hallucination_prompt(sample)` and parses a `{fabricated, reason}` JSON verdict; retries up to `VERIFIER_MAX_RETRIES = 2` → `match` |
| Consistency Validation expert (line 120) | `consistency.py:73–82`; `prompts.py:218–253` | `ConsistencyExpert.check` runs `build_consistency_prompt(sample)` and parses `{consistent, reason}`; same retry pattern → `match` |
| Tool Response Check expert (line 122) | `tool_response.py:102–111`; `prompts.py:261–295` | `ToolResponseExpert.check` runs `build_tool_response_prompt(sample)` and parses `{aligned, reason}` per (api, response) pair → `match` |
| Each aspect by an individual expert agent powered by an LLM (line 124) | `experts/*.py`; `pipeline.py:129–134` | All three experts constructed with the shared `LLMClient` (default `deepseek-v4-flash`) at `VERIFIER_TEMPERATURE = 0.2` → `match` |
| Auxiliary prompts to eliminate repetitive responses + meaningless tokens (line 124) | `model_verifier.py:128–209, 217–270` | `_detect_repetition` flags any whitespace-delimited `REP_NGRAM = 8`-gram occurring ≥`REP_MIN_REPEAT = 4` times; `_detect_meaningless_run` flags runs of ≥`MEANINGLESS_RUN = 3` non-alphanumeric chunks or U+FFFD; borderline meaningless cases adjudicated by the auxiliary LLM via `build_auxiliary_prompt` → `match` |
| Aggregation (inferred conjunctive) | `model_verifier.py:115–116` | `passed = all(av.passed for av in aspect_verdicts)` — conjunctive across all 4 aspect verdicts → `match` |
| Prompts are real non-stub templates | `prompts.py:174–334` | Each builder returns a full role+task+instruction template annotated `[INFERRED from §2.3, line 118/120/122/124 — "<paper quote>"]` (per addendum D2 — Appendix F contains no agent prompts, so reconstruction is the faithful path; reconstructed prompts are NOT a gap) → `match` |
| Pseudocode integrity — every paper aspect implemented | `model_verifier.py:80–122` | M1–M6 control flow matches the plan pseudocode; failing samples dropped (`pipeline.py:236–239`) → `match` |
| Train-vs-eval divergence | N/A | Alg-6 is an LLM-call verification layer; no train/eval flag applies → `match` (vacuous) |
| Inference / prediction procedure | `model_verifier.py:89–122` | Stages present: load OpenAI-compatible client + sample that cleared Alg-5 → pre-inference config (`VERIFIER_TEMPERATURE = 0.2`) → sub-query calls M2–M4 + M5 → aggregate M6 → emit verdict → `match` |
| Method-hyperparameter resolution | `config.py:328–366` | `VERIFIER_TEMPERATURE`, `VERIFIER_MAX_RETRIES`, `VERIFIER_AGGREGATION`, `REP_NGRAM`, `REP_MIN_REPEAT`, `MEANINGLESS_RUN` each carry `[INFERRED — …, §2.3 line 124]` annotation → `match` |

**Status**: OK

---

#### Paper anchor — Shared utility — OpenAI-compatible LLM client

##### Paper evidence

Consumed by every generation / verification agent named in §2: the Alg-1
speciation/evolution agents ("an agent powered by a frontier LLM", §2.1 line 54;
"An LLM is instructed to synthesize new APIs", §2.1 line 58); the Alg-2
user/assistant/tool agents ("each simulated by an LLM", §2.2.1 line 72); the
Alg-4 directive surface (§2.2.3 line 106 — instruction rewrite consumed by
Alg-2's user agent); and the Alg-6 three verifier experts + auxiliary
adjudicator ("Each aspect is evaluated by an individual expert agent, powered by
an LLM", §2.3 line 124). Addendum D1 (authoritative): one OpenAI-compatible
client (`openai` SDK, `OpenAI(base_url, api_key)`), default model
`deepseek-v4-flash`; the `LLMClient.generate(prompt, *, temperature, max_tokens,
n, logprobs=None)` interface wraps the chat-completions endpoint; `n>1` is used
by Alg-2's consistency vote.

##### Plan navigation aid

`plan.md §1 / openai, lines 17–27` (version pin, usage summary, `n>1` fallback
required by Alg-2's vote); `plan.md §5`, `src/toolace/llm_client.py` entry at
`531–540`.

##### Code sites

- **Definition site**: `src/toolace/llm_client.py:61–292`
- **Call sites**:

| Call site (file:line range) | Calling algorithm / context |
|---|---|
| `src/toolace/tss/speciation.py:83–88` | Alg-1 speciation agent (per-doc + recursive expansion) |
| `src/toolace/tss/evolution.py:90–113, 170–194` | Alg-1 evolution (synthesis + diversity-indicator rewrite) |
| `src/toolace/sdg/agents.py:93–120, 171–202, 212–218, 244–254` | Alg-2 UserAgent / AssistantAgent (vote + summarize) / ToolAgent |
| `src/toolace/dlv/experts/hallucination.py:80–101` | Alg-6 M2 hallucination expert |
| `src/toolace/dlv/experts/consistency.py:73–82` | Alg-6 M3 consistency expert |
| `src/toolace/dlv/experts/tool_response.py:102–111` | Alg-6 M4 tool-response expert |
| `src/toolace/dlv/model_verifier.py:198–205` | Alg-6 M5 auxiliary adjudicator |
| `src/toolace/pipeline.py:101–106` | single shared client constructed once per pipeline run |

##### Match check

| Paper says | Caller | Call site | Code does | Check (with reason) |
|---|---|---|---|---|
| Single OpenAI-compatible client shared by all generation/verification agents (addendum D1) | Caller: all | `pipeline.py:101–106` | One `LLMClient(model=cfg.model, base_url, api_key, supports_n)` constructed in `ToolACEPipeline.__init__` and injected into every Alg-1/2/6 caller; Alg-4 makes no LLM call (pure control logic) → `match` |
| Default model `deepseek-v4-flash` (addendum D1 line 26) | Definition | `config.py:32`; `llm_client.py:73` | `DEFAULT_MODEL = "deepseek-v4-flash"`; `LLMClient.__init__(model: str = DEFAULT_MODEL, …)` → `match` |
| `generate(prompt, *, temperature, max_tokens, n, logprobs)` interface (addendum D1) | Definition | `llm_client.py:89–156` | `generate(self, prompt, *, temperature, max_tokens, n=1, logprobs=False, top_logprobs=None) -> list[GenerationResult]` wraps `client.chat.completions.create(model=…, messages=[{"role":"user","content":prompt}], temperature=…, max_tokens=…, n=…, logprobs=…, top_logprobs=…)` → `match` |
| `n>1` realizes Alg-2's k independent samples (consistency vote, §2.2.1 line 72) — with fallback when the endpoint rejects server-side `n` | Definition | `llm_client.py:112–156, 186–233` | When `supports_n is False` OR the `n=k` request errors OR returns `< k` choices, falls back to `k` sequential single-sample calls at the same temperature and caches the result in `supports_n` → `match` |
| `logprobs` is a bool on chat endpoint (`top_logprobs: int` carries the count) | Definition | `llm_client.py:96–98, 160–184` | `logprobs: bool = False`, `top_logprobs: Optional[int] = None`; `top_logprobs` passed only alongside `logprobs=True` → `match` |
| Definition integrity — formula / reduction / axis | Definition | `llm_client.py:255–292` | `_choice_to_result` normalizes `None`/empty content to `""`; `_extract_sampled_logprobs` reads `choice.logprobs.content[].logprob` (chat-endpoint shape) → `match` |
| This client does NOT compute Eq. (1) (addendum D1.1 — Eq. 1 is local) | Definition | `llm_client.py:13–17` | Module docstring + design: Eq. (1) lives in `sdg/complexity.py` via the local `transformers` forward pass; log-probs here are an optional diagnostic surface only → `match` |
| Suspect silent framework defaults | Definition | `llm_client.py:160–184` | `messages` always `[{"role":"user","content":prompt}]`; no silent `temperature=0`/`max_tokens` override; the wrapper passes the caller's `temperature`/`max_tokens` verbatim → `match` |
| Alg-1 callers pass `TSS_TEMPERATURE = 0.8` | Alg-1 | `speciation.py:83–88`; `evolution.py:90–113, 170–194` | Each call passes `temperature=self.temperature` defaulted to `TSS_TEMPERATURE` → `match` |
| Alg-2 callers pass `SDG_AGENT_TEMPERATURE = 0.7`; AssistantAgent vote uses `n=N_CONSISTENCY_VOTES` | Alg-2 | `agents.py:171–194` | `self.llm.generate(prompt, temperature=self.temperature, max_tokens=…, n=self.n_votes)` with `n_votes = N_CONSISTENCY_VOTES = 3` → `match` |
| Alg-6 callers pass `VERIFIER_TEMPERATURE = 0.2` | Alg-6 | `experts/*.py` (per explore) | Each expert calls `self.llm.generate(prompt, temperature=self.temperature, max_tokens=…, n=1)` with `temperature = VERIFIER_TEMPERATURE` → `match` |

**Status**: OK

---

#### Paper anchor — Shared utility — Local `transformers` evaluator forward-pass (Eq. 1 engine)

##### Paper evidence

§2.2.2 lines 80–86 name `𝓜` ("the LLM to be tuned") as the evaluator that
supplies the per-token probabilities in Eq. (1). Addendum D1.1 (authoritative):
`𝓜` is a LOCAL fine-tuned model loaded via `transformers`
(`AutoModelForCausalLM.from_pretrained` + `AutoTokenizer.from_pretrained`),
default `Qwen3-0.6B`; Eq. (1) is computed by a LOCAL forward pass over `x ++ y`
yielding logits → `log_softmax` → per-token log-prob of the `y` span; `𝓜` does
NOT route through the OpenAI-compatible API. Consumed by Alg-3 (scoring +
calibration) and by Alg-5 R3.2 (the length rule reuses the same `AutoTokenizer`
instance to count tokens, per plan §1).

##### Plan navigation aid

`plan.md §1 / transformers (+torch), lines 29–40` (version pin, usage summary
including `apply_chat_template` + `log_softmax` + `torch.quantile`);
`plan.md §2 / Alg-3`, `complexity.py` entry at `642–651`; R3.2 tokenizer
injection at `plan.md §2 / Alg-5, line 391` and `plan.md §5`,
`dialog_correctness.py` at `676–681`.

##### Code sites

- **Definition site**: `src/toolace/sdg/complexity.py:138–212` (`compute_complexity_loss` — the forward-pass engine)
- **Model load site**: `src/toolace/pipeline.py:304–321` (`_load_evaluator` — `AutoModelForCausalLM.from_pretrained` + `AutoTokenizer.from_pretrained`, default `EVALUATOR_MODEL = "Qwen/Qwen3-0.6B"`)
- **Call sites**:

| Call site (file:line range) | Calling algorithm / context |
|---|---|
| `src/toolace/sdg/complexity.py:374–386` (`_per_sample_complexity`) | Alg-3 — per-(x, y) scoring within `evaluate` and within calibration |
| `src/toolace/sdg/complexity.py:421–428` (`_greedy_decode_mastered`) | Alg-3 — calibration mastered-split check (`model.generate(do_sample=False)`) |
| `src/toolace/sdg/complexity.py:502–513` (calibration faithful path) | Alg-3 — re-scoring under the fine-tuned copy |
| `src/toolace/pipeline.py:208` | Alg-5 R3.2 — the same `AutoTokenizer` injected into `RuleVerifier` for token-counting |

##### Match check

| Paper says | Caller | Call site | Code does | Check (with reason) |
|---|---|---|---|---|
| 𝓜 loaded locally via `transformers` (addendum D1.1) | Definition (load) | `pipeline.py:315–320` | `AutoTokenizer.from_pretrained(model_id)` + `AutoModelForCausalLM.from_pretrained(model_id)` with `model_id = cfg.evaluator_model or EVALUATOR_MODEL`; no OpenAI-client call → `match` |
| 𝓜 default `Qwen3-0.6B` (addendum D1.1 line 47) | Definition (load) | `config.py:38`; `pipeline.py:317` | `EVALUATOR_MODEL = "Qwen/Qwen3-0.6B"` → `match` |
| Forward pass over `x ++ y` → logits → `log_softmax` → per-token log-prob of the `y` span (addendum D1.1) | Definition | `complexity.py:196–206` | `with torch.no_grad(): logits = model(input_ids=input_ids).logits`; `pred_rows = logits[0, L_x-1 : L_x+n_y-1, :]`; `log_probs = F.log_softmax(pred_rows.float(), dim=-1)`; `gathered = log_probs.gather(1, resp_ids.unsqueeze(1)).squeeze(1)` → `match` |
| Single-call tokenization of `x ++ y` with response-span slicing | Definition | `complexity.py:179–188` | `prompt_ids = tokenizer(prompt_text).input_ids`; `full_ids = tokenizer(prompt_text + y).input_ids`; `n_y = len(full_ids) - len(prompt_ids)` → `match` |
| Chat-template-aware rendering when 𝓜 is a chat model (Qwen3) | Definition | `complexity.py:107–135` | `_render_prompt_text` routes a list of chat messages through `tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)` before concatenation with `y` → `match` |
| `.eval()` mode for the forward pass | Definition | `complexity.py:614`; `pipeline.py:321` | `self.model.eval()` on `ComplexityEvaluator` construction; `_load_evaluator` also calls `.eval()` → `match` |
| Same `AutoTokenizer` injected into Alg-5 R3.2 length rule | Alg-5 | `pipeline.py:208`; `dialog_correctness.py:182–213` | After loading the evaluator, the pipeline re-builds `RuleVerifier(tokenizer=self._evaluator_tokenizer)` so R3.2 counts tokens in 𝓜's vocabulary; falls back to `len(content)/CHARS_PER_TOKEN` only when no tokenizer is injected → `match` |
| Definition integrity — no silent framework defaults | Definition | `complexity.py:196–212` | `F.log_softmax(…, dim=-1)` (dim explicit); `.float()` upcast before softmax for fp16 stability; `clamp(min=LOGPROB_FLOOR)` explicit; `gather` index dtype `long`; no `reduction='mean'` reliance (the mean is computed by hand as `-gathered.sum()/n_y`) → `match` |
| Suspect silent framework defaults (eval-mode dropout/BN) | Definition | `complexity.py:614` | 𝓜 set to `.eval()` so dropout/BN are in eval mode during the forward pass → `match` |
| Calibration re-uses the same local engine | Alg-3 (calibration) | `complexity.py:498–520` | The faithful path fine-tunes a COPY of 𝓜 via the caller-supplied `finetune_fn` and re-runs `_per_sample_complexity` (same forward-pass engine) under the tuned copy → `match` |

**Status**: OK

---

### Blocker summary

Every `mismatch (gap #N)` / `missing-in-code (gap #N)` Match-check row becomes
one row here. Each row carries the `Plan position` field.

| # | Category | Type | Plan position | Code site | Paper cite | Description |
|---|---|---|---|---|---|---|
| 1 | [ALGORITHM] | correctness | `plan.md §2 / Alg-2, lines 197–201` — "Append the assistant's follow-up summarization turn (action == summarize the tool feedback). This turn is emitted unconditionally rather than re-entering the 4-action vote, because §2.2.1 line 74 fixes the control flow at this point: 'the tool agent will provide simulated results, and the assistant agent will summarize the results and present the user'" | `src/toolace/sdg/multi_agent.py:141–146` | §2.2.1 lines 72–74 — "If tool calls are required, the tool agent will provide simulated results, and the assistant agent will summarize the results and present the user" (also Appendix D Figures 10–11, paper lines 342–348, where the assistant tool-call turn precedes any tool feedback) | Tool-turn ordering is reversed. The code emits `tool_turn` (line 142) BEFORE the assistant's tool-call turn `_assistant_call_turn(action)` (line 144) and BEFORE the summary turn (line 146), producing the order `… → tool → assistant(call) → assistant(summary) → …`. The paper-required (and standard function-calling) order is `assistant(call) → tool → assistant(summary)`. Consequences: (a) the tool turn is placed before the assistant tool-call turn that triggered it, contradicting §2.2.1 line 74; (b) two consecutive assistant turns (call + summary) break canonical role alternation; (c) the project's own Alg-5 R4.3 (`consistency.py:343–362`) requires a `tool` turn to be immediately preceded by an `assistant` turn WITH `tool_calls` — the emitted order violates this on every tool-calling dialog; Alg-5 R4.4 (`consistency.py:422–432`) also fires because `first_response_idx < first_call_idx`. Net effect: every tool-calling dialog (3 of the 4 dialog types: single/parallel/dependent) is rejected at the rule layer, leaving only `non_tool_use` dialogs in the verified dataset. The fix is to swap lines 142 and 144: append `_assistant_call_turn(action)` first, then `tool_turn`, then the summary turn. |

**Orphan findings** (no code-site row — recorded but do not block):

| Code site | Description |
|---|---|
| (none) | No `plan-extra` Orphan: every plan §2 anchor maps to a paper anchor; no dead/unreached code site was found in the method modules. |

**Blocker count**: 1

---

VERDICT: FAIL — 1 blocker, the method implementation is NOT complete
