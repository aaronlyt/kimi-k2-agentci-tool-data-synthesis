# Addendum — ToolACE (USER REPRODUCTION DIRECTIVE)

This file is **user-supplied reproduction context** for paper `ToolACE` (arXiv 2409.00920).
It resolves paper-silent slots with authoritative, user-authorized choices. The
plan-builder MUST incorporate these, and the plan-auditor / integration-auditor
MUST treat them as authoritative ground truth alongside `paper.md` — values set
here are NOT "invented defaults" and must NOT be flagged as `incorrect` /
`unverifiable` blockers merely because `paper.md` does not name them.

The paper's *method* (§2, Appendix B, Appendix F) is implemented faithfully; this
addendum only fills the slots the paper leaves silent.

---

## D1 — LLM client: OpenAI-compatible API, default model `deepseek-v4-flash`

Every **generation / verification** LLM invocation in the pipeline — Alg-1
speciation/evolution agents, Alg-2 user/assistant/tool agents, and Alg-6's three
verifier experts — goes through a **single OpenAI-compatible API client** (default
model `deepseek-v4-flash`). The Alg-3 **complexity-evaluator model `𝓜` is a
SEPARATE LOCAL fine-tuned model** loaded via `transformers` (see D1.1) — it does
NOT use the API.

- Client: the `openai` Python SDK (`openai>=1.x`), `OpenAI(base_url=<configurable>,
  api_key=<configurable>)`, exposing chat-completions-style calls.
- **Default model id: `deepseek-v4-flash`** (configurable at runtime; the user
  names this model explicitly).
- The `LLMClient.generate(prompt, *, temperature, max_tokens, n, logprobs=None)`
  interface wraps the OpenAI-compatible chat/completions endpoint; `n>1` maps to
  the API's `n` parameter (used by the consistency-vote step); `logprobs` exposes
  token log-probabilities.
- §1 packages: ADD an `openai` SDK subsection (OpenAI-compatible client for all
  generation / verification agents, default `deepseek-v4-flash`). KEEP a
  `transformers` subsection (and `torch`) — it loads the LOCAL evaluator model `𝓜`
  (default `Qwen3-0.6B`) used by Alg-3's forward-pass log-probs (see D1.1). `vllm`
  is optional — drop it from §1 unless explicitly used to serve the local
  evaluator.

### D1.1 — Alg-3 (Eq. 1 complexity loss) uses a LOCAL fine-tuned model, NOT the API

Eq. (1) requires EXACT per-token log-probabilities `log p(t_i | x, t_1,…,t_{i-1})`
of the response `y` under model `𝓜`. To obtain these reliably (logprob of an
arbitrary fixed target continuation), `𝓜` MUST be a **local model loaded via
`transformers`** (`AutoModelForCausalLM` + `AutoTokenizer`) — NOT the
OpenAI-compatible API.

- **Evaluator model `𝓜` = a local fine-tuned LLM; default `Qwen3-0.6B`** (e.g.
  `Qwen/Qwen3-0.6B`). It is the paper's "the LLM to be tuned" (§2.2.2 line 80).
  Loaded with `AutoModelForCausalLM.from_pretrained(...)` +
  `AutoTokenizer.from_pretrained(...)`; a forward pass over `x ++ y` yields logits
  → `log_softmax` → the per-token log-prob of the `y` span.
- Eq. (1) stays VERBATIM: `H_𝓜(x,y) = -(1/n_y) Σ_{i=1}^{n_y} log p(t_i | x, t_<i)`,
  the mean negative log-prob over the `y` span. This is exactly the ORIGINAL plan's
  mechanism (local `transformers` forward pass) — **Alg-3 does NOT switch to the
  API.** `𝓜` is local; only the generation / verification agents (Alg-1, Alg-2,
  Alg-6) use the OpenAI-compatible API (`deepseek-v4-flash`).
- The complexity-range calibration (Step C5) uses the same local `𝓜` + a small
  prior dataset.
- Do NOT route Eq. 1 through the OpenAI-compatible API; do NOT mark the local
  forward pass as out of scope.

---

## D2 — Paper-silent prompts & related: INFER faithfully from the paper (no official repo)

The paper's Appendix F ("Prompting Templates", paper.md line 390) contains **no**
agent prompts (only benchmark examples). Per the user directive, the plan-builder
must **reconstruct faithful prompt templates from the paper's own prose** rather
than leave them as bare `[UNRESOLVED]` placeholders, and must NOT fetch an
official repo.

Applies to all agent prompts and the structured-thinking scaffold:
- Alg-1: speciation prompt, evolution prompt.
- Alg-2: user-init prompt, user-continue prompt, assistant prompt (+ structured
  thinking scaffold), tool-execution prompt.
- Alg-4: complication instruction-rewrite directive.
- Alg-6: hallucination / consistency / tool-response expert prompts; auxiliary
  repetition / meaningless-token prompt.

Resolution rule for each:
- Anchor the reconstruction on the paper sentence(s) that describe what the agent
  does (e.g. tool agent: §2.2.1 line 72 — "acts as the API executor, processing
  tool descriptions and input parameters provided by the assistant, and outputs
  the potential execution results"). Write a faithful role+task+instruction
  template that realizes exactly that behavior.
- Annotate each reconstructed template: `[INFERRED from §X, line Y — "<paper quote>"]`.
- These are real, runnable templates in `prompts.py` builder functions — NOT empty
  stubs. They run end-to-end; only their exact wording is reconstructed.

## D3 — Other paper-silent items: infer faithful defaults, keep configurable

For the remaining paper-silent scalars / sets (sampling temperatures, rule
thresholds such as max response length / invalid-char set / mixed-language rule /
necessary-fields set, consistency-vote count, `target_turn_length`, API-sample
count, retry bounds, complexity-range calibration-dataset construction, buffer /
subtree sampling distributions, verifier aggregation rule):

- Infer a faithful default wherever the paper's described behavior implies one
  (annotate `[INFERRED — <basis>, §X line Y]`); otherwise expose as a named,
  configurable constant with a documented default + the search target retained.
- Reserve bare `[UNRESOLVED — search target: …]` ONLY for items the paper
  genuinely cannot answer even by inference.
- Never drop a method component, formula, or rule to avoid resolving a slot.

---

## Scope reminder (unchanged)

`paper.md` §3 (Experiments), ablations, benchmarks (§C.1), and training
hyper-parameters (Table 5 / §C.2) remain OUT OF SCOPE — method only.
