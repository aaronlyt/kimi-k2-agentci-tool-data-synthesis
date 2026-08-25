# Plan — `normal_data_construction`: implement the Normal half of Alg-9

> Fills the largest coverage gap in the repo: ACEBench **§3.1.1 (lines 58–62) Normal-data
> construction** — currently only the Special builders + a `[UNRESOLVED]` 3-agent stub exist in
> `src/data/construction.py`. The two methods ACEBench cites are reproduced faithfully:
> **ToolACE** (arXiv 2409.00920, Liu et al. 2024 / ICLR 2025) for **API synthesis**, and
> **ToolFlow** (arXiv 2410.18447, Wang et al. 2024 / NAACL 2025) for **graph-based candidate
> sampling** + the **3-agent dialogue protocol**.

Backing extraction notes (implementation-grade, with verbatim pseudocode/schemas/rules) and
source PDFs are persisted in the repo: `refs/notes_toolace.md`, `refs/notes_toolflow.md`,
`refs/ToolACE_2409.00920.pdf`, `refs/ToolFlow_2410.18447.pdf`.

---

## 1. What ACEBench §3.1.1 requires (the spec we must meet)

Verbatim from `paper.md` §3.1.1:

> **(1) API Synthesis.** We use real APIs … as reference … synthetic APIs … **a self-evolution
> approach by building a hierarchical API context tree** … (Liu et al., 2024b). Initially, we
> extract relevant information from technical documents to guide the API generation. As the
> process progresses, the context tree is gradually expanded …
>
> **(2) Dialogue Construction.** … **three to six candidate APIs are selected for each evaluation
> instance**. For most cases, APIs are chosen randomly. However, for instances requiring specific
> functionality (e.g., similar APIs or multi-turn scenarios), **advanced methods, including
> graph-based sampling (Wang et al., 2024d)**, are used. Simple cases … use a **template-based
> generation** … We employ a **multi-agent dialogue pipeline** for more complex scenarios, where
> **three agents (user, assistant, and tool)** … Both pipelines are supported by **carefully
> hand-crafted examples**.

Normal subcategories (§A.1): **Single-Turn, Multi-Turn, Similar APIs, Preference, Atom**
(number / enum / list / bool / object).

So Alg-9's Normal half = **(A) synthesize an API pool** → **(B) pick 3–6 candidate APIs per
instance** (random or graph-based) → **(C) generate a dialogue** (template for simple, 3-agent for
complex) → **(D) hand off to the existing Automated Quality Inspection** (`src/data/quality.py`).

---

## 2. Fidelity posture (what is faithful vs. substituted)

| Mechanism | Source | Reproducible from the paper? | Posture |
|---|---|---|---|
| `ApiDef` JSON schema (name/description/parameters/required, nested array+dict, `pattern`) | ToolACE Figs 13, 15, 16 | ✅ verbatim (Fig 14 is API-Bank's different schema) | implement exactly |
| 4 diversity-indicator mutation operators | ToolACE §2.1 | ✅ verbatim names | implement exactly |
| Self-evolution loop (subtree + exemplar buffer + mutate + rule-check) | ToolACE §2.1 | ✅ prose-only, no Algorithm box | reconstruct (clearly labelled) |
| 14 rule-check rules (4 aspects) | ToolACE App. B / Table 4 | ✅ verbatim | **reuse** — already ≈ `quality.py`'s 4 dims |
| Hierarchical context **tree** (shape, depth, branching, recursion prompt, seed corpus) | ToolACE Fig 9 | ⚠️ **image-only / unreleased** | faithful-in-mechanism + **substituted seed** (`[UNRESOLVED]`) |
| Eq. 1 complexity-loss evaluator (learner NLL) | ToolACE §2.2.2 | ✅ formula given, but needs learner logprobs | **OUT of ACEBench scope** — ACEBench cites only the tree+evolution. Interface + no-op default |
| Tool graph (P-P / P-R edges, τ=0.82, Sentence-BERT) | ToolFlow §3.1.1, Eq. 2 | ✅ | implement; **embedder injectable** (`[UNRESOLVED]` default) |
| Graph sampling = random walk (Algorithm 1) | ToolFlow §3.1.2, Alg.1 | ✅ verbatim — **corrected**: L8 = `Uniform(N(v_i))` over **all** neighbours; the `if v_j∉V̂` guard is **load-bearing** | implement verbatim + livelock-guard restart |
| Dialogue plan format | ToolFlow §3.2 + **Table 14** | ✅ **full text** (not image-only) | numbered list `N. Tool Call Request\|Chitchat : <prose>` + `[tgt_turn_num]`; **transcribe Table 14 verbatim** |
| 3-agent turn protocol (user→assistant→tool→assistant) | ToolFlow §3.3 | ✅ prose detailed | implement; **prompts transcribed verbatim** (Tables 16–18, full text) |
| Internal dialogue wire format | ToolFlow Tables 16–17 | ✅ full text | XML-tagged turns + **pipe-format** `name\|{json}` calls; normalize to OpenAI `tool_calls` on output only |
| Tool-agent simulated return | ToolFlow Table 18 + Fig 2 | ✅ full text | `[{"name","results"}]` JSON; tools carry a `results` schema |
| Post-filter rule module | ToolFlow §3.3 | ⚠️ delegates rules to APIGen/ToolACE | reuse `quality.py` shape, flagged `[UNRESOLVED]` |
| "similar vs multi-turn" subset split | **ACEBench's gloss** — ToolFlow does not branch | n/a | **our construction**: P-R edge presence discriminates |
| Template-based generation (simple cases) | ACEBench §3.1.1 | ⚠️ templates unreleased | minimal hand-authored templates (`[UNRESOLVED]`) |
| **Bilingual (Chinese + English, equal distribution)** | ACEBench §3.1 ("two linguistically parallel versions") | ⚠️ method not specified | parallel CN/EN generation via DeepSeek (`[UNRESOLVED]` method) |

**Net:** every algorithm ACEBench *cites* is implementable, and the ToolFlow prompts (Tables 14–18)
plus the ToolACE schema/rules are all **full text** in the papers — transcribed verbatim, not
authored. The remaining substitutions are only on parts genuinely unreleased (ToolACE's
context-tree seed/recursion prompt; the Sentence-BERT embedder backend; the random-walk restart;
ACEBench's own templates/hand-crafted examples; the CN/EN parallelism method) — each flagged
inline with a `[UNRESOLVED — <paper §>]` marker, the same convention used throughout the repo.

---

## 3. Target module layout

### NEW modules

```
src/data/api_synthesis.py     # ToolACE TSS: context tree + self-evolution + ApiDef + diversity
src/data/tool_graph.py        # ToolFlow graph build (P-P/P-R, τ=0.82) + Algorithm 1 sampling
src/data/dialogue_plan.py     # ToolFlow plan generation (numbered Tool Call Request|Chitchat list)
src/data/normal_dialogue.py   # ToolFlow 3-agent protocol — REPLACES the round-robin stub
src/data/normal.py            # Normal subcategory builders + build_normal_data() dispatcher
src/prompts/api_synthesis.py  # context-tree recursion + API-synthesis + diversity prompts
src/prompts/normal_dialogue.py# plan-gen + user/assistant/tool prompts (transcribed verbatim from Tables 14, 16–18)
```

### EDIT existing

```
src/data/construction.py     # multi_agent_dialogue stub -> delegate to normal_dialogue.synthesize_dialogue
src/data/__init__.py          # export build_normal_data, synthesize_api_pool, build_tool_graph, ...
README.md                     # Alg-9 row: Normal now implemented; add a Normal-construction section
```

### REUSE unchanged

```
src/data/quality.py           # automated_quality_inspection (4 dims ≈ ToolACE Table 4) — Normal data flows through it
src/llm.py                    # chat_complete(client, ..., tools=, response_format=) — DeepSeek
src/eval/ast_utils.py         # parse_function_calls — parse assistant tool-calls in dialogues
src/sandbox/base.py           # _schema_to_json_schema + tool_definitions — ApiDef -> DeepSeek tools
```

---

## 4. Detailed design

### 4.1 `src/data/api_synthesis.py` — ToolACE TSS (Speciation → Adaptation → Evolution)

**`ApiDef`** (TypedDict / dataclass) — the ToolACE JSON schema, verbatim from Figs 13, 15, 16
(Fig 14 is the API-Bank benchmark example and uses a *different* schema — `input_parameters` /
`type:"str"` / no `dict` wrapper — so it is excluded):

```python
class ApiParam(TypedDict, total=False):
    type: str            # "integer"|"float"|"string"|"array"|"dict"   (ToolACE convention)
    description: str
    items: dict          # only when type=="array"   e.g. {"type":"float"}
    properties: dict     # only when type=="dict" (nested object)
    required: list[str]  # only when type=="dict"
    pattern: str         # optional regex constraint

class ApiDef(TypedDict):
    name: str                                  # dotted namespace allowed: "music.streaming.play"
    description: str                           # defaults/constraints embedded inline (ToolACE convention)
    parameters: dict                           # {"type":"dict","properties":{<param>:ApiParam},"required":[...]}
```

**Type bridge to the rest of the repo** (`_api_def_to_tool_def`): ToolACE uses
`dict`/`float`/`integer`; OpenAI/DeepSeek uses `object`/`number`/`integer`/`boolean`. Map
`dict→object`, `float→number`, keep `integer`/`string`/`array`; then reuse
`src/sandbox/base.py::_schema_to_json_schema` to emit the `{"type":"function","function":{…}}`
DeepSeek tool entry. This lets a synthesized API be handed straight to the agent loop.

**`build_context_tree(seed_docs, client, *, max_depth=4, max_children=8)`** — *Speciation*.
`Node{label, kind∈{domain,subdomain,functionality}, gloss, children}`. Recursively prompt the
LLM (`src/prompts/api_synthesis.py::render_tree_expansion_prompt`) to propose child
functionalities of a node, seeded from `seed_docs`.
> `[UNRESOLVED — ToolACE §2.1 / Fig 9]` — the seed corpus (pretraining slices), the recursion
> prompt, depth/branching bounds, and termination criterion are **not released**. Defaults
> (`max_depth=4`, `max_children=8`, termination = "LLM proposes no new child") are our
> substitutions; `seed_docs` is injectable (default: a curated ~50-domain open list standing in
> for ToolACE's unreleased 390).

**`sample_subtree(tree, rng, *, min_nodes=1, max_nodes=6)`** — *Adaptation*. Variable-size
subtree ⇒ per-API diversity knob (few nodes = simple API, many = rich). ToolACE §2.1.

**`synthesize_api(subtree, exemplar, client)`** — *Evolution*. One LLM call
(`render_api_synthesis_prompt`) producing an `ApiDef` grounded in the subtree path + the
exemplar. Requires: clear `description`, typed `parameters` with `properties`/`required`,
support `array`/`dict` nesting, defaults inline, constraints via `pattern`.

**`apply_diversity_indicators(api, client, *, operators=ALL_FOUR)`** — the 4 **verbatim**
ToolACE mutation operators, each an LLM rewrite: (1) add new functionalities/parameters;
(2) include additional constraints; (3) mutate parameter type; (4) update returned results.

**`ApiExampleBuffer`** — FIFO buffer of `{subtree, api}` exemplars; `sample()` each iteration.
Seed with real APIs ("both real and synthesized APIs", ToolACE §2.1).

**`synthesize_api_pool(client, *, seed_docs, target_size, ...)`** — the loop:
```
buffer = ApiExampleBuffer(seed_real_apis())
tree   = build_context_tree(seed_docs, client)
pool   = []
while len(pool) < target_size:
    subtree  = sample_subtree(tree)
    exemplar = buffer.sample()
    api      = synthesize_api(subtree, exemplar, client)
    api      = apply_diversity_indicators(api, client)
    if rule_check_api(api):          # the 14 ToolACE rules (reuse quality.rule_based_check shape)
        buffer.add({subtree, api}); pool.append(api)
return pool
```
> `[UNRESOLVED — ToolACE §2.1]` — iteration count, buffer size, dedup logic, synthesis
> temperatures, and the synthesis-LLM identity are all unspecified; defaults chosen + injectable.

### 4.2 `src/data/tool_graph.py` — ToolFlow graph + Algorithm 1

**`Encoder` Protocol** (injectable): `embed(text: str) -> Vector`.
> `[UNRESOLVED — ToolFlow §3.1.1]` — ToolFlow uses **Sentence-BERT** (Reimers & Gurevych 2019).
> DeepSeek exposes no embedding endpoint. Default: `sentence-transformers` if importable, else a
> clearly-marked lexical fallback (TF-IDF/hash cosine) — **non-faithful**, flagged. Inject the
> real encoder for fidelity.

**`build_tool_graph(tools: list[ApiDef], *, tau=0.82, encoder)`** — undirected, unweighted
`G=(V,E)`; node = one tool. For each tool, embed every `"{Name}: {Description}"` string (ToolFlow
§3.1.1 — curly-brace template) of its parameters **and** its declared return-values (taken from
the tool's `results` schema, Fig 2). Edge `e_{i,j}=1` iff any P-P or P-R cosine > τ (ToolFlow
Eq. 2, verbatim). Return adjacency.

**`graph_sample(graph, n, *, restart="fresh-seed", rng)`** — **Algorithm 1 verbatim**
(ToolFlow §3.1.2): `V̂ ← {Uniform(V)}`; then loop — `v_j ← Uniform(N(v_i))` over **all**
neighbours of the current node, and add `v_j` to `V̂` **only if `v_j ∉ V̂`**. That `if`-guard is
**load-bearing** — it is the *only* thing preventing re-adding already-visited nodes (the earlier
draft wrongly sampled from *unvisited* neighbours and called the guard a no-op). Loop until
`|V̂|=n`.
> `[UNRESOLVED — ToolFlow §3.1.2]` — the paper specifies **no restart**. Under the verbatim rule,
> a node whose entire neighbourhood is already in `V̂` will **livelock** (keep re-picking visited
> nodes). `restart="fresh-seed"` detects that dead-end (all neighbours visited) and re-seeds,
> keeping the partial subset; alternative `"uniform-fallback"` samples from `V\V̂` (matches
> ACEBench's "random for most cases").

**`classify_subset(graph, subset)`** — **our construction** (not ToolFlow's): the induced
subgraph has ≥1 P-R edge ⇒ **multi-turn** candidate; else (dense P-P cluster) ⇒ **similar-API**.
This is the discriminator ACEBench's "similar vs multi-turn" split needs.

### 4.3 `src/data/dialogue_plan.py` — ToolFlow plan generation (Table 14, verbatim)

**`generate_plan(tool_subset, client, *, tgt_turn_num)`** — one LLM call with the **verbatim**
Table 14 prompt (`src/prompts/normal_dialogue.py::render_plan_prompt`, transcribed in
`refs/toolflow_prompts.md`). Inputs: the tool definitions (`[tool_defs]`) and a **target turn
count `[tgt_turn_num]`** — the paper's prompt takes this slot, which the earlier draft dropped.
Output is a **numbered plain-text list** (NOT a JSON object), each line
`<n>. Tool Call Request | Chitchat : <user-intent prose>`:
```
1. Tool Call Request: The user expresses the need to reserve a meeting room.
2. Tool Call Request: The user requests to modify the reserved meeting room.
3. Chitchat: The user engages in casual conversation about having too many meetings.
4. Tool Call Request: The user wishes to book multiple meetings and send email reminders.
```
`generate_plan` parses this into an internal `list[PlanReq]` with
`PlanReq{index, kind∈{"tool","chitchat"}, intent}` for the agent loop — but the **paper's emitted
format is the numbered list**, and the prompt is transcribed verbatim (no authoring, and the
earlier `{id,type,intent}` JSON schema is dropped as fabricated).

### 4.4 `src/data/normal_dialogue.py` — ToolFlow 3-agent protocol (replaces the stub)

The load-bearing module. Three agents, each an LLM call per step, driven by the **verbatim**
prompts Tables 16 (User) / 17 (Assistant) / 18 (Tool) — transcribed in `refs/toolflow_prompts.md`
and rendered by `src/prompts/normal_dialogue.py`. **Internal wire format is textual** (Tables
16–17): turns are XML-tagged (`<user>…</user>`, `<assistant>…</assistant>`, `<tool>…</tool>`)
and tool calls are **pipe-format** `name|{json}` — NOT OpenAI `tool_calls`. OpenAI Function
Calling (Fig 2) is the **output normalization** only: the final dialogue is converted to
`user`/`assistant`/`tool` roles with native `tool_calls` before emission.

**`UserAgent.step(plan, history, pointer, *, style) -> (utterance, new_pointer)`** — per Table 16:
first states which plan step the conversation is on, then emits one `<user>` turn. If the last
assistant turn was a clarification request, it supplies the missing params; if the last turn
fulfilled a requirement, it advances the pointer and opens the next (per the plan). The `[style]`
slot carries language style (also the bilingual knob, §4.6).

**`AssistantAgent.step(user_utt, tool_docs, history, client) -> (msg, calls?)`** — per Table 17,
the 3-way branch: no tool needed (chitchat) → respond directly; tool needed but a required param
missing → ask the user; tool needed and all params present → emit the **pipe-format** call
`name|{json}` (parsed by `parse_function_calls` — extend it to accept the bare `name|{json}`
form). On receiving a tool return, emits a natural-language follow-up.

**`ToolAgent.step(tool_call, tool_doc, client) -> list[dict]`** — per Table 18: simulate a
schema-consistent return and emit `[{"name": <tool>, "results": <value>}, …]` JSON. The tool's
`results` schema (Fig 2) guides the simulated value shape.

**`synthesize_dialogue(tool_subset, plan, client, *, turn_limit=12)`** — the turn loop, steps
A→E: **(A)** `UserAgent.step` → append `<user>`; **(B)** `AssistantAgent.step` → append
`<assistant>` (with a pipe-format call, or a direct/clarification reply); **(C)** if a call was
emitted, `ToolAgent.step` → append `<tool>`; **(D)** assistant follow-up call → append
`<assistant>`; **(E)** stop on plan-exhaustion or `turn_limit`. Internal roles
`<user>`/`<assistant>`/`<tool>`; normalized to OpenAI roles on output.
**Stop:** plan-exhausted **or** `turn_limit` (ToolFlow §3.3; value unspecified → default 12,
matching ToolFlow's ≈6–10 turns/dialogue).

**`filter_dialogue(d)`** — rule-based: valid pipe/JSON tool-call format, no missing tool turns,
minimum length, all plan requirements addressed. Reuses `parse_function_calls`.
> `[UNRESOLVED — ToolFlow §3.3]` — ToolFlow does **not** enumerate its filter rules; it delegates
> them to APIGen / ToolACE (Liu et al. 2024a,b). We reuse the `quality.py` rule shape as a
> reasonable stand-in, flagged.

> The three agent prompts are **full text** (Tables 16–18) — transcribed verbatim into
> `refs/toolflow_prompts.md`, not authored from prose.

### 4.5 `src/data/normal.py` — subcategory builders + dispatcher

Candidate-API selection per ACEBench §3.1.1:
```python
def select_candidates(pool, subcategory, *, graph=None, n_range=(3,6), rng):
    n = rng.randint(*n_range)                       # "three to six"
    if subcategory in ("similar_apis","multi_turn") and graph is not None:
        return graph_sample(graph, n)               # graph-based sampling (ToolFlow)
    return rng.sample(pool, n)                      # "random for most cases"
```

Dialogue generation routed by complexity (ACEBench §3.1.1):
```python
def generate_dialogue(tool_subset, subcategory, client, *, graph=None):
    if subcategory in ("single_turn","atom_*"):
        return template_dialogue(tool_subset, subcategory)     # template-based (simple)
    plan = generate_plan(tool_subset, client)
    return synthesize_dialogue(tool_subset, plan, client)      # 3-agent (complex)
```

Subcategory builders (each returns the ACEBench instance shape
`{"question":..., "candidate_apis":[...], "answer":..., "reference":{...}}` compatible with
`src/eval/normal.py::evaluate_normal` / Alg-1):
- `build_single_turn` — one user→assistant round; sub-modes **single-function** and **parallel**
  (§A.1 line 292).
- `build_multi_turn` — sub-modes **switch** (conversation changes topic) and **adjust** (refines
  or modifies the original request) per §A.1 line 294; driven by the plan's requirement
  relatedness — unrelated requirements ⇒ switch, refinements of one intent ⇒ adjust.
- `build_similar_apis` — candidate pool is a dense P-P cluster (`classify_subset`); the dialogue
  forces the assistant to disambiguate between near-identical APIs (§A.1 line 296).
- `build_preference` — injects a supplementary **user-profile block** (past interactions,
  interests, personalized attributes) into the context; argument values must be **mined from the
  profile**, not stated in the user turn (§A.1 line 298).
- `build_atom_{number,enum,list,bool,object}` — candidate APIs whose parameters are restricted to
  a single Atom type, probing type-sensitive argument filling (§A.1 line 300).

**Few-shot hand-crafted examples** (ACEBench §3.1.1 line 62: "both pipelines supported by
carefully hand-crafted examples") — wire a small few-shot seed set into `template_dialogue` and
the agent prompts (Tables 16–17 already embed worked examples we can mirror).
> `[UNRESOLVED — ACEBench §3.1.1]` — the actual hand-crafted examples and template-based
> templates are unreleased; minimal seeds provided, flagged.

**`build_normal_data(subcategory, *, pool, client, graph=None, languages=("en","zh"), ...)`** —
dispatcher → `select_candidates` → `generate_dialogue` → `automated_quality_inspection` (reuse
`quality.py`) → return accepted instance.

### 4.6 Bilingual handling (Chinese + English, equal distribution)

ACEBench §3.1 (line 52): "two linguistically parallel versions (Chinese and English), ensuring
equal distribution of data types between them". The construction must emit **both** a CN and an
EN instance per datum, with equal per-subcategory distribution. `build_normal_data` takes a
`languages` param and produces a parallel pair via:
- **primary generation** in the requested language (the `[style]` slot in the User-agent prompt,
  Table 16, already carries a language-style knob), then
- a **parity pass** through the DeepSeek client that produces the linguistically-matched
  counterpart, preserving tool names, argument keys, and the `reference`.

> `[UNRESOLVED — ACEBench §3.1]` — the paper states the bilingual parallelism *requirement* but
> not the *method* (parallel-generation vs translate vs both). The two-step approach above is our
> construction; the dispatcher guarantees equal per-subcategory distribution across CN/EN.

---

## 5. Phased implementation order

| Phase | Scope | Modules | Verify-offline |
|---|---|---|---|
| **0** | `ApiDef` schema + `_api_def_to_tool_def` (type map → reuse `_schema_to_json_schema`) | `api_synthesis.py` (schema part) | round-trip ApiDef→DeepSeek tool; Alg-1 parser reads the call |
| **1** | ToolACE TSS: context tree, sample_subtree, synthesize_api, 4 diversity ops, ApiExampleBuffer, `synthesize_api_pool` | `api_synthesis.py`, `prompts/api_synthesis.py` | diversity-op unit tests; rule_check on stubbed LLM output |
| **2** | ToolFlow graph + Algorithm 1 + subset classifier | `tool_graph.py` | hand-built 5-tool graph, assert P-P/P-R edges + random-walk reaches size n |
| **3** | Plan gen (Table 14) + 3-agent protocol (Tables 16–18) + filter; **rewrite the `multi_agent_dialogue` stub** to delegate; extend `parse_function_calls` for bare `name\|{json}` | `dialogue_plan.py`, `normal_dialogue.py`, `prompts/normal_dialogue.py`, edit `construction.py`, `eval/ast_utils.py` | stubbed-client dialogue yields valid `<user>/<assistant>/<tool>` order + pipe-format calls; filter rejects malformed |
| **4** | Normal subcategory builders (incl. multi-turn switch/adjust + Preference profile) + `select_candidates` + `build_normal_data` dispatcher + **bilingual CN/EN parity pass** | `normal.py` | each subcategory returns an Alg-1-compatible instance in BOTH languages; flows through `quality.py` |
| **5** | README update (Alg-9 row + Normal-construction section) | `README.md` | doc check |

Each phase is independently testable and leaves the existing graders/sandbox/agent loop untouched.

---

## 6. Verification

**Offline (no API key)** — `$CLAUDE_JOB_DIR/tmp/verify_normal.py`:
- `ApiDef` ↔ DeepSeek `tool_definitions()` round-trip (type map correct).
- Algorithm 1 on a hand-built graph reaches `|V̂|=n`; P-P and P-R edges present.
- 4 diversity operators produce structurally-valid `ApiDef`s (schema-conformant).
- `synthesize_dialogue` with a stubbed `client` (canned responses) yields valid `user/assistant/tool` role order and stops on plan-exhaustion.
- `filter_dialogue` rejects a dialogue with a missing tool turn.
- Each Normal subcategory builder returns an instance that `evaluate_normal` (Alg-1) can grade without raising.
- **Regression:** existing `verify_fixes2.py` + `verify_deepseek.py` still pass (untouched graders/Overall/sandbox).

**Live (opt-in, `DEEPSEEK_API_KEY`):**
- `synthesize_api_pool(client, seed_docs=<small list>, target_size=20)` → 20 schema-valid APIs.
- `build_tool_graph(pool)` + `graph_sample(g, 4)` → a connected 4-tool subset.
- `generate_plan` + `synthesize_dialogue` → one complete multi-turn dialogue; the assistant actually emits DeepSeek `tool_calls`; `ToolAgent` returns schema-consistent values.
- `build_normal_data("multi_turn", pool=pool, client=build_client(), graph=g)` → one instance accepted by `automated_quality_inspection`.

---

## 7. Explicit `[UNRESOLVED]` / out-of-scope inventory

- **ToolACE context-tree seed corpus, recursion prompt, depth/branching, termination** (§2.1, Fig 9 image-only) → substituted defaults, injectable.
- **ToolACE synthesis-LLM identity, temperatures, iteration count, buffer size, dedup** (§2.1) → defaults, injectable.
- **ToolACE Eq. 1 complexity-loss evaluator** (§2.2.2) → **out of ACEBench scope** (ACEBench cites only tree+evolution). Interface + no-op default; not on the critical path.
- **ToolFlow embedder** (Sentence-BERT, §3.1.1 — variant not named) → injectable `Encoder`; lexical fallback flagged non-faithful.
- **ToolFlow random-walk restart** (§3.1.2 — none specified) → `fresh-seed` default handles the livelock dead-end caused by the load-bearing `if v_j∉V̂` guard.
- **ToolFlow post-filter rules** (§3.3) → ToolFlow delegates them to APIGen/ToolACE (Liu et al. 2024a,b); reuse `quality.py` shape, flagged.
- **ToolFlow internal wire format** → pipe-format calls `name|{json}` + XML-tagged turns (Tables 16–17) implemented faithfully; OpenAI `tool_calls` is output normalization only.
- ~~ToolFlow plan schema + 5 prompt templates~~ → **RESOLVED**: Tables 14–18 are full text; transcribed verbatim into `refs/toolflow_prompts.md` + `src/prompts/normal_dialogue.py`.
- **ACEBench template-based templates + hand-crafted examples** (§3.1.1, unreleased) → minimal hand-authored seeds, flagged.
- **ACEBench bilingual parallelism method** (§3.1 — "two linguistically parallel versions") → requirement stated, method not; CN/EN two-step generation is our construction, flagged.
- **Human Quality Inspection** (§3.1.2) → manual procedure, already out of code scope (`quality.py` docstring).

---

## 8. References

- ACEBench — `paper.md` §3.1 (lines 52, 58–62), §3.1.2, §A.1 (lines 288–300).
- ToolACE — Liu et al., *ToolACE: Winning the Points of LLM Function Calling*, arXiv:2409.00920 (ICLR 2025). §2.1 (TSS), §2.3 (DLV rules / Table 4), Figs 9 / 13 / 15 / 16.
- ToolFlow — Wang et al., *Boosting LLM Tool-Calling Through Natural and Coherent Dialogue Synthesis*, arXiv:2410.18447 (NAACL 2025). §3.1.1 (graph, Eq. 2), §3.1.2 (Algorithm 1), §3.2 (plan), §3.3 (3-agent protocol), Tables 14–18 (verbatim prompts), Fig 2 (tool JSON).
- Repo backing: `refs/notes_toolace.md`, `refs/notes_toolflow.md` (extraction notes), `refs/toolflow_prompts.md` (verbatim Tables 14–18 + Fig 2).
