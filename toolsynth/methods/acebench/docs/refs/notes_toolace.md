# ToolACE — Implementation-Grade Extraction Notes

Source: ToolACE: Winning the Points of LLM Function Calling, Liu et al., **ICLR 2025** (arXiv 2409.00920).
PDF: arXiv 2409.00920 (23 pages; body pp.1–10, appendix pp.14–23).
All page cites `(p.N)` refer to the printed page number in the PDF.

---

## Pipeline Overview

ToolACE is an **automatic data-synthesis pipeline** that produces accurate, diverse, complex function-calling training data. Three modules in sequence (Figure 1, p.3):

1. **TSS — Tool Self-Evolution Synthesis** (§2.1, p.3): synthesizes a large pool of diverse, partly-real/partly-synthetic API definitions. Output: **26,507 APIs across 390 domains** (abstract p.1; Table 1 p.2). Supports nested types (lists / lists-of-dicts), parallel, dependent, multi-type calls.
2. **SDG — Self-Guided Dialog Generation** (§2.2, pp.4–5): multi-agent (user / assistant / tool) role-play produces 4 dialog types (single, parallel, dependent, non-tool-use). Complexity is controlled by the **same LLM that will be fine-tuned**, used as an evaluator via per-sample loss.
3. **DLV — Dual-Layer Verification** (§2.3, pp.5–6): rule-checker then model-checker; human experts oversee.

Final dataset size used for the headline ablations: **~25,000 training samples** (Table 6 p.17, Table 7 p.18). Diversity ablation uses **~30,000 samples per subset** (§3.3.3 p.9).

---

## Hierarchical API Context Tree

Defined in **Speciation** step of TSS (§2.1, p.3). Quoting verbatim:

> "we propose to create a hierarchical API context tree to guide the synthesis process with possible API domains and functionalities. … Starting with API-related raw documents from the pretraining data (e.g., technical manuals, API documentation, product specifications, user guides, and tutorials), we prompt an agent powered by a frontier LLM to extract an API domain along with all possible API functionalities or use cases from each document. **Children nodes of the context tree are recursively generated at each step**, with each node denoting a possible API functionality (e.g., get the weather forecast, get the stock price, send an email). Figure 9 in the Appendix A showcases the subtree under the entertainment domain as an example."

**Node** = a (sub)domain or an API functionality / use-case label (free-text phrase, e.g. "get the weather forecast").
**Edge** = parent→child sub-functional refinement (recursively expanded by the LLM agent).
**Root** = a top-level **API Domain** (e.g., Entertainment, Education, Finance, …). 390 domains total (Table 1, p.2).
**Seeding** = API-related raw documents harvested from the LLM's **pretraining corpus** (technical manuals, API docs, product specs, user guides, tutorials). Each document → LLM extracts (domain, all functionalities). The paper does **not** publish the document list.
**Expansion** = recursive: at each node the agent proposes its children functionalities; this recurses until the agent produces leaves (the paper does not state a fixed depth or branching factor — termination is implicit when the LLM stops proposing new sub-functionalities).
**Deduplication / coverage control** = not explicitly described at tree-build time; coverage is later enforced in **Adaptation** (sample a *subtree* per API so different APIs get *distinct* functionalities) and measured by clustering APIs into **30 groups based on the context tree** for the diversity ablation (§3.3.3, p.9).

**Tree shape (from Figure 9, p.14 — the only worked example, Entertainment domain):**

```
Root: API Domain
├── Entertainment
│   ├── Music
│   │   ├── Music Streaming   (user-specific music streaming service)
│   │   └── Live Music        (enhance the experience of live music events)
│   ├── Anime
│   └── Books
├── Education
└── ...
```

So the levels are: **L0 API Domain → L1 Domain (Entertainment) → L2 sub-domain (Music/Anime/Books) → L3 functionality (Music Streaming / Live Music) → [free-text gloss in parentheses]**. Figure 9 is a small illustrative image-only diagram; the full 390-domain tree is **not released**.

> ⚠️ **Image-only / unreleased**: the only concrete tree picture is Figure 9 (Entertainment subtree, p.14). The full tree, the seeding document corpus, the recursion prompt, the depth/branching bounds, and the termination criterion are **not in the paper**. The released HF repo (`Team-ACE`) ships APIs but not the tree.

---

## Self-Evolution Loop

TSS is three steps — **Speciation → Adaptation → Evolution** (§2.1, p.3). The "self-evolution" is the **Evolution** step + the **API example buffer**.

**Iteration (verbatim, §2.1 Evolution, p.3):**

> "An LLM is instructed to synthesize new APIs according to a sampled subtree of the API context tree **and an API example**. The generated definitions of new APIs are required to be clear and thorough. We then apply a set of **diversity indicators**, e.g., *adding new functionalities or parameters, including additional constraints, mutating parameter type, and updating returned results*, to diversify the generated APIs. We maintain an **API example buffer** containing various API examples. **Iteratively, we sample an example from the buffer, adapt it to the current subtree of functionalities, and generate the next generation of the APIs.**"

Concrete loop:

```
# Pseudocode reconstructed from §2.1 (no Algorithm box exists in the paper)
buffer = seed_real_apis()                       # "incorporating both real and synthesized APIs" (p.3)
tree   = build_context_tree(pretrain_docs)      # Speciation
while not enough_apis():                        # termination: target pool size reached
    subtree = sample_subtree(tree)              # Adaptation: pick a subtree -> unique functionalities
    exemplar = buffer.sample()                  # Evolution: few-shot anchor
    new_api = LLM.synthesize(subtree, exemplar) # Evolution: clear & thorough definition
    new_api = apply_diversity_indicators(new_api,
               # "adding new functionalities or parameters,
               #  including additional constraints,
               #  mutating parameter type,
               #  updating returned results"
             )
    if rule_check(new_api):                     # DLV rule layer (Appendix B, p.14)
        buffer.add(new_api)
```

**LLM roles in TSS:** a single "agent powered by a frontier LLM" (p.3). The paper never names the generator model or gives temperatures for TSS. (The fine-tuned learner is LLaMA-3.1-8B-Instruct; the *synthesis* LLM is just called "a frontier LLM".)

**Diversity / coverage control:**
- Tree itself seeds breadth (390 domains).
- Per-API **Adaptation** samples a *subtree* of variable size → some APIs cover many nodes (rich, domain-specific), others a single node (simple, focused). This is the explicit diversity-level knob.
- **Diversity indicators** (4 named mutation operators above) perturb each new API away from its exemplar.
- Global coverage is validated by clustering the final pool into **30 groups** and showing accuracy rises with cluster count 6→14→30 (§3.3.3, p.9; Figure 5).

**Deduplication:** not explicitly described; "unique functionalities … so that different APIs possess distinct functionalities" (Adaptation, p.3) is the only dedup-like statement.

**Termination / scale:** target pool = **26,507 APIs / 390 domains** (abstract p.1, Table 1 p.2). Number of evolution iterations and buffer size are **not given**.

---

## Synthetic API Schema

The paper does **not** print a standalone schema table, but Appendix D "Case Study" + the benchmark prompt templates (Figures 13–16, pp.20–23) show the **exact JSON shape** ToolACE emits. Every tool in every example uses this schema:

```json
{
  "name": "calc_absolute_pressure",
  "description": "Calculates the absolute pressure from gauge and atmospheric pressures.",
  "parameters": {
    "type": "dict",
    "properties": {
      "atm_pressure": {
        "type": "integer",
        "description": "The atmospheric pressure in atmospheres (atm). Default is 1 atm if not provided."
      },
      "gauge_pressure": {
        "type": "integer",
        "description": "The gauge pressure in atmospheres (atm). Must be provided."
      }
    },
    "required": ["gauge_pressure"]
  }
}
```

(Verbatim from Figure 15, p.22.)

**Field inventory (exact names):**

| Field | Level | Type | Notes |
|---|---|---|---|
| `name` | top | string | dotted namespaces allowed, e.g. `performanceArt.get_upcoming_events`, `calculus.integralSolver`, `FunctionIntersect.calculateRoots` (Figs 10–16) |
| `description` | top | string | free text; often ends with default/required hints |
| `parameters` | top | object | wrapper |
| `parameters.type` | param | string | always `"dict"` in the ToolACE convention |
| `parameters.properties` | param | object | map of param-name → param-schema |
| `<param>.type` | prop | string | `integer` / `float` / `string` / `array` / `dict` |
| `<param>.description` | prop | string | free text |
| `<param>.items` | prop | object | only when `type == "array"`; `items.type` gives element type (e.g. `"float"`) — see `get_weather_data` Fig 13 p.20: `coordinates: {type: array, items: {type: float}}` |
| `<param>.properties` + `<param>.required` | prop | object/array | only when `type == "dict"` (nested object) — see `limits` in `calculus.integralSolver`, Fig 16 p.23 |
| `<param>.pattern` | prop | regex string | optional, e.g. `^-?\d+(\.\d+)?$` for numeric strings (Fig 16) |
| `<param>.enum` | prop | array | *implied* by API-Bank schema (Fig 14) and by ToolACE's "Multi-type"/enum support; not shown verbatim in ToolACE's own JSON, but the released data uses it |
| `<param>.default` | prop | any | expressed **inline in the description** ("Default is 1 atm if not provided"), not as a dedicated field — ToolACE convention |
| `parameters.required` | param | string[] | list of param names that must be provided |

**Nested types** explicitly supported: "lists of lists or lists of dictionaries" (§2.1 closing, p.4). Verified by `coordinates` (array of float) and `limits` (dict with own properties) in the appendix examples.

> ⚠️ **Caveat on `default` / `enum` / `constraints`:** the paper's own JSON examples embed defaults *inside the description string* and rely on `pattern` (regex) for constraints. The released ToolACE HF dataset adds dedicated `default`, `enum`, and `maximum/minimum`-style fields, but those are **not** in the paper text — they come from the BFCL schema convention. An implementer should follow the **BFCL/Gorilla function-calling JSON schema** (which ToolACE targets) rather than expect a ToolACE-specific schema doc.

**Real-vs-synthetic grounding (§2.1 + Table 1, pp.2–3):** the pool is "incorporating **both real and synthesized APIs**". Real APIs are collected ("Beyond collecting real API data…"). Synthetic APIs are grounded by (a) the context-tree path sampled for them and (b) a real/synthetic exemplar drawn from the buffer. There is no per-API provenance flag published.

---

## Dialogue Generation / Multi-Agent

**Module SDG, §2.2.1, p.4.** Three LLM-simulated agents (verbatim roles):

> "The data generator includes three agents — **user, assistant, and tool** — each simulated by an LLM. One or more API candidates are sampled from our curated API pool and present the sampled APIs to the agents. Dialogs are then generated through role-playing among the three agents…"

- **User agent** — makes requests / provides info; carries the **self-guided complication** behaviour (§2.2.3 p.5): if the evaluator says the sample is too simple, the user is re-prompted to "generate a more complex query — one that either requires additional APIs or diverges further from the API description"; if too hard, simpler query.
- **Assistant agent** — action space (verbatim): "calling the APIs, requesting further information, summarizing the tool feedback, and providing non-tool-use answers." **Self-verification via majority vote:** "each assistant action is generated multiple times, and only responses with consistent decisions across multiple instances are adopted." A "specialized and structured thinking process specifically designed for function calls" is also applied (no template given).
- **Tool agent** — acts as the API executor; takes tool descriptions + the assistant's input params, returns simulated execution results.

**Four dialog types generated** (§2.2.1, p.4): single function calls, parallel function calls, dependent function calls, non-tool-use dialogs. Case studies in Appendix D (Figs 10–12, pp.15–17) show each.

**Complexity Evaluator (§2.2.2, p.4, Eq. 1):** the *learner LLM itself* (`M`) scores each candidate sample by its token-normalized negative log-likelihood:

> `H_M(x, y) = -(1/n_y) Σ_{i=1..n_y} log p(t_i | x, t_1, …, t_{i-1})`  (Eq. 1, p.4)

Higher loss = harder for `M`. A small **prior dataset spanning complexity levels** is used to calibrate a **lower bound** (sample `M` already gets right → drop) and an **upper bound** (loss stays high after FT → too hard → drop). The evaluator returns `[lower, upper]` + the sample's loss as guidance to the multi-agent generator.

**Validation of loss as complexity proxy (Figure 2, p.5):** loss is positively correlated with (a) #candidate APIs, (b) #APIs utilized, (c) dissimilarity between user query and API descriptions.

**Self-guided loop:** generate → score with `M` → if outside `[lower, upper]`, re-prompt user agent to simplify/complicate → regenerate. (§2.2.3, p.5.)

> **On "solution self-doubt / explorer-solver-observer":** ToolACE does **not** use those role names. Its self-verification primitives are (i) the **assistant-action majority vote** ("generated multiple times … consistent decisions") and (ii) the **model-verification layer**'s three sub-agents (Hallucination Detection / Consistency Validation / Tool Response Check, §2.3 p.6). If you've seen "explorer/solver/observer" or "self-doubt" attached to ToolACE, those are from **ToolFlow / APIGen-style** pipelines, not ToolACE.

**Scale of dialog generation:** final training set ≈ 25k samples (Tables 6–7); complexity ablation draws 60k-per-tier subsets (§3.3.2 p.8); diversity ablation draws ~30k-per-subset (§3.3.3 p.9). Total generated (pre-filter) count not given.

---

## Pseudocode (verbatim)

**There is no Algorithm box in the paper.** The only formal artifact is **Equation 1** (complexity loss), reproduced under §Dialogue Generation above. All pseudocode in the present notes is *reconstructed* from prose and clearly labelled as such.

---

## Implementable Primitives

What a developer would need to build to reproduce ToolACE's API-synthesis + dialog-generation (the parts ACEBench §3.1.1 cites):

- **`build_context_tree(seed_docs, llm)`** → `Tree[Node]`
  - `Node { label: str, kind: "domain"|"subdomain"|"functionality", gloss: Optional[str], children: List[Node] }`
  - Seed docs: API-related slices of a pretraining corpus (tech manuals, API docs, product specs, user guides, tutorials). The actual corpus is not released — substitute with, e.g., a scrape of public API doc sites / an open pretraining slice.
  - Recursive LLM call: given a node, propose child functionalities; stop when none are new.
- **`sample_subtree(tree, rng)`** → variable-size subtree; controls per-API diversity level (few nodes = simple API, many nodes = rich API).
- **`synthesize_api(subtree, exemplar, llm)`** → `ApiDef` (JSON matching the schema above). Prompt must require: clear `description`, typed `parameters` with `properties`/`required`, support `array`/`dict` nesting, embed defaults in description, use `pattern` for constraints.
- **`apply_diversity_indicators(api, llm)`** → mutated `ApiDef`. Four operators (verbatim from p.3): (1) add new functionalities/parameters, (2) add constraints, (3) mutate parameter type, (4) update returned results.
- **`ApiExampleBuffer`** — FIFO/LRU buffer of `{subtree, api}` pairs used as few-shot exemplars; resampled each iteration.
- **`rule_check(api_or_dialog)`** — deterministic checker implementing Appendix B / Table 4 (see below).
- **`complexity_eval(sample, learner_M)`** — compute Eq. 1 NLL under the *learner* model; calibrate `[lower, upper]` from a small prior dataset.
- **Multi-agent dialog generator:**
  - `UserAgent` (with complication policy: simplify/complicate per evaluator feedback)
  - `AssistantAgent` (action space: call_api / ask_info / summarize / no_tool_use; **majority-vote over k generations**)
  - `ToolAgent` (simulated executor over `ApiDef`)
  - Loop until target turn count.
- **Model-verification sub-agents:** `HallucinationDetection`, `ConsistencyValidation`, `ToolResponseCheck` (§2.3 p.6) — each an LLM call with a focused yes/no + reason prompt (prompts not published).
- **Rule list (Appendix B / Table 4, p.14 — verbatim):**
  - *API Definition Clarity:* (1) complies with JSON Schema specs; (2) contains all necessary fields.
  - *Function Calling Executability:* (3) API name is in the tool list; (4) all required parameters provided; (5) parameter formats/patterns match the API definition (regex).
  - *Dialog Correctness:* (6) dialog contains all necessary fields; (7) assistant response not too long; (8) no invalid characters; (9) no mixed-language; (10) response is complete.
  - *Data Sample Consistency:* (11) API names in function-call and tool-response agree; (12) no format conflicts with system-prompt requirements; (13) dialogue role order correct; (14) tool response follows the function call.

---

## Concrete Parameters & Scales

| Quantity | Value | Source |
|---|---|---|
| Total APIs in pool | **26,507** | abstract (p.1), Table 1 (p.2) |
| Total domains | **390** | Table 1 (p.2) |
| Supported call types | nested, parallel, dependent, multi-type (irrelevance) | Table 1 (p.2) |
| Synthesis LLM | "a frontier LLM" — **not named** | §2.1 (p.3) |
| Fine-tune backbone (learner/evaluator) | **LLaMA-3.1-8B-Instruct** (also Qwen1.5-7B/14B-Chat, LLaMA-3-8B) | §3.1 (p.6), Table 8 (p.18) |
| Training set size (headline) | **~25,000** samples | Tables 6, 7 (pp.17–18) |
| Complexity-ablation subsets | 60,000 each (easy/medium/hard) | §3.3.2 (p.8) |
| Diversity-ablation subsets | ~30,000 each (low/med/high) | §3.3.3 (p.9) |
| Diversity clusters | **30** (built from context tree); ablation uses 6/14/30 | §3.3.3 (p.9) |
| SFT method | LoRA, **rank=16, alpha=32**, all modules | §3.1 (p.6), Table 5 (p.15) |
| Optimizer hyperparams | LR **1e-4**, warmup ratio **0.1**, cosine schedule, batch size **48**, epochs **3** | Table 5 (p.15) |
| BFCL test cases | 4,951 (3,951 single-turn + 1,000 multi-turn) | Appendix C.1 (p.14) |
| API-Bank test set | 314 dialogues, 753 API calls | Appendix C.1 (p.15) |
| Sampling temperatures | **not published** for any module | — |
| #evolution iterations, buffer size | **not published** | — |
| Context-tree depth / branching bound | **not published** | — |
| Seeding document corpus | **not published** | — |

---

## Caveats

1. **No Algorithm box / no pseudocode** in the paper. Everything algorithmic is prose; the only formal artifact is Eq. 1 (complexity NLL). All pseudocode in these notes is reconstructed.
2. **Context tree is image-only.** Figure 9 (p.14) shows just the Entertainment subtree (4 levels, ~6 named nodes). The full 390-domain tree, the recursion prompt, depth/branching bounds, and termination criterion are **not in the paper and not released**.
3. **No prompt templates for TSS / SDG / verification** are published. The only prompts in the appendix (Figs 13–16, pp.20–23) are the *benchmark* (BFCL, API-Bank) inference prompts, which double as the schema example.
4. **Synthesis LLM identity, temperatures, iteration counts, buffer size, dedup logic** are all unspecified.
5. **Per-API real-vs-synthetic provenance** is not flagged in the released data.
6. **ACEBench mapping (the reason we care):** ACEBench §3.1.1 cites ToolACE for (i) hierarchical context tree, (ii) self-evolution, (iii) synthetic-API grounding. All three are *described* here at the level above, but a faithful re-implementation needs the released ToolACE code (Huawei `Team-ACE` HF repo) or a reasonable substitute for the seeding corpus + recursion prompt. The schema, the diversity-indicator operators, the rule list, and the complexity-loss evaluator **are** specified well enough to implement directly.
7. **Role names caution:** "explorer/solver/observer" and "solution self-doubt" are **not** ToolACE terms — do not import them from ToolFlow-style descriptions when implementing the ToolACE-cited ACEBench path. ToolACE's self-checks are (a) assistant-action majority vote and (b) the three model-verification sub-agents.
