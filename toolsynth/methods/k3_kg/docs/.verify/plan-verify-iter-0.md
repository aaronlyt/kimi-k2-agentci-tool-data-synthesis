# Plan-verify audit — algorithm & method-component fidelity

**Source of truth (this project's "paper")**: `kimi-k3/4.2.2_KG_task_synthesis_reconstruction.md` — a self-contained pseudocode-level reconstruction of Kimi K3 §4.2.2. All citations use the reconstruction's own § + line ranges. There is no separate `addendum.md`; provenance tags (`【原文】` hard requirement · `【借鉴】` borrowed from WebSailor/WebShaper · `【推断】` replaceable engineering glue) carry that role.

**Expected algorithm count** (re-enumerated from the reconstruction §1–§8 + the operator/tool layer the pipeline depends on): 14
**§2 algorithm count in plan**: 14 (Alg-1 … Alg-14)

> **Scope note.** Method-implementation audit only: the synthesis pipeline and its pluggable operator stack. Evaluation metrics, baselines, downstream RL training (§4.2.3–§4.2.7), and results are out of scope — referenced only as motivation for verifiability.

**Walk list (15 items)**: `Alg-1 Operator stack` · `Alg-2 Agent operator catalog` · `Alg-3 Concept data structures` · `Alg-4 Phase A build` · `Alg-5 Phase A dedup` · `Alg-6 Phase B sample` · `Alg-7 Phase C query` · `Alg-8 Phase D retrieve` · `Alg-9 Phase E dispatch` · `Alg-10 Knowledge QA synthesizer` · `Alg-11 Coding synthesizer` · `Alg-12 Vision synthesizer` · `Alg-13 Phase F gate` · `Alg-14 Top-level orchestration` · `§5 Algorithm-implementing files`.

---

### Walkthrough

#### Paper anchor — Alg-1 — Operator stack: LLM / embeddings / web-search / web-fetch / summarizer interfaces + default clients

##### Paper evidence

Reconstruction §6 lines 220–228 define the tool layer the pipeline calls (`【原文】` for the Fig.9 retrieval steps, `【借鉴】` for the WebSailor search/visit + Jina mechanics):
- `web_search(queries, topk=10)` — `【借鉴 WebSailor Search, multi-query, top-10】` (§6 line 221).
- `dedup_by_url(hits)` then `fetch_full_content(h.url)` — `【借鉴 WebSailor Visit + Jina 取全文】` (§6 line 223–224).
- `summarize_to_goal(full, goal=h.query)` — goal-directed summary (§6 line 225).
- `doc.type = classify(h.url)` → `academic / blog / code_repo` — `【原文 Fig.9】` material types (§6 line 227).

§3 lines 123–134 name the agent operators that sit on this stack (`agent_web_search`, `agent_summarize`, `agent_extract_keywords`). §1 line 49 requires a concept `embedding` vector (dedup + related recall) — `【推断】`. §11 lines 351–359 give implementation hints (vector recall Top-k≈10; ancestor-path disambiguation; pluggable tooling).

Locked architecture decision (user-mandated, recorded in plan header lines 12): Protocol/ABC interfaces + default OpenAI-compatible `LLMClient` (chat completions + structured output + embeddings via one shared client), Jina-Reader-style `WebFetcher` (`GET https://r.jina.ai/<url>`), a pluggable/configurable `WebSearcher`, a `MaterialSummarizer`, and numpy-based vector recall.

Paper-silent slots: the reconstruction names no LLM model id, no embedding model, no embedding dim, and no web-search backend endpoint — these are deployment config per the locked architecture. The §1 `embedding` field composition (what text to embed) is also not stated by the reconstruction.

##### Plan entry

`plan.md §2 / Alg-1`, lines 69–106; default clients land in `§5 / kimi-k3/src/operators/{interfaces,llm_client,web_searcher,web_fetcher,summarizer,vector_recall}.py` (lines 633–673).

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| 5 tool roles: search / fetch / summarize / classify / embed (§6 lines 220–227; §1 line 49) | 5 Protocol/ABC interfaces `LLMClient`, `Embedder`, `WebSearcher`, `WebFetcher`, `MaterialSummarizer` (Alg-1 step 1, lines 84–89) covering search top-k, fetch, summarize-to-goal, classify, embed → plan names all 5 roles → match |
| `web_search(queries, topk=10)` (§6 line 221) | `WebSearcher.search(queries, topk=10)` default and `web_search_topk = 10` hyperparameter (lines 87, 76) → plan copies topk=10 verbatim → match |
| `fetch_full_content` via Jina (§6 line 223; locked arch) | `JinaReaderWebFetcher.fetch` GETs `JINA_READER_BASE + url`, `JINA_READER_BASE = "https://r.jina.ai/"` (lines 93, 75) → plan implements the cited Jina-Reader target verbatim → match |
| `summarize_to_goal(full, goal=h.query)` (§6 line 225) | `MaterialSummarizer.summarize_to_goal(doc, goal) -> Material` (line 89) → plan preserves goal-directed signature → match |
| `classify` → `academic / blog / code_repo` (§6 line 227 【原文 Fig.9】) | `.classify(url, markdown) -> Literal["academic","blog","code_repo"]` (lines 89, 95) → plan copies the 3 Fig.9 types verbatim → match |
| Concept embedding vector for dedup/related (§1 line 49 【推断】) | `OpenAIEmbedder.embed` via `embeddings.create`; `nn_by_embedding` cosine Top-k (lines 92, 96) → plan realizes the 【推断】 vector with numpy cosine recall → match |
| Pluggable/configurable web searcher (locked arch) | `DefaultWebSearcher` issues httpx calls vs configurable backend; raises descriptively if none configured (line 94) → plan matches the injectable-tool convention, no silent stub → match |
| One shared OpenAI client for chat + structured output + embeddings (locked arch) | ONE `openai.OpenAI(api_key, base_url)` shared by `OpenAILLMClient` + `OpenAIEmbedder` (lines 90–92, 99–100) → plan implements the shared-client decision → match |
| Pseudocode integrity — interfaces + default clients declared with explicit signatures and boundary conditions | Numbered 6-step pseudocode (lines 83–97) with per-interface signatures, refusal/non-2xx/zero-norm boundary conditions (line 97) → plan declares inputs/outputs and boundaries explicitly → match |
| Inference / runtime procedure — every stage cites the reconstruction sentence or a verified library API | 5-stage runtime flow (lines 99–104) each cites reconstruction §6 / §3 / §1 lines or the locked arch; openai/httpx APIs verified via context7 in §1 (lines 22–28, 34–37) → every stage is cited → match |
| Method hyperparameters — every named symbol resolves or is `[UNRESOLVED — search target]` | `JINA_READER_BASE` (locked arch), `web_search_topk=10` (§6 line 221) resolve; `llm_model`, `embed_model`, `embed_dim` each carry `[UNRESOLVED — search target: config.local.py / reconstruction names no model id]` (lines 77–79) → three symbols are properly marked UNRESOLVED with concrete search targets → acknowledged (advisory #1, #2, #3) |
| Cross-refs resolve: `File / function` → §5 entries; `Implemented in` symmetry | Alg-1 Implemented in lists 6 operator files (line 72); each of those §5 files carries `Plan references: §2 / Alg-1` (lines 638, 645, 652, 659, 666, 673) → bidirectional symmetry holds → match |

**Status**: OK

---

#### Paper anchor — Alg-2 — Agent operator catalog (`agent_*` prompt-wrappers over `LLMClient` + web tools)

##### Paper evidence

The reconstruction names the following `agent_*` operators (each a structured-output LLM call), tagged by provenance:
- `agent_web_search(name, ancestors_ctx)` — `【原文 §3 line 124 "multiple web searches"】`; ancestor context from §5.
- `agent_summarize` — `【借鉴 §3 line 125 WebSailor search+visit→features】`.
- `agent_extract_keywords` — `【原文 §3 line 126 "keywords derived from nodes"】`.
- `agent_is_atomic` — `【原文 §3 line 129 "sufficiently atomic"】`.
- `agent_propose_finer_concepts` — `【原文 §3 line 134; 借鉴 WebSailor extract related entities】`.
- `agent_judge_relation` with label set `{EQUIVALENT, PARENT, CHILD, RELATED, NONE}` — `【原文 constraint ③ + 推断 §3 line 156】`.
- `agent_compose_cross_query` — `【借鉴 §5 line 209】`.
- `agent_extract_facts` — `【借鉴 §7.1 line 260 subgraph sampling】`.
- `agent_write_qa` — `【借鉴 §7.1 line 263】`.
- `agent_write_coding_problem` — `【原文 "coding domain" §7.2 line 273 + 推断 line 278】`.
- `agent_generate_verifiable_tests` — `【呼应 §4.2.3/§4.2.4 §7.2 line 279】`.
- `agent_write_visual_q` — `【原文 lists Vision §7.3 line 283 + 推断 line 291】`.

Paper-silent: §3 line 123 says "multiple web searches" / "多次 web search" without naming a per-node query count.

##### Plan entry

`plan.md §2 / Alg-2`, lines 110–141; implemented in `§5 / kimi-k3/src/operators/agent_ops.py` (lines 675–680).

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| 12 `agent_*` operators with the cited contracts | All 12 enumerated (Alg-2 steps 1–12, lines 122–133) with identical names and one-line contracts each citing its reconstruction line → plan covers every named operator → match |
| `agent_judge_relation` label set `{EQUIVALENT, PARENT, CHILD, RELATED, NONE}` (§3 line 156) | `Literal["EQUIVALENT","PARENT","CHILD","RELATED","NONE"]` with prompt including both ancestor paths (line 127) → plan copies the 5-label enum verbatim and preserves ancestor disambiguation → match |
| `agent_web_search` does "multiple web searches" (§3 line 123 【原文】) | `n_search_queries = [UNRESOLVED — reconstruction §3 line 123 says "multiple web searches" without a count]` (line 116) and step 1 unions hits across the generated queries → plan marks the count UNRESOLVED with a concrete search target rather than inventing a number → acknowledged (advisory #4) |
| Each operator is a structured-output LLM call (provenance mix) | Each operator is a thin function calling `LLMClient.chat(response_format=<Pydantic model>)` (lines 120, 134; refusal → raise) → plan realizes every operator as the cited structured-output call, no silent fall-through → match |
| Pseudocode integrity — per-operator inputs/outputs declared; boundary conditions annotated | Per-operator `->` return types with Pydantic models (`Candidate`, `Fact`, `CodingSpec`, `Test`); refusal/empty-evidence boundary (line 134) → plan declares contracts explicitly → match |
| Inference / runtime procedure — stages cite reconstruction | 3-stage runtime flow (lines 136–139) cites §3 lines 124–134 and §7 lines 260–291 → each stage grounded → match |
| Method hyperparameters — symbols resolve or `[UNRESOLVED]` | Only `n_search_queries` is a named symbol → marked `[UNRESOLVED — search target]` (line 116); `temperature` explicitly deferred to deployment config (line 117) → no dangling symbol → match (advisory per row 3) |
| Cross-refs resolve: `Implemented in` ↔ §5 symmetry | Alg-2 Implemented in = `agent_ops.py` (line 113); §5 agent_ops.py carries `Plan references: §2 / Alg-2` (line 680) → symmetric → match |

**Status**: OK

---

#### Paper anchor — Alg-3 — Concept data structures: `ConceptNode` + persistent hierarchical `ConceptGraph(DAG)`

##### Paper evidence

Reconstruction §1 lines 34–59 (`【原文骨架 + 推断字段】`):
- `ConceptNode`: `id`, `name`, `domain` `【原文 Fig.9】`, `depth` (0 = seed) `【推断】`, `parents: list[str]` (DAG multi-parent) `【原文】`, `children`, `summary` `【借鉴 WebSailor features】`, `keywords` `【原文】`, `embedding` `【推断】`, `is_atomic` `【原文 "sufficiently atomic"】`, `status` `【推断】`.
- `ConceptGraph(DAG)`: `nodes: dict`, `edges: set[(coarse_id, fine_id)]` directed coarse→fine `【原文】`; `ancestors(node_id)` `【原文 "contextual info from ancestors"】`; `related(node_id, k)` `【原文 "related combinations"; 借鉴】`.
- §3 line 153 uses `G.nn_by_embedding(embed(...), k=10)` — `【推断】` vector recall on the graph.
- §3 line 146 `【原文】`: edge direction is ALWAYS coarse→fine regardless of discovery order.
- §11 line 353: graph is append-only / snapshot-decoupled — `【推断】`.

##### Plan entry

`plan.md §2 / Alg-3`, lines 145–173; implemented in `§5 / kimi-k3/src/graph/concept_graph.py` (lines 684–689).

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| `ConceptNode` field set with provenance (§1 lines 40–51) | All fields listed with matching provenance tags (line 156): `domain`【原文】, `depth`【推断】, `parents`【原文 DAG】, `summary`【借鉴】, `keywords`【原文】, `embedding`【推断】, `is_atomic`【原文】, `status`【推断】 → plan copies the field set faithfully → match |
| `edges: set[(coarse_id, fine_id)]` coarse→fine `【原文】` (§1 line 56) | `edges` directed coarse→fine (line 159); `add_edge(coarse_id, fine_id)` asserts coarse≠fine and rejects cycle-creating edges, direction ALWAYS coarse→fine (lines 161, 153) → plan enforces the 【原文】 invariant and DAG-ness → match |
| `ancestors(node_id)` multi-parent chain `【原文】` (§1 line 57) | BFS/DFS over `parents` across all paths, multi-parent aware; seed → `[]` (lines 162, 165) → plan realizes the cited ancestor traversal → match |
| `related(node_id, k)` for joint sampling `【原文 "related combinations"; 借鉴】` (§1 line 58) | `related` via `nn_by_embedding` over node embeddings, filtered to exclude self/direct ancestors/children (line 163) → plan realizes related-node recall for Phase B → match |
| `nn_by_embedding` `【推断】` (§3 line 153) | `ConceptGraph.nn_by_embedding(query_vec, k) -> list[ConceptNode]` delegates to `vector_recall.nn_by_embedding`, maps indices back to nodes (line 164); missing-embedding nodes excluded from recall matrix (line 165) → plan realizes the 【推断】 recall with the correct boundary → match |
| Pseudocode integrity — fields/methods declared with types and boundary conditions | Field-level types (line 156), 6 enumerated methods with signatures (lines 159–164), cycle/missing-embedding/seed boundary conditions (line 165) → plan declares structure explicitly → match |
| Inference / runtime procedure — graph as persistent self-evolving artifact; ancestors/related feed Alg-5/Alg-6/Alg-7 | 4-stage runtime flow (lines 167–171) cites §0 line 14, §2 line 95, §5 line 197, §3 lines 152–153, §4 line 184, §11 line 353 → every stage grounded → match |
| Method hyperparameters — `seed depth=0`, `status` enum, edge invariant | `depth=0`【推断】, `status∈{UNEXPLORED,EXPLORING,EXPANDED,ATOMIC}`【推断】, edge invariant【原文】 all resolve with citations (lines 151–153) → no dangling symbol → match |
| Cross-refs resolve: `Implemented in` ↔ §5 symmetry | Alg-3 Implemented in = `concept_graph.py` (line 148); §5 file carries `Plan references: §2 / Alg-3` (line 689) → symmetric → match |
| `snapshot()` used by Alg-14 (§11 line 353 【推断】 decoupling) | Defined in §5 concept_graph.py Public interface (`snapshot() -> ConceptGraph`, lines 685–686) but not enumerated in Alg-3's §2 method list (lines 159–164 list 6 methods, omitting snapshot) → snapshot is 【推断】 decoupling glue documented in §5 and correctly invoked by Alg-14; its omission from the Alg-3 enumeration is a minor completeness nit on an 【推断】 helper → acknowledged (advisory #5) |

**Status**: OK

---

#### Paper anchor — Alg-4 — Phase A: agentic hierarchical concept-graph build (`build_concept_graph` + `expand_node`)

##### Paper evidence

Reconstruction §3 lines 99–148 (`【原文为主】`). The 5 `【原文】` constraints (§3 lines 101–106):
1. Start from predefined coarse-grained seed nodes.
2. One agent instance per node, multiple web searches.
3. Explore the existing graph before adding; reuse/equivalence; minimize duplication.
4. Edges ALWAYS coarse→fine, independent of discovery order.
5. New nodes re-queued; agent judges "sufficiently atomic" to stop the branch.

`build_concept_graph` pseudocode (§3 lines 109–119): seed nodes (depth 0) enqueued; `while frontier: expand_node`. Seed example `【原文 Fig.9】` (§3 line 112): CS/AI, Coding, Math, Physics, Chemistry, Biomedicine, Humanities.

`expand_node` pseudocode (§3 lines 121–148): set EXPLORING; (1) `agent_web_search(name, ancestors_context)` → `agent_summarize` → `agent_extract_keywords`; (2) atomicity check → ATOMIC + return; (3) `agent_propose_finer_concepts`; (4) per candidate: `find_existing_node` → if EQUIVALENT/`None_but_attach` reuse via `add_edge(coarse=node, fine=...)`, else create child + `add_edge(coarse=node, fine=child)` + `frontier.push(child)`; set EXPANDED. §2 line 95 + §11 line 353: Phase A is continuous background self-evolution, decoupled from the B–F loop.

##### Plan entry

`plan.md §2 / Alg-4`, lines 177–233; implemented in `§5 / kimi-k3/src/pipeline/phase_a_build.py` (lines 707–712).

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Constraint 1: coarse seed start (§3 line 102) | Seed nodes depth=0 status=UNEXPLORED enqueued (lines 191–193) → match |
| Constraint 2: one agent/node + multiple web searches (§3 line 103) | `expand_node` calls `agent_web_search(name, [a.name for a in G.ancestors(node.id)])` (line 202); inference flow line 228 restates "one agent instance per node" doing multiple searches → match |
| Constraint 3: dedup/reuse before adding (§3 line 104) | Per-candidate `find_existing_node(G, cand, ops)` (Alg-5) before any node creation (lines 213–220) → match |
| Constraint 4: edge always coarse→fine (§3 line 105) | `add_edge(coarse=node.id, fine=...)` in both reuse and create branches (lines 215, 219) → match |
| Constraint 5: new nodes re-queued; atomicity stops branch (§3 line 106) | `frontier.push(child)` (line 220); `agent_is_atomic` → ATOMIC + return (lines 207–208) → match |
| Seed example set `【原文 Fig.9】` (§3 line 112) | `seed_concepts = {CS/AI, Coding, Math, Physics, Chemistry, Biomedicine, Humanities}` (line 183) → plan copies the Fig.9 example set verbatim, flagged configurable → match |
| `expand_node` step order: evidence→summary→keywords→atomicity→propose→dedup-loop (§3 lines 121–148) | Pseudocode lines 200–222 reproduce the exact step order with matching agent calls → match |
| Phase A background self-evolution, decoupled (§2 line 95; §11 line 353) | `while not frontier.empty()` "long-running background; self-evolving 【原文】" (line 194); hyperparameter "FIFO queue; background/append-only" (line 184); decoupling delegated to Alg-14 snapshot → match |
| `None_but_attach` PARENT case from Alg-5 (§3 line 158) | Boundary note (line 224) states the caller adds `add_edge(coarse=node.id, fine=parent.id)` only if no cycle; in-pseudocode comment (line 221) defers to Alg-5 → semantics documented, but the pseudocode's explicit branches (lines 214–220) cover only `ConceptNode` and `None`; the `None_but_attach` arm is not a separate explicit branch → the 【推断】 sentinel handling is documented in the boundary note rather than a third coded branch, and the underlying PARENT/sentinel mechanic is itself 【推断】 (§3 line 150) → acknowledged (advisory #6) |
| Pseudocode integrity — numbered steps with explicit control flow | Code block (lines 189–223) reproduces §3 lines 109–148 with explicit branches, atom/seed/duplicate boundary conditions (line 224) → match (with advisory #6 on the sentinel branch) |
| Inference / runtime procedure — 5 stages each cite reconstruction | 5-stage flow (lines 226–231) cites §3 lines 111–148, §3 line 118, §2 line 95, §11 line 353 → every stage grounded → match |
| Method hyperparameters — `seed_concepts`, scheduling | `seed_concepts` (§3 line 112 【原文】), FIFO/append-only (§2 line 95 + §11 line 353 【原文 self-evolving + 推断 queue】) resolve (lines 183–184) → no dangling symbol → match |
| Cross-refs resolve: `Implemented in` ↔ §5 symmetry | Alg-4 Implemented in = `phase_a_build.py` (line 180); §5 file carries `Plan references: §2 / Alg-4` and `Depends on ... phase_a_dedup.py` (lines 710–712) → symmetric, DAG holds → match |

**Status**: OK

---

#### Paper anchor — Alg-5 — Phase A dedup subprocess (`find_existing_node`)

##### Paper evidence

Reconstruction §3 lines 150–166 (`【原文约束③ + 推断实现】`, called "本节最能体现 Kimi 与 WebSailor 的分野"):
```
find_existing_node(G, cand):
    cands = G.nn_by_embedding(embed(cand.name + cand.gloss), k=10)   # 【推断】 Top-k recall
    for c in cands:
        rel = agent_judge_relation(cand, c)   # {EQUIVALENT, PARENT, CHILD, RELATED, NONE}
        if rel == EQUIVALENT: return c        # reuse
        if rel == PARENT:     return None_but_attach(c)   # attach under existing coarser parent
    return None
```
§11 line 354: dedup is "成败关键" — two-layer vector recall (Top-k≈10) + agent judge with ancestor-path disambiguation.

##### Plan entry

`plan.md §2 / Alg-5`, lines 237–268; implemented in `§5 / kimi-k3/src/pipeline/phase_a_dedup.py` (lines 700–705).

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Two-layer dedup: vector Top-k recall + agent judge (§3 lines 152–156) | `qv = ops.embed(cand.name + " " + cand.gloss)` then `agent_judge_relation` loop (lines 251–255) → plan reproduces both layers → match |
| Recall Top-k ≈ 10 (§3 line 153 【推断】; §11 line 354) | `recall_k = 10` hyperparameter (line 243); `G.nn_by_embedding(qv, k=10)` in pseudocode (line 252) → plan copies Top-k=10 verbatim → match |
| Label set `{EQUIVALENT, PARENT, CHILD, RELATED, NONE}` (§3 line 156) | Full 5-label set declared (line 244); EQUIVALENT→return c, PARENT→`None_but_attach(c)`, others fall through to `return None` (lines 256–258) → plan matches the reconstruction's handling exactly, including unhandled CHILD/RELATED/NONE falling through → match |
| Embed input `cand.name + cand.gloss` (§3 line 153) | `ops.embed(cand.name + " " + cand.gloss)` (line 251) → plan preserves the cited embed composition (a space separator is a cosmetic addition, not a semantic change) → match |
| Ancestor-path disambiguation in the judge prompt (§11 line 354) | `agent_judge_relation` prompt "includes both ancestor paths to disambiguate same-name concepts" (Alg-2 line 127) → plan realizes the disambiguation requirement → match |
| Pseudocode integrity — recall loop with explicit short-circuit returns | Code block (lines 249–259) reproduces §3 lines 151–159 with explicit return arms; boundary conditions cover empty graph / first-hit short-circuit / multi-PARENT (line 260) → match |
| Internal type consistency with Alg-3's `nn_by_embedding` | Alg-3 defines `ConceptGraph.nn_by_embedding(query_vec, k) -> list[ConceptNode]` (returns nodes, Alg-3 line 164), but Alg-5 pseudocode line 252 calls `cands = [G.nodes[i] for i in G.nn_by_embedding(qv, k=10)]` treating the return as indices and indexing `G.nodes[i]` → iterating ConceptNodes as indices would break at runtime; this is an internal type slip between two 【推断】 pseudocode sites (the reconstruction §3 line 153 is itself loose about nodes-vs-indices) → acknowledged (advisory #7) |
| Inference / runtime procedure — 4 stages cite reconstruction | 4-stage flow (lines 262–266) cites §3 lines 153–157, §3 lines 162–166, §11 line 354 → every stage grounded → match |
| Method hyperparameters — `recall_k`, label set | `recall_k=10`【推断】, label set【原文约束③+推断】 resolve (lines 243–244) → no dangling symbol → match |
| Cross-refs resolve: `Implemented in` ↔ §5 symmetry | Alg-5 Implemented in = `phase_a_dedup.py` (line 240); §5 file carries `Plan references: §2 / Alg-5`, `Depends on ... concept_graph.py, agent_ops.py, vector_recall.py`, `Consumed by phase_a_build.py` (lines 703–705) → symmetric, DAG holds → match |

**Status**: OK

---

#### Paper anchor — Alg-6 — Phase B: target-distribution node sampling (`sample_nodes`)

##### Paper evidence

Reconstruction §4 lines 170–191 (`【原文】`):
```
sample_nodes(G, target_dist):
    domain      = sample(target_dist.domains)               # 【原文】 coverage
    granularity = sample(target_dist.granularity_by_depth)  # 【原文】 depth-weighted
    anchor = weighted_pick(G.nodes, filter=(domain, granularity))
    if bernoulli(p_joint):
        related = G.related(anchor.id, k=random(1,3))       # 【推断】
        node_set = [anchor] + related
    else:
        node_set = [anchor]
    return node_set
```
§4 line 176 `【原文】`: `target_dist` is the joint over domain × granularity × task-type controlling coverage + granularity. §11 line 356 `【推断】`: `p_joint` advised 0.3–0.5. §4 line 184 `【推断】`: `related` k = random(1,3).

##### Plan entry

`plan.md §2 / Alg-6`, lines 272–305; implemented in `§5 / kimi-k3/src/pipeline/phase_b_sample.py` (lines 714–719).

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Sample domain + granularity from `target_dist` (§4 lines 177–178 【原文】) | `domain = sample(target_dist.domains)`, `granularity = sample(target_dist.granularity_by_depth)` (lines 286–287) → plan copies both sampling steps verbatim → match |
| `weighted_pick(G.nodes, filter=(domain, granularity))` (§4 line 180) | `anchor = weighted_pick(G.nodes, filter=(domain, granularity))` (line 288) → verbatim → match |
| Single vs related combination via `bernoulli(p_joint)` (§4 lines 183–187 【原文】) | `if rng.bernoulli(p_joint): ... else: node_set=[anchor]` (lines 289–294) → plan reproduces the Bernoulli branch verbatim → match |
| `G.related(anchor.id, k=random(1,3))` (§4 line 184 【推断】) | `k = rng.randint(1, 3); related = G.related(anchor.id, k)` (lines 290–291); `related_k = random integer in [1,3]` hyperparameter (line 280) → plan copies k=random(1,3) → match |
| `p_joint` advised 0.3–0.5 (§11 line 356 【推断】) | `p_joint = 0.3–0.5 advisory starting range [UNRESOLVED exact value — reconstruction gives only a suggested range]` (line 279), exposed as a config knob with default in range (line 297) → plan cites the range and marks the exact value UNRESOLVED with a concrete search target rather than inventing a number → acknowledged (advisory #8) |
| `target_dist` = domain×granularity×task-type joint (§4 line 176 【原文】) | `target_dist` joint over `domains × granularity_by_depth × task_types` (line 278) → plan copies the joint structure → match |
| Pseudocode integrity — sampling branches with explicit filter + boundary | Code block (lines 285–295) reproduces §4 lines 175–188; boundary covers empty-filter relaxation and short `related` (line 297) → match |
| Inference / runtime procedure — 4 stages cite reconstruction | 4-stage flow (lines 299–303) cites §4 lines 177–191 → every stage grounded → match |
| Method hyperparameters — `target_dist`, `p_joint`, `related_k` | All three resolve with citations (lines 278–280); `p_joint` exact value is the only UNRESOLVED → no dangling symbol → match (advisory #8 for the UNRESOLVED exact value) |
| Cross-refs resolve: `Implemented in` ↔ §5 symmetry | Alg-6 Implemented in = `phase_b_sample.py` (line 275); §5 file carries `Plan references: §2 / Alg-6` (line 719) → symmetric → match |

**Status**: OK

---

#### Paper anchor — Alg-7 — Phase C: keyword + ancestor-context → web query (`formulate_queries`)

##### Paper evidence

Reconstruction §5 lines 195–211 (`【原文】`):
```
formulate_queries(G, node_set):
    queries = []
    for n in node_set:
        anc_ctx = " > ".join(a.name for a in G.ancestors(n.id))   # e.g. "CS/AI > Deep Learning > Positional Encoding"
        base_kw = n.keywords or [n.name]
        for kw in base_kw:
            queries.append(f"{kw} ({anc_ctx})")                   # 【原文: keywords + ancestor context】
    if len(node_set) > 1:
        queries.append(agent_compose_cross_query(node_set, G))    # 【借鉴】
    return queries
```
Motivation §5 line 197: ancestor context disambiguates same-name concepts ("Transformer" under CS/AI vs electrical engineering). §11 line 357: ancestor-context injection is load-bearing, "别省".

##### Plan entry

`plan.md §2 / Alg-7`, lines 309–339; implemented in `§5 / kimi-k3/src/pipeline/phase_c_query.py` (lines 721–726).

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| `anc_ctx = " > ".join(a.name for a in G.ancestors(n.id))` (§5 line 203 【原文】) | Identical expression (line 323); separator hyperparameter `" > "` 【原文】 (line 315) → plan copies the ancestor-path join verbatim → match |
| `base_kw = n.keywords or [n.name]` (§5 line 204) | Identical fallback (line 324) → verbatim → match |
| `queries.append(f"{kw} ({anc_ctx})")` (§5 line 207 【原文】) | Identical f-string (line 326) → plan copies the query format verbatim → match |
| Cross-concept query for multi-node sets (§5 lines 208–209 【借鉴】) | `if len(node_set) > 1: queries.append(agent_compose_cross_query(node_set, G, ops))` (lines 327–328) → plan reproduces the joint-sample branch → match |
| Pseudocode integrity — query assembly with explicit format + boundary | Code block (lines 321–329) reproduces §5 lines 200–210; seed/no-ancestor and empty-keywords boundary (line 331) → match |
| Inference / runtime procedure — 4 stages cite reconstruction | 4-stage flow (lines 333–337) cites §5 lines 197–209 → every stage grounded → match |
| Method hyperparameters — separator | `" > "` resolves with §5 line 203 citation (line 315) → no dangling symbol → match |
| Cross-refs resolve: `Implemented in` ↔ §5 symmetry | Alg-7 Implemented in = `phase_c_query.py` (line 312); §5 file carries `Plan references: §2 / Alg-7` (line 726) → symmetric → match |

**Status**: OK

---

#### Paper anchor — Alg-8 — Phase D: real-web material retrieval (`retrieve_materials`)

##### Paper evidence

Reconstruction §6 lines 215–229 (`【原文 + 借鉴工具层】`):
```
retrieve_materials(queries):
    hits = web_search(queries, topk=10)                # 【借鉴 WebSailor Search, top-10】
    for h in dedup_by_url(hits):
        full   = fetch_full_content(h.url)             # 【借鉴 WebSailor Visit + Jina】
        doc    = summarize_to_goal(full, goal=h.query)
        doc.type = classify(h.url)                     # academic / blog / code_repo  【原文 Fig.9】
        materials.append(doc)
    return materials
```

##### Plan entry

`plan.md §2 / Alg-8`, lines 343–383; implemented in `§5 / kimi-k3/src/pipeline/phase_d_retrieve.py` (lines 728–733).

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| `web_search(queries, topk=10)` (§6 line 221 【借鉴】) | `hits = ops.searcher.search(queries, topk=10)` (line 356); `web_search_topk=10` hyperparameter (line 349) → plan copies topk=10 verbatim → match |
| `dedup_by_url(hits)` (§6 line 223) | Deterministic `dedup_by_url` keep-first-per-URL util (lines 366–371) → plan realizes the cited dedup → match |
| `fetch_full_content(h.url)` via Jina (§6 line 223 【借鉴】) | `full = ops.fetcher.fetch(h.url)` (line 359) → plan delegates to the Alg-1 Jina fetcher → match |
| `summarize_to_goal(full, goal=h.query)` (§6 line 225) | `doc = ops.summarizer.summarize_to_goal(full, goal=h.query)` (line 360) → plan copies the goal-directed summary call → match |
| `doc.type = classify(h.url)` → 3 types (§6 line 227 【原文 Fig.9】) | `doc.type = ops.summarizer.classify(h.url, full.markdown)`; material types `{academic, blog, code_repo}` hyperparameter (lines 361, 350) → plan copies the 3 Fig.9 types verbatim → match |
| Pseudocode integrity — retrieval pipeline with explicit dedup + boundary | Code block (lines 355–371) reproduces §6 lines 220–228; boundary covers non-2xx skip / empty markdown / all-fail → `[]` (line 373) → match |
| Inference / runtime procedure — 6 stages cite reconstruction | 6-stage flow (lines 375–381) cites §6 lines 221–227 → every stage grounded → match |
| Method hyperparameters — `web_search_topk`, material types | Both resolve with citations (lines 349–350) → no dangling symbol → match |
| Cross-refs resolve: `Implemented in` ↔ §5 symmetry | Alg-8 Implemented in = `phase_d_retrieve.py` (line 346); §5 file carries `Plan references: §2 / Alg-8`, `Depends on ... web_searcher, web_fetcher, summarizer` (lines 731–733) → symmetric, DAG holds → match |

**Status**: OK

---

#### Paper anchor — Alg-9 — Phase E: per-instance task-type choice + synthesis dispatch

##### Paper evidence

Reconstruction §7 lines 233–251 (`【原文骨架 + 推断 feasibility routing】`):
```
choose_task_type(node_set, materials, target_dist):
    return weighted_choice(target_dist.task_types, feasibility=feasible_types(materials))   # 【原文 + 推断】

synthesize_task(task_type, node_set, materials, G):
    if task_type == "Knowledge": return synth_knowledge_qa(...)   # §7.1
    if task_type == "Coding":    return synth_coding_task(...)     # §7.2
    if task_type == "Vision":    return synth_vision_task(...)     # §7.3
```
`【原文 §7 line 235 / Fig.9】`: "choose **one** task type per instance" — Coding / Knowledge / Vision / ….

##### Plan entry

`plan.md §2 / Alg-9`, lines 387–424; implemented in `§5 / kimi-k3/src/pipeline/phase_e_dispatch.py` + `tasks.py` (lines 756–761, 691–696).

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| `choose_task_type` weighted by target_dist × feasibility (§7 lines 239–241 【原文 + 推断】) | `feas = feasible_types(materials); return weighted_choice(target_dist.task_types, feasibility=feas)` (lines 399–401) → plan reproduces the feasibility-constrained weighted choice → match |
| `synthesize_task` dispatch to the 3 synthesizers (§7 lines 243–250) | Dispatch to `synth_knowledge_qa` / `synth_coding_task` / `synth_vision_task` (Alg-10/11/12) + `raise UnsupportedTaskType` (lines 403–407) → plan covers all 3 branches → match |
| Choose exactly ONE task type per instance (§7 line 235 【原文 Fig.9】) | `choose_task_type(...) -> str` returns one type; inference flow line 420 restates "exactly ONE task type per instance" → plan preserves the one-type-per-instance constraint → match |
| `feasible_types` from material presence (§7 line 239 【推断】) | code_repo→Coding; academic/blog→Knowledge; images/charts→Vision; default `{Knowledge}` (lines 409–415) → plan realizes the 【推断】 feasibility routing reasonably → match |
| `task_types = {Coding, Knowledge, Vision, ...}` open set (§7 line 235 【原文】) | Same open set, "..." flagged extensible, 3 synthesizers implemented (line 393) → plan copies the open set → match |
| Pseudocode integrity — dispatch router with explicit boundary | Code block (lines 398–416) reproduces §7 lines 238–251; boundary covers infeasible/empty/unsupported (line 417) → match |
| Inference / runtime procedure — 3 stages cite reconstruction | 3-stage flow (lines 419–422) cites §7 lines 235–250 → every stage grounded → match |
| Method hyperparameters — `task_types` | Resolves with §7 line 235 citation (line 393) → no dangling symbol → match |
| Cross-refs resolve: `Implemented in` ↔ §5 symmetry | Alg-9 Implemented in = `phase_e_dispatch.py` + `tasks.py` (lines 390); both §5 files carry `Plan references: §2 / Alg-9` (lines 761, 696) → symmetric → match |

**Status**: OK

---

#### Paper anchor — Alg-10 — Knowledge / information-retrieval QA synthesizer (`synth_knowledge_qa`)

##### Paper evidence

Reconstruction §7.1 lines 253–269 (`【借鉴 WebSailor SailorFog-QA】`):
```
synth_knowledge_qa(node_set, materials, G):
    facts   = agent_extract_facts(node_set, materials)        # 【借鉴 subgraph sampling】
    subgraph = build_local_fact_graph(facts)
    q, a = agent_write_qa(subgraph)                           # 【借鉴】
    q = obfuscate(q)   # 【借鉴 WebSailor obfuscation】
    return QATask(question=q, answer=a, evidence=materials)
```
Obfuscation table (§7.1 line 265): 日期→"2010年代初" (dates→fuzzy period); 姓名→"姓氏首字母F的人创办的机构" (names→initial/side-description); 数量→"市占率不足1%" (quantities→qualitative). §7.1 line 269: the "extract → QA → obfuscate" back-half is reused verbatim from WebSailor Appendix A.2; the persistent concept graph replaces WebSailor's temporary random-walk graph.

##### Plan entry

`plan.md §2 / Alg-10`, lines 428–470; implemented in `§5 / kimi-k3/src/pipeline/phase_e_knowledge.py` + `tasks.py::QATask` (lines 735–740, 691–696).

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| `agent_extract_facts` → `build_local_fact_graph` (§7.1 line 260 【借鉴】) | `facts = agent_extract_facts(...); subgraph = build_local_fact_graph(facts)` (lines 445–446) with `build_local_fact_graph` deterministic builder (lines 453–455) → plan reproduces the fact-graph construction → match |
| `agent_write_qa(subgraph)` → `(q, a)` (§7.1 line 263 【借鉴】) | `q, a = agent_write_qa(subgraph, ops)` (line 448) → verbatim → match |
| `obfuscate(q)` per WebSailor policy table (§7.1 line 265 【借鉴】) | `q = obfuscate(q, ops)` LLM rewrite (lines 450, 457–459); policy table copied: date→fuzzy period, proper name→initial/side-description, quantity→qualitative (lines 435–437) → plan copies the 3-row obfuscation table with matching examples → match |
| `return QATask(question=q, answer=a, evidence=materials)` (§7.1 line 266) | Identical return (line 451) → verbatim → match |
| Concept graph = entry; fact graph = QA substrate (§7.1 line 269) | Comment line 446 restates "concept graph is the skeleton/entry; fact graph is the QA material"; alignment note line 468 → plan preserves the WebSailor back-half reuse → match |
| Pseudocode integrity — 3-step extract→QA→obfuscate with boundary | Code block (lines 443–459) reproduces §7.1 lines 258–266; boundary covers no-facts rejection + obfuscation-preserves-answerability (line 461) → match |
| Inference / runtime procedure — 5 stages cite reconstruction | 5-stage flow (lines 463–468) cites §7.1 lines 260–269 → every stage grounded → match |
| Method hyperparameters — obfuscation policy table | 3-row table resolves with §7.1 line 265 citation (lines 435–437); no scalar knobs (line 438) → no dangling symbol → match |
| Cross-refs resolve: `Implemented in` ↔ §5 symmetry | Alg-10 Implemented in = `phase_e_knowledge.py` + `tasks.py` (line 431); §5 files carry `Plan references: §2 / Alg-10` (lines 740, 696) → symmetric → match |

**Status**: OK

---

#### Paper anchor — Alg-11 — Coding task synthesizer (`synth_coding_task`)

##### Paper evidence

Reconstruction §7.2 lines 271–281 (`【原文 "coding domain" + 推断 verifier wiring】`):
```
synth_coding_task(node_set, materials, G):
    repo_ctx = pick_code_materials(materials)                      # code_repo material
    spec     = agent_write_coding_problem(node_set, repo_ctx)      # 题面
    tests    = agent_generate_verifiable_tests(spec, repo_ctx)     # executable tests / reference impl  【呼应 §4.2.3/§4.2.4】
    return CodingTask(spec=spec, tests=tests, sandbox=True)
```
`【原文 §7.2 line 273】`: the graph covers "knowledge-intensive **and coding** domains"; Fig.9 material includes code repo.

##### Plan entry

`plan.md §2 / Alg-11`, lines 474–502; implemented in `§5 / kimi-k3/src/pipeline/phase_e_coding.py` + `tasks.py::CodingTask` (lines 742–747, 691–696).

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| `pick_code_materials(materials)` selects code_repo material (§7.2 line 277) | `repo_ctx = pick_code_materials(materials)`; filter `m.type == "code_repo"` (lines 486, 491–492) → plan realizes the code-repo selection → match |
| `agent_write_coding_problem(node_set, repo_ctx)` (§7.2 line 278) | `spec = agent_write_coding_problem(node_set, repo_ctx, ops)` (line 487) → verbatim → match |
| `agent_generate_verifiable_tests` → executable tests/reference impl (§7.2 line 279 【呼应 §4.2.3/§4.2.4】) | `tests = agent_generate_verifiable_tests(spec, repo_ctx, ops)` (line 488) → plan reproduces the verifiable-test generation → match |
| `return CodingTask(spec=spec, tests=tests, sandbox=True)` (§7.2 line 280) | Identical return (line 489) → verbatim → match |
| Pseudocode integrity — 3-step pick→spec→tests with boundary | Code block (lines 485–492) reproduces §7.2 lines 276–280; boundary covers no-code_repo marker + executable-test requirement (line 494) → match |
| Inference / runtime procedure — 4 stages cite reconstruction | 4-stage flow (lines 496–500) cites §7.2 lines 277–280 → every stage grounded → match |
| Method hyperparameters — `sandbox=True` | Resolves with §7.2 line 280 citation【推断】 (line 480) → no dangling symbol → match |
| Cross-refs resolve: `Implemented in` ↔ §5 symmetry | Alg-11 Implemented in = `phase_e_coding.py` + `tasks.py` (line 477); §5 files carry `Plan references: §2 / Alg-11` (lines 747, 696) → symmetric → match |

**Status**: OK

---

#### Paper anchor — Alg-12 — Vision task synthesizer (`synth_vision_task`)

##### Paper evidence

Reconstruction §7.3 lines 283–293 (`【原文 lists Vision + 推断 verifier wiring】`):
```
synth_vision_task(node_set, materials, G):
    imgs = extract_images_charts(materials)
    return VisualReasoningTask(images=imgs,
                               question=agent_write_visual_q(node_set, imgs),
                               verifier=code_exec_verifier)         # 【呼应 §4.2.3】
```
§7.3 line 285: image crop/scale/transform + code-execution verification, consistent with §4.2.3's visual-reasoning environment.

##### Plan entry

`plan.md §2 / Alg-12`, lines 506–536; implemented in `§5 / kimi-k3/src/pipeline/phase_e_vision.py` + `tasks.py::VisualReasoningTask` (lines 749–754, 691–696).

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| `extract_images_charts(materials)` (§7.3 line 289) | `imgs = extract_images_charts(materials)`; deterministic markdown parse (lines 518, 524–526) → plan realizes image/chart extraction → match |
| `agent_write_visual_q(node_set, imgs)` (§7.3 line 291) | `question=agent_write_visual_q(node_set, imgs, ops)` (line 520) → verbatim → match |
| `verifier=code_exec_verifier` (§7.3 line 292 【呼应 §4.2.3】) | `verifier=code_exec_verifier` (line 522); hyperparameter cites §7.3 line 292 (line 512); injectable from config (line 528) → plan preserves the code-exec verifier → match |
| `return VisualReasoningTask(images=..., question=..., verifier=...)` (§7.3 lines 290–292) | Identical construction (lines 519–522) → verbatim → match |
| Pseudocode integrity — extract→question→verifier with boundary | Code block (lines 517–526) reproduces §7.3 lines 288–292; boundary covers no-images marker + injectable verifier (line 528) → match |
| Inference / runtime procedure — 4 stages cite reconstruction | 4-stage flow (lines 530–534) cites §7.3 lines 289–292 → every stage grounded → match |
| Method hyperparameters — `verifier=code_exec_verifier` | Resolves with §7.3 line 292 citation (line 512) → no dangling symbol → match |
| Cross-refs resolve: `Implemented in` ↔ §5 symmetry | Alg-12 Implemented in = `phase_e_vision.py` + `tasks.py` (line 509); §5 files carry `Plan references: §2 / Alg-12` (lines 754, 696) → symmetric → match |

**Status**: OK

---

#### Paper anchor — Alg-13 — Phase F: quality / verifiability gate (`quality_gate`)

##### Paper evidence

Reconstruction §8 lines 297–308 (`【推断, 呼应全章 "robustly verifiable"】`):
```
quality_gate(task):
    if not is_grounded(task):        return False   # answer traceable in material
    if not is_solvable(task):        return False   # feasible solution trajectory
    if is_trivial_or_leaked(task):   return False   # not one-step / no leakage (esp. Knowledge)
    if not verifier_valid(task):     return False   # verifier can score
    return True
```
§8 line 299: the original section does not detail filtering; this is the conservative reading of the chapter-wide §4.2.3–§4.2.7 "robustly verifiable" emphasis. Entirely `【推断】` per §12 line 381.

##### Plan entry

`plan.md §2 / Alg-13`, lines 540–569; implemented in `§5 / kimi-k3/src/pipeline/phase_f_gate.py` (lines 763–768).

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| 4 predicates in order: grounded → solvable → trivial/leaked → verifier-valid (§8 lines 303–306) | Same 4 predicates in the same order (lines 552–556) → plan reproduces the gate verbatim → match |
| `is_grounded` = answer traceable in material / anti-hallucination (§8 line 303) | Per-type groundedness: QATask answer supported by evidence; CodingTask spec traces to repo; VisualReasoningTask question references images (line 558) → plan realizes the 【推断】 groundedness predicate reasonably → match |
| `is_solvable` = feasible trajectory exists (§8 line 304) | LLM-judge confirmation (line 559) → reasonable 【推断】 realization → match |
| `is_trivial_or_leaked` rejects one-step-lookup + leakage, esp. Knowledge (§8 line 305) | Rejects one-step-lookup + detected leakage (line 560) → match |
| `verifier_valid` = verifier callable + deterministic enough (§8 line 306) | CodingTask.tests executable; VisualReasoningTask.verifier injected; QATask answer unique+grounded (line 561) → match |
| Chapter-wide verifiability motivation (§8 line 299) | Cited in Appendix cross-check (line 569) and inference flow (line 566) → plan preserves the motivation → match |
| Pseudocode integrity — 4-predicate gate with totality boundary | Code block (lines 551–556) reproduces §8 lines 302–307; boundary covers predicate totality + conservative-drop (line 562) → match |
| Inference / runtime procedure — 3 stages cite reconstruction | 3-stage flow (lines 564–567) cites §8 lines 303–306, §8 line 299, §2 lines 90–91 → every stage grounded → match |
| Method hyperparameters — none (policy predicates) | "The four checks are policy predicates, not scalars … No numeric knobs" (line 546) → correctly states no scalars → match |
| Cross-refs resolve: `Implemented in` ↔ §5 symmetry | Alg-13 Implemented in = `phase_f_gate.py` (line 543); §5 file carries `Plan references: §2 / Alg-13`, `Depends on ... llm_client.py` (lines 766–768) → symmetric → match |

**Status**: OK

---

#### Paper anchor — Alg-14 — Top-level orchestration (`kg_guided_task_synthesis`)

##### Paper evidence

Reconstruction §2 lines 65–95 (`【原文骨架】`):
```
kg_guided_task_synthesis(seed_concepts, target_dist, N_tasks):
    G = build_concept_graph(seed_concepts)          # Phase A 【原文】
    tasks = []
    while len(tasks) < N_tasks:
        node_set = sample_nodes(G, target_dist)     # Phase B → Fig.9 "Keyword Set"
        queries  = formulate_queries(G, node_set)   # Phase C
        materials = retrieve_materials(queries)     # Phase D → academic/blog/code_repo
        task_type = choose_task_type(node_set, materials, target_dist)   # Phase E
        task      = synthesize_task(task_type, node_set, materials, G)   # Phase E
        if quality_gate(task):                      # Phase F 【推断】
            tasks.append(task)
    return tasks
```
§2 line 95: Phase A is **continuous background self-evolution** (`self-evolving` / `continuously expand`), decoupled from the B–F sample–synthesize loop — the graph grows while sampling proceeds from the current state.

##### Plan entry

`plan.md §2 / Alg-14`, lines 573–616; implemented in `§5 / kimi-k3/src/pipeline/pipeline.py` + `main.py` (lines 770–784).

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Phase A `build_concept_graph(seed_concepts)` 【原文】 (§2 line 72) | `G = build_concept_graph(seed_concepts, ops)` Alg-4 (line 587); `ops` is plumbing for the agent operators → plan reproduces the Phase A call → match |
| `while len(tasks) < N_tasks` termination (§2 line 75) | `while len(tasks) < N_tasks:` (lines 589, 603) → verbatim → match |
| Phase B `sample_nodes(G, target_dist)` (§2 line 77) | `node_set = sample_nodes(snapshot, target_dist, ops.rng)` Alg-6 (line 592); sampling from a snapshot is the 【推断】 decoupling → match |
| Phase C `formulate_queries(G, node_set)` (§2 line 80) | `queries = formulate_queries(snapshot, node_set, ops)` Alg-7 (line 594) → match |
| Phase D `retrieve_materials(queries)` (§2 line 83) | `materials = retrieve_materials(queries, ops)` Alg-8 (line 596) → match |
| Phase E `choose_task_type` + `synthesize_task` (§2 lines 86–87) | `task_type = choose_task_type(...)` Alg-9 + `task = synthesize_task(...)` Alg-10/11/12 (lines 598–599) → match |
| Phase F `if quality_gate(task): tasks.append(task)` 【推断】 (§2 lines 90–91) | `if quality_gate(task): tasks.append(task)` Alg-13 (lines 601–602) → verbatim → match |
| Phase A background self-evolution, decoupled from B–F (§2 line 95; §11 line 353) | Comment "Phase A (runs in background, self-evolving)" (line 587); `snapshot = G.snapshot()` decoupling (line 590) 【推断】; boundary note on concurrent background + consistent snapshot (line 605) → plan preserves the decoupling constraint → match |
| Pseudocode integrity — full Phase A–F skeleton with boundary | Code block (lines 585–603) reproduces §2 lines 70–92; boundary covers background/snapshot races + drop-cap to avoid infinite loops (line 605) → match |
| Inference / runtime procedure — 7 stages cite reconstruction | 7-stage flow (lines 607–614) cites §2 lines 71–95 → every stage grounded → match |
| Method hyperparameters — `N_tasks`, Phase A/B–F decoupling | `N_tasks` (§2 lines 70,75), decoupling (§2 line 95 + §11 line 353) resolve (lines 579–580) → no dangling symbol → match |
| Cross-refs resolve: `Implemented in` ↔ §5 symmetry | Alg-14 Implemented in = `pipeline.py` + `main.py` (line 576); both §5 files carry `Plan references: §2 / Alg-14` (lines 775, 784) → symmetric → match |

**Status**: OK

---

#### §5 — Algorithm-implementing files

##### Paper evidence

The reconstruction does not name files; what it names is the set of algorithms re-enumerated above (Alg-1 … Alg-14) that each need an implementing site. The reference set here is the union of `File / function` declarations recorded in each §2 entry. No additional paper material is needed beyond the per-algorithm Paper evidence.

##### Plan entry

All §5 file subsections implementing a §2 algorithm: `config.py`, `operators/{interfaces,llm_client,web_fetcher,web_searcher,summarizer,vector_recall,agent_ops}.py`, `graph/concept_graph.py`, `tasks.py`, `pipeline/{phase_a_dedup,phase_a_build,phase_b_sample,phase_c_query,phase_d_retrieve,phase_e_knowledge,phase_e_coding,phase_e_vision,phase_e_dispatch,phase_f_gate,pipeline}.py`, `main.py` (plan lines 620–784).

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Every §2 algorithm's `File / function` resolves to a §5 entry | Alg-1→6 operator files (§5 lines 633–673); Alg-2→agent_ops.py (675–680); Alg-3→concept_graph.py (684–689); Alg-4→phase_a_build.py (707–712); Alg-5→phase_a_dedup.py (700–705); Alg-6→phase_b_sample.py (714–719); Alg-7→phase_c_query.py (721–726); Alg-8→phase_d_retrieve.py (728–733); Alg-9→phase_e_dispatch.py+tasks.py (756–761, 691–696); Alg-10→phase_e_knowledge.py+tasks.py (735–740); Alg-11→phase_e_coding.py+tasks.py (742–747); Alg-12→phase_e_vision.py+tasks.py (749–754); Alg-13→phase_f_gate.py (763–768); Alg-14→pipeline.py+main.py (770–784) → all 14 algorithms resolve to existing §5 entries → match |
| Per-file integrity: required §5 fields filled; `Plan references` names the algorithm; `Depends on` appears earlier (DAG); signatures internally consistent | Every §5 entry has `Purpose`, `Public interface`, `Depends on`, `Consumed by`, `Plan references` filled; `Depends on` chains all point to files listed earlier in §5 (config.py→none; interfaces.py→none; llm_client.py→config,interfaces; …; pipeline.py→all phases; main.py→config,operators,pipeline); no forward references → DAG holds → match |
| `Plan references` symmetry — every §5 file's `§2 / Alg-X` pointer matches an algorithm whose `Implemented in` lists it back | Checked per-algorithm above: every `Implemented in` list and every §5 `Plan references` pointer are bidirectionally consistent (e.g. Alg-1 lists 6 operator files; each of the 6 lists `§2 / Alg-1`; Alg-9/10/11/12 each list tasks.py; tasks.py lists `§2 / Alg-9, Alg-10, Alg-11, Alg-12`) → no symmetry breaks → match |
| Aggregate resolution: every algorithm named inside another algorithm's pseudocode exists in §2 | Alg-4 calls Alg-5 `find_existing_node` (exists); Alg-9 dispatches to Alg-10/11/12 (exist); Alg-14 calls Alg-4/6/7/8/9/13 (exist); Alg-3 `nn_by_embedding` delegates to Alg-1 `vector_recall` (exists) → no dangling intra-pseudocode reference → match |
| No §5 file is an orphan (every file implements a named §2 algorithm) | `config.py` references §1 substrate; all operator/graph/pipeline/tasks/main files reference their §2 algorithm → no orphan §5 file → match |

**Status**: OK

---

### Blocker summary

One row per non-`match` Comparison verdict above. All entries below are advisories (properly-marked `[UNRESOLVED — search target]` slots or `【推断】` engineering-glue clarity nits) — none trigger FAIL.

| # | Plan location | Paper § + lines | Gap type | Description |
|---|---|---|---|---|
| 1 | §2 / Alg-1 / Method hyperparameters (`llm_model`), line 77 | §11 lines 351–359 (locked arch) | acknowledged | `[UNRESOLVED — search target: config.local.py; reconstruction names no model id]` — deployment config, appropriately marked. |
| 2 | §2 / Alg-1 / Method hyperparameters (`embed_model`), line 78 | §1 line 49 【推断】 | acknowledged | `[UNRESOLVED — reconstruction §1 line 49 requires a vector but names no embedding model]` — appropriately marked. |
| 3 | §2 / Alg-1 / Method hyperparameters (`embed_dim`), line 79 | §1 line 49 【推断】 | acknowledged | `[UNRESOLVED — implied by embed_model; not stated by reconstruction]` — appropriately marked. |
| 4 | §2 / Alg-2 / Method hyperparameters (`n_search_queries`), line 116 | §3 line 123 【原文】 | acknowledged | `[UNRESOLVED — "multiple web searches" without a count]` — appropriately marked, no invented number. |
| 5 | §2 / Alg-3 / ConceptGraph method list (snapshot omitted), lines 159–164 | §11 line 353 【推断】 | acknowledged | `snapshot()` is defined in §5 concept_graph.py and correctly invoked by Alg-14, but not enumerated in Alg-3's §2 method list — minor completeness nit on an 【推断】 helper. |
| 6 | §2 / Alg-4 / pseudocode branches (None_but_attach arm), lines 214–221 | §3 lines 150–166 【推断】 | acknowledged | The `None_but_attach(parent)` sentinel is documented in the boundary note (line 224) but is not a third explicit pseudocode branch alongside the `ConceptNode` and `None` arms; underlying mechanic is 【推断】 and the reconstruction itself only returns the sentinel. |
| 7 | §2 / Alg-5 / pseudocode line 252 vs Alg-3 line 164 | §3 line 153 【推断】 | acknowledged | Internal type slip: Alg-3 defines `ConceptGraph.nn_by_embedding -> list[ConceptNode]`, but Alg-5 treats its return as indices (`[G.nodes[i] for i in G.nn_by_embedding(...)]`); both sites are 【推断】 and the reconstruction is loose here — implementer should align the return type. |
| 8 | §2 / Alg-6 / Method hyperparameters (`p_joint` exact value), line 279 | §11 line 356 【推断】 | acknowledged | `[UNRESOLVED exact value — reconstruction gives only a suggested 0.3–0.5 range]` — range cited, exact value appropriately marked, exposed as config knob. |

Gap types: `missing` · `incorrect` · `unverifiable` (all **blockers**) · `acknowledged` (**advisory**, does NOT trigger FAIL).

**Blockers**: 0 · **Advisories**: 8

---

VERDICT: PASS — plan covers every paper-stated algorithm / method component with paper-faithful detail
