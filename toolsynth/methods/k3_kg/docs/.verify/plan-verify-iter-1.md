# Plan-verify audit — algorithm & method-component fidelity

**Source of truth**: `kimi-k3/4.2.2_KG_task_synthesis_reconstruction.md` (reconstruction's own §0–§12 + line numbers). Provenance tags: 【原文】 = hard requirement (Kimi K3 §4.2.2 / Fig.9); 【借鉴】 = borrowed from WebSailor/WebShaper, documented in source; 【推断】 = inferred engineering glue ("replaceable"), audited under advisory discipline.
**Plan under audit**: `kimi-k3/plan.md` (842 lines, on disk).

**Expected algorithm count** (re-enumerated from the reconstruction §1–§8 + the operator/tool layer the pipeline calls): **13** paper anchors — (1) §1 data structures `ConceptNode`/`ConceptGraph`, (2) §2 top-level `kg_guided_task_synthesis`, (3) §3 Phase A `build_concept_graph`+`expand_node`, (4) §3 `find_existing_node` dedup, (5) §4 Phase B `sample_nodes`, (6) §5 Phase C `formulate_queries`, (7) §6 Phase D `retrieve_materials`, (8) §7 Phase E `choose_task_type`+`synthesize_task` dispatch, (9) §7.1 `synth_knowledge_qa`, (10) §7.2 `synth_coding_task`, (11) §7.3 `synth_vision_task`, (12) §8 Phase F `quality_gate`, (13) operator/tool stack (`agent_*` + `web_search`/`fetch_full_content`/`summarize_to_goal`/`classify`/`embed`/vector recall).
**§2 algorithm count in plan**: **14** (Alg-1 … Alg-14). The plan decomposes anchor #13 into two entries — Alg-1 (infrastructure interfaces + default clients) and Alg-2 (the `agent_*` prompt-wrapper catalog). Both halves are grounded in the reconstruction (§3–§7 call both `agent_*` operators AND the `web_*`/`embed` tools), so the split is over-coverage, not a gap.

> **Scope note.** Method-implementation plan (synthesis pipeline), not experiment reproduction. Evaluation metrics, baselines, and downstream RL training (§4.2.3–§4.2.7) are out of scope — referenced only as motivation for verifiability. Per the task brief, several 【推断】 engineering additions the plan introduces (`Ops` bundle, `related_edges`, `save`/`load` checkpointing, `budget`, background Phase A + warm-up/drop-cap guards, `RejectedTask`, `AttachUnder`/`AttachOver`/`Verdicts` dedup sentinels, `Material.image_urls`) are evaluated under advisory discipline: legitimate as long as each is (a) grounded in a property the source states or (b) flagged as a runnable-impl necessity with `[UNRESOLVED]` where the source is silent. The dedup sentinel rewrite (Alg-4/Alg-5) is 【推断】 territory (§3 line 150) — audited against the 【原文】 constraints ("reuse-first, minimize duplication"; "edges coarse→fine"), not the reconstruction's type-errored literal `None_but_attach(c)` code.

**Walk list (13 paper anchors + §5 aggregate = 14 mini-sections)**:
`Paper anchor — §1 Concept data structures` · `Paper anchor — §2 Top-level kg_guided_task_synthesis` · `Paper anchor — §3 Phase A build_concept_graph + expand_node` · `Paper anchor — §3 find_existing_node dedup` · `Paper anchor — §4 Phase B sample_nodes` · `Paper anchor — §5 Phase C formulate_queries` · `Paper anchor — §6 Phase D retrieve_materials` · `Paper anchor — §7 Phase E choose_task_type + synthesize_task` · `Paper anchor — §7.1 synth_knowledge_qa` · `Paper anchor — §7.2 synth_coding_task` · `Paper anchor — §7.3 synth_vision_task` · `Paper anchor — §8 Phase F quality_gate` · `Paper anchor — Operator/tool stack` · `§5 — Algorithm-implementing files`

---

### Walkthrough — one mini-section per paper algorithm anchor, then the §5 aggregate

#### Paper anchor — §1 Concept data structures (`ConceptNode` + persistent hierarchical `ConceptGraph(DAG)`)

##### Paper evidence

Reconstruction §1 lines 34–59. `ConceptNode` fields (lines 40–51): `id: str`, `name: str`, `domain: str` 【原文 Fig.9】, `depth: int` (0 = seed) 【推断:量化"粒度"】, `parents: list[str]` (DAG allows multi-parent) 【原文:DAG,粗→细】, `children: list[str]`, `summary: str` 【借鉴:WebSailor "features"】, `keywords: list[str]` 【原文:"keywords derived from nodes"】, `embedding: vector` 【推断:实现去重与"related"采样】, `is_atomic: bool` 【原文:"sufficiently atomic"】, `status: enum{UNEXPLORED, EXPLORING, EXPANDED, ATOMIC}` 【推断:调度用】.

`ConceptGraph(DAG)` (lines 54–59): `nodes: dict[str, ConceptNode]`; `edges: set[(coarse_id, fine_id)]` — directed coarse→fine 【原文】; `ancestors(node_id) -> list[ConceptNode]` — full ancestor chain from seed, multi-parent aware 【原文:"contextual info from ancestors"】; `related(node_id, k) -> list[ConceptNode]` — semantic near-neighbors / same-parent siblings for joint sampling 【原文:"related combinations"; 借鉴】. The `nn_by_embedding` recall method used by dedup is 【推断】 (§3 line 153).

Hard invariants 【原文】: DAG (acyclic); edges ALWAYS coarse→fine independent of discovery order (§3 line 146); nodes are multi-granularity CONCEPTS (not WebSailor entities). §11 line 353 【推断】: persistent graph is append-only ("图只增不减、可断点续跑"). §12 fidelity table lines 367–368: DAG + recursive agent expansion = covered.

##### Plan entry

`plan.md §2 / Alg-3` (lines 146–182); `§5 / kimi-k3/src/graph/concept_graph.py` (lines 742–747).

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| `ConceptNode` field set with per-field provenance (§1 lines 40–51) | Alg-3 line 158 enumerates all 11 fields with matching 【原文】/【借鉴】/【推断】 tags (`id,name,domain` 原文; `depth,embedding,status` 推断; `parents` 原文 multi-parent; `summary` 借鉴; `keywords` 原文; `is_atomic` 原文) → every field the reconstruction names is present with the correct provenance tag → match |
| `edges: set[(coarse_id, fine_id)]` directed coarse→fine 【原文】 (§1 line 56) | Alg-3 line 161 `edges: set[(coarse_id, fine_id)]` plus `add_edge` line 163 "Direction is ALWAYS coarse→fine regardless of discovery order 【原文 §3 line 146】" and asserts no cycle (DAG invariant) → plan copies the coarse→fine invariant verbatim and adds a cycle guard that preserves the DAG property the reconstruction requires → match |
| `ancestors(node_id)` full chain, multi-parent aware 【原文】 (§1 line 57) | Alg-3 line 164 "BFS/DFS over `parents` across all paths to seed(s); returns the full ancestor chain (multi-parent aware)" → matches the reconstruction's "取从 seed 到该节点的祖先链（含跨父）" → match |
| `related(node_id, k)` semantic-near-neighbor + siblings 【原文 "related combinations" + 借鉴】 (§1 line 58) | Alg-3 line 165 composes `related` as union of (a) `related_edges` partners 【推断】, (b) structural siblings, (c) cosine `nn_by_embedding`; exclusion of self/parents/children flagged 【推断】 line 169 "drop it if joint samples become too sparse" → plan's composition is 【推断】 but grounded in the reconstruction's stated sources ("语义近邻/同父兄弟") and the 【原文】 "equivalent or related" dedup output; the extra `related_edges` source and exclusion filter are explicitly tagged advisory and reversible → match |
| `nn_by_embedding` recall is 【推断】 (§3 line 153) | Alg-3 line 170 `nn_by_embedding` delegates to `vector_recall.nn_by_embedding`, returns NODES not indices, tagged 【推断】; runtime-flow line 178 cites §3 lines 152–153 → matches the reconstruction's inferred recall method with the correct return-type contract → match |
| Persistent, append-only, resumable graph 【推断 §11 line 353】 | Alg-3 lines 171–172 `snapshot()` (read view, not deep copy) + `save`/`load` (append-only JSONL); boundary line 173 "load on a missing directory → empty graph (cold start)" → plan realizes the 【推断】 append-only/resumable property the source states, with the snapshot decoupling §11 line 353 calls for → match |
| Pseudocode integrity — concept-graph invariants (DAG, coarse→fine, multi-parent, atomic termination) preserved; boundary conditions annotated | Alg-3 lines 161–173 give field-level + method-level pseudocode with explicit boundary conditions (cycle→raise, seed→ancestors=[], missing embedding→skip, related<k→return what's available, cold-start load) → all 【原文】 invariants copied, boundaries annotated → match |
| Inference / prediction procedure (runtime execution flow) — graph is the persistent self-evolving artifact; `ancestors` feeds query/dedup disambiguation; `related`+`nn_by_embedding` serve joint sampling + dedup recall; append-only enables snapshot sampling | Alg-3 runtime-flow lines 176–180: 5 stages each citing reconstruction lines (§0 line 14; §2 line 95; §5 line 197; §3 lines 152–153; §4 line 184; §11 line 353) → every stage cites a reconstruction sentence; no stage missing → match |
| Method hyperparameters — `seed depth=0`, `status` enum, edge-direction invariant, persistence format all named in pseudocode | Alg-3 Method hyperparameters lines 152–155: `seed depth = 0` (cited §1 line 44 推断), `status ∈ {UNEXPLORED,EXPLORING,EXPANDED,ATOMIC}` (cited §1 line 51 推断), edge invariant (cited §1 line 56 + §3 line 146 原文), persistence format (cited §11 line 353 推断) → every symbol resolves to a reconstruction-cited value → match |
| Cross-refs resolve: `File/function` → §5 entry; `Implemented in` symmetry; `Paper citation` present | Alg-3 File → `§5 / concept_graph.py` (exists lines 742–747); `Implemented in` lists `concept_graph.py`; §5 concept_graph.py `Plan references` = `§2 / Alg-3` (symmetric); Paper citation §1 lines 34–59 + §3 lines 99–107 + §11 line 354 present → all resolve, symmetric → match |

**Status**: OK

---

#### Paper anchor — §2 Top-level orchestration (`kg_guided_task_synthesis`)

##### Paper evidence

Reconstruction §2 lines 65–95. Signature `kg_guided_task_synthesis(seed_concepts, target_dist, N_tasks)` (line 70). Structure:
- Phase A 【原文】: `G = build_concept_graph(seed_concepts)` (line 72).
- Loop `while len(tasks) < N_tasks:` (line 75):
  - Phase B 【原文】: `node_set = sample_nodes(G, target_dist)` → Fig.9 "Keyword Set" (line 77).
  - Phase C 【原文】: `queries = formulate_queries(G, node_set)` (line 80).
  - Phase D 【原文】: `materials = retrieve_materials(queries)` → academic/blog/code_repo (line 83).
  - Phase E 【原文】: `task_type = choose_task_type(node_set, materials, target_dist)`; `task = synthesize_task(task_type, node_set, materials, G)` (lines 86–87).
  - Phase F 【推断】: `if quality_gate(task): tasks.append(task)` (lines 90–91).
- `return tasks` (line 92).

Critical decoupling constraint 【原文】 (line 95): "Phase A 是持续后台自演化的（原文：`self-evolving` / `continuously expand`），与 B–F 的采样-合成循环解耦并行：图在长大，采样在不断从当前图里取样。" Phase A is long-running background; B–F sample from the current snapshot.

§12 fidelity rows 367–379 map every Phase to its reconstruction location.

##### Plan entry

`plan.md §2 / Alg-14` (lines 621–674); `§5 / kimi-k3/src/pipeline/pipeline.py` (lines 828–833) + `kimi-k3/src/main.py` (lines 837–842).

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Signature `kg_guided_task_synthesis(seed_concepts, target_dist, N_tasks)` (§2 line 70) | Alg-14 line 634 `kg_guided_task_synthesis(seed_concepts, target_dist, N_tasks, ops, budget, store=None)` — adds `ops` (uniform wiring convention), `budget` 【推断】, `store` 【推断】 §11 line 353; the three paper-named parameters are preserved → plan keeps every paper-stated parameter and flags the additions → match |
| Phase A `G = build_concept_graph(seed_concepts)` 【原文】 (line 72) | Alg-14 lines 636–638 `G = ConceptGraph.load(store); phase_a = start_background(build_concept_graph, seed_concepts, ops, budget, store, graph=G)` → calls Alg-4 `build_concept_graph` with the seed concepts as the reconstruction requires; the load+background scheduling is 【推断】 grounded in line 95's decoupling → match |
| Phase A is background/decoupled/self-evolving 【原文】 (line 95 "self-evolving / continuously expand … 解耦并行") | Alg-14 lines 637–639 `start_background(...)` + line 643 `snapshot = G.snapshot()`; appendix line 674 "with the 【推断】 guards disabled (`budget=None`, no warm-up, no cap) the code reduces exactly to reconstruction §2 lines 70–92" → the background scheduling is faithful to the 【原文】 narrative (line 95 explicitly says background/parallel), and the plan flags the literal-code departure (the source's `while not frontier.empty()` is unbounded, so a sync call would never reach Phase B) → match |
| Phases B–F in order, each calling the matching sub-procedure (§2 lines 76–91) | Alg-14 lines 645–654: Phase B `sample_nodes(snapshot, target_dist, ops.rng)` (Alg-6), Phase C `formulate_queries(snapshot, node_set, ops)` (Alg-7), Phase D `retrieve_materials(queries, ops)` (Alg-8), Phase E `choose_task_type` + `synthesize_task` (Alg-9/10/11/12), Phase F `quality_gate(task, ops)` (Alg-13) → every Phase present in order, each delegating to the correct Alg → match |
| Loop termination `while len(tasks) < N_tasks` 【原文】 (line 75) | Alg-14 line 642 `while len(tasks) < N_tasks:` — verbatim; plus 【推断】 drop-cap `max_consecutive_drops` → `SynthesisStalled` (line 658) so the loop never spins silently → termination condition preserved; drop-cap is advisory → match |
| `return tasks` (line 92) | Alg-14 line 660 `return tasks` → match |
| Pseudocode integrity — Phase structure with 【原文】 tags per Phase, boundary conditions | Alg-14 pseudocode lines 634–660 copy the Phase comments verbatim with 【原文】/【推断】 tags inline; boundary line 662 covers empty node_set, empty materials, budget exhaustion → structure and boundaries preserved → match |
| Inference / prediction procedure (runtime execution flow) — Phase A background build; B–F sample-synthesize loop from snapshot; F filters; loop terminates at N_tasks | Alg-14 runtime-flow lines 664–672: 8 stages each citing reconstruction lines (§2 lines 71–72, 76–77, 79–80, 82–83, 85–87, 89–91, 75; §0 line 22; §11 line 353) → every stage cites a reconstruction sentence → match |
| Method hyperparameters — `N_tasks` (input), Phase A/B–F decoupling | Alg-14 Method hyperparameters lines 627–629: `N_tasks` (cited §2 lines 70,75), decoupling = queue/DB snapshot (cited §2 line 95 + §11 line 353 原文 self-evolving + 推断 decoupling), `min_nodes_before_sampling`/`max_consecutive_drops` `[UNRESOLVED — neither value is stated anywhere in the source]` → N_tasks and decoupling resolve; the two guards carry [UNRESOLVED] with a concrete search target → acknowledged (advisory #1) |
| Cross-refs resolve: `File/function` → §5; `Implemented in` symmetry; `Paper citation` | Alg-14 File → `§5 / pipeline.py` + `main.py` (both exist lines 828–842); `Implemented in` lists both; §5 pipeline.py `Plan references` = `§2 / Alg-14` (line 833); §5 main.py `Plan references` = `§2 / Alg-14` (line 842) — symmetric; Paper citation §2 lines 65–95 + §0 line 14 + §9 + §11 lines 351–353 + §12 lines 367–379 present → all resolve, symmetric → match |

**Status**: OK

---

#### Paper anchor — §3 Phase A agentic graph build (`build_concept_graph` + `expand_node`)

##### Paper evidence

Reconstruction §3 lines 99–148. The 5 【原文】 expansion constraints (lines 101–106): (1) start from predefined coarse-grained seed nodes; (2) one agent instance per node, doing multiple web searches; (3) before adding a new node, explore the existing graph, identify equivalent/related concepts, reuse nodes and minimize duplication; (4) edges ALWAYS coarse→fine regardless of discovery order; (5) new nodes re-queued for continued exploration; agent stops the branch when the concept is "sufficiently atomic".

`build_concept_graph(seed_concepts)` (lines 109–119): init `ConceptGraph` + FIFO `frontier`; for each seed `c`: create `ConceptNode(name=c, domain=c, depth=0, status=UNEXPLORED)`, add node, push to frontier; `while not frontier.empty(): node = frontier.pop(); expand_node(G, node)`.

`expand_node(G, node)` (lines 121–148): `node.status = EXPLORING`; (1) 【原文:multiple web searches】【借鉴:WebSailor search+visit→features】 `evidence = agent_web_search(node.name, node.ancestors_context())`; `node.summary = agent_summarize(evidence)`; `node.keywords = agent_extract_keywords(evidence)`; (2) 【原文:"sufficiently atomic"】 `if agent_is_atomic(node, evidence): node.status = ATOMIC; node.is_atomic = True; return`; (3) 【原文:粗→细扩张】【借鉴】 `candidate_children = agent_propose_finer_concepts(node, evidence)`; (4) for each cand: 【原文 constraint ③】 `match = find_existing_node(G, cand)`; `if match is not None: G.add_edge(coarse=node.id, fine=match.id)` (reuse, DAG multi-parent, not re-enqueued); `else: child = ConceptNode(...); G.add_node(child); G.add_edge(coarse=node.id, fine=child.id); frontier.push(child)`; `node.status = EXPANDED`.

##### Plan entry

`plan.md §2 / Alg-4` (lines 186–259); `§5 / kimi-k3/src/pipeline/phase_a_build.py` (lines 765–770).

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Constraint ① predefined coarse seed, depth=0 【原文】 (§3 lines 101, 112) | Alg-4 lines 202–205 cold start: `for c in seed_concepts: n = ConceptNode(name=c, domain=c, depth=0, status=UNEXPLORED); ...; G.add_node(n); frontier.push(n)` → verbatim seed-init with depth=0 → match |
| Constraint ② one agent per node + multiple web searches 【原文】 (§3 lines 102, 118, 123–124) | Alg-4 line 217 `evidence = agent_web_search(node.name, [a.name for a in G.ancestors(node.id)], ops)` with comment 【原文 §3 line 124 "multiple web searches"】; runtime-flow line 252 "Each `expand_node` is 'one agent instance per node' doing multiple web searches" citing §3 lines 122–127 + line 118 → both halves of constraint ② covered → match |
| Constraint ③ dedup/reuse before adding, minimize duplication 【原文】 (§3 lines 103, 137–138) | Alg-4 line 230 `match = find_existing_node(G, cand, cand_vec, ops)` 【原文 constraint ③】; line 232 on EQUIVALENT reuse: `G.add_edge(coarse=node.id, fine=match.id)` "not re-enqueued: match may already be EXPANDED/ATOMIC" → reuse-first behavior of constraint ③ preserved (the sentinel mechanism is audited under the find_existing_node anchor below) → match |
| Constraint ④ edges ALWAYS coarse→fine 【原文】 (§3 lines 104, 146) | Alg-4 lines 232, 238 `G.add_edge(coarse=node.id, fine=child.id)` with comment 【原文:edge always coarse->fine】 → invariant preserved on both the reuse and create branches → match |
| Constraint ⑤ new nodes re-queued; atomicity stops branch 【原文】 (§3 lines 105–106, 129–131, 147) | Alg-4 lines 222–223 atomicity: `if agent_is_atomic(...): node.status = ATOMIC; node.is_atomic = True; return` 【原文 §3 line 129】; line 245 `frontier.push(child)` 【原文: new nodes keep being explored】 → both halves of constraint ⑤ covered → match |
| `expand_node` body: summarize + keywords + propose-children 【原文/借鉴】 (§3 lines 125–126, 134) | Alg-4 lines 218–225 `agent_summarize`, `agent_extract_keywords`, `agent_propose_finer_concepts` each citing the matching reconstruction line → all three operator calls present with correct provenance → match |
| Candidate dedup branches: reuse (EQUIVALENT) vs create (else) (§3 lines 138–147) | Alg-4 lines 231–245 implement reuse (`isinstance(match, ConceptNode)`) and create (else), PLUS 【推断】 `AttachUnder`/`AttachOver`/`Verdicts` sentinel handling; appendix line 259 explicitly documents the departure: the reconstruction's literal `if match is not None: add_edge(...)` type-errors on its own `None_but_attach(c)` sentinel (§3 line 158) and would drop the candidate; the plan implements the sentinel's STATED INTENT ("挂到已存在的更粗父下" = create candidate + give it the coarser existing node as extra parent), which is what 【原文】 DAG multi-parent support exists for → the plan honors the 【原文】 constraints (reuse-first, minimize duplication, edges coarse→fine) rather than the buggy literal code, which is the correct fidelity choice per the task brief → match |
| Pseudocode integrity — 5 constraints each mapped to a code line; boundaries annotated | Alg-4 pseudocode lines 199–247 preserve the structure with inline 【原文】/【推断】 tags; appendix line 259 claims all 5 constraints mapped (verified above); boundary line 248 covers ATOMIC no-op, duplicate seed, sentinel semantics, `try_add_edge` cycle guard, budget exhaustion → integrity holds → match |
| Inference / prediction procedure — seeds enqueued; per-node agent expand; atomicity stop; propose+dedup+enqueue; checkpoint; loop until frontier/budget | Alg-4 runtime-flow lines 250–257: 7 stages each citing reconstruction lines (§3 lines 111–114, 122–127, 129–131, 133–148 + line 158, line 118; §11 line 353; §2 line 95) → every stage cites a reconstruction sentence → match |
| Method hyperparameters — `seed_concepts` representative set; frontier scheduling FIFO | Alg-4 Method hyperparameters lines 192–194: `seed_concepts = {CS/AI, Coding, Math, Physics, Chemistry, Biomedicine, Humanities}` (cited §3 line 112 原文 Fig.9, "illustrative 如 list; configurable input"), frontier scheduling = FIFO queue background/append-only (cited §2 line 95 + §11 line 353 原文 self-evolving + 推断 queue), `budget` `[UNRESOLVED ... §3 line 116 says the loop "可无限后台运行"]` 【推断 — REQUIRED for runnable/affordable impl】 → seed set + scheduling resolve; budget carries [UNRESOLVED] with concrete search target → acknowledged (advisory #2) |
| Cross-refs resolve | Alg-4 File → `§5 / phase_a_build.py` (exists lines 765–770); `Implemented in` lists it; §5 phase_a_build.py `Plan references` = `§2 / Alg-4` (symmetric, line 770); Paper citation §3 lines 99–148 + §2 lines 70–72 + §9 present → all resolve, symmetric → match |

**Status**: OK

---

#### Paper anchor — §3 dedup subprocess (`find_existing_node`: vector recall + agent semantic judge)

##### Paper evidence

Reconstruction §3 lines 150–166. The reconstruction flags this as 【原文 constraint ③ + 推断实现】 and "本节最能体现 Kimi 与 WebSailor 的分野". Pseudocode (lines 151–159):
```
def find_existing_node(G, cand):
    # 1) 向量召回 Top-k 近邻
    cands = G.nn_by_embedding(embed(cand.name + cand.gloss), k=10)
    # 2) agent 语义判等（等价 / 上下位 / 无关）
    for c in cands:
        rel = agent_judge_relation(cand, c)   # {EQUIVALENT, PARENT, CHILD, RELATED, NONE}
        if rel == EQUIVALENT: return c        # 复用
        if rel == PARENT:     return None_but_attach(c)  # 挂到已存在的更粗父下
    return None
```
Named constants: recall `k=10` 【推断】 (§11 line 354 "向量召回 Top-k≈10"); label set `{EQUIVALENT, PARENT, CHILD, RELATED, NONE}` 【原文 constraint ③ + 推断】. Disambiguation requirement 【推断】 (§11 line 354): "判等 prompt 要给祖先路径消歧，否则同名概念误并". §3 lines 162–166: Kimi's dedup is the structural OPPOSITE of WebSailor's density-maximizing random walk — "主动去重、复用节点、边严格粗→细".

Note: the literal `None_but_attach(c)` sentinel (line 158) is type-errored by its own caller `if match is not None:` (line 139) — audited under 【推断】 discipline against the STATED INTENT, not the buggy literal.

##### Plan entry

`plan.md §2 / Alg-5` (lines 263–306); `§5 / kimi-k3/src/pipeline/phase_a_dedup.py` (lines 758–763).

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Vector recall Top-k=10 【推断】 (§3 line 153, §11 line 354) | Alg-5 line 277 `cands = G.nn_by_embedding(cand_vec, k=10)` 【推断 §3 line 153】; Method hyperparameters line 269 `recall_k = 10` (cited §3 line 153 推断) → recall_k resolves to the cited value → match |
| Agent semantic judge label set `{EQUIVALENT, PARENT, CHILD, RELATED, NONE}` 【原文 constraint ③ + 推断】 (§3 line 156) | Alg-5 line 282 `rel = agent_judge_relation(cand, c, G, ops)` with the full 5-label set; Method hyperparameters line 270 cites the set (§3 line 156) → label set preserved verbatim → match |
| EQUIVALENT → reuse existing node 【原文 constraint ③】 (§3 line 157) | Alg-5 line 284 `if rel == "EQUIVALENT": return c # reuse existing node 【原文 constraint ③】` → reuse-first behavior preserved → match |
| PARENT → attach candidate under existing coarser node 【推断, §3 line 158 "挂到已存在的更粗父下"】 | Alg-5 line 286 `if rel == "PARENT": return AttachUnder(parent=c, related_ids=related_ids)` where Alg-4 line 240 on AttachUnder adds `G.add_edge(coarse=match.parent.id, fine=child.id)` — i.e. CREATE the candidate and give it the coarser existing node as an extra parent → this is the STATED INTENT of the reconstruction's `None_but_attach(c)` (which the reconstruction's own caller type-errors on); the plan's sentinel realizes that intent correctly → match |
| `agent_judge_relation` uses ancestor-path disambiguation 【推断 §11 line 354】 | Alg-5 line 282 calls `agent_judge_relation(cand, c, G, ops)`; Alg-2 line 128 specifies "the prompt includes BOTH ancestor paths (`G.ancestors`) to disambiguate same-name concepts 【原文 constraint ③ + 推断 §3 line 156; 祖先路径消歧 = §11 line 354】" → the disambiguation requirement is realized in the operator contract → match |
| CHILD + RELATED verdicts computed by the agent but discarded in the reconstruction's code (§3 line 156 labels them, lines 157–158 only act on EQUIVALENT/PARENT) | Alg-5 lines 287–293 carry CHILD and RELATED verdicts back to the caller via `AttachOver`/`Verdicts` sentinels and `related_ids`; appendix line 306 "The `CHILD` branch and the `RELATED` side-links are additions beyond the reconstruction's code, which computes those two labels and then discards them; both are tagged 【推断】 and can be disabled without touching any 【原文】 behaviour (disable → the code degenerates to the reconstruction's EQUIVALENT/PARENT-only form)" → the additions are 【推断】 plumbing, explicitly reversible to the reconstruction's form, no 【原文】 conflict → match |
| Precedence: reuse wins 【原文 constraint ③ "minimize duplication"] | Alg-5 line 296 "Precedence: `EQUIVALENT` (reuse) > `PARENT` (extra parent) > `CHILD` (extra child) > `RELATED` (side-link only). `EQUIVALENT` and `PARENT` short-circuit on first hit … `CHILD` does not short-circuit, because a later recall may still be `EQUIVALENT` and reuse always wins" → reuse-always-wins precedence honors constraint ③'s minimize-duplication intent → match |
| Pseudocode integrity — two-layer (vector + agent) structure preserved; sentinels declared; precedence + boundaries annotated | Alg-5 pseudocode lines 275–293 preserve the two-layer structure; sentinels declared line 295; precedence line 296; boundary line 297 (empty graph→None, multiple PARENT→first wins, AttachOver cycle guarded by Alg-4, judge refusal propagates as error) → integrity holds → match |
| Inference / prediction procedure — embed candidate; recall Top-10; agent judge with ancestor disambiguation; result drives reuse-first behavior | Alg-5 runtime-flow lines 299–304: 5 stages each citing reconstruction lines (§3 line 153; §11 line 354; §3 lines 154–157; §3 lines 162–166) → every stage cites a reconstruction sentence → match |
| Method hyperparameters — `recall_k=10`, label set | Alg-5 Method hyperparameters lines 269–270: `recall_k = 10` (cited §3 line 153 推断), label set (cited §3 line 156 原文 constraint ③ + 推断) → both resolve to cited values → match |
| Cross-refs resolve | Alg-5 File → `§5 / phase_a_dedup.py` (exists lines 758–763); `Implemented in` lists it; §5 phase_a_dedup.py `Plan references` = `§2 / Alg-5` (symmetric, line 763); Paper citation §3 lines 150–166 + §11 line 354 + §12 line 370 present → all resolve, symmetric → match |

**Status**: OK

---

#### Paper anchor — §4 Phase B target-distribution node sampling (`sample_nodes`)

##### Paper evidence

Reconstruction §4 lines 170–191. 【原文】. Pseudocode (lines 175–188):
```
def sample_nodes(G, target_dist):
    # target_dist: 领域×粒度×任务类型 联合分布 【原文:control granularity & coverage】
    domain      = sample(target_dist.domains)
    granularity = sample(target_dist.granularity_by_depth)
    anchor = weighted_pick(G.nodes, filter=(domain, granularity))
    if bernoulli(p_joint):
        related = G.related(anchor.id, k=random(1,3))
        node_set = [anchor] + related
    else:
        node_set = [anchor]
    return node_set
```
Named knobs: `target_dist` = joint over domain × granularity × task-type 【原文】; `p_joint` 【推断, §11 line 356 suggests 0.3–0.5】; `related_k = random(1,3)` 【推断】. Motivation 【原文】 (line 191): fine-grained sampling surfaces specialized/under-represented knowledge; cross-concept sampling expands coverage and forces combinatorial tasks. §12 fidelity row 374.

Note: although §4 line 176 calls `target_dist` a 3-D joint, the reconstruction's OWN pseudocode (lines 177–178) only samples `domains` and `granularity_by_depth` here; `task_types` is consumed later in Phase E (§7 line 240).

##### Plan entry

`plan.md §2 / Alg-6` (lines 310–343); `§5 / kimi-k3/src/pipeline/phase_b_sample.py` (lines 772–777).

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| `sample(target_dist.domains)` + `sample(target_dist.granularity_by_depth)` 【原文】 (§4 lines 177–178) | Alg-6 lines 324–325 `domain = sample(target_dist.domains)`, `granularity = sample(target_dist.granularity_by_depth)` with 【原文】 tags → verbatim → match |
| `weighted_pick(G.nodes, filter=(domain, granularity))` 【原文】 (§4 line 180) | Alg-6 line 326 `anchor = weighted_pick(G.nodes, filter=(domain, granularity))` → verbatim → match |
| Single OR related-combination via `bernoulli(p_joint)` 【原文 "individually or in related combinations"】 (§4 lines 183–187) | Alg-6 lines 327–332 `if rng.bernoulli(p_joint): k = rng.randint(1, 3); related = G.related(anchor.id, k); node_set = [anchor] + related … else: node_set = [anchor]` → both branches verbatim → match |
| `p_joint` 【推断, §11 line 356 range 0.3–0.5】 | Alg-6 Method hyperparameters line 317 `p_joint = 0.4 default, inside the reconstruction's advisory 0.3–0.5 range (§11 line 356) 【推断 — the source gives only the range; the exact value is a config knob】` → concrete default inside the cited range, flagged 【推断】 → resolves cleanly → match |
| `related_k = random(1,3)` 【推断】 (§4 line 184) | Alg-6 line 318 `related_k = random integer in [1, 3]` (cited §4 line 184 推断); pseudocode line 328 `k = rng.randint(1, 3)` → resolves to the cited value → match |
| `target_dist` is a joint over domain × granularity × task-type 【原文】 (§4 line 176) | Alg-6 Method hyperparameters line 316 notes the reconstruction calls it a 3-D joint but "the pipeline only ever consumes three independent marginals: `domains` and `granularity_by_depth` here in Phase B, `task_types` later in Phase E (Alg-9). Implement it as three weight dicts, NOT a 3-D joint table 【推断 clarification】" → the plan's marginal decomposition matches how the reconstruction's OWN pseudocode uses `target_dist` (Phase B samples only domains + granularity; task_types is sampled in Phase E), so it is faithful to the code's actual behavior with an explicit 【推断】 flag → match |
| Motivation: fine-grained → specialized/under-represented; cross-concept → coverage + combinatorial tasks 【原文】 (§4 line 191) | Alg-6 runtime-flow stage 4 line 341 cites §4 line 191 verbatim → motivation preserved → match |
| Pseudocode integrity — both branches + weighted_pick preserved; boundary conditions | Alg-6 pseudocode lines 323–333 copy the structure; boundary line 335 (no node matches → relax granularity → resample → unfiltered fallback → never raise; related<k → return available; empty graph → [] and Alg-14 waits) → integrity holds → match |
| Inference / prediction procedure — sample domain+granularity; weighted_pick anchor; p_joint related-k; motivation | Alg-6 runtime-flow lines 337–341: 4 stages each citing reconstruction lines (§4 lines 177–178, 180, 183–185, 191) → every stage cites a reconstruction sentence → match |
| Method hyperparameters — `target_dist`, `p_joint`, `related_k` | Alg-6 lines 316–318: all three resolve (target_dist cited + 推断 clarification; p_joint=0.4 cited 推断 range; related_k=[1,3] cited 推断) → all resolve → match |
| Cross-refs resolve | Alg-6 File → `§5 / phase_b_sample.py` (exists lines 772–777); `Implemented in` lists it; §5 phase_b_sample.py `Plan references` = `§2 / Alg-6` (symmetric, line 777); Paper citation §4 lines 170–191 + §0 line 16 + §12 line 374 present → all resolve, symmetric → match |

**Status**: OK

---

#### Paper anchor — §5 Phase C keyword + ancestor-context → web query (`formulate_queries`)

##### Paper evidence

Reconstruction §5 lines 195–211. 【原文】. Pseudocode (lines 200–210):
```
def formulate_queries(G, node_set):
    queries = []
    for n in node_set:
        anc_ctx = " > ".join(a.name for a in G.ancestors(n.id))   # e.g. "CS/AI > Deep Learning > Positional Encoding"
        base_kw = n.keywords or [n.name]
        for kw in base_kw:
            queries.append(f"{kw} ({anc_ctx})")
    if len(node_set) > 1:
        queries.append(agent_compose_cross_query(node_set, G))
    return queries
```
Key 【原文】 (line 197): "Keywords derived from the sampled nodes are combined with contextual information from their ancestors to formulate web queries." Ancestor context is the disambiguation key ("Transformer" under CS/AI vs under electrical engineering). `agent_compose_cross_query` for joint node-sets is 【借鉴 §5 line 209】. §12 fidelity row 375.

##### Plan entry

`plan.md §2 / Alg-7` (lines 347–377); `§5 / kimi-k3/src/pipeline/phase_c_query.py` (lines 779–784).

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| `anc_ctx = " > ".join(a.name for a in G.ancestors(n.id))` 【原文】 (§5 line 203) | Alg-7 line 361 `anc_ctx = " > ".join(a.name for a in G.ancestors(n.id))` — verbatim, including the `" > "` separator and ancestor-chain join → match |
| `base_kw = n.keywords or [n.name]` 【原文】 (§5 line 204) | Alg-7 line 362 `base_kw = n.keywords or [n.name]` — verbatim → match |
| `queries.append(f"{kw} ({anc_ctx})")` keyword + ancestor context 【原文】 (§5 line 207) | Alg-7 line 364 `queries.append(f"{kw} ({anc_ctx})")` with 【原文】 tag → verbatim query format → match |
| Cross-query for joint node-sets 【借鉴 §5 line 209】 (§5 lines 208–209) | Alg-7 lines 365–366 `if len(node_set) > 1: queries.append(agent_compose_cross_query(node_set, G, ops))` 【借鉴 §5 line 209】 → cross-query present with correct provenance → match |
| Ancestor context motivation: disambiguation 【原文】 (§5 line 197) | Alg-7 runtime-flow stage 1 line 372 cites §5 line 197 + the "Transformer" example → motivation preserved → match |
| Pseudocode integrity — query assembly + cross-query preserved; boundaries | Alg-7 pseudocode lines 358–367 verbatim; boundary line 369 (seed no ancestors → anc_ctx="" → keyword-only query; empty keywords → [n.name]) → integrity holds → match |
| Inference / prediction procedure — ancestor join; per-keyword query; cross-query; outputs feed Phase D | Alg-7 runtime-flow lines 371–375: 4 stages citing §5 lines 203, 197, 207, 208–209, and §2 line 80 → every stage cites a reconstruction sentence → match |
| Method hyperparameters — `" > "` separator | Alg-7 Method hyperparameters line 353: separator `" > "` (cited §5 line 203 原文) → resolves → match |
| Cross-refs resolve | Alg-7 File → `§5 / phase_c_query.py` (exists lines 779–784); `Implemented in` lists it; §5 phase_c_query.py `Plan references` = `§2 / Alg-7` (symmetric, line 784); Paper citation §5 lines 195–211 + §12 line 375 + §11 line 357 present → all resolve, symmetric → match |

**Status**: OK

---

#### Paper anchor — §6 Phase D real-web material retrieval (`retrieve_materials`)

##### Paper evidence

Reconstruction §6 lines 215–229. 【原文 + 借鉴工具层】. Pseudocode (lines 220–228):
```
def retrieve_materials(queries):
    hits = web_search(queries, topk=10)                # 【借鉴:WebSailor Search, 多 query 并行, top-10】
    materials = []
    for h in dedup_by_url(hits):
        full   = fetch_full_content(h.url)             # 【借鉴:WebSailor Visit + Jina 取全文】
        doc    = summarize_to_goal(full, goal=h.query)
        doc.type = classify(h.url)                     # academic / blog / code_repo  【原文 Fig.9】
        materials.append(doc)
    return materials
```
Named: `topk=10` 【借鉴】; material types `{academic, blog, code_repo}` 【原文 Fig.9】. §0 line 16 + §12 fidelity row 376.

##### Plan entry

`plan.md §2 / Alg-8` (lines 381–426); `§5 / kimi-k3/src/pipeline/phase_d_retrieve.py` (lines 786–791).

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| `web_search(queries, topk=10)` 【借鉴】 (§6 line 221) | Alg-8 line 394 `hits = ops.searcher.search(queries, topk=10)` 【借鉴 WebSailor Search, multi-query, top-10】; Method hyperparameters line 387 `web_search_topk = 10` (cited §6 line 221 借鉴) → topk resolves to cited value → match |
| `dedup_by_url(hits)` (§6 line 223) | Alg-8 lines 396 + 405–410 `dedup_by_url(hits)` deterministic util (keep first occurrence per URL) → present → match |
| `fetch_full_content(h.url)` 【借鉴 WebSailor Visit + Jina】 (§6 line 224) | Alg-8 line 397 `full = ops.fetcher.fetch(h.url)` 【借鉴 WebSailor Visit + Jina full text】; Alg-1 line 104 `JinaReaderWebFetcher` GETs `JINA_READER_BASE + url` → fetch_full_content realized via the Jina-style fetcher the reconstruction's 【借鉴】 tag calls for → match |
| `summarize_to_goal(full, goal=h.query)` goal-directed (§6 line 225) | Alg-8 line 398 `doc = ops.summarizer.summarize_to_goal(full, goal=h.query)` → goal-directed summary preserved → match |
| `classify(h.url)` → academic / blog / code_repo 【原文 Fig.9】 (§6 lines 226–227) | Alg-8 line 399 `doc.type = ops.summarizer.classify(h.url, full.markdown)` with 【原文 Fig.9】 tag; Method hyperparameters line 388 `material types = {academic, blog, code_repo}` (cited §6 line 227 原文 Fig.9) → 3 material types preserved verbatim; plan passes both url+markdown (vs reconstruction's url-only) for richer LLM signal — grounded, boundary line 415 notes "no separate URL-heuristic path" → match |
| Pseudocode integrity — 5-step retrieval preserved; deterministic utils declared | Alg-8 pseudocode lines 393–413 copy all 5 steps + declare `dedup_by_url` and `scan_image_urls`; boundary line 415 (fetch non-2xx → skip; empty markdown → empty summary + classify still called; all fail → []) → integrity holds → match |
| `scan_image_urls` 【推断 addition for Vision feasibility】 — not in reconstruction but grounded in Fig.9 Vision + §7.3 line 289 | Alg-8 line 401 `doc.image_urls = scan_image_urls(full.markdown)` 【推断】; appendix line 423 explains it keeps Phase D → Phase E dependency direction clean; the task brief explicitly lists `Material.image_urls` as a legitimate 【推断】 engineering addition → advisory, grounded in 【原文】 Vision task type → acknowledged (advisory #3) |
| Inference / prediction procedure — multi-query search top-10; URL-dedup; Jina fetch; goal-summary; classify; image scan; outputs feed Phase E | Alg-8 runtime-flow lines 417–424: 7 stages each citing reconstruction lines (§6 line 221, 223, 224, 227; §2 line 83) → every stage cites a reconstruction sentence → match |
| Method hyperparameters — `web_search_topk=10`, material types | Alg-8 lines 387–388: both resolve to cited values → match |
| Cross-refs resolve | Alg-8 File → `§5 / phase_d_retrieve.py` (exists lines 786–791); `Implemented in` lists it; §5 phase_d_retrieve.py `Plan references` = `§2 / Alg-8` (symmetric, line 791); Paper citation §6 lines 215–229 + §0 line 16 + §12 line 376 present → all resolve, symmetric → match |

**Status**: OK

---

#### Paper anchor — §7 Phase E per-instance task-type choice + synthesis dispatch (`choose_task_type`, `synthesize_task`)

##### Paper evidence

Reconstruction §7 lines 233–251. 【原文骨架 + 推断 feasibility routing】. 【原文】 (line 235): "a synthesis agent produces training tasks of various task types"; Fig.9 "choose one task type per instance: Coding / Knowledge / Vision / …". Pseudocode (lines 238–251):
```
def choose_task_type(node_set, materials, target_dist):
    # 受目标分布 + 素材可得性约束：有代码库素材→偏 Coding；纯文本知识→偏 Knowledge；含图/图表→Vision  【原文 + 推断】
    return weighted_choice(target_dist.task_types, feasibility=feasible_types(materials))

def synthesize_task(task_type, node_set, materials, G):
    if task_type == "Knowledge": return synth_knowledge_qa(...)
    if task_type == "Coding":    return synth_coding_task(...)
    if task_type == "Vision":    return synth_vision_task(...)
    ...
```
The feasibility logic IS stated in the reconstruction's comment (line 239): code_repo→Coding, text→Knowledge, images/charts→Vision. §12 fidelity rows 377–378.

##### Plan entry

`plan.md §2 / Alg-9` (lines 430–468); `§5 / kimi-k3/src/pipeline/phase_e_dispatch.py` (lines 814–819) + `kimi-k3/src/tasks.py` (lines 749–754).

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| "choose one task type per instance" 【原文】 (§7 line 235) | Alg-9 runtime-flow stage 1 line 464 cites §7 line 235 "choose one task type per instance"; pseudocode returns a single `str` task type → one-type-per-instance preserved → match |
| `weighted_choice(target_dist.task_types, feasibility=feasible_types(materials))` 【原文 + 推断】 (§7 lines 240–241) | Alg-9 line 444 `return weighted_choice(target_dist.task_types, feasibility=feas)` → verbatim weighted-by-target×feasibility → match |
| Feasibility logic: code_repo→Coding; text→Knowledge; images→Vision 【原文 + 推断 §7 line 239 comment】 | Alg-9 lines 452–458 `feasible_types`: `code_repo → Coding; {academic,blog} → Knowledge; any(image_urls) → Vision; default Knowledge` → matches the reconstruction's line-239 comment exactly → match |
| Dispatch to the 3 synthesizers (§7 lines 243–250) | Alg-9 lines 447–449 dispatch Knowledge→Alg-10, Coding→Alg-11, Vision→Alg-12; line 450 `raise UnsupportedTaskType` for the open-set "…" → all three dispatch branches present → match |
| `task_types = {Coding, Knowledge, Vision, ...}` open set 【原文 Fig.9】 (§7 line 235) | Alg-9 Method hyperparameters line 436 `task_types = {Coding, Knowledge, Vision, ...}` (cited §7 line 235 原文 Fig.9, open set; 3 synthesizers implemented, "..." extensible) → resolves → match |
| Pseudocode integrity — choice + dispatch + feasibility preserved; boundaries | Alg-9 pseudocode lines 441–459 copy all three; boundary line 461 (infeasible chosen → weighted_choice respects feasibility; empty feas → Knowledge; unsupported → raise; RejectedTask passes through) → integrity holds → match |
| Inference / prediction procedure — choose one type; dispatch; each synthesizer returns typed task | Alg-9 runtime-flow lines 463–466: 3 stages citing §7 lines 235, 239, 243–250 → every stage cites a reconstruction sentence → match |
| Method hyperparameters — `task_types` set | Alg-9 line 436 resolves (cited 原文 Fig.9) → match |
| Cross-refs resolve | Alg-9 File → `§5 / phase_e_dispatch.py` + `tasks.py` (both exist); `Implemented in` lists both; §5 phase_e_dispatch.py `Plan references` = `§2 / Alg-9` (line 819); §5 tasks.py `Plan references` = `§2 / Alg-9, Alg-10, Alg-11, Alg-12` (line 754, includes Alg-9) — symmetric; Paper citation §7 lines 233–251 + §0 line 16 + §12 lines 377–378 present → all resolve, symmetric → match |

**Status**: OK

---

#### Paper anchor — §7.1 Knowledge QA synthesizer (`synth_knowledge_qa`)

##### Paper evidence

Reconstruction §7.1 lines 253–269. 【借鉴 WebSailor SailorFog-QA】. Pseudocode (lines 258–266):
```
def synth_knowledge_qa(node_set, materials, G):
    facts   = agent_extract_facts(node_set, materials)           # 【借鉴:subgraph 采样】
    subgraph = build_local_fact_graph(facts)
    q, a = agent_write_qa(subgraph)                              # 【借鉴】
    q = obfuscate(q)   # 日期->"2010年代初"; 姓名->"姓氏首字母F的人创办的机构"; 数量->"市占率不足1%"  【借鉴:WebSailor obfuscation】
    return QATask(question=q, answer=a, evidence=materials)
```
Obfuscation policy table 【借鉴 WebSailor】 (line 265): date → fuzzy time period; proper name → initial / side-description; quantity → qualitative. Alignment note (line 269): the persistent concept graph replaces WebSailor's per-question temporary random-walk graph, but "extract entities/relations → write QA → obfuscate" back-half is reused verbatim. §11 line 358 + §12 line 378.

##### Plan entry

`plan.md §2 / Alg-10` (lines 472–514); `§5 / kimi-k3/src/pipeline/phase_e_knowledge.py` (lines 793–798) + `kimi-k3/src/tasks.py::QATask` (line 750).

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| `agent_extract_facts` → `build_local_fact_graph` 【借鉴 subgraph sampling】 (§7.1 lines 260–261) | Alg-10 lines 489–490 `facts = agent_extract_facts(node_set, materials, ops)`, `subgraph = build_local_fact_graph(facts)` 【借鉴 §7.1 line 260】 → both steps present → match |
| `agent_write_qa(subgraph)` → `(q, a)` 【借鉴】 (§7.1 line 263) | Alg-10 line 492 `q, a = agent_write_qa(subgraph, ops)` 【借鉴 §7.1 line 263】 → present → match |
| `obfuscate(q)` with WebSailor policy table 【借鉴】 (§7.1 line 265) | Alg-10 line 494 `q = obfuscate(q, ops)` 【借鉴 WebSailor §7.1 line 265】; Method hyperparameters lines 478–482 list the 3-row policy table (date→fuzzy period; proper name→initial/side-description; quantity→qualitative) each with the reconstruction's example → obfuscation + policy table preserved verbatim → match |
| `return QATask(question=q, answer=a, evidence=materials)` (§7.1 line 266) | Alg-10 line 495 `return QATask(question=q, answer=a, evidence=materials)` → verbatim → match |
| Concept graph is skeleton/entry; fact graph is QA material (§7.1 line 261) | Alg-10 line 490 comment "concept graph is the skeleton/entry; fact graph is the QA material"; runtime-flow stage 1 line 508 cites §7.1 line 260 → distinction preserved → match |
| Alignment with WebSailor: concept graph replaces temp random-walk graph; back-half reused (§7.1 line 269) | Alg-10 runtime-flow stage 5 line 512 cites §7.1 line 269 alignment note → preserved → match |
| Pseudocode integrity — 3-step synth + deterministic fact-graph builder + obfuscate preserved; boundaries | Alg-10 pseudocode lines 487–503 copy all 3 steps + `build_local_fact_graph` + `obfuscate`; boundary line 505 (no facts → RejectedTask; obfuscate must preserve answerability) → integrity holds → match |
| Inference / prediction procedure — extract facts; write QA; obfuscate; return QATask; WebSailor alignment | Alg-10 runtime-flow lines 507–512: 5 stages each citing §7.1 lines 260, 263, 265, 266, 269 → every stage cites a reconstruction sentence → match |
| Method hyperparameters — obfuscation policy table (no scalar knobs) | Alg-10 lines 478–482 list the 3-row policy table (cited 【借鉴 WebSailor §7.1 line 265】); line 482 "No scalar knobs" → resolves → match |
| Cross-refs resolve | Alg-10 File → `§5 / phase_e_knowledge.py` + `tasks.py::QATask` (both exist); `Implemented in` lists both; §5 phase_e_knowledge.py `Plan references` = `§2 / Alg-10` (line 798); §5 tasks.py includes Alg-10 (line 754) — symmetric; Paper citation §7.1 lines 253–269 + §11 line 358 + §12 line 378 present → all resolve, symmetric → match |

**Status**: OK

---

#### Paper anchor — §7.2 Coding task synthesizer (`synth_coding_task`)

##### Paper evidence

Reconstruction §7.2 lines 271–281. 【原文提"coding domain" + 推断 verifier wiring】. 【原文】 (line 273): graph covers "knowledge-intensive and coding domains"; Fig.9 material includes code_repo; task type Coding is first-class. Pseudocode (lines 276–280):
```
def synth_coding_task(node_set, materials, G):
    repo_ctx = pick_code_materials(materials)                      # code_repo 类素材
    spec     = agent_write_coding_problem(node_set, repo_ctx)      # 题面：函数/模块/优化目标
    tests    = agent_generate_verifiable_tests(spec, repo_ctx)     # 可执行测试/参考实现 -> 可验证奖励  【呼应 §4.2.3/§4.2.4】
    return CodingTask(spec=spec, tests=tests, sandbox=True)
```
§11 line 359 + §12 line 378.

##### Plan entry

`plan.md §2 / Alg-11` (lines 518–546); `§5 / kimi-k3/src/pipeline/phase_e_coding.py` (lines 800–805) + `kimi-k3/src/tasks.py::CodingTask` (line 750).

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| `pick_code_materials(materials)` selects code_repo-typed material (§7.2 line 277) | Alg-11 line 530 `repo_ctx = pick_code_materials(materials)`; line 536 `pick_code_materials` deterministic filter `m.type == "code_repo"` → present → match |
| `agent_write_coding_problem(node_set, repo_ctx)` spec = function/module/optimization objective (§7.2 line 278) | Alg-11 line 531 `spec = agent_write_coding_problem(node_set, repo_ctx, ops)` → present → match |
| `agent_generate_verifiable_tests(spec, repo_ctx)` executable tests + reference impl 【呼应 §4.2.3/§4.2.4】 (§7.2 line 279) | Alg-11 line 532 `tests = agent_generate_verifiable_tests(spec, repo_ctx, ops)` 【呼应 §4.2.3/§4.2.4】 → present → match |
| `return CodingTask(spec=spec, tests=tests, sandbox=True)` (§7.2 line 280) | Alg-11 line 533 `return CodingTask(spec=spec, tests=tests, sandbox=True)` → verbatim → match |
| Pseudocode integrity — 3-step synth + deterministic filter preserved; boundaries | Alg-11 pseudocode lines 529–536 copy all 3 steps + `pick_code_materials`; boundary line 538 (no code_repo → RejectedTask; tests must be executable) → integrity holds → match |
| Inference / prediction procedure — select code_repo; write spec; generate tests; return CodingTask | Alg-11 runtime-flow lines 540–543: 4 stages each citing §7.2 lines 277, 278, 279, 280 → every stage cites a reconstruction sentence → match |
| Method hyperparameters — `sandbox=True` | Alg-11 line 524 `sandbox = True` (cited §7.2 line 280 推断) → resolves → match |
| Cross-refs resolve | Alg-11 File → `§5 / phase_e_coding.py` + `tasks.py::CodingTask` (both exist); `Implemented in` lists both; §5 phase_e_coding.py `Plan references` = `§2 / Alg-11` (line 805); §5 tasks.py includes Alg-11 (line 754) — symmetric; Paper citation §7.2 lines 271–281 + §11 line 359 + §12 line 378 present → all resolve, symmetric → match |

**Status**: OK

---

#### Paper anchor — §7.3 Vision task synthesizer (`synth_vision_task`)

##### Paper evidence

Reconstruction §7.3 lines 283–293. 【原文列了 Vision + 推断 verifier wiring】. 【原文】 (line 283): Vision is a listed task type. Pseudocode (lines 288–292):
```
def synth_vision_task(node_set, materials, G):
    imgs = extract_images_charts(materials)
    return VisualReasoningTask(images=imgs,
                               question=agent_write_visual_q(node_set, imgs),
                               verifier=code_exec_verifier)         # 【呼应 §4.2.3】
```
Verifier mechanics 【推断】 (line 285): image crop/scale/transform + code-execution verification, consistent with §4.2.3's visual-reasoning environment. §11 line 359 + §12 line 378.

##### Plan entry

`plan.md §2 / Alg-12` (lines 550–583); `§5 / kimi-k3/src/pipeline/phase_e_vision.py` (lines 807–812) + `kimi-k3/src/tasks.py::VisualReasoningTask` (line 750).

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| `extract_images_charts(materials)` (§7.3 line 289) | Alg-12 line 562 `imgs = extract_images_charts(materials)`; line 571 `extract_images_charts` reads `Material.image_urls` (populated by Alg-8 `scan_image_urls`) → present → match |
| `agent_write_visual_q(node_set, imgs)` multi-step verifiable visual-reasoning question (§7.3 line 291) | Alg-12 line 567 `question=agent_write_visual_q(node_set, imgs, ops)` → present → match |
| `verifier=code_exec_verifier` crop/scale/transform + code-exec 【呼应 §4.2.3】 (§7.3 lines 285, 292) | Alg-12 line 568 `verifier=ops.code_exec_verifier` 【呼应 §4.2.3】 "crop/scale/transform + code-exec verification … injected via Ops (Alg-1), not a free variable" → verifier wiring preserved; the callable is config-injected per the locked architecture → match |
| `return VisualReasoningTask(images=..., question=..., verifier=...)` (§7.3 lines 290–292) | Alg-12 lines 565–569 `return VisualReasoningTask(images=imgs, question=..., verifier=...)` → verbatim field set → match |
| Pseudocode integrity — extract + visual-q + verifier preserved; boundaries | Alg-12 pseudocode lines 561–573 copy all steps + `extract_images_charts`; boundary lines 575 (no images → RejectedTask; code_exec_verifier None → verifier_valid fails descriptively) → integrity holds → match |
| Inference / prediction procedure — extract images; write visual q; attach code-exec verifier; return task | Alg-12 runtime-flow lines 577–580: 4 stages each citing §7.3 lines 289, 291, 285+292 → every stage cites a reconstruction sentence → match |
| Method hyperparameters — `verifier = code_exec_verifier` | Alg-12 line 556 `verifier = ops.code_exec_verifier` (cited §7.3 line 292 呼应 §4.2.3) with `[UNRESOLVED — no sandbox implementation is in scope; §4.2.3's visual-reasoning environment is referenced, not implemented]` → the symbol is named and resolves to the Ops-injected callable; the [UNRESOLVED] marks that no sandbox impl is in scope (correct — §4.2.3 is out of scope), with a concrete search target → acknowledged (advisory #4) |
| Cross-refs resolve | Alg-12 File → `§5 / phase_e_vision.py` + `tasks.py::VisualReasoningTask` (both exist); `Implemented in` lists both; §5 phase_e_vision.py `Plan references` = `§2 / Alg-12` (line 812); §5 tasks.py includes Alg-12 (line 754) — symmetric; Paper citation §7.3 lines 283–293 + §11 line 359 + §12 line 378 present → all resolve, symmetric → match |

**Status**: OK

---

#### Paper anchor — §8 Phase F quality / verifiability gate (`quality_gate`)

##### Paper evidence

Reconstruction §8 lines 297–308. 【推断, 呼应全章 "robustly verifiable"】. 【推断】 (line 297): "原文本节没细写过滤，但整章（§4.2.3–4.2.7）反复强调「robustly verifiable」。为可跑补一道闸". Pseudocode (lines 302–307):
```
def quality_gate(task):
    if not is_grounded(task):        return False   # 答案能在素材中溯源，防幻觉
    if not is_solvable(task):        return False   # 存在可行解轨迹
    if is_trivial_or_leaked(task):   return False   # 非一步可查 / 无答案泄漏（对 Knowledge 尤其）
    if not verifier_valid(task):     return False   # 验证器（规则/LLM/代码执行）可判分
    return True
```
Four predicates: grounded (answer traceable in material, anti-hallucination); solvable (feasible solution trajectory exists); not trivial/leaked (no one-step lookup / no answer leakage, esp. Knowledge); verifier_valid (rule/LLM/code-exec verifier can score). §11 line 359 + §12 line 381 (flagged 推断).

##### Plan entry

`plan.md §2 / Alg-13` (lines 587–617); `§5 / kimi-k3/src/pipeline/phase_f_gate.py` (lines 821–826).

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| `is_grounded` — answer traceable in material, anti-hallucination 【推断】 (§8 line 303) | Alg-13 line 600 `if not is_grounded(task, ops): return False`; line 606 `is_grounded`: QATask answer supported by evidence; CodingTask spec traces to repo; VisualReasoningTask question references extracted images → predicate preserved with per-task-type grounding semantics → match |
| `is_solvable` — feasible solution trajectory exists 【推断】 (§8 line 304) | Alg-13 line 601 `if not is_solvable(task, ops): return False`; line 607 LLM judge confirms feasible trajectory → predicate preserved → match |
| `is_trivial_or_leaked` — not one-step-lookup / no leakage, esp. Knowledge 【推断】 (§8 line 305) | Alg-13 line 602 `if is_trivial_or_leaked(task, ops): return False`; line 608 "rejects one-step-lookup answers and detected answer leakage … LLM judge + deterministic substring check of the answer against the obfuscated question" → predicate preserved, Knowledge emphasis retained → match |
| `verifier_valid` — rule/LLM/code-exec verifier can score 【推断】 (§8 line 306) | Alg-13 line 603 `if not verifier_valid(task, ops): return False`; line 609 deterministic: CodingTask.tests non-empty+executable; VisualReasoningTask.verifier is not None; QATask answer non-empty+unique → predicate preserved with the reconstruction's three verifier modalities → match |
| Predicate order: grounded → solvable → trivial/leaked → verifier_valid 【推断】 (§8 lines 303–306) | Alg-13 lines 600–603 implement the same 4-predicate order verbatim → order preserved → match |
| Phase F is entirely 【推断】 (§8 line 297) | Alg-13 header line 587 tags 【推断, 呼应全章 "robustly verifiable"】; appendix line 617 "Phase F is entirely 【推断】 (reconstruction §8 line 297 …); it is the conservative reading of the chapter-wide verifiability requirement. Flagged advisory/replaceable" → provenance tag correct → match |
| Pseudocode integrity — 4-predicate gate preserved; `ops` plumbing flagged 【推断】 | Alg-13 pseudocode lines 598–604 copy the 4-predicate gate; line 596 explicitly flags the `ops` argument as 【推断】 ("three of the four predicates are LLM judges and cannot run without a client — the reconstruction's bare `quality_gate(task)` elides the plumbing it also elides everywhere else"); boundary line 610 (each predicate total; unevaluable → False conservative drop; depends on interfaces.py not llm_client.py) → integrity holds → match |
| Inference / prediction procedure — 4 predicates in order; groundedness anti-hallucination; trivial/leak protects Knowledge; verifier-validity = robustly verifiable; all-pass enters pool | Alg-13 runtime-flow lines 612–615: 3 stages citing §8 lines 303–306, 299, and §2 lines 90–91 → every stage cites a reconstruction sentence → match |
| Method hyperparameters — four policy predicates (no scalars) | Alg-13 line 593 "The four checks are policy predicates, not scalars (reconstruction §8 lines 303–306). No numeric knobs" → resolves → match |
| Cross-refs resolve | Alg-13 File → `§5 / phase_f_gate.py` (exists lines 821–826); `Implemented in` lists it; §5 phase_f_gate.py `Plan references` = `§2 / Alg-13` (symmetric, line 826); Paper citation §8 lines 297–308 + §11 line 359 + §12 line 381 present → all resolve, symmetric → match |

**Status**: OK

---

#### Paper anchor — Operator / tool stack (`agent_*` LLM operators + `web_search`/`fetch_full_content`/`summarize_to_goal`/`classify`/`embed`/vector recall)

##### Paper evidence

The reconstruction's pseudocode across §3–§7 calls a set of LLM/web operators that the plan must realize as concrete interfaces + default clients (per the locked architecture: Protocol interfaces + OpenAI-compatible LLM client, Jina-style fetcher, configurable web searcher, numpy vector recall). The operators are:

- `agent_*` LLM operators (prompt-wrappers): `agent_web_search` (§3 line 124), `agent_summarize` (§3 line 125), `agent_extract_keywords` (§3 line 126), `agent_is_atomic` (§3 line 129), `agent_propose_finer_concepts` (§3 line 134), `agent_judge_relation` (§3 line 156), `agent_compose_cross_query` (§5 line 209), `agent_extract_facts` (§7.1 line 260), `agent_write_qa` (§7.1 line 263), `agent_write_coding_problem` (§7.2 line 278), `agent_generate_verifiable_tests` (§7.2 line 279), `agent_write_visual_q` (§7.3 line 291).
- Web/tool operators: `web_search(queries, topk=10)` 【借鉴 WebSailor Search】 (§6 line 221); `fetch_full_content(url)` 【借鉴 WebSailor Visit + Jina】 (§6 line 223); `summarize_to_goal(full, goal)` (§6 line 224); `classify(url)` → `{academic, blog, code_repo}` 【原文 Fig.9】 (§6 line 226); `embed(text)` + `nn_by_embedding(vec, k)` 【推断】 vector recall (§3 line 153, §1 line 49).

The reconstruction's §11 line 354 names the two-layer dedup ("向量召回 Top-k≈10 + agent 判等"); §11 line 357 names ancestor-path injection into queries; §11 line 359 names verifier choice per task type. These are all operator-dependent.

##### Plan entry

`plan.md §2 / Alg-1` (operator stack: interfaces + default clients, lines 69–107) + `Alg-2` (agent operator catalog, lines 111–142); `§5 / kimi-k3/src/operators/{interfaces,llm_client,web_searcher,web_fetcher,summarizer,vector_recall,agent_ops}.py` (lines 691–738).

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| `agent_web_search` multiple disambiguated queries 【原文 §3 line 124 "multiple web searches"】 | Alg-2 line 123 `agent_web_search(name, ancestors_ctx, ops) -> list[SearchHit]` — generate `n_search_queries` disambiguated queries, call `ops.searcher.search` per query, union 【原文 §3 line 124】 → operator contract present → match |
| `agent_summarize` → concept features/summary 【借鉴 §3 line 125】 | Alg-2 line 124 `agent_summarize(evidence, ops) -> str` 【借鉴 §3 line 125 WebSailor search+visit→features】 → present → match |
| `agent_extract_keywords` 【原文 §3 line 126】 | Alg-2 line 125 `agent_extract_keywords(evidence, ops) -> list[str]` 【原文 §3 line 126】 → present → match |
| `agent_is_atomic` 【原文 §3 line 129 "sufficiently atomic"】 | Alg-2 line 126 `agent_is_atomic(node, evidence, ops) -> bool` 【原文 §3 line 129】 → present → match |
| `agent_propose_finer_concepts` → Candidate{name,gloss} 【原文 §3 line 134 + 借鉴】 | Alg-2 line 127 `agent_propose_finer_concepts(node, evidence, ops) -> list[Candidate]` 【原文 §3 line 134; 借鉴 WebSailor extract related entities】 → present → match |
| `agent_judge_relation` with 5-label enum + ancestor disambiguation 【原文 constraint ③ + 推断 §3 line 156; §11 line 354】 | Alg-2 line 128 `agent_judge_relation(cand, existing, G, ops) -> Literal["EQUIVALENT","PARENT","CHILD","RELATED","NONE"]` with "prompt includes BOTH ancestor paths (`G.ancestors`) to disambiguate same-name concepts 【… §11 line 354】" → label set + ancestor disambiguation preserved → match |
| `agent_compose_cross_query` 【借鉴 §5 line 209】 | Alg-2 line 129 `agent_compose_cross_query(node_set, G, ops) -> str` 【借鉴 §5 line 209】 → present → match |
| `agent_extract_facts` → Fact{s,p,o} 【借鉴 §7.1 line 260】 | Alg-2 line 130 `agent_extract_facts(node_set, materials, ops) -> list[Fact]` 【借鉴 §7.1 line 260 subgraph sampling】 → present → match |
| `agent_write_qa` → (q,a) 【借鉴 §7.1 line 263】 | Alg-2 line 131 `agent_write_qa(fact_graph, ops) -> tuple[str,str]` 【借鉴 §7.1 line 263】 → present → match |
| `agent_write_coding_problem` → CodingSpec 【原文 + 推断 §7.2 line 278】 | Alg-2 line 132 `agent_write_coding_problem(node_set, repo_ctx, ops) -> CodingSpec` 【原文 "coding domain" §7.2 line 273 + 推断 line 278】 → present → match |
| `agent_generate_verifiable_tests` → list[Test] 【呼应 §4.2.3/§4.2.4 §7.2 line 279】 | Alg-2 line 133 `agent_generate_verifiable_tests(spec, repo_ctx, ops) -> list[Test]` 【呼应 §4.2.3/§4.2.4 §7.2 line 279】 → present → match |
| `agent_write_visual_q` 【原文 + 推断 §7.3 line 291】 | Alg-2 line 134 `agent_write_visual_q(node_set, images, ops) -> str` 【原文 lists Vision §7.3 line 283 + 推断 line 291】 → present → match |
| `web_search(queries, topk=10)` 【借鉴 WebSailor Search】 (§6 line 221) | Alg-1 line 87 `WebSearcher.search(queries, topk= int = 10) -> list[SearchHit]`; Alg-1 Method hyperparameters line 76 `web_search_topk = 10` (cited §6 line 221 借鉴) → interface + cited topk present → match |
| `fetch_full_content` via Jina 【借鉴 WebSailor Visit + Jina】 (§6 line 223) | Alg-1 line 88 `WebFetcher.fetch(url) -> FetchedDoc`; Alg-1 line 94 `JinaReaderWebFetcher` GETs `JINA_READER_BASE + url`; Method hyperparameters line 75 `JINA_READER_BASE = "https://r.jina.ai/"` (locked architecture decision) → fetch_full_content realized via the cited Jina-style fetcher → match |
| `summarize_to_goal(full, goal)` goal-directed (§6 line 224) | Alg-1 line 89 `MaterialSummarizer.summarize_to_goal(doc, goal) -> Material` → interface present → match |
| `classify(url)` → {academic, blog, code_repo} 【原文 Fig.9】 (§6 line 226) | Alg-1 line 89 `.classify(url, markdown) -> Literal["academic","blog","code_repo"]`; Alg-1 line 96 `LLMMaterialSummarizer.classify` structured-output call returning the 3 Fig.9 types → classify + 3 types present → match |
| `embed(text)` + `nn_by_embedding(vec, k)` cosine Top-k 【推断】 (§3 line 153, §1 line 49) | Alg-1 line 86 `Embedder.embed(text) -> list[float]`; Alg-1 line 97 `vector_recall.nn_by_embedding(matrix, query_vec, k) -> list[int]` cosine similarity (L2-normalize, guard zero-norm, Top-k descending) → embed + numpy vector recall present → match |
| Uniform `Ops` bundle threaded through every operator/phase 【推断 wiring; locked architecture decision】 | Alg-1 line 90 `Ops{llm, embedder, searcher, fetcher, summarizer, code_exec_verifier, rng}` + `ops.embed(text)` delegate; "threaded through EVERY agent operator and phase algorithm (Alg-2 … Alg-14)"; Alg-2 line 121 "Calling convention (uniform, no exceptions): every operator takes the `Ops` bundle (Alg-1) as its last positional argument" → the 【推断】 wiring convention the task brief lists as legitimate is declared in interfaces.py (no entrypoint dependency) → acknowledged (advisory #5) — grounded in the locked architecture decision |
| Pseudocode integrity — interface Protocols + default clients declared with boundaries | Alg-1 pseudocode lines 84–98 declare all 5 interfaces + Ops + 6 default-client realizations; boundary line 98 (missing key → OpenAIError; Jina non-2xx → raise; empty search → []; zero-norm → cosine 0); Alg-2 lines 123–134 declare all 12 operators with refusal→raise boundary → integrity holds → match |
| Inference / prediction procedure — config load; shared OpenAI client; Jina fetch; search; summarize+classify; nn_by_embedding for dedup/related | Alg-1 runtime-flow lines 100–105: 5 stages citing reconstruction lines (§6 line 223, §6 line 221, §6 lines 225–227, §3 lines 152–153); Alg-2 runtime-flow lines 137–140: 3 stages citing §3 lines 124–134 + §7 lines 260–291 → every stage cites a reconstruction sentence → match |
| Method hyperparameters — `JINA_READER_BASE`, `web_search_topk=10`, `llm_model`, `embed_model`, `embed_dim`, `n_search_queries` | Alg-1 lines 75–79: `JINA_READER_BASE` (cited locked arch), `web_search_topk=10` (cited §6 line 221 借鉴), `llm_model`/`embed_model`/`embed_dim` each `[UNRESOLVED — search target: config.local.py …]`; Alg-2 line 117 `n_search_queries = [UNRESOLVED — reconstruction §3 line 123 says "multiple web searches" without a count]` → cited values resolve; the 4 deployment-config symbols carry [UNRESOLVED] with concrete search targets → acknowledged (advisory #6, #7, #8 — llm_model=#6, embed_model+embed_dim=#7, n_search_queries=#8 in the Blocker summary) |
| Cross-refs resolve | Alg-1 File → `§5 / interfaces.py, llm_client.py, web_searcher.py, web_fetcher.py, summarizer.py, vector_recall.py` (all exist lines 691–731); `Implemented in` lists all 6; each §5 file's `Plan references` = `§2 / Alg-1` (symmetric, lines 696/703/710/717/724/731). Alg-2 File → `§5 / agent_ops.py` (exists lines 733–738); `Implemented in` lists it; §5 agent_ops.py `Plan references` = `§2 / Alg-2` (symmetric, line 738). Paper citations present (Alg-1 line 73, Alg-2 line 115) → all resolve, symmetric → match |

**Status**: OK

---

#### §5 — Algorithm-implementing files

##### Paper evidence

The reconstruction does not name files; what it names is the set of method components (re-enumerated above) that need an implementing site. The reference set here is the union of algorithms → `File / function` declarations recorded in their plan §2 entries. No additional reconstruction material is needed beyond the per-anchor Paper evidence already captured.

##### Plan entry

Every §5 file subsection that implements a §2 algorithm (lines 684–842): `config.py`, `operators/{interfaces,llm_client,web_fetcher,web_searcher,summarizer,vector_recall,agent_ops}.py`, `graph/concept_graph.py`, `tasks.py`, `pipeline/{phase_a_dedup,phase_a_build,phase_b_sample,phase_c_query,phase_d_retrieve,phase_e_knowledge,phase_e_coding,phase_e_vision,phase_e_dispatch,phase_f_gate,pipeline}.py`, `main.py`.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Alg-1 → 6 operator files | §5 has all 6 (interfaces.py L691, llm_client.py L698, web_fetcher.py L705, web_searcher.py L712, summarizer.py L719, vector_recall.py L726); each carries `Plan references: §2 / Alg-1` → all exist, symmetric → match |
| Alg-2 → agent_ops.py | §5 has agent_ops.py (L733); `Plan references: §2 / Alg-2` → exists, symmetric → match |
| Alg-3 → concept_graph.py | §5 has concept_graph.py (L742); `Plan references: §2 / Alg-3` → exists, symmetric → match |
| Alg-4 → phase_a_build.py | §5 has phase_a_build.py (L765); `Plan references: §2 / Alg-4` → exists, symmetric → match |
| Alg-5 → phase_a_dedup.py | §5 has phase_a_dedup.py (L758); `Plan references: §2 / Alg-5` → exists, symmetric → match |
| Alg-6 → phase_b_sample.py | §5 has phase_b_sample.py (L772); `Plan references: §2 / Alg-6` → exists, symmetric → match |
| Alg-7 → phase_c_query.py | §5 has phase_c_query.py (L779); `Plan references: §2 / Alg-7` → exists, symmetric → match |
| Alg-8 → phase_d_retrieve.py | §5 has phase_d_retrieve.py (L786); `Plan references: §2 / Alg-8` → exists, symmetric → match |
| Alg-9 → phase_e_dispatch.py + tasks.py | §5 has phase_e_dispatch.py (L814) `Plan references: §2 / Alg-9`; tasks.py (L749) `Plan references: §2 / Alg-9, Alg-10, Alg-11, Alg-12` (includes Alg-9) → both exist, symmetric → match |
| Alg-10 → phase_e_knowledge.py + tasks.py | §5 has phase_e_knowledge.py (L793) `Plan references: §2 / Alg-10`; tasks.py includes Alg-10 → both exist, symmetric → match |
| Alg-11 → phase_e_coding.py + tasks.py | §5 has phase_e_coding.py (L800) `Plan references: §2 / Alg-11`; tasks.py includes Alg-11 → both exist, symmetric → match |
| Alg-12 → phase_e_vision.py + tasks.py | §5 has phase_e_vision.py (L807) `Plan references: §2 / Alg-12`; tasks.py includes Alg-12 → both exist, symmetric → match |
| Alg-13 → phase_f_gate.py | §5 has phase_f_gate.py (L821); `Plan references: §2 / Alg-13` → exists, symmetric → match |
| Alg-14 → pipeline.py + main.py | §5 has pipeline.py (L828) `Plan references: §2 / Alg-14`; main.py (L837) `Plan references: §2 / Alg-14` → both exist, symmetric → match |
| Per-file integrity: `Purpose`, `Public interface`, `Depends on`, `Consumed by`, `Plan references` filled; `Depends on` entries appear earlier (DAG holds); `Public interface` consistent with callers | All 22 §5 files carry the 5 required fields; Phase ordering (1: config+operators, 2: graph+tasks, 3: pipeline phases, 4: entrypoint) respects dependencies — e.g. phase_e_dispatch.py Depends on `{tasks.py, phase_e_knowledge.py, phase_e_coding.py, phase_e_vision.py}` (all Phase 2/3, earlier); pipeline.py Depends on all 6 phase files + graph + tasks (all earlier); main.py Depends on config + operators + pipeline (all earlier). Public-interface signatures spot-checked against callers: `sample_nodes(G, target_dist, rng)` (Alg-6) called by pipeline.py as `sample_nodes(snapshot, target_dist, ops.rng)` ✓; `choose_task_type(node_set, materials, target_dist, rng)` (Alg-9) called as `choose_task_type(node_set, materials, target_dist, ops.rng)` ✓; `synthesize_task(task_type, node_set, materials, snapshot, ops)` called verbatim ✓; `quality_gate(task, ops)` called verbatim ✓; `find_existing_node(G, cand, cand_vec, ops)` (Alg-5) called by phase_a_build.py as `find_existing_node(G, cand, cand_vec, ops)` ✓ → DAG holds, interfaces consistent → match |
| Aggregate resolution: every §2 algorithm's `File/function` resolves to a §5 entry; every §2 algorithm named inside another's pseudocode exists in §2; every §5 file's `§2 / Alg-X` pointer resolves to an existing §2 algorithm (symmetry) | All 14 Alg entries' File pointers resolve (verified per-row above); intra-§2 references resolve (Alg-4→Alg-5 find_existing_node exists; Alg-9→Alg-10/11/12 exist; Alg-14→Alg-4/6/7/8/9/13 exist; Alg-3.5 related→Alg-5 related_edges; Alg-8→Alg-1 ops); every §5 `Plan references` §2/Alg-X pointer resolves to an existing Alg entry (Alg-1 through Alg-14 all exist); each Alg's `Implemented in` list includes every §5 file that names it back → full symmetry, no orphans → match |

**Status**: OK

---

### Blocker summary

Zero blockers. All 13 reconstruction method anchors are covered by plan §2 (Alg-1 … Alg-14), every 【原文】 constraint in the §12 fidelity table maps to a §2 entry, every 【借鉴】 mechanic is implemented, every 【推断】 engineering addition is grounded in a source-stated property or flagged as a runnable-impl necessity, and all §5 cross-references are symmetric with DAG-ordered dependencies. The 8 advisories are `[UNRESOLVED]` deployment-config symbols that the reconstruction is silent on — each carries a concrete search target and does not trigger FAIL. (`p_joint=0.4` is a concrete default inside the cited 0.3–0.5 range and resolves cleanly; it is NOT an advisory.)

| # | Plan location | Paper § + lines | Gap type | Description |
|---|---|---|---|---|
| 1 | §2 / Alg-14, Method hyperparameters `min_nodes_before_sampling`, `max_consecutive_drops` | reconstruction §2 line 95; §11 line 353 (values not stated) | acknowledged | `[UNRESOLVED — neither value is stated anywhere in the source]` 【推断】 warm-up + drop-cap guards; disable-able to recover the source's literal loop. |
| 2 | §2 / Alg-4, Method hyperparameters `budget` | reconstruction §3 line 116 (loop "可无限后台运行") | acknowledged | `[UNRESOLVED — neither the paper nor the reconstruction states any budget]` 【推断 — REQUIRED for runnable/affordable impl】; `budget=None` recovers unbounded self-evolving behaviour. |
| 3 | §2 / Alg-8, `scan_image_urls` / `Material.image_urls` | reconstruction §6 (names no image field); Fig.9 Vision + §7.3 line 289 imply one | acknowledged | 【推断】 image-URL field + deterministic markdown scan to drive Vision feasibility; grounded in 【原文】 Vision task type; advisory per task brief. |
| 4 | §2 / Alg-12, Method hyperparameters `verifier = ops.code_exec_verifier` | reconstruction §7.3 line 292 【呼应 §4.2.3】 | acknowledged | `[UNRESOLVED — no sandbox implementation is in scope; §4.2.3's visual-reasoning environment is referenced, not implemented]`; callable injected via Ops, fails loudly when None. |
| 5 | §2 / Alg-1, `Ops` bundle declared in interfaces.py | reconstruction (names no wiring); locked architecture decision | acknowledged | 【推断】 uniform `Ops` bundle threaded through every operator/phase; grounded in the locked pluggable-client architecture; advisory per task brief. |
| 6 | §2 / Alg-1, Method hyperparameters `llm_model` | reconstruction §3 lines 123–134 (names no model id) | acknowledged | `[UNRESOLVED — search target: config.local.py; reconstruction names no model id; deployment config per locked architecture decision]`. |
| 7 | §2 / Alg-1, Method hyperparameters `embed_model`, `embed_dim` | reconstruction §1 line 49 (requires a vector, names no embedding model/dim) | acknowledged | `[UNRESOLVED — search target: config.local.py … implied by the chosen embed_model]`. |
| 8 | §2 / Alg-2, Method hyperparameters `n_search_queries` | reconstruction §3 line 123 ("multiple web searches" without a count) | acknowledged | `[UNRESOLVED — reconstruction §3 line 123 says "multiple web searches" without a count]`. |

Gap types: `missing` · `incorrect` · `unverifiable` (all **blockers**) · `acknowledged` (**advisory**, does NOT trigger FAIL).

**Blockers**: 0 · **Advisories**: 8

---

VERDICT: PASS — plan covers every paper-stated algorithm / method component with paper-faithful detail
