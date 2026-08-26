# Integration Review — `kimi-k3` §4.2.2 KG-Guided Task Synthesis — iter-0

> Ground-truth source (read BEFORE any code): `kimi-k3/4.2.2_KG_task_synthesis_reconstruction.md`
> (pseudocode-level reconstruction of Kimi K3 §4.2.2; own §-numbering §0–§12). Provenance
> tags 【原文】/【借鉴】/【推断】 are inline in the reconstruction. No separate `addendum.md`.
> Plan (`kimi-k3/plan.md`) is a navigation aid only — verdicts are decided by code vs reconstruction.
>
> This is a synthesis pipeline, NOT a trainable model: there are no tensors / train-vs-eval /
> loss-reduction concerns. Per-anchor verification covers (a) operation order & control flow,
> (b) boundary conditions, (c) method-hyperparameter resolution, (d) the coarse→fine edge
> invariant, (e) reuse-first dedup.

## Integration audit — algorithm & formula fidelity

**Expected algorithm count** (re-enumerated from reconstruction §1–§8 + tool layer): **14**
- Alg-1 Operator stack (interfaces + default clients) · Alg-2 Agent operator catalog ·
  Alg-3 `ConceptNode` + `ConceptGraph(DAG)` · Alg-4 Phase A `build_concept_graph`+`expand_node` ·
  Alg-5 Phase A dedup `find_existing_node` · Alg-6 Phase B `sample_nodes` ·
  Alg-7 Phase C `formulate_queries` · Alg-8 Phase D `retrieve_materials` ·
  Alg-9 Phase E `choose_task_type`+`synthesize_task` · Alg-10 `synth_knowledge_qa`+`obfuscate` ·
  Alg-11 `synth_coding_task` · Alg-12 `synth_vision_task` · Alg-13 Phase F `quality_gate` ·
  Alg-14 `kg_guided_task_synthesis`.

**Expected shared-utility count** (used by >1 algorithm/call site, OR task-enumerated): **4**
- `nn_by_embedding` (cosine Top-k vector recall) · `embed` (single-vector embed delegate) ·
  `dedup_by_url` (URL-dedup, §6 line 223) · `scan_image_urls` (markdown image scan, 【推断】).
  (The `agent_*` operators and `ConceptGraph.ancestors/related/snapshot/save/load` are definitional
  to Alg-2 / Alg-3 respectively and are covered within those mini-sections.)

**Walk list (18 items)**: the 14 algorithms above, then the 4 shared utilities.

### Enumeration completeness — common-miss list (MANDATORY scan)

Scanned the reconstruction for algorithm/formula anchors across §1–§8 + §11 hyperparameters + §12 fidelity table:
- Phase pseudocode boxes (§2 lines 70–92 top-level; §3 lines 109–160 build+dedup; §4 lines 175–188 sample; §5 lines 200–210 query; §6 lines 220–228 retrieve; §7 lines 238–250 dispatch; §7.1 258–266; §7.2 276–280; §7.3 288–292; §8 302–307). → all enumerated (Alg-1…Alg-14).
- Method hyperparameters named in §11 lines 351–359 and §3 line 153 (`k=10`), §4 line 184 (`random(1,3)`), §6 line 221 (`topk=10`), §5 line 203 (`" > "` join). → all enumerated within their algorithm's hyperparameter resolution row.
- Borrowed algorithm (WebSailor SailorFog-QA obfuscation table, §7.1 line 265, 【借鉴】). → covered in Alg-10.
- §12 fidelity self-check table (lines 367–379): every 【原文】 row mapped to a walk-list item. ✓.
- Cross-walk `plan.md §2`: plan entries Alg-1…Alg-14 each have a walk-list item; plan cites no formula anchor outside these. No `plan-extra` orphans.

No anchor dropped silently.

---

### Walkthrough — one mini-section per paper anchor

#### Paper anchor — Algorithm 1 — Operator stack: LLM / embeddings / web-search / web-fetch / summarizer interfaces + default clients

##### Paper evidence

Reconstruction §3 lines 123–134 (agent web search / summarize / extract all need an LLM + web substrate); §6 lines 220–228 (`web_search(queries, topk=10)`, `fetch_full_content`, `summarize_to_goal`, `classify(h.url)`); §1 line 49 (concept `embedding` vector for dedup/related). 【原文】 tool roles = Fig.9 material-retrieval steps; 【借鉴】 WebSailor search/visit mechanics; locked architecture decision = OpenAI-compatible `LLMClient` + embeddings via one shared client, Jina-Reader-style `WebFetcher` (`GET https://r.jina.ai/<url>`), pluggable `WebSearcher`, `MaterialSummarizer`. Named method constants: `topk=10` (§6 line 221), `JINA_READER_BASE` (locked decision). Boundary: missing api key → `OpenAIError` at construction (do not catch-and-hide); Jina non-2xx → raise with status+url; empty search → `[]`; zero-norm embedding row → cosine 0 never NaN.

##### Plan navigation aid

`plan.md §2 / Alg-1, lines 69–107` — interfaces + default clients; `§5` Phase-1 files.

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/operators/interfaces.py:32–228` | Protocols (`LLMClient`/`Embedder`/`WebSearcher`/`WebFetcher`/`MaterialSummarizer`), DTOs (`SearchHit`/`FetchedDoc`/`Material`), `Ops` bundle + `Ops.embed` delegate |
| `src/operators/llm_client.py:45–180` | `build_openai_client`, `OpenAILLMClient`, `OpenAIEmbedder` (shared `openai.OpenAI`) |
| `src/operators/web_fetcher.py:22–58` | `JinaReaderWebFetcher` |
| `src/operators/web_searcher.py:57–153` | `DefaultWebSearcher` |
| `src/operators/summarizer.py:51–114` | `LLMMaterialSummarizer` |
| `src/operators/vector_recall.py:26–80` | `embed`, `nn_by_embedding` (covered as shared utilities below) |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| `topk=10` per-query web-search budget (§6 line 221 【借鉴】) | `web_searcher.py:78,138` | `def search(..., topk:int=10)`; `if index >= topk: break` per query | Code enforces `topk=10` default and caps per-query results at `topk`, matching the reconstruction's `topk=10` → match |
| Jina-Reader fetch `https://r.jina.ai/<url>` (locked decision; §6 line 223 【借鉴】) | `web_fetcher.py:36,48` | `self._base = config.jina_reader_base` (`DEFAULT_JINA_READER_BASE="https://r.jina.ai/"`); `target=f"{self._base}{url}"` | Code GETs `JINA_READER_BASE+url` with the locked base URL → match |
| Non-2xx fetch raises with status+url (Alg-1 boundary) | `web_fetcher.py:50–53` | `if not (200 <= response.status_code < 300): raise RuntimeError(...)` | Code raises a descriptive RuntimeError carrying status+url on non-2xx, matching the boundary → match |
| No-backend searcher raises descriptively at call time (Alg-1 boundary) | `web_searcher.py:86–92` | `if not endpoint: raise RuntimeError(...)` | Code raises a descriptive RuntimeError when no backend configured, never a silent empty list → match |
| Missing api key → SDK raises at construction, not caught-and-hidden | `llm_client.py:54` | `return OpenAI(api_key=config.api_key or None, ...)` | Empty key falls through to `None` so the SDK raises `OpenAIError` if neither config nor env supplies a key — not caught → match |
| Structured-output refusal raises (Alg-1/Alg-2 boundary) | `llm_client.py:135–146` | `if getattr(message,"refusal",None): raise StructuredOutputRefusal(...)`; parsed None also raises | Code raises `StructuredOutputRefusal` on truthy refusal or null parse, never a silent fallback → match |
| `Material` carries `type∈{academic,blog,code_repo}` (Fig.9; §6 line 227) + image field for Vision (§7.3 line 289) | `interfaces.py:85–99`; `summarizer.py:24,27–30` | `Material{...type:Optional[str], image_urls:list[str]}`; `MATERIAL_TYPES=("academic","blog","code_repo")`; `MaterialClassification` Literal | Code defines the three Fig.9 types and an `image_urls` field (【推断】, reconstruction names no image field but §7.3 requires one) → match |
| `classify` is always an LLM structured-output call (Alg-1/Alg-8 — no URL-heuristic path) | `summarizer.py:101–114` | `result=self._llm.chat(messages, response_format=MaterialClassification)` | Code always issues a structured-output LLM call given URL+markdown, no heuristic shortcut → match |
| `Ops` bundle threaded through every operator/phase (locked decision) | `interfaces.py:190–228` | `@dataclass Ops{llm,embedder,searcher,fetcher,summarizer,code_exec_verifier,rng}` + `Ops.embed(text)` delegate | Code declares `Ops` in the dependency-free interfaces module with the delegate, matching the locked wiring → match |
| Pseudocode integrity — every reconstruction Fig.9 tool role implemented | all sites above | all five Protocols + default clients present | All five operator roles (LLM/embed/search/fetch/summarize+classify) have Protocol + default client → match |
| Train-vs-eval divergence | N/A | no trainable model | Pipeline has no train/eval modes — not applicable → match (n/a) |
| Runtime execution flow — config→clients→search→fetch→summarize+classify (Alg-1) | `llm_client.py`; `web_*.py`; `summarizer.py` | shared `OpenAI` client; Jina GET; httpx search; LLM summarize+classify | Every stage present in the order the reconstruction states → match |
| Method-hyperparameter resolution — `JINA_READER_BASE`, `topk=10`, `web_search_topk` | `config.py:42`; `agent_ops.py:49`; `phase_d_retrieve.py:34`; `web_searcher.py:78` | `DEFAULT_JINA_READER_BASE="https://r.jina.ai/"`; `WEB_SEARCH_TOPK=10`; `search(topk=10)` | All reconstruction-named constants resolve to explicit code values (no silent defaults) → match |

**Status**: OK

---

#### Paper anchor — Algorithm 2 — Agent operator catalog (`agent_*` prompt-wrappers)

##### Paper evidence

Reconstruction §3 lines 124–134 (`agent_web_search` with ancestor context, `agent_summarize`, `agent_extract_keywords`); §3 line 129 (`agent_is_atomic` — "sufficiently atomic"); §3 line 134 (`agent_propose_finer_concepts`); §3 line 156 (`agent_judge_relation` → `{EQUIVALENT,PARENT,CHILD,RELATED,NONE}`, ancestor-path disambiguation §11 line 354); §5 line 209 (`agent_compose_cross_query` for joint sets); §7.1 lines 260–263 (`agent_extract_facts`, `agent_write_qa`); §7.2 lines 278–279 (`agent_write_coding_problem`, `agent_generate_verifiable_tests`); §7.3 line 291 (`agent_write_visual_q`). 【原文】 "multiple web searches" per node (§3 line 123); 【借鉴】 WebSailor features/subgraph extraction. Named constants: `" > "` ancestor join (§5 line 203), 5-label relation set (§3 line 156). Boundary: refusal → raise (never silent); empty evidence → empty list / False.

##### Plan navigation aid

`plan.md §2 / Alg-2, lines 111–142` — 12 operators with uniform `(..., ops)` last-positional convention.

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/operators/agent_ops.py:206–245` | `agent_web_search` |
| `src/operators/agent_ops.py:248–278` | `agent_summarize` |
| `src/operators/agent_ops.py:281–311` | `agent_extract_keywords` |
| `src/operators/agent_ops.py:314–346` | `agent_is_atomic` |
| `src/operators/agent_ops.py:349–385` | `agent_propose_finer_concepts` |
| `src/operators/agent_ops.py:388–434` | `agent_judge_relation` |
| `src/operators/agent_ops.py:437–472` | `agent_compose_cross_query` |
| `src/operators/agent_ops.py:475–510` | `agent_extract_facts` |
| `src/operators/agent_ops.py:513–545` | `agent_write_qa` |
| `src/operators/agent_ops.py:548–583` | `agent_write_coding_problem` |
| `src/operators/agent_ops.py:586–625` | `agent_generate_verifiable_tests` |
| `src/operators/agent_ops.py:628–664` | `agent_write_visual_q` |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| `agent_web_search` does MULTIPLE web searches (§3 line 123 【原文】) | `agent_ops.py:236–245` | LLM proposes `QueryList` (2–5 queries), then `for query in result.queries: hits.extend(ops.searcher.search(query, topk=WEB_SEARCH_TOPK))` | Code issues one search per LLM-emitted query (multiple), unioning hits, matching 【原文】 "multiple web searches" → match |
| `agent_web_search(name, ancestors_context)` — ancestor context in (§3 line 124) | `agent_ops.py:219,233` | `anc = ANCESTOR_JOIN.join(ancestors_ctx)`; user msg `Concept: {name}\nAncestor path: {anc}` | Code passes concept name + `" > "`-joined ancestor context → match |
| `agent_judge_relation` label set `{EQUIVALENT,PARENT,CHILD,RELATED,NONE}` (§3 line 156) | `agent_ops.py:57,59,89–92,428–434` | `RELATION_LABELS=("EQUIVALENT","PARENT","CHILD","RELATED","NONE")`; `RelationLabel=Literal[...]`; `RelationJudge.relation` | Code uses exactly the reconstruction's 5-label set → match |
| Judge prompt gives ancestor path for same-name disambiguation (§11 line 354) | `agent_ops.py:402,419–426` | `existing_path=_ancestor_path(G, existing)`; prompt includes `existing ancestor path: {existing_path}` plus `cand.name`+`cand.gloss` | Code injects the existing node's ancestor path (the candidate is not yet in the graph so has no ancestors; its name+gloss is its identity), satisfying the disambiguation requirement → match |
| `agent_is_atomic` returns bool to stop the branch (§3 line 129 【原文】) | `agent_ops.py:341–346` | `AtomicityJudge.is_atomic: bool`; returns `bool(result.is_atomic)` | Code returns a bool meaning "stop expansion", matching 【原文】 "sufficiently atomic" → match |
| `agent_propose_finer_concepts` returns finer children with gloss (§3 line 134 【原文】) | `agent_ops.py:379–385` | `CandidateList(candidates:list[Candidate])`; `Candidate{name, gloss}` | Code returns strictly-finer candidates each with a gloss used for dedup recall+embedding → match |
| `agent_compose_cross_query` for joint node sets (§5 line 209 【借鉴】) | `agent_ops.py:466–472` | `CrossQuery.query: str`; composes one joint-coverage query | Code returns a single query whose material covers all nodes jointly → match |
| Ancestor-path join separator `" > "` (§5 line 203 【原文】) | `agent_ops.py:53` | `ANCESTOR_JOIN = " > "` | Code uses the reconstruction's formatting constant → match |
| Refusal propagates as descriptive error (Alg-2 boundary) | `agent_ops.py` (all operators call `ops.llm.chat(response_format=...)`) | underlying `OpenAILLMClient._structured_chat` raises `StructuredOutputRefusal` on refusal | Refusals surface as errors via the shared client; operators never swallow → match |
| Empty evidence → empty list / False (Alg-2 boundary) | `agent_ops.py:262–264,294–297,366–368,490–494` | system prompts instruct "return an empty list/string if evidence is empty"; structured models default to empty | Operators return empty results for empty evidence, never crash → match |
| Pseudocode integrity — 12 operators, uniform `(..., ops)` convention | `agent_ops.py:206–664` | every operator takes `ops: Ops` as last positional arg | All 12 operators present with the uniform Ops convention → match |
| Train-vs-eval divergence | N/A | no trainable model | Not applicable → match (n/a) |
| Runtime execution flow — each operator: assemble prompt → `ops.llm.chat(response_format=<model>)` → typed result | `agent_ops.py` (all) | every operator follows prompt→structured-chat→isinstance-check→return | Matches the Alg-2 contract → match |
| Method-hyperparameter resolution — `WEB_SEARCH_TOPK=10`, `ANCESTOR_JOIN=" > "`, `RELATION_LABELS` | `agent_ops.py:49,53,57` | `WEB_SEARCH_TOPK=10`; `ANCESTOR_JOIN=" > "`; `RELATION_LABELS=(...)` | Every reconstruction-named constant resolves to an explicit value → match |

**Status**: OK

---

#### Paper anchor — Algorithm 3 — `ConceptNode` + persistent hierarchical `ConceptGraph(DAG)`

##### Paper evidence

Reconstruction §1 lines 34–59. `ConceptNode` 【原文】 fields: `name`, `domain` (Fig.9), `parents` (DAG multi-parent), `children`, `keywords` (【原文】), `is_atomic` (【原文】 "sufficiently atomic"). 【推断】 fields: `depth` (0=seed), `embedding`, `status∈{UNEXPLORED,EXPLORING,EXPANDED,ATOMIC}` (§1 lines 44,49,51). `ConceptGraph(DAG)`: `nodes: dict[id,ConceptNode]`; `edges: set[(coarse_id,fine_id)]` directed coarse→fine 【原文】 (§1 line 56); `ancestors(node_id)` — full chain to seed(s) 【原文】 "contextual info from ancestors"; `related(node_id,k)` — semantic near-neighbors/siblings for joint sampling 【原文】 "related combinations" (§1 line 58). 【原文】 constraints (§3 lines 101–106): coarse seed start; one agent per node + multiple web searches; dedup/reuse before adding; edges ALWAYS coarse→fine regardless of discovery order; new nodes re-queued; atomicity stop. §11 line 353 【推断】: graph is append-only, resumable ("图只增不减、可断点续跑"). Boundary: cycle→reject (DAG invariant); seed `ancestors`→`[]`; `related` returns fewer than k when exhausted.

##### Plan navigation aid

`plan.md §2 / Alg-3, lines 146–182` — data structures + methods incl. 【推断】 `related_edges`/`snapshot`/`save`/`load`.

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/graph/concept_graph.py:61–92` | `ConceptNode` dataclass |
| `src/graph/concept_graph.py:119–148` | `_ancestors` (multi-parent BFS, coarsest-first) |
| `src/graph/concept_graph.py:151–227` | `_nn_over_nodes`, `_collect_related` (3-source union) |
| `src/graph/concept_graph.py:235–265` | `GraphView` (snapshot) |
| `src/graph/concept_graph.py:273–431` | `ConceptGraph` mutation + reads + `snapshot` |
| `src/graph/concept_graph.py:333–384` | `add_edge` (cycle guard) + `try_add_edge` |
| `src/graph/concept_graph.py:435–554` | `save` / `load` (append-only JSONL) |
| Call sites: `phase_a_build.py`, `phase_a_dedup.py`, `phase_b_sample.py`, `phase_c_query.py`, `pipeline.py` | `ancestors`/`related`/`snapshot`/`save`/`load` consumers |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| `ConceptNode` fields per §1 lines 40–51 | `concept_graph.py:82–92` | `name,domain,depth,id,parents,children,summary,keywords,embedding,is_atomic,status` | Code defines every 【原文】 field (name/domain/parents/children/keywords/is_atomic) and every 【推断】 field (depth/embedding/status) → match |
| `edges: set[(coarse_id,fine_id)]` directed coarse→fine 【原文】 (§1 line 56) | `concept_graph.py:293,360` | `self.edges: set[tuple[str,str]] = set()`; `self.edges.add((coarse_id,fine_id))` | Code stores directed `(coarse,fine)` pairs in the edge set → match |
| `add_edge` direction ALWAYS coarse→fine regardless of discovery order 【原文】 (§3 line 146) | `concept_graph.py:333–367` | `add_edge(coarse_id, fine_id)` asserts `coarse != fine`, both exist, no cycle; updates children/parents | Code enforces coarse→fine by signature position + DAG cycle guard (see next row) → match |
| Cycle-creating edge raises (DAG invariant) | `concept_graph.py:353–359` | `ancestor_ids={a.id for a in _ancestors(self.nodes, coarse_id)}; if fine_id in ancestor_ids: raise ValueError(...)` | Code rejects `coarse→fine` when `fine` is already an ancestor of `coarse` — the exact condition under which the edge would cycle → match |
| `ancestors(node_id)` full multi-parent chain, coarsest-first (§1 line 57) | `concept_graph.py:119–148` | BFS over `parents` across all paths, dedup, ordered by ascending `depth` | Code returns the full ancestor chain (multi-parent aware), seed→`[]` → match |
| `related(node_id,k)` = related-edges ∪ siblings ∪ cosine near-neighbors (§1 line 58; §4 line 184) | `concept_graph.py:174–227` | `_collect_related`: (a) `related_edges` partners, (b) siblings sharing ≥1 parent, (c) `_nn_over_nodes` cosine; excludes self/parents/children; truncated to `k` | Code implements the 3-source union with the stated precedence and exclusion, returning fewer-than-k when exhausted → match |
| `related_edges` kept OUT of the DAG (coarse→fine invariant untouched) 【推断】 | `concept_graph.py:294` | separate `self.related_edges: set[frozenset]`; never traversed by `_ancestors` | The non-hierarchical side-set is distinct from `edges` and never used by `ancestors`, so the DAG invariant is preserved → match |
| `nn_by_embedding` returns NODES (not indices) | `concept_graph.py:151–171,412–415` | `_nn_over_nodes` builds matrix, calls `nn_by_embedding`, maps indices→ConceptNode | Callers receive `ConceptNode` objects → match |
| `snapshot()` consistent read view, not deep copy 【推断】 (Alg-14 decoupling) | `concept_graph.py:417–431` | `GraphView` captures live refs under lock + version | Shallow ref view is sound because Phase A is append-only → match |
| `save`/`load` append-only, resumable 【推断】 (§11 line 353) | `concept_graph.py:435–554` | `nodes.jsonl`/`edges.jsonl`/`related.jsonl`/`frontier.json`; load replays last-write-wins + rebuilds parents/children from edges | Checkpoint is append-only and resumable; edges are the single source of truth for hierarchy → match |
| Boundary — missing embedding excluded from recall matrix | `concept_graph.py:166` | `embedded=[(nid,n) for nid,n in nodes.items() if n.embedding]` | Unembedded nodes are skipped (not crashed on); Alg-4 embeds every node at creation → match |
| Boundary — `add_node` validates status enum | `concept_graph.py:324–328` | `if node.status not in _ALL_STATUS: raise ValueError(...)` | Code validates the 【推断】 status enum → match |
| Pseudocode integrity — DAG invariants + 5 【原文】 expansion constraints supported | all sites above | data structure realizes every constraint used by Alg-4/5 | Every 【原文】 DAG property (multi-parent, coarse→fine, acyclic) is enforced → match |
| Train-vs-eval divergence | N/A | no trainable model | Not applicable → match (n/a) |
| Runtime flow — graph is persistent self-evolving artifact; `ancestors`/`related`/`nn_by_embedding` serve Alg-5/6/7; append-only enables snapshot sampling | `concept_graph.py` | all methods present and lock-guarded | Matches reconstruction §0 line 14 / §11 line 353 → match |
| Method-hyperparameter resolution — seed `depth=0`, status enum, edge direction | `concept_graph.py:49–53,84` | `UNEXPLORED/EXPLORING/EXPANDED/ATOMIC` constants; `depth:int=0` | Hyperparameters resolve to explicit values → match |

**Status**: OK

---

#### Paper anchor — Algorithm 4 — Phase A `build_concept_graph` + `expand_node`

##### Paper evidence

Reconstruction §3 lines 99–148. 【原文】 5 expansion constraints (lines 101–106): (1) start from predefined coarse-grained seeds (depth 0); (2) one agent instance per node, multiple web searches; (3) BEFORE adding a node, explore the graph and reuse equivalent/related concepts to minimize duplication; (4) edges ALWAYS coarse→fine regardless of discovery order; (5) new nodes enqueued for further exploration; agent stops the branch when sufficiently atomic. Pseudocode lines 121–148: `status=EXPLORING`; `evidence=agent_web_search(name, ancestors_context())`; `summary=agent_summarize(evidence)`; `keywords=agent_extract_keywords(evidence)`; atomicity check → `status=ATOMIC`; else `candidate_children=agent_propose_finer_concepts(...)`; per candidate `find_existing_node` → reuse (`add_edge(coarse=node.id, fine=match.id)`, NOT re-enqueued) or create (`add_node`; `add_edge(coarse=node.id, fine=child.id)`; `frontier.push(child)`). §11 line 353 【推断】 append-only/resumable. The plan's dedup-branch departure (AttachUnder/AttachOver/Verdicts sentinels) is 【推断】 territory — must still honor 【原文】 reuse-first + coarse→fine.

##### Plan navigation aid

`plan.md §2 / Alg-4, lines 186–259` — incl. 【推断】 budget, candidate-vector reuse, AttachOver arm, per-node checkpoint.

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/pipeline/phase_a_build.py:122–157` | `load_or_init` (cold start seeds depth 0, embed-at-creation) |
| `src/pipeline/phase_a_build.py:183–273` | `expand_node` |
| `src/pipeline/phase_a_build.py:281–336` | `build_concept_graph` (FIFO frontier, budget guard, checkpoint) |
| `src/pipeline/phase_a_build.py:86–114` | `_exhausted` budget guard |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| Constraint ① coarse seed start, depth 0 【原文】 | `phase_a_build.py:151–156` | `ConceptNode(name=name, domain=name, depth=0, status=UNEXPLORED)`; embed; `add_node`; `push_frontier` | Seeds are created at depth 0, embedded, enqueued → match |
| Constraint ② one agent per node + multiple web searches 【原文】 | `phase_a_build.py:217` | `evidence = agent_web_search(node.name, ancestors_ctx, ops)` (which does multiple searches, Alg-2) | One `expand_node` per node issues multiple web searches via `agent_web_search` → match |
| Constraint ③ dedup/reuse BEFORE adding, minimize duplication 【原文】 | `phase_a_build.py:233–239` | `match = find_existing_node(G, cand, cand_vec, ops)`; `if isinstance(match, ConceptNode): G.add_edge(coarse_id=node.id, fine_id=match.id); continue` | EQUIVALENT → reuse existing node (edge only, no new node, not re-enqueued), honoring reuse-first → match |
| Constraint ④ edges ALWAYS coarse→fine 【原文】 | `phase_a_build.py:238,252,257,261` | all `add_edge`/`try_add_edge` calls pass coarse first (`node.id`/`match.parent.id`/`child.id`) | Every candidate edge is coarse→fine by position → match |
| Constraint ⑤ new nodes re-queued; atomicity stops branch 【原文】 | `phase_a_build.py:223–226,271` | atomicity → `status=ATOMIC`; new child → `frontier.push(child.id)` | Atomic branch stops; new children enqueued → match |
| expand_node order: status→search→summarize→keywords→embed→atomicity→propose→dedup loop (§3 lines 121–148) | `phase_a_build.py:213–273` | EXPLORING; web_search; summarize; keywords; refresh embedding; is_atomic; propose; per-candidate embed+dedup+attach | Operation order matches the reconstruction pseudocode → match |
| Reuse path does NOT re-enqueue (§3 line 141 comment) | `phase_a_build.py:239` | `continue` after reuse edge (no `frontier.push`) | Reused match is not re-enqueued → match |
| Embed-at-creation: candidate embedded ONCE, vector reused for recall + new node 【推断】 | `phase_a_build.py:232,247` | `cand_vec = ops.embed(cand.name+" "+cand.gloss)`; `ConceptNode(..., embedding=cand_vec)` | Single embed reused for both recall and the new node → match |
| Per-node incremental checkpoint 【推断】 (§11 line 353) | `phase_a_build.py:334–335` | `if store: G.save(store)` after each `expand_node` | Checkpoint is incremental per expansion → match |
| Budget guard — `budget=None` recovers unbounded self-evolving loop 【推断】 | `phase_a_build.py:100–114,322` | `_exhausted` returns False when `budget is None`; loop bound `not _exhausted(...)` | `budget=None` is unbounded (matches §3 line 116); finite budget stops on any dimension → match |
| AttachOver edge guarded by `try_add_edge` (only edge that can cycle) 【推断】 | `phase_a_build.py:261` | `try_add_edge(G, coarse=child.id, fine=match.child.id)` | The candidate→existing-finer edge is the only cycle-capable edge and is guarded → match |
| Boundary — `expand_node` on ATOMIC node is a no-op | `phase_a_build.py:210–211` | `if node.status == ATOMIC or node.is_atomic: return` | Atomic nodes are skipped → match |
| Boundary — duplicate seed name: first wins | `phase_a_build.py:147–149` | `if not name or name in seen_names: continue` | Duplicate seed names skipped → match |
| Pseudocode integrity — 5 constraints each mapped to a code line | all rows above | each 【原文】 constraint has a corresponding code expression | Faithful to reconstruction §3 lines 109–148 → match |
| Train-vs-eval divergence | N/A | no trainable model | Not applicable → match (n/a) |
| Runtime flow — seeds enqueued → per-node expand (search/summarize/keyword/embed/atomicity/propose/dedup/attach) → checkpoint → loop | `phase_a_build.py:317–336` | `load_or_init`; while loop pops+expands+saves | Matches §3 lines 111–119 → match |
| Method-hyperparameter resolution — seed_concepts (Fig.9 set), budget dimensions | `phase_a_build.py:122–157,86–114`; `config.py:46–54,64–77` | `DEFAULT_SEED_CONCEPTS=(CS/AI,Coding,Math,Physics,Chemistry,Biomedicine,Humanities)`; `Budget{max_nodes,max_depth,max_expansions,wall_clock_s}` all default None | Seeds match §3 line 112; budget defaults recover unbounded behaviour → match |

**Status**: OK

---

#### Paper anchor — Algorithm 5 — Phase A dedup `find_existing_node`

##### Paper evidence

Reconstruction §3 lines 150–166 ("本节最能体现 Kimi 与 WebSailor 的分野"). Two layers: (1) vector recall Top-`k=10` by cosine (§3 line 153 `nn_by_embedding(embed(cand.name+cand.gloss), k=10)`); (2) agent semantic judge per recall (§3 line 156 `agent_judge_relation → {EQUIVALENT,PARENT,CHILD,RELATED,NONE}`). Reuse logic (§3 lines 154–159): `EQUIVALENT → return c` (reuse); `PARENT → return None_but_attach(c)` (attach under coarser existing). 【原文】 constraint ③ = reuse-first, minimize duplication (§3 lines 162–166). §11 line 354 【推断】 recall_k≈10 + ancestor-path disambiguation. Boundary: empty graph → no cands → None; refusal propagates as error.

##### Plan navigation aid

`plan.md §2 / Alg-5, lines 263–306` — sentinels AttachUnder/AttachOver/Verdicts; precedence EQUIVALENT>PARENT>CHILD>RELATED.

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/pipeline/phase_a_dedup.py:55–88` | `AttachUnder`/`AttachOver`/`Verdicts` sentinels |
| `src/pipeline/phase_a_dedup.py:97` | `RECALL_K = 10` |
| `src/pipeline/phase_a_dedup.py:100–154` | `find_existing_node` |
| Call site: `phase_a_build.py:233` | invoked per candidate in Alg-4 |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| Vector recall Top-k=10 (§3 line 153 【推断】) | `phase_a_dedup.py:97,128` | `RECALL_K=10`; `cands = G.nn_by_embedding(cand_vec, k=RECALL_K)` | Code recalls Top-10 existing nodes by cosine → match |
| Candidate vector computed ONCE by caller, passed in 【推断】 | `phase_a_dedup.py:100–104` | `find_existing_node(G, cand, cand_vec, ops)` takes `cand_vec` | Vector is passed in (not re-embedded) → match |
| `EQUIVALENT → return c` reuse (§3 line 157 【原文】) | `phase_a_dedup.py:135–137` | `if rel == "EQUIVALENT": return c` | EQUIVALENT reuses the existing node → match |
| `PARENT → attach under coarser existing` (§3 line 158) | `phase_a_dedup.py:138–140` | `if rel == "PARENT": return AttachUnder(parent=c, related_ids=related_ids)` | PARENT returns an AttachUnder sentinel (create candidate + add c as parent) → match |
| Precedence EQUIVALENT>PARENT short-circuit on first hit | `phase_a_dedup.py:135–140` | EQUIVALENT/PARENT `return` immediately | Both short-circuit on first hit (recall is descending-cosine) → match |
| CHILD does NOT short-circuit (later recall may be EQUIVALENT) 【推断】 | `phase_a_dedup.py:141–144` | `if rel == "CHILD" and attach_over is None: attach_over = c` (no return) | CHILD is remembered but scanning continues for an EQUIVALENT/PARENT → match |
| RELATED collected as side-links 【推断】 | `phase_a_dedup.py:145–147` | `if rel == "RELATED": related_ids.append(c.id)` | RELATED verdicts are carried back to Alg-4 as `related_edges` → match |
| Boundary — empty/all-unembedded graph → None | `phase_a_dedup.py:128,150–154` | `cands=[]`; loop skipped; `attach_over is None`; returns `None` | Empty graph returns None (plain new node) → match |
| Boundary — judge refusal propagates as error, never silently NONE | `phase_a_dedup.py:134` | `agent_judge_relation(...)` raises `StructuredOutputRefusal` on refusal | Refusal surfaces as an error via Alg-2 → match |
| Reuse-first, minimize duplication 【原文】 (§3 lines 162–166) | `phase_a_dedup.py:135–154` | EQUIVALENT reuse always wins; only genuinely-new candidates create nodes | Kimi's reuse-first behavior is honored (structural opposite of WebSailor density-max) → match |
| Pseudocode integrity — two-layer dedup faithful to §3 lines 151–159 | all rows above | vector recall + agent judge with the stated precedence | Matches the reconstruction → match |
| Train-vs-eval divergence | N/A | no trainable model | Not applicable → match (n/a) |
| Runtime flow — recall→judge→return node-or-sentinel | `phase_a_dedup.py:127–154` | recall loop, judge per cand, return on EQUIVALENT/PARENT, else sentinel/None | Matches §3 lines 151–159 → match |
| Method-hyperparameter resolution — `recall_k=10`, 5-label set | `phase_a_dedup.py:97`; `agent_ops.py:57` | `RECALL_K=10`; `RELATION_LABELS` 5-label set | Hyperparameters resolve explicitly → match |

**Status**: OK

---

#### Paper anchor — Algorithm 6 — Phase B `sample_nodes`

##### Paper evidence

Reconstruction §4 lines 170–191. 【原文】 "system samples nodes at different granularities, individually or in related combinations" (lines 172–173); Fig.9 "sample related keys jointly" (e.g. `RoPE`+`GPU kernel`). Pseudocode lines 175–188: `domain=sample(target_dist.domains)`; `granularity=sample(target_dist.granularity_by_depth)`; `anchor=weighted_pick(G.nodes, filter=(domain,granularity))`; `if bernoulli(p_joint): related=G.related(anchor.id, k=random(1,3)); node_set=[anchor]+related; else node_set=[anchor]`. 【推断】 `target_dist` (§4 line 176 names domains×granularity×task_types joint, but only 2 marginals consumed here), `p_joint` advisory range 0.3–0.5 (§11 line 356), `related_k∈[1,3]`. Motivation (line 191): fine-grained sampling surfaces specialized/underrepresented knowledge.

##### Plan navigation aid

`plan.md §2 / Alg-6, lines 310–343` — `p_joint=0.4` default, `related_k∈[1,3]`, filter-miss fallback.

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/pipeline/phase_b_sample.py:35–46` | `_weighted_draw` |
| `src/pipeline/phase_b_sample.py:49–74` | `_maybe_joint` (Bernoulli + related) |
| `src/pipeline/phase_b_sample.py:77–146` | `sample_nodes` |
| Call site: `pipeline.py:157–163` | Alg-14 invokes with snapshot + rng |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| Sample domain from `target_dist.domains` (§4 line 177 【原文】) | `phase_b_sample.py:123` | `domain = _weighted_draw(domains, rng) if has_domain else None` | Code weighted-draws a domain label → match |
| Sample granularity from `target_dist.granularity_by_depth` (§4 line 178 【原文】) | `phase_b_sample.py:124` | `granularity = _weighted_draw(gran, rng) if has_gran else None` | Code weighted-draws a depth key → match |
| Pick anchor among matching nodes (§4 line 180) | `phase_b_sample.py:126–140` | `matches=[n for n in nodes if _matches(n)]; anchor=rng.choice(matches)` | Code filters by (domain,granularity) then picks; among matches no per-node weight is stated anywhere so uniform pick is the faithful reading → match |
| Bernoulli `p_joint` joint sampling 【原文】 (§4 line 183) | `phase_b_sample.py:61` | `if p_joint <= 0.0 or rng.random() >= p_joint: return [anchor]` | Code draws Bernoulli(`p_joint`) to decide joint vs single → match |
| `related_k = random(1,3)` (§4 line 184 【推断】) | `phase_b_sample.py:63` | `k = rng.randint(1, 3)` | `randint(1,3)` inclusive = the reconstruction's `[1,3]` → match |
| Related via `G.related(anchor.id, k)` 【原文】 (§4 line 184) | `phase_b_sample.py:64` | `related = G.related(anchor.id, k)` | Code calls Alg-3 `related` → match |
| `node_set = [anchor] + related` for joint; else `[anchor]` (§4 lines 185–187) | `phase_b_sample.py:65–74` | builds `[anchor]+related` deduped by id; `[anchor]` when no related / Bernoulli fail | Joint set formed, single anchor otherwise → match |
| `p_joint` default in 0.3–0.5 (§11 line 356 【推断】) | `config.py:58`; `phase_b_sample.py:82` | `DEFAULT_P_JOINT=0.4`; `p_joint:float=DEFAULT_P_JOINT` | Default 0.4 is inside the advisory 0.3–0.5 range → match |
| Boundary — filter miss → relax granularity → fallback unfiltered; NEVER raises | `phase_b_sample.py:118–146` | retry loop with `depth_tol += 1`, then `anchor=rng.choice(nodes)` fallback | Code never raises on a filter miss → match |
| Boundary — empty graph → `[]` | `phase_b_sample.py:107–108` | `if not nodes: return []` | Empty graph returns `[]` → match |
| Boundary — `G.related` fewer than k → return what is available | `phase_b_sample.py:65–66` | `if not related: return [anchor]` (and Alg-3 truncates to available) | Fewer-than-k handled gracefully → match |
| Pseudocode integrity — single-vs-related + granularity faithful to §4 lines 175–188 | all rows above | domain+granularity draw, Bernoulli joint, related-k | Matches the reconstruction → match |
| Train-vs-eval divergence | N/A | no trainable model | Not applicable → match (n/a) |
| Runtime flow — draw domain+granularity → pick anchor → maybe joint → node_set | `phase_b_sample.py:122–146` | the stated sequence | Matches §4 lines 177–187 → match |
| Method-hyperparameter resolution — `p_joint=0.4`, `related_k∈[1,3]`, `max_resample` | `config.py:58,126`; `phase_b_sample.py:63,83` | `DEFAULT_P_JOINT=0.4`; `randint(1,3)`; `max_resample=None` default | All explicit → match |

**Status**: OK

---

#### Paper anchor — Algorithm 7 — Phase C `formulate_queries`

##### Paper evidence

Reconstruction §5 lines 195–211. 【原文】 "Keywords derived from the sampled nodes are combined with contextual information from their ancestors to formulate web queries" (line 197). Ancestor context is disambiguation key ("Transformer" under CS/AI vs under electrical engineering). Pseudocode lines 200–210: per node `anc_ctx = " > ".join(a.name for a in G.ancestors(n.id))`; `base_kw = n.keywords or [n.name]`; per keyword `queries.append(f"{kw} ({anc_ctx})")`; if `len(node_set)>1`: `queries.append(agent_compose_cross_query(node_set, G))`. Named constant: `" > "` join (line 203). Boundary: seed (no ancestors) → empty context; empty keywords → `[n.name]`.

##### Plan navigation aid

`plan.md §2 / Alg-7, lines 347–377` — ancestor join `" > "`, cross-query for joint sets.

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/pipeline/phase_c_query.py:30–55` | `formulate_queries` |
| Consumes: `agent_ops.ANCESTOR_JOIN`, `agent_compose_cross_query` | constants/operator |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| `anc_ctx = " > ".join(a.name for a in G.ancestors(n.id))` (§5 line 203 【原文】) | `phase_c_query.py:45` | `anc_ctx = ANCESTOR_JOIN.join(a.name for a in G.ancestors(n.id))` (`ANCESTOR_JOIN=" > "`) | Code joins ancestor names with `" > "` → match |
| `base_kw = n.keywords or [n.name]` (§5 line 204) | `phase_c_query.py:46` | `base_kw = n.keywords or [n.name]` | Keywords with name fallback → match |
| One query per keyword suffixed with ancestor context (§5 line 207 【原文】) | `phase_c_query.py:47–52` | `for kw in base_kw: queries.append(f"{kw} ({anc_ctx})")` (or just `kw` when no ancestors) | Code emits `"{kw} ({anc_ctx})"` per keyword → match |
| Cross-query appended for joint sets `len(node_set)>1` (§5 line 209 【借鉴】) | `phase_c_query.py:53–54` | `if len(node_set) > 1: queries.append(agent_compose_cross_query(node_set, G, ops))` | Code appends one cross-concept query for multi-node sets → match |
| Boundary — seed node (no ancestors) → query is just the keyword | `phase_c_query.py:48–52` | `if anc_ctx: ... else: queries.append(kw)` | Seed yields keyword-only query → match |
| Boundary — empty keywords → fall back to `[n.name]` | `phase_c_query.py:46` | `n.keywords or [n.name]` | Empty keywords fall back to name → match |
| Pseudocode integrity — faithful to §5 lines 200–210 | all rows above | ancestor-join + per-keyword query + cross-query | Matches the reconstruction → match |
| Train-vs-eval divergence | N/A | no trainable model | Not applicable → match (n/a) |
| Runtime flow — per-node ancestor path → per-keyword query → cross-query for joints | `phase_c_query.py:43–54` | the stated sequence | Matches §5 lines 200–210 → match |
| Method-hyperparameter resolution — `" > "` separator | `agent_ops.py:53`; `phase_c_query.py:45` | `ANCESTOR_JOIN=" > "` | Explicit → match |

**Status**: OK

---

#### Paper anchor — Algorithm 8 — Phase D `retrieve_materials`

##### Paper evidence

Reconstruction §6 lines 215–229. 【原文】 "retrieved real-world materials"; Fig.9 types academic/blog/code_repo. 【借鉴】 WebSailor search+visit (Jina full text) + goal-directed summarize. Pseudocode lines 220–228: `hits=web_search(queries, topk=10)`; `for h in dedup_by_url(hits): full=fetch_full_content(h.url); doc=summarize_to_goal(full, goal=h.query); doc.type=classify(h.url); materials.append(doc)`. Named: `topk=10` (line 221 【借鉴】). Boundary: non-2xx fetch skip; empty markdown → empty summary; all fail → `[]`.

##### Plan navigation aid

`plan.md §2 / Alg-8, lines 381–426` — search top-10, URL-dedup, Jina fetch, summarize+classify, image scan.

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/pipeline/phase_d_retrieve.py:50–69` | `scan_image_urls` 【推断】 |
| `src/pipeline/phase_d_retrieve.py:72–84` | `dedup_by_url` |
| `src/pipeline/phase_d_retrieve.py:92–123` | `retrieve_materials` |
| Call site: `pipeline.py:176` | Alg-14 invokes |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| `web_search(queries, topk=10)` (§6 line 221 【借鉴】) | `phase_d_retrieve.py:34,101` | `WEB_SEARCH_TOPK=10`; `hits=ops.searcher.search(queries, topk=WEB_SEARCH_TOPK)` | Code searches at `topk=10` → match |
| `dedup_by_url(hits)` (§6 line 223) | `phase_d_retrieve.py:72–84,103` | first-occurrence URL dedup, then `for h in dedup_by_url(hits)` | Code URL-deduplicates before fetch → match |
| `fetch_full_content(h.url)` per hit (§6 line 223 【借鉴】) | `phase_d_retrieve.py:105` | `full = ops.fetcher.fetch(h.url)` | Code fetches full content per deduped hit → match |
| `summarize_to_goal(full, goal=h.query)` (§6 line 224 【借鉴】) | `phase_d_retrieve.py:113` | `doc = ops.summarizer.summarize_to_goal(full, goal=h.query)` | Goal-directed summary scoped to originating query → match |
| `doc.type = classify(h.url)` → academic/blog/code_repo (§6 line 227 【原文】 Fig.9) | `phase_d_retrieve.py:119` | `doc.type = ops.summarizer.classify(h.url, full.markdown)` | Code classifies into the three Fig.9 types → match |
| Boundary — non-2xx / failed fetch skips that hit, continues | `phase_d_retrieve.py:104–111` | `try: full=...fetch(...) except Exception: continue`; `if full.status and not 2xx: continue` | Failed/non-2xx fetches are skipped (logged), not fatal → match |
| Boundary — all hits fail → `[]` | `phase_d_retrieve.py:102–123` | materials list stays empty if every fetch fails | Returns `[]` when all fetches fail → match |
| Image-URL scan populates `Material.image_urls` 【推断】 (§7.3 line 289 requires image field) | `phase_d_retrieve.py:121` | `doc.image_urls = scan_image_urls(full.markdown)` | Phase D scans markdown into the image field read by Alg-9/12 → match |
| Pseudocode integrity — faithful to §6 lines 220–228 | all rows above | search→dedup→fetch→summarize→classify→scan | Matches the reconstruction → match |
| Train-vs-eval divergence | N/A | no trainable model | Not applicable → match (n/a) |
| Runtime flow — multi-query search→URL-dedup→fetch→summarize→classify→image-scan | `phase_d_retrieve.py:98–122` | the stated sequence | Matches §6 lines 220–228 → match |
| Method-hyperparameter resolution — `topk=10`, material types | `phase_d_retrieve.py:34`; `summarizer.py:24` | `WEB_SEARCH_TOPK=10`; `MATERIAL_TYPES=("academic","blog","code_repo")` | Explicit → match |

**Status**: OK

---

#### Paper anchor — Algorithm 9 — Phase E `choose_task_type` + `synthesize_task` dispatch

##### Paper evidence

Reconstruction §7 lines 233–251. 【原文】 "a synthesis agent produces training tasks of various task types"; Fig.9 "choose one task type per instance: Coding/Knowledge/Vision/…". Pseudocode lines 238–250: `choose_task_type` returns a type constrained by target distribution + material feasibility (code_repo→Coding; text→Knowledge; images→Vision); `synthesize_task` dispatches to the matching synthesizer. 【推断】 feasibility routing.

##### Plan navigation aid

`plan.md §2 / Alg-9, lines 430–468` — feasibility authoritative here; RejectedTask defensive second line.

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/pipeline/phase_e_dispatch.py:42–63` | `feasible_types` |
| `src/pipeline/phase_e_dispatch.py:66–90` | `choose_task_type` |
| `src/pipeline/phase_e_dispatch.py:93–114` | `synthesize_task` |
| Call site: `pipeline.py:177–182` | Alg-14 invokes both |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| "choose ONE task type per instance" 【原文】 (§7 line 235) | `phase_e_dispatch.py:78–90` | draws one type via `rng.choices(...,k=1)[0]` or `rng.choice(sorted(feas))` | Code returns exactly one task type per call → match |
| Feasibility constrains the choice 【推断】 (§7 line 239) | `phase_e_dispatch.py:78,80–84` | `feas=feasible_types(materials)`; restrict candidates to `t in feas` | Choice is feasibility-constrained → match |
| code_repo→Coding; academic/blog→Knowledge; images→Vision (§7 line 239) | `phase_e_dispatch.py:54–61` | `"code_repo" in types → Coding`; `types & {"academic","blog"} → Knowledge`; `image_urls → Vision`; always add Knowledge | Mapping matches the reconstruction's feasibility signals → match |
| `synthesize_task` dispatches to matching synthesizer (§7 lines 243–250) | `phase_e_dispatch.py:106–111` | `if Knowledge → synth_knowledge_qa`; `if Coding → synth_coding_task`; `if Vision → synth_vision_task` | Dispatch routes to Alg-10/11/12 → match |
| Unsupported type raises | `phase_e_dispatch.py:112–113` | `raise UnsupportedTaskType(...)` | Unknown type raises → match |
| Boundary — `feasible_types` always ≥ {Knowledge} | `phase_e_dispatch.py:62` | `out.add("Knowledge")` unconditional | Always at least Knowledge-feasible → match |
| Boundary — RejectedTask passes through unchanged | `phase_e_dispatch.py:106–111` | synthesizer returns RejectedTask; dispatch does not catch | RejectedTask flows to Phase F → match |
| Pseudocode integrity — faithful to §7 lines 238–251 | all rows above | feasibility + weighted choice + dispatch | Matches the reconstruction → match |
| Train-vs-eval divergence | N/A | no trainable model | Not applicable → match (n/a) |
| Runtime flow — feasibility→choice→dispatch | `phase_e_dispatch.py:78–114` | the stated sequence | Matches §7 lines 238–250 → match |
| Method-hyperparameter resolution — task_types, feasibility mapping | `phase_e_dispatch.py:42–63` | deterministic mapping; `target_dist.task_types` weights | Explicit → match |

**Status**: OK

---

#### Paper anchor — Algorithm 10 — `synth_knowledge_qa` + `build_local_fact_graph` + `obfuscate`

##### Paper evidence

Reconstruction §7.1 lines 253–269 【借鉴 WebSailor SailorFog-QA Appendix A.2】. Pseudocode lines 258–266: (1) `facts=agent_extract_facts(node_set, materials)`; `subgraph=build_local_fact_graph(facts)` (entities=union of s/o; edges=facts, line 261); (2) `q,a=agent_write_qa(subgraph)`; (3) `q=obfuscate(q)` per WebSailor table (line 265): date→fuzzy period ("2010年代初"); proper name→initial/side-description ("姓氏首字母F的人创办的机构"); quantity→qualitative ("市占率不足1%"); (4) `return QATask(question=q, answer=a, evidence=materials)`. §7.1 line 269: persistent concept graph replaces WebSailor's per-question temporary graph, but the extract→QA→obfuscate back-half is reused verbatim.

##### Plan navigation aid

`plan.md §2 / Alg-10, lines 472–514` — obfuscation policy table; RejectedTask on no facts.

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/pipeline/phase_e_knowledge.py:40–61` | `ObfuscatedQuestion` model + `_OBFUSCATION_POLICY` |
| `src/pipeline/phase_e_knowledge.py:69–83` | `build_local_fact_graph` |
| `src/pipeline/phase_e_knowledge.py:91–114` | `obfuscate` |
| `src/pipeline/phase_e_knowledge.py:122–155` | `synth_knowledge_qa` |
| Call site: `phase_e_dispatch.py:107` | Alg-9 dispatch |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| `facts=agent_extract_facts(node_set, materials)` (§7.1 line 260 【借鉴】) | `phase_e_knowledge.py:146` | `facts = agent_extract_facts(node_set, materials, ops)` | Fact triples extracted from material → match |
| `build_local_fact_graph`: entities=union of s/o, edges=facts (§7.1 line 261) | `phase_e_knowledge.py:69–83` | entities collected from `f.s, f.o`; `FactGraph(entities, facts)` | Deterministic builder matches the stated structure → match |
| `q,a = agent_write_qa(subgraph)` (§7.1 line 263 【借鉴】) | `phase_e_knowledge.py:153` | `question, answer = agent_write_qa(subgraph, ops)` | Multi-hop QA authored from fact graph → match |
| Obfuscation policy: date→fuzzy (§7.1 line 265) | `phase_e_knowledge.py:52–53` | `"DATES -> fuzzy time period (e.g. 'early 2010s', ...)"` | Date mapping matches → match |
| Obfuscation policy: name→initial/side-description (§7.1 line 265) | `phase_e_knowledge.py:54–56` | `"PROPER NAMES -> initial or side-description (e.g. 'an institution founded by someone whose surname starts with F', ...)"` | Name mapping matches → match |
| Obfuscation policy: quantity→qualitative (§7.1 line 265) | `phase_e_knowledge.py:57–58` | `"QUANTITIES -> qualitative phrasing (e.g. 'market share under 1%', ...)"` | Quantity mapping matches → match |
| `obfuscate` preserves answerability (§7.1 line 265 — raise uncertainty, not make unanswerable) | `phase_e_knowledge.py:49–51,101–104` | policy states "preserve answerability"; system prompt requires obfuscated question "remain answerable by the SAME answer" | Obfuscation is answerability-preserving; Phase F re-checks → match |
| `return QATask(question=q, answer=a, evidence=materials)` (§7.1 line 266) | `phase_e_knowledge.py:155` | `return QATask(question=question, answer=answer, evidence=list(materials))` | QATask carries obfuscated q, precise a, evidence → match |
| Boundary — no facts / empty materials → RejectedTask | `phase_e_knowledge.py:141–150` | `if not materials: return RejectedTask(reason="no_facts",...)`; `if not facts: return RejectedTask(...)` | No-facts returns RejectedTask (Phase F drops) → match |
| Pseudocode integrity — extract→fact-graph→QA→obfuscate→QATask faithful to §7.1 lines 258–266 | all rows above | the stated sequence | Matches the reconstruction → match |
| Train-vs-eval divergence | N/A | no trainable model | Not applicable → match (n/a) |
| Runtime flow — facts→subgraph→QA→obfuscate→QATask | `phase_e_knowledge.py:146–155` | the stated sequence | Matches §7.1 lines 258–266 → match |
| Method-hyperparameter resolution — obfuscation policy (no scalar knobs) | `phase_e_knowledge.py:48–61` | policy embedded verbatim | No scalar hyperparameters named; policy faithful → match |

**Status**: OK

---

#### Paper anchor — Algorithm 11 — `synth_coding_task`

##### Paper evidence

Reconstruction §7.2 lines 271–281 【原文 "coding domain" + 推断】. Pseudocode lines 276–280: `repo_ctx=pick_code_materials(materials)` (code_repo type); `spec=agent_write_coding_problem(node_set, repo_ctx)`; `tests=agent_generate_verifiable_tests(spec, repo_ctx)`; `return CodingTask(spec=spec, tests=tests, sandbox=True)`. 【呼应 §4.2.3/§4.2.4】 verifiable reward.

##### Plan navigation aid

`plan.md §2 / Alg-11, lines 518–546` — code_repo filter, spec+tests, sandbox=True.

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/pipeline/phase_e_coding.py:34–36` | `pick_code_materials` |
| `src/pipeline/phase_e_coding.py:39–66` | `synth_coding_task` |
| Call site: `phase_e_dispatch.py:109` | Alg-9 dispatch |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| `pick_code_materials` selects code_repo materials (§7.2 line 277) | `phase_e_coding.py:34–36` | `return [m for m in materials if getattr(m,"type",None) == "code_repo"]` | Code filters to code_repo type → match |
| `spec=agent_write_coding_problem(node_set, repo_ctx)` (§7.2 line 278) | `phase_e_coding.py:64` | `spec = agent_write_coding_problem(node_set, repo_ctx, ops)` | Spec authored from repo context → match |
| `tests=agent_generate_verifiable_tests(spec, repo_ctx)` (§7.2 line 279) | `phase_e_coding.py:65` | `tests = agent_generate_verifiable_tests(spec, repo_ctx, ops)` | Executable tests generated for verifiable reward → match |
| `return CodingTask(spec, tests, sandbox=True)` (§7.2 line 280) | `phase_e_coding.py:66` | `return CodingTask(spec=spec, tests=tests, sandbox=True)` | CodingTask with sandbox=True → match |
| Boundary — no code_repo → RejectedTask | `phase_e_coding.py:56–62` | `if not repo_ctx: return RejectedTask(reason="no_code_material",...)` | No code material returns RejectedTask → match |
| Pseudocode integrity — faithful to §7.2 lines 276–280 | all rows above | pick→spec→tests→CodingTask | Matches the reconstruction → match |
| Train-vs-eval divergence | N/A | no trainable model | Not applicable → match (n/a) |
| Runtime flow — code_repo filter→spec→tests→CodingTask | `phase_e_coding.py:56–66` | the stated sequence | Matches §7.2 lines 276–280 → match |
| Method-hyperparameter resolution — `sandbox=True` (§7.2 line 280 【推断】) | `phase_e_coding.py:66`; `tasks.py:155` | `CodingTask.sandbox: bool = True` | Explicit → match |

**Status**: OK

---

#### Paper anchor — Algorithm 12 — `synth_vision_task`

##### Paper evidence

Reconstruction §7.3 lines 283–293 【原文 lists Vision + 推断】. Pseudocode lines 288–292: `imgs=extract_images_charts(materials)`; `return VisualReasoningTask(images=imgs, question=agent_write_visual_q(node_set, imgs), verifier=code_exec_verifier)`. 【呼应 §4.2.3】 visual-reasoning environment (crop/scale/transform + code execution).

##### Plan navigation aid

`plan.md §2 / Alg-12, lines 550–583` — image extraction, visual question, code-exec verifier via Ops.

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/pipeline/phase_e_vision.py:33–48` | `extract_images_charts` |
| `src/pipeline/phase_e_vision.py:51–76` | `synth_vision_task` |
| Call site: `phase_e_dispatch.py:111` | Alg-9 dispatch |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| `imgs=extract_images_charts(materials)` (§7.3 line 289) | `phase_e_vision.py:66` | `imgs = extract_images_charts(materials)` reading `Material.image_urls` | Images extracted from material image field → match |
| `question=agent_write_visual_q(node_set, imgs)` (§7.3 line 291) | `phase_e_vision.py:71` | `question = agent_write_visual_q(node_set, imgs, ops)` | Multi-step visual question authored → match |
| `verifier=code_exec_verifier` (§7.3 line 292 【呼应 §4.2.3】) | `phase_e_vision.py:72–75` | `VisualReasoningTask(images=imgs, question=question, verifier=ops.code_exec_verifier)` | Code-exec verifier injected via Ops → match |
| Boundary — no images → RejectedTask | `phase_e_vision.py:67–70` | `if not imgs: return RejectedTask(reason="no_images",...)` | No images returns RejectedTask → match |
| Boundary — `code_exec_verifier is None` fails the gate (Alg-13), not silent | `phase_e_vision.py:75`; `phase_f_gate.py:289–290` | passes `ops.code_exec_verifier` (may be None); `verifier_valid` returns False when None | None verifier surfaces as a gate failure, never an unverifiable emitted task → match |
| Pseudocode integrity — faithful to §7.3 lines 288–292 | all rows above | extract→visual_q→VisualReasoningTask | Matches the reconstruction → match |
| Train-vs-eval divergence | N/A | no trainable model | Not applicable → match (n/a) |
| Runtime flow — extract images→visual question→attach verifier | `phase_e_vision.py:66–76` | the stated sequence | Matches §7.3 lines 288–292 → match |
| Method-hyperparameter resolution — verifier is injected (【推断】 `[UNRESOLVED — no sandbox in scope]`) | `phase_e_vision.py:75`; `config.py:135` | `code_exec_verifier: Optional[Callable]=None` | Knob is config-resolved with None default (loud gate failure) → match |

**Status**: OK

---

#### Paper anchor — Algorithm 13 — Phase F `quality_gate`

##### Paper evidence

Reconstruction §8 lines 297–308 【推断, 呼应全章 "robustly verifiable"】. Four predicates (lines 303–306): `is_grounded` (answer traceable in material, anti-hallucination); `is_solvable` (feasible solution trajectory exists); `is_trivial_or_leaked` (not one-step-lookup / no answer leakage, esp. Knowledge); `verifier_valid` (verifier — rule/LLM/code-exec — can score). Pseudocode lines 302–307: short-circuit `return False` on first failure.

##### Plan navigation aid

`plan.md §2 / Alg-13, lines 587–617` — predicate order; `verifier_valid` deterministic; RejectedTask dropped first.

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/pipeline/phase_f_gate.py:165–207` | `is_grounded` |
| `src/pipeline/phase_f_gate.py:210–230` | `is_solvable` |
| `src/pipeline/phase_f_gate.py:233–264` | `is_trivial_or_leaked` |
| `src/pipeline/phase_f_gate.py:267–293` | `verifier_valid` |
| `src/pipeline/phase_f_gate.py:301–321` | `quality_gate` |
| Call site: `pipeline.py:184` | Alg-14 invokes |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| `is_grounded` — answer traceable in evidence (§8 line 303) | `phase_f_gate.py:165–207` | QATask: answer supported by evidence; Coding: spec/tests coherent; Vision: question references images; LLM judge | Groundedness checked per task type → match |
| `is_solvable` — feasible solution trajectory (§8 line 304) | `phase_f_gate.py:210–230` | LLM judge over task profile | Solvability checked → match |
| `is_trivial_or_leaked` — one-step lookup / leakage, esp. Knowledge (§8 line 305) | `phase_f_gate.py:233–264` | deterministic substring leak check (QATask) + LLM judge | Both trivial-lookup and leakage checked; Knowledge gets the substring check ("对 Knowledge 尤其") → match |
| `verifier_valid` — verifier can score (§8 line 306) | `phase_f_gate.py:267–293` | Coding: tests non-empty+executable-shaped; Vision: verifier not None; QA: answer non-empty; DETERMINISTIC | Deterministic verifier-validity per task type → match |
| Short-circuit `return False` on first failure (§8 lines 302–307) | `phase_f_gate.py:311–321` | sequential `if not is_grounded: return False` ... `if not verifier_valid: return False` | Predicate order + short-circuit matches → match |
| RejectedTask dropped first 【推断】 | `phase_f_gate.py:311–312` | `if isinstance(task, RejectedTask): return False` | RejectedTask short-circuits to False → match |
| Boundary — predicates total; unevaluable → False (conservative drop) | `phase_f_gate.py:141–157` | `_llm_bool` catches exceptions → False | Predicates are total, never raise → match |
| Pseudocode integrity — faithful to §8 lines 302–307 | all rows above | 4 predicates in order + RejectedTask | Matches the reconstruction → match |
| Train-vs-eval divergence | N/A | no trainable model | Not applicable → match (n/a) |
| Runtime flow — RejectedTask→grounded→solvable→trivial/leak→verifier | `phase_f_gate.py:311–321` | the stated sequence | Matches §8 lines 302–307 → match |
| Method-hyperparameter resolution — policy predicates, no scalars | `phase_f_gate.py` | no numeric knobs | Matches §8 "policy predicates, not scalars" → match |

**Status**: OK

---

#### Paper anchor — Algorithm 14 — Top-level `kg_guided_task_synthesis`

##### Paper evidence

Reconstruction §2 lines 65–95. 【原文】 skeleton: Phase A `G=build_concept_graph(seed_concepts)`; `while len(tasks)<N_tasks`: Phase B `node_set=sample_nodes(G,target_dist)`; Phase C `queries=formulate_queries(G,node_set)`; Phase D `materials=retrieve_materials(queries)`; Phase E `task_type=choose_task_type(...)`; `task=synthesize_task(task_type,node_set,materials,G)`; Phase F `if quality_gate(task): tasks.append(task)`. §2 line 95 【原文 self-evolving + 推断 decoupling】: Phase A is continuously running / self-evolving, decoupled from the B–F sampling loop. §11 line 353 【推断】: graph append-only, resumable, snapshot-sampled.

##### Plan navigation aid

`plan.md §2 / Alg-14, lines 621–674` — background Phase A + warm-up/drop-cap + snapshot decoupling.

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/pipeline/pipeline.py:60–74` | `SynthesisStalled` |
| `src/pipeline/pipeline.py:77–203` | `kg_guided_task_synthesis` |
| `src/main.py:57–87` | `build_ops` (entrypoint wiring) |
| `src/main.py:228–298` | `main` CLI |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| `G = build_concept_graph(seed_concepts)` — Phase A builds/evolves the graph 【原文】 (§2 lines 71–72) | `pipeline.py:123,128–142` | `G=ConceptGraph.load(store)`; background `build_concept_graph` thread (concurrent) or sequential call | Phase A constructs/evolves the persistent graph → match |
| `while len(tasks) < N_tasks` loop 【原文】 (§2 line 75) | `pipeline.py:155` | `while len(tasks) < N_tasks:` | Loop terminates at N_tasks accepted → match |
| Phase B `node_set=sample_nodes(G, target_dist)` 【原文】 (§2 lines 76–77) | `pipeline.py:156–163` | `snapshot=G.snapshot(); node_set=sample_nodes(snapshot, target_dist, ops.rng, p_joint=..., max_resample=...)` | Samples from the snapshot per target_dist → match |
| Phase C `queries=formulate_queries(G, node_set)` 【原文】 (§2 lines 79–80) | `pipeline.py:175` | `queries = formulate_queries(snapshot, node_set, ops)` | Formulates queries from keywords+ancestor context → match |
| Phase D `materials=retrieve_materials(queries)` 【原文】 (§2 lines 82–83) | `pipeline.py:176` | `materials = retrieve_materials(queries, ops)` | Retrieves real web materials → match |
| Phase E `task_type=choose_task_type(...)`; `task=synthesize_task(...)` 【原文】 (§2 lines 85–87) | `pipeline.py:177–182` | `task_type=choose_task_type(node_set, materials, target_dist, ops.rng)`; `task=synthesize_task(task_type, node_set, materials, snapshot, ops)` | One task type chosen + synthesized → match |
| Phase F `if quality_gate(task): tasks.append(task)` 【原文/推断】 (§2 lines 89–91) | `pipeline.py:184–186` | `if quality_gate(task, ops): tasks.append(task); drops=0` | Gate-accepted tasks appended → match |
| Phase A self-evolving / continuously expand, decoupled from B–F 【原文】 (§2 line 95) | `pipeline.py:128–138,156` | Phase A runs in a daemon thread appending to shared G; B–F reads `G.snapshot()` each iteration | Phase A is concurrent/decoupled; B–F samples snapshots → match |
| Snapshot decoupling — B–F reads a consistent view 【推断】 (§11 line 353) | `pipeline.py:156` | `snapshot = G.snapshot()` per iteration | Consistent read view, re-snapshotted each iteration → match |
| Boundary — empty `node_set` → skip + wait on Phase A, NOT a drop | `pipeline.py:164–173` | `if not node_set: if _phase_a_alive(): sleep; continue` | Empty node_set waits, doesn't count a drop → match |
| Boundary — drop cap raises `SynthesisStalled` (loud) 【推断】 | `pipeline.py:188–193` | `drops += 1; if max_consecutive_drops is not None and drops >= max_consecutive_drops: raise SynthesisStalled(...)` | Drop cap raises loudly, never spins silently → match |
| Boundary — Phase A wind-down leaves checkpoint on disk 【推断】 (§11 line 353) | `pipeline.py:194–201` | `finally: stop_event.set(); phase_a_thread.join(...)` | Cooperative cancel; checkpoint intact → match |
| `build_ops` wires ONE shared OpenAI client (locked decision) | `main.py:72–87` | `shared=build_openai_client(config)`; LLM+Embedder share it; fetcher/searcher/summarizer + seeded rng + code_exec_verifier into `Ops` | Single shared substrate; `Ops` constructed (not redeclared) → match |
| Pseudocode integrity — faithful to §2 lines 70–92 | all rows above | the full Phase A + B–F skeleton | Matches the reconstruction → match |
| Train-vs-eval divergence | N/A | no trainable model | Not applicable → match (n/a) |
| Runtime flow — load→Phase A background→warm-up→sample→formulate→retrieve→synthesize→gate→loop | `pipeline.py:123–203` | the stated sequence | Matches §2 lines 70–92 → match |
| Method-hyperparameter resolution — `N_tasks`, warm-up, drop-cap, `p_joint`, `max_resample` | `pipeline.py:85–91`; `config.py:122–141` | all forwarded from config with None defaults recovering source behaviour | Hyperparameters resolve explicitly → match |

**Status**: OK

---

#### Paper anchor — Shared utility — `nn_by_embedding` (cosine Top-k vector recall)

##### Paper evidence

Reconstruction §3 line 153 `G.nn_by_embedding(embed(...), k=10)` (dedup); §1 line 49 concept `embedding` vector for dedup/related; §11 line 354 "向量召回 Top-k≈10". 【推断】 numpy-based cosine Top-k over in-memory matrix, zero-norm rows guarded to 0 (never NaN). Consumed by Alg-3 `related` (source c) AND Alg-5 dedup recall (via `G.nn_by_embedding`→`_nn_over_nodes`→`nn_by_embedding`).

##### Plan navigation aid

`plan.md §2 / Alg-1 step 6, lines 97–98`; `§1 / numpy, lines 50–59`.

##### Code sites

- **Definition site**: `src/operators/vector_recall.py:43–80`
- **Call sites**:

| Call site (file:line) | Calling algorithm / context |
|---|---|
| `src/graph/concept_graph.py:170` | Alg-3 `_nn_over_nodes` (serves Alg-3 `related` source (c) AND Alg-5 dedup via `G.nn_by_embedding`) |

##### Match check

| Paper says | Caller | Call site | Code does | Check (with reason) |
|---|---|---|---|---|
| Cosine Top-k over embedding matrix, returns indices (callers map to nodes) | Definition | `vector_recall.py:43–80` | L2-normalize rows+query; `sims[nonzero]=(mat@query)/denom`; `np.argsort(-sims)[:limit]` | Cosine Top-k descending; definition returns row indices per plan → match |
| Zero-norm rows → similarity 0, never NaN (Alg-1 boundary) | Definition | `vector_recall.py:64–72` | `sims=np.zeros(n_rows)`; only `nonzero_rows` filled when `query_norm>0` | Zero-norm rows are 0, never NaN → match |
| Empty matrix → `[]`; k clamped to row count | Definition | `vector_recall.py:57,74–76` | `if matrix.size==0 or ...shape[0]==0: return []`; `limit=max(0,min(int(k),n_rows))` | Empty→[]; k clamped → match |
| Definition integrity — single function answers dedup (Alg-5) + related (Alg-3) cosine needs | Alg-3 + Alg-5 | `concept_graph.py:170` | `_nn_over_nodes` delegates to `nn_by_embedding` for both `related` and dedup recall | One definition serves both consumers → match |
| Suspect silent defaults — none applicable (no reduction/dim/eps; raw numpy) | Definition | `vector_recall.py:43–80` | explicit norms + argsort, no hidden defaults | No silent framework default diverges → match |

**Status**: OK

---

#### Paper anchor — Shared utility — `embed` (single-vector embed delegate)

##### Paper evidence

Reconstruction §3 line 153 `embed(cand.name+cand.gloss)`; §1 line 49 concept embedding; Alg-4 embeds nodes/candidates. 【推断】 single-string embed contract returns one `list[float]`. Consumed at multiple call sites: Alg-4 seed embed (`load_or_init`), Alg-4 candidate embed + node-refresh embed, and `Ops.embed` delegate.

##### Plan navigation aid

`plan.md §2 / Alg-1, lines 90,97,221,229` — `Ops.embed` delegate + `vector_recall.embed`.

##### Code sites

- **Definition sites**: `src/operators/vector_recall.py:26–40` (`embed`); `src/operators/interfaces.py:221–228` (`Ops.embed` delegate)
- **Call sites**:

| Call site (file:line) | Calling algorithm / context |
|---|---|
| `src/pipeline/phase_a_build.py:154` | Alg-4 `load_or_init` — embed each seed at creation |
| `src/pipeline/phase_a_build.py:220` | Alg-4 `expand_node` — refresh node embedding with `name+" "+summary` |
| `src/pipeline/phase_a_build.py:232` | Alg-4 `expand_node` — embed candidate `name+" "+gloss` once |

##### Match check

| Paper says | Caller | Call site | Code does | Check (with reason) |
|---|---|---|---|---|
| Single-string embed → one vector (§3 line 153; §1 line 49) | Definition | `vector_recall.py:26–40` | `def embed(text, embedder)` returns `list(vec)`; guards batched return | Single-vector contract honored → match |
| `Ops.embed(text)` delegate forwards to `ops.embedder.embed` | Definition | `interfaces.py:221–228` | `def embed(self, text): return self.embedder.embed(text)` | Delegate forwards correctly → match |
| Embed at creation, never later 【推断】 (Alg-4 ordering fix) | Alg-4 (seed) | `phase_a_build.py:154` | `n.embedding = ops.embed(name)` before `add_node` | Seeds embedded at creation → match |
| Refresh embedding with richer text 【推断】 (§1 line 49) | Alg-4 (node) | `phase_a_build.py:220` | `node.embedding = ops.embed(node.name + " " + node.summary)` | Node embedding refreshed after summarize → match |
| Candidate embedded ONCE, reused for recall + new node 【推断】 | Alg-4 (candidate) | `phase_a_build.py:232` | `cand_vec = ops.embed(cand.name + " " + cand.gloss)` reused at `ConceptNode(..., embedding=cand_vec)` | Single embed reused → match |
| Definition integrity — single-vector contract; batched-input guard | Definition | `vector_recall.py:32–40` | guards `isinstance(vec[0], list)` → raises TypeError | Defends the single-vector contract → match |
| Suspect silent defaults — none (no reduction; explicit delegate) | Definition | all sites | no hidden defaults | No silent default diverges → match |

**Status**: OK

---

#### Paper anchor — Shared utility — `dedup_by_url` (URL-dedup of search hits)

##### Paper evidence

Reconstruction §6 line 223 `for h in dedup_by_url(hits):` — deterministic URL-dedup before fetch. 【推断】 keep first occurrence per URL. Single consumer (Alg-8), task-enumerated.

##### Plan navigation aid

`plan.md §2 / Alg-8, lines 405–410`.

##### Code sites

- **Definition site**: `src/pipeline/phase_d_retrieve.py:72–84`
- **Call site**: `src/pipeline/phase_d_retrieve.py:103` (Alg-8 `retrieve_materials`).

##### Match check

| Paper says | Caller | Call site | Code does | Check (with reason) |
|---|---|---|---|---|
| Dedup hits by URL before fetch, first occurrence wins (§6 line 223) | Alg-8 | `phase_d_retrieve.py:72–84,103` | `seen` set; `if h.url in seen: continue`; `for h in dedup_by_url(hits)` | Deterministic first-occurrence URL dedup before fetch → match |
| Definition integrity — deterministic, preserves recall order | Definition | `phase_d_retrieve.py:72–84` | iterates hits in order, appends first occurrence | Order-preserving → match |
| Suspect silent defaults — none (pure stdlib set) | Definition | `phase_d_retrieve.py:72–84` | no hidden defaults | No silent default diverges → match |

**Status**: OK

---

#### Paper anchor — Shared utility — `scan_image_urls` (markdown image/chart URL scan)

##### Paper evidence

【推断】 utility (reconstruction names no image field, but §7.3 line 289 + Fig.9 Vision task type require one). Populates `Material.image_urls` in Phase D so Alg-9 feasibility and Alg-12 image extraction read a field. Single consumer (Alg-8), task-enumerated.

##### Plan navigation aid

`plan.md §2 / Alg-8, lines 412–413`; `§2 / Alg-1 Material.image_urls, line 89`.

##### Code sites

- **Definition site**: `src/pipeline/phase_d_retrieve.py:50–69`
- **Call site**: `src/pipeline/phase_d_retrieve.py:121` (Alg-8 `retrieve_materials`); consumed by Alg-9 (`phase_e_dispatch.py:60`) and Alg-12 (`phase_e_vision.py:44`).

##### Match check

| Paper says | Caller | Call site | Code does | Check (with reason) |
|---|---|---|---|---|
| Deterministic markdown scan into `Material.image_urls` 【推断】 | Alg-8 | `phase_d_retrieve.py:50–69,121` | regex `_MD_IMAGE_RE` + `_HTML_IMG_RE`; dedup by URL; `doc.image_urls = scan_image_urls(full.markdown)` | Scans `![alt](url)` + `<img src=...>` into the image field → match |
| Read by Alg-9 feasibility + Alg-12 extraction 【推断】 (dependency direction Phase D→E only) | Alg-9 / Alg-12 | `phase_e_dispatch.py:60`; `phase_e_vision.py:44` | `feasible_types` reads `m.image_urls`; `extract_images_charts` reads `m.image_urls` | Downstream phases read the field, never re-parse → match |
| Definition integrity — empty markdown → `[]` | Definition | `phase_d_retrieve.py:59–60` | `if not markdown: return []` | Empty markdown returns [] → match |
| Suspect silent defaults — none (explicit regexes) | Definition | `phase_d_retrieve.py:42–69` | no hidden defaults | No silent default diverges → match |

**Status**: OK

---

### Blocker summary

Every Match-check row across all 18 walk-list items resolved to `match`. No `mismatch (gap #N)` or `missing-in-code (gap #N)` rows were recorded.

| # | Category | Type | Plan position | Code site | Paper cite | Description |
|---|---|---|---|---|---|---|
| — | — | — | — | — | — | no blockers |

**Orphan findings**: none. No dead/unreached code site; no `plan-extra` anchor.

**Blocker count**: 0

---

VERDICT: PASS — no blockers found; the implemented method is faithful to the paper
