# Plan — Kimi K3 §4.2.2 Knowledge-Graph-Guided Task Synthesis

> Ground-truth source: `kimi-k3/4.2.2_KG_task_synthesis_reconstruction.md` (a self-contained, pseudocode-level reconstruction of Kimi K3 §4.2.2). All citations use the **reconstruction's own §-numbering and line ranges** (e.g. `§3, lines 121–148`). There is no separate `addendum.md`; provenance is carried inline by the reconstruction's tags:
> - **【原文】** = hard method requirement (Kimi K3 §4.2.2 / Fig.9). Every one has a §2 entry.
> - **【借鉴】** = borrowed from WebSailor SailorFog-QA / WebShaper, documented in our source. Implement faithfully.
> - **【推断】** = inferred engineering glue ("实现时可替换 / replaceable"). Implement as stated, flag as advisory/replaceable; do not invent extra defaults.
>
> **Scope**: the METHOD only — the synthesis pipeline (persistent hierarchical concept DAG, Phase A agentic graph build + dedup, Phase B distribution sampling, Phase C query formulation, Phase D material retrieval, Phase E task-type choice + 3 synthesizers incl. WebSailor-style obfuscation, Phase F quality gate, and the pluggable operator stack that drives every `agent_*` / web step). Experiments, benchmarks, baselines, metrics, and downstream RL training (§4.2.3–§4.2.7) are OUT of scope (referenced only as motivation for verifiability).
>
> **"Inference / prediction procedure" semantics (NOTE for this plan)**: this is a synthesis pipeline, not a trainable model. Per the plan-builder brief, the template's "Inference / prediction procedure (REQUIRED)" field on each §2 algorithm is adapted to mean the **end-to-end RUNTIME execution flow** of that component (inputs → stages → outputs), citing the reconstruction sentences it follows. It is never omitted.
>
> **Locked architecture decision (user-mandated)**: all `agent_*` operators and web tools are LLM/web calls, not deterministic algorithms. They are implemented as **pluggable Protocol/ABC interfaces + default clients**: `LLMClient`, `Embedder`, `WebSearcher`, `WebFetcher`, `MaterialSummarizer`, plus numpy-based vector recall. Defaults: an OpenAI-compatible `LLMClient` (chat completions + structured output + embeddings via one shared client), a Jina-Reader-style `WebFetcher` (`GET https://r.jina.ai/<url>`), a pluggable `WebSearcher`, and a `MaterialSummarizer`. All keys/URLs via a gitignored `config.local.py`. The deterministic orchestration (graph build, dedup, sampling, query formulation, task-type routing, the 3 synthesizers, quality gate) is REAL code, never a stub.

---

## §1 — Packages

### `openai` — `>=1.50,<2.0`

- **Version pin** — `openai>=1.50,<2.0` (v1 line; matches the repo's `kimi-k2-agentci-tool-data-synthesis/2407.03502_AgentInstruct/src/llm_client.py` Chat-Completions substrate, which deliberately avoids the OpenAI Agents SDK).
- **Usage in paper** — provides the OpenAI-compatible substrate for the entire operator stack (Alg-1): chat completions for every `agent_*` operator (Alg-2), Structured Outputs (`response_format` / `.parse()`) for relation-judge enums / keyword lists / QA pairs / coding specs, and `embeddings.create` for the concept vectors used in dedup (Alg-5) and related-node recall (Alg-3). Reconstruction §3 lines 123–134; §6 lines 220–228.
- **API usage summary** (verified via context7 `/openai/openai-python`):
  - `OpenAI(api_key: str | None, base_url: str | None) -> OpenAI` — client construction; reads `OPENAI_API_KEY` from env when `api_key is None`.
  - `client.chat.completions.create(model: str, messages: list[dict], response_format: dict | None = None, temperature: float | None = None, tools: list | None = None) -> ChatCompletion` — chat; result at `.choices[0].message.content`. `response_format={"type":"json_schema","json_schema":{...}}` enables Structured Outputs; `{"type":"json_object"}` enables JSON mode.
  - `client.chat.completions.parse(model: str, messages: list[dict], response_format: type[pydantic.BaseModel]) -> Completion` — Pydantic Structured Outputs; `.choices[0].message.parsed` (model instance) or `.choices[0].message.refusal`.
  - `client.embeddings.create(model: str, input: str | list[str]) -> CreateEmbeddingResponse` — `.data[i].embedding: list[float]`.
- **Paper / addendum citation** — reconstruction §3 lines 123–134; §6 lines 220–228; §11 lines 351–359; locked architecture decision.
- **Source** — context7 library ID `/openai/openai-python` (queried: `chat.completions.create` signature, `.parse()` Pydantic example, `POST /embeddings`).

### `httpx` — `>=0.27,<1.0`

- **Version pin** — `httpx>=0.27,<1.0`.
- **Usage in paper** — HTTP substrate for the default `WebFetcher` (Jina-Reader-style fetch of a URL to markdown, Alg-1 / Alg-8) and the default `WebSearcher` backend. Reconstruction §6 lines 223–224 (fetch_full_content; 【借鉴 WebSailor Visit + Jina】); locked architecture decision.
- **API usage summary** (verified via context7 `/encode/httpx`):
  - `httpx.Client(timeout: float | httpx.Timeout | None = 5.0, headers: dict | None = None) -> Client` — sync client with default timeout + headers.
  - `client.get(url: str, *, headers: dict | None = None, timeout: float | None = None) -> Response` — `.status_code: int`, `.text: str`.
- **Paper / addendum citation** — reconstruction §6 lines 220–228; locked architecture decision ("Jina-Reader-style WebFetcher", "HTTP GET to `https://r.jina.ai/<url>`").
- **Source** — context7 library ID `/encode/httpx` (queried: `Client` GET with timeout + default headers).

### `pydantic` — `>=2.0,<3.0`

- **Version pin** — `pydantic>=2.0,<3.0`.
- **Usage in paper** — defines the JSON-schema models used as `response_format` for every structured-output `agent_*` operator (Alg-2: keyword lists, the 5-label relation enum, QA pairs, coding specs, fact triples) and the task dataclasses (`QATask` / `CodingTask` / `VisualReasoningTask`). Pairs with `openai`'s `.parse()` path. Reconstruction §1 lines 38–59; §7.1 lines 258–266.
- **API usage summary**:
  - `class M(BaseModel): field: T` — schema model; `M.model_validate_json(str) -> M`; passed as `response_format=M` to `chat.completions.parse`.
  - `Field(default_factory=...)` — collection defaults; `model_validator` — input normalization (cf. repo `AgentInstruct/src/llm_client.py:ApiSpec`).
- **Paper / addendum citation** — reconstruction §1 lines 38–59; §7 lines 243–266; locked architecture decision.
- **Source** — context7 `/openai/openai-python` (Pydantic `.parse()` example); pydantic docs at `https://docs.pydantic.dev/latest/`.

### `numpy` — `>=1.26,<3.0`

- **Version pin** — `numpy>=1.26,<3.0`.
- **Usage in paper** — numpy-based vector recall `nn_by_embedding` (cosine similarity over an in-memory embedding matrix, Top-k) used for the dedup subprocess (Alg-5) and `ConceptGraph.related` (Alg-3). Reconstruction §3 lines 152–153 (`G.nn_by_embedding(embed(...), k=10)`); §1 line 49 (concept vector for dedup / related); locked architecture decision ("numpy-based vector recall").
- **API usage summary**:
  - `numpy.array(list[list[float]], dtype=float32) -> ndarray` shape `(N, D)` — stack node embeddings.
  - `(M @ q) / (numpy.linalg.norm(M, axis=1) * numpy.linalg.norm(q))` — cosine similarities; guard zero-norm rows.
  - `numpy.argsort(-sim)[:k]` — Top-k indices by descending similarity.
- **Paper / addendum citation** — reconstruction §1 line 49; §3 lines 152–153; §11 line 354; locked architecture decision.
- **Source** — numpy reference docs `https://numpy.org/doc/stable/reference/` (linear-algebra norms / argsort).

---

## §2 — Algorithms

> **Provenance legend for each entry**: a tag in brackets states whether the component is 【原文】 (hard requirement), 【借鉴】 (borrowed from WebSailor/WebShaper), or 【推断】 (replaceable engineering glue). 【推断】 items are implemented exactly as the reconstruction states but are advisory/replaceable; no additional defaults are invented.

---

### Alg-1 — Operator stack: LLM / embeddings / web-search / web-fetch / summarizer interfaces + default clients 【原文 tooling layer + 借鉴 WebSailor search/visit + 推断 client wiring】

- **File / function** — `→ §5 / kimi-k3/src/operators/interfaces.py` (Protocols), `llm_client.py`, `web_searcher.py`, `web_fetcher.py`, `summarizer.py`, `vector_recall.py`.
- **Implemented in** — `kimi-k3/src/operators/interfaces.py`; `kimi-k3/src/operators/llm_client.py`; `kimi-k3/src/operators/web_searcher.py`; `kimi-k3/src/operators/web_fetcher.py`; `kimi-k3/src/operators/summarizer.py`; `kimi-k3/src/operators/vector_recall.py`.
- **Paper citation** — reconstruction §3 lines 123–134 (agent web search / summarize / extract); §6 lines 220–228 (web_search / fetch_full_content / summarize_to_goal / classify); §11 lines 351–359; locked architecture decision.
- **Method hyperparameters**
  - `JINA_READER_BASE = "https://r.jina.ai/"` — locked architecture decision (default WebFetcher target; url appended as `JINA_READER_BASE + url`).
  - `web_search_topk = 10` — reconstruction §6 line 221 【借鉴】 (`topk=10`).
  - `llm_model` = `[UNRESOLVED — search target: config.local.py; reconstruction names no model id; deployment config per locked architecture decision]`.
  - `embed_model` = `[UNRESOLVED — search target: config.local.py; reconstruction §1 line 49 requires a vector but names no embedding model]`.
  - `embed_dim` = `[UNRESOLVED — implied by the chosen embed_model; not stated by the reconstruction]`.
- **Implementation-ready pseudocode (REQUIRED)**:

  Inputs: a `config` (api_key, base_url, model ids, jina base, search backend) loaded from `config.local.py`. Outputs: concrete clients realizing the 5 interfaces.

  1. Define `Protocol`/`ABC` interfaces in `interfaces.py`:
     - `LLMClient.chat(messages: list[dict], *, model: str|None=None, response_format: type[BaseModel]|dict|None=None, temperature: float|None=None, tools: list|None=None) -> str | BaseModel` — returns assistant text, or a parsed Pydantic instance when `response_format` is a BaseModel (structured output).
     - `Embedder.embed(text: str | list[str]) -> list[float] | list[list[float]]` — single or batched.
     - `WebSearcher.search(queries: list[str] | str, topk: int = 10) -> list[SearchHit]` where `SearchHit{url, title, snippet, query}`.
     - `WebFetcher.fetch(url: str) -> FetchedDoc` where `FetchedDoc{url, markdown, status}`.
     - `MaterialSummarizer.summarize_to_goal(doc: FetchedDoc, goal: str) -> Material` and `.classify(url: str, markdown: str) -> Literal["academic","blog","code_repo"]`, where `Material{url, markdown, summary, type, query, image_urls: list[str]}`. `image_urls` is populated deterministically in Phase D (Alg-8) by scanning the fetched markdown; the derived property `Material.has_images_or_charts == bool(image_urls)` is what Alg-9 feasibility and Alg-12 consume 【推断 — the reconstruction names no image field, but Fig.9's Vision task type and §7.3 line 289 require one】.
     - `Ops` — the single operator bundle threaded through EVERY agent operator and phase algorithm (Alg-2 … Alg-14): `Ops{llm: LLMClient, embedder: Embedder, searcher: WebSearcher, fetcher: WebFetcher, summarizer: MaterialSummarizer, code_exec_verifier: Callable | None, rng: random.Random}`, plus the convenience delegate `ops.embed(text) -> list[float]` forwarding to `ops.embedder.embed`. Declared HERE in `interfaces.py` (which has no dependencies) and merely *constructed* by `main.py:build_ops`, so no module has to import the entrypoint. Every operator/phase signature below takes `ops` as its last positional argument 【推断 wiring; locked architecture decision】.
  2. `llm_client.py` — build ONE shared `openai.OpenAI(api_key=config.api_key, base_url=config.base_url)`; expose:
     - `OpenAILLMClient(LLMClient)` — `chat()` calls `client.chat.completions.create(...)` for text, or `client.chat.completions.parse(response_format=<BaseModel>)` for structured output; on `message.refusal` raise a descriptive error (no silent stub).
     - `OpenAIEmbedder(Embedder)` — `embed()` calls `client.embeddings.create(model=config.embed_model, input=...)`, returns `.data[i].embedding`.
  3. `web_fetcher.py` — `JinaReaderWebFetcher(WebFetcher)` holds an `httpx.Client(timeout=config.fetch_timeout, headers={"Accept":"text/markdown"})`; `fetch(url)` does `client.get(JINA_READER_BASE + url)`; on non-2xx raise; return `FetchedDoc(url, markdown=response.text, status=response.status_code)`.
  4. `web_searcher.py` — `WebSearcher` default backend is pluggable via config (`config.search_backend`); the default `DefaultWebSearcher` issues `httpx` calls against a configurable search endpoint and returns `SearchHit` lists. When no backend is configured, `search()` raises a descriptive `RuntimeError` at call time (clear error, not a silent stub) — matching the repo's injectable-tool convention (`AgentInstruct/src/llm_client.py:make_search_tool`).
  5. `summarizer.py` — `LLMMaterialSummarizer(MaterialSummarizer)` built on an `LLMClient`; `summarize_to_goal` is a chat call with a goal-directed prompt (returns a concise summary scoped to `goal`); `classify` is a structured-output call returning one of `{academic, blog, code_repo}`.
  6. `vector_recall.py` — `embed(text, embedder)` delegates to `Embedder`; `nn_by_embedding(matrix: ndarray, query_vec: list[float], k: int) -> list[int]` computes cosine similarity (L2-normalize, guard zero-norm rows → similarity 0) and returns Top-k indices descending.
  - Boundary conditions: missing api key → `openai.OpenAI` raises `OpenAIError` at construction (do not catch-and-hide); Jina non-2xx → raise with status + url; empty search results → return `[]` (caller handles); zero-norm embedding row → cosine 0, never NaN.

- **Inference / prediction procedure (runtime execution flow)** —
  1. `config.local.py` is imported once; `OpenAILLMClient` + `OpenAIEmbedder` are constructed from one shared `openai.OpenAI` client (locked architecture decision).
  2. `JinaReaderWebFetcher` GETs `https://r.jina.ai/<url>` and returns page markdown (reconstruction §6 line 223 【借鉴】).
  3. `DefaultWebSearcher` returns ranked `SearchHit`s for a query (reconstruction §6 line 221, `topk=10`).
  4. `LLMMaterialSummarizer.summarize_to_goal` produces a goal-scoped summary; `.classify` labels each material `academic | blog | code_repo` (reconstruction §6 lines 225–227).
  5. `nn_by_embedding` answers every cosine-Top-k need (dedup Alg-5, related Alg-3) against the in-memory node-embedding matrix (reconstruction §3 lines 152–153).

- **Appendix cross-check** — no main-body/appendix split in this source; provenance is 【原文】 for the tool roles (search/visit/summarize/classify are Fig.9 material-retrieval steps) and 【借鉴】 for the Jina/search/visit mechanics from WebSailor. No conflict.

---

### Alg-2 — Agent operator catalog (`agent_*` prompt-wrappers over `LLMClient` + web tools) 【原文 agent calls + 借鉴 WebSailor features/subgraph + 推断 prompt glue】

- **File / function** — `→ §5 / kimi-k3/src/operators/agent_ops.py`.
- **Implemented in** — `kimi-k3/src/operators/agent_ops.py`.
- **Paper citation** — reconstruction §3 lines 124–158; §5 line 209; §7.1 lines 260–263; §7.2 lines 278–279; §7.3 line 291.
- **Method hyperparameters**
  - `n_search_queries` = **emergent** — the reconstruction §3 line 123 says only "multiple web searches" without a count. Resolution (implemented): `agent_web_search` asks the LLM (structured-output `QueryList`) to propose the disambiguating queries, then issues one `ops.searcher.search` call per emitted query at the Alg-1 budget (`web_search_topk = 10`). No fixed scalar is needed; "multiple" is satisfied by the LLM-emitted list (typically 2–5). Per-query budget `WEB_SEARCH_TOPK = 10` 【借鉴 §6 line 221】.
  - No scalar hyperparameters are named for the remaining operators; each is an `LLMClient` structured-output call. Sampling `temperature` is deployment config via `config.local.py` (not a method constant).
- **Implementation-ready pseudocode (REQUIRED)**:

  Every operator is a thin function that assembles a prompt (purpose stated below) and calls `ops.llm.chat(response_format=<Pydantic model>)`. **Calling convention (uniform, no exceptions): every operator takes the `Ops` bundle (Alg-1) as its last positional argument** — never a bare `llm` / `searcher` — so that call sites in Alg-4 … Alg-14 match these signatures verbatim 【推断 wiring】. Inputs/outputs per operator (citing the reconstruction line):

  1. `agent_web_search(name: str, ancestors_ctx: list[str], ops) -> list[SearchHit]` — generate `n_search_queries` disambiguated queries (concept + ancestor path) and call `ops.searcher.search` per query, union hits. 【原文 §3 line 124 "multiple web searches"; ancestor context from §5】
  2. `agent_summarize(evidence: list[SearchHit]|str, ops) -> str` — distill evidence into a concept "features/summary". 【借鉴 §3 line 125 WebSailor search+visit→features】
  3. `agent_extract_keywords(evidence, ops) -> list[str]` — retrieval keywords. 【原文 §3 line 126 "keywords derived from nodes"】
  4. `agent_is_atomic(node: ConceptNode, evidence, ops) -> bool` — is the concept "sufficiently atomic" to stop expansion. 【原文 §3 line 129】
  5. `agent_propose_finer_concepts(node, evidence, ops) -> list[Candidate]` where `Candidate{name, gloss}` — coarse→fine children. 【原文 §3 line 134; 借鉴 WebSailor extract related entities】
  6. `agent_judge_relation(cand: Candidate, existing: ConceptNode, G, ops) -> Literal["EQUIVALENT","PARENT","CHILD","RELATED","NONE"]` — semantic relation of `existing` to `cand`; the prompt includes BOTH ancestor paths (`G.ancestors`) to disambiguate same-name concepts 【原文 constraint ③ + 推断 §3 line 156; 祖先路径消歧 = §11 line 354】.
  7. `agent_compose_cross_query(node_set: list[ConceptNode], G, ops) -> str` — a single query whose material covers all nodes jointly. 【借鉴 §5 line 209】
  8. `agent_extract_facts(node_set, materials, ops) -> list[Fact]` where `Fact{s, p, o}` — fact triples / relations from material. 【借鉴 §7.1 line 260 subgraph sampling】
  9. `agent_write_qa(fact_graph, ops) -> tuple[str, str]` — `(question, answer)`. 【借鉴 §7.1 line 263】
  10. `agent_write_coding_problem(node_set, repo_ctx, ops) -> CodingSpec` — function/module/optimization objective. 【原文 "coding domain" §7.2 line 273 + 推断 line 278】
  11. `agent_generate_verifiable_tests(spec, repo_ctx, ops) -> list[Test]` — executable tests / reference implementation. 【呼应 §4.2.3/§4.2.4 §7.2 line 279】
  12. `agent_write_visual_q(node_set, images, ops) -> str` — multi-step verifiable visual-reasoning question. 【原文 lists Vision §7.3 line 283 + 推断 line 291】
  - Boundary conditions: structured-output refusal (`.refusal`) → raise a descriptive error with the operator name (no silent fall-through); empty evidence → operators return empty lists / `False`, never crash.

- **Inference / prediction procedure (runtime execution flow)** —
  1. Each operator is invoked by its parent phase algorithm with the shared `LLMClient` (and `WebSearcher` for `agent_web_search`).
  2. The operator builds its prompt from the stated contract, calls `LLMClient.chat(response_format=<model>)`, and returns the parsed structured object (reconstruction §3 lines 124–134; §7 lines 260–291).
  3. Failures surface as explicit errors (refusal / empty structured output), so the pipeline degrades loudly when keys/network are absent.

- **Appendix cross-check** — provenance mix as tagged above; the contracts are 【原文】 where the reconstruction names the step and 【借鉴】/【推断】 for the WebSailor-derived extraction/QA mechanics. No conflict — the reconstruction explicitly aligns the QA half with WebSailor Appendix A.2 (§7.1 line 269).

---

### Alg-3 — Concept data structures: `ConceptNode` + persistent hierarchical `ConceptGraph(DAG)` with `ancestors` / `related` / `nn_by_embedding` 【原文骨架 + 推断字段】

- **File / function** — `→ §5 / kimi-k3/src/graph/concept_graph.py::ConceptNode, ConceptGraph`.
- **Implemented in** — `kimi-k3/src/graph/concept_graph.py`.
- **Paper citation** — reconstruction §1 lines 34–59; §3 lines 99–107 (5 原文 constraints on DAG expansion); §11 line 354.
- **Method hyperparameters**
  - `seed depth = 0` — reconstruction §1 line 44 【推断】 (`depth`, 0 = seed domain).
  - `status ∈ {UNEXPLORED, EXPLORING, EXPANDED, ATOMIC}` — reconstruction §1 line 51 【推断】 (scheduler states).
  - Edge direction invariant = coarse → fine always — reconstruction §1 line 56; §3 line 146 【原文】.
  - Persistence format = one JSONL file for nodes + one for edges/related-edges + one for the frontier, appended in place — reconstruction §11 line 353 【推断】 ("图只增不减、可断点续跑"): append-only means a crash loses at most the in-flight node.
- **Implementation-ready pseudocode (REQUIRED)**:

  `ConceptNode` fields (reconstruction §1 lines 40–51): `id: str`, `name: str`, `domain: str` 【原文 Fig.9】, `depth: int` (0 = seed) 【推断】, `parents: list[str]` (DAG, multi-parent) 【原文】, `children: list[str]`, `summary: str` 【借鉴 WebSailor features】, `keywords: list[str]` 【原文】, `embedding: list[float]` 【推断】, `is_atomic: bool` 【原文 "sufficiently atomic"】, `status` 【推断】.

  `ConceptGraph(DAG)` (§1 lines 54–59):
  1. `nodes: dict[str, ConceptNode]`; `edges: set[(coarse_id, fine_id)]` — directed coarse→fine 【原文】. Plus `related_edges: set[frozenset({id_a, id_b})]` — a SEPARATE, non-hierarchical, symmetric link set that records the agent's `RELATED` judgments from dedup (Alg-5). It is never part of the DAG, never traversed by `ancestors`, and never subject to the coarse→fine invariant 【推断 storage; grounded in 原文 "identify equivalent **or related** concepts" (paper §4.2.2 / reconstruction §3 line 104) — the judgments are produced anyway, and Fig.9 draws non-hierarchical cross-branch links】.
  2. `add_node(n)` — assign `n.id` if missing; insert into `nodes`.
  3. `add_edge(coarse_id, fine_id)` — assert `coarse_id != fine_id`, assert no cycle is introduced (DAG invariant; reject any edge that would create a cycle), append to `edges`, update both nodes' `parents`/`children`. Direction is ALWAYS coarse→fine regardless of discovery order 【原文 §3 line 146】. Adding an edge INTO a freshly created node can never create a cycle (it has no outgoing edges yet), so the Alg-4 multi-parent attach is always safe; only edges into pre-existing nodes need the guard.
  4. `ancestors(node_id) -> list[ConceptNode]` — BFS/DFS over `parents` across all paths to seed(s); returns the full ancestor chain (multi-parent aware) 【原文 "contextual info from ancestors"】.
  5. `related(node_id, k) -> list[ConceptNode]` — the UNION of three sources, deduplicated, then truncated to `k` 【原文 "related combinations"; 推断 composition】:
     (a) recorded `related_edges` partners of `node_id` — the agent's own `RELATED` verdicts (highest precedence, they are semantic judgments rather than cosine proxies);
     (b) structural siblings — nodes sharing at least one parent with `node_id` (reconstruction §1 line 58 "同父兄弟");
     (c) cosine near-neighbors via `nn_by_embedding`, which supplies the weak cross-domain links (Fig.9's jointly-sampled group spans the CS/AI and Coding branches: `RoPE` + `GPU kernel`).
     Exclusions: the node itself, and its direct parents/children (a parent–child pair is a hierarchy relation already expressible via `ancestors`, so pairing them adds no coverage) 【推断 — this filter is NOT stated by the source; drop it if joint samples become too sparse】.
  6. `nn_by_embedding(query_vec, k) -> list[ConceptNode]` — delegate to `vector_recall.nn_by_embedding` (which returns row INDICES) over `numpy.array([n.embedding for n in nodes_with_embeddings])`, then map indices back to `ConceptNode`s internally. **Callers receive nodes, never indices** (this is the single return type used by Alg-5 and by (c) above).
  7. `snapshot() -> GraphView` — a consistent READ-ONLY view for the B–F loop (Alg-14), NOT a deep copy: take the graph lock, capture `(nodes_ref, edges_ref, related_ref, version)`, release. Because Phase A is append-only (§11 line 353), a reader can never observe a deleted node, so a shallow view is sufficient and avoids an O(N) copy on every task iteration 【推断 decoupling】.
  8. `save(dir)` / `load(dir)` — append-only JSONL persistence of `nodes`, `edges`, `related_edges`, and the pending frontier ids, so Phase A is resumable across restarts 【推断; reconstruction §11 line 353 "图只增不减、可断点续跑"】. `save` is called incrementally by Alg-4 (per expanded node), not once at the end.
  - Boundary conditions: cycle-creating edge → raise (preserves DAG); missing `embedding` → excluded from the recall matrix (skip, do not crash) — Alg-4 now embeds every node at creation time, so this path should only trigger for graphs loaded from an older snapshot; `ancestors` on a seed → `[]`; `related` returning fewer than `k` after exclusions → return what is available; `load` on a missing directory → empty graph (cold start).

- **Inference / prediction procedure (runtime execution flow)** —
  1. `ConceptGraph` is the persistent, self-evolving artifact (reconstruction §0 line 14; §2 line 95 "self-evolving / continuously expand").
  2. `ancestors` feeds ancestor-path context into query formulation (Alg-7) and dedup disambiguation (Alg-5) — reconstruction §5 line 197.
  3. `related` + `nn_by_embedding` serve joint sampling (Alg-6) and dedup recall (Alg-5) — reconstruction §3 lines 152–153; §4 line 184.
  4. Graph is append-only (nodes/edges never removed), enabling snapshot sampling while Phase A grows it in the background — reconstruction §11 line 353.
  5. `save`/`load` make that background growth resumable: Phase A checkpoints after each expanded node, so a restart continues from the persisted frontier instead of re-paying the LLM/web cost of the whole graph — reconstruction §11 line 353 【推断】.

- **Appendix cross-check** — fields flagged 【推断】 (`embedding`, `depth`, `status`) are explicitly acknowledged as replaceable engineering completion in reconstruction §1 line 36 and §12 line 381. `related_edges`, `snapshot`, and `save`/`load` are likewise 【推断】 engineering completion: the source states the properties (persistent, append-only, resumable, "related combinations", agent identifies "equivalent or related" concepts) but names no storage for them. No conflict with 【原文】 DAG constraints — `related_edges` is deliberately kept OUT of the DAG so the coarse→fine invariant is untouched.

---

### Alg-4 — Phase A: agentic hierarchical concept-graph build (`build_concept_graph` + `expand_node`) 【原文为主】

- **File / function** — `→ §5 / kimi-k3/src/pipeline/phase_a_build.py::build_concept_graph, expand_node`.
- **Implemented in** — `kimi-k3/src/pipeline/phase_a_build.py`.
- **Paper citation** — reconstruction §3 lines 99–148; §2 lines 70–72; §9 Mermaid (Phase A subgraph).
- **Method hyperparameters**
  - `seed_concepts` (representative set) = `{CS/AI, Coding, Math, Physics, Chemistry, Biomedicine, Humanities}` — reconstruction §3 line 112 【原文 Fig.9】 (illustrative "如" list; configurable input, the method requires a non-empty coarse-grained seed set).
  - Frontier scheduling = FIFO queue; background/long-running, append-only — reconstruction §2 line 95; §11 line 353 【原文 self-evolving + 推断 queue】.
  - `budget` (expansion budget: `max_nodes`, `max_depth`, `max_expansions`, `wall_clock_s`; any one reached stops the loop) — `[UNRESOLVED — neither the paper nor the reconstruction states any budget; §3 line 116 says the loop "可无限后台运行"]` 【推断 — REQUIRED for a runnable/affordable implementation: each expansion costs `n_search_queries` web searches + 4 LLM calls, so an unbounded frontier neither terminates nor bounds spend. Defaults live in `config.local.py`; set them to `None` to recover the source's unbounded self-evolving behaviour.】
- **Implementation-ready pseudocode (REQUIRED)**:

  Faithful to reconstruction §3 lines 109–148; the `budget`, the candidate-vector reuse, and the explicit third dedup branch are 【推断】 additions marked inline.
  ```
  build_concept_graph(seed_concepts, ops, budget=None, store=None, graph=None):
      G, frontier = load_or_init(graph, store, seed_concepts)   # reuse the caller's graph, else resume from
                                                                # checkpoint, else cold start 【推断 §11 line 353】
      # cold start: for c in seed_concepts:
      #     n = ConceptNode(name=c, domain=c, depth=0, status=UNEXPLORED)
      #     n.embedding = ops.embed(c)                   # embed at creation, never later 【推断】
      #     G.add_node(n); frontier.push(n)
      while not frontier.empty() and not exhausted(budget, G):  # long-running background; self-evolving 【原文】
                                                                # budget guard, `budget=None` -> never exhausted,
                                                                # i.e. exactly §3 line 116's unbounded loop 【推断】
          node = frontier.pop()
          expand_node(G, node, frontier, ops)
          G.save(store)                                  # incremental checkpoint 【推断】
      return G

  expand_node(G, node, frontier, ops):
      node.status = EXPLORING
      # (1) multiple web searches -> evidence -> summary + keywords
      evidence    = agent_web_search(node.name, [a.name for a in G.ancestors(node.id)], ops)  # 【原文 §3 line 124】
      node.summary  = agent_summarize(evidence, ops)                                          # 【借鉴 §3 line 125】
      node.keywords = agent_extract_keywords(evidence, ops)                                   # 【原文 §3 line 126】
      node.embedding = ops.embed(node.name + " " + node.summary)   # REFRESH with the richer text 【推断 §1 line 49】
      # (2) atomicity -> stop this branch
      if agent_is_atomic(node, evidence, ops):                                                # 【原文 §3 line 129】
          node.status = ATOMIC; node.is_atomic = True; return
      # (3) propose finer children
      candidate_children = agent_propose_finer_concepts(node, evidence, ops)                  # 【原文 §3 line 134】
      for cand in candidate_children:
          # (4) dedup BEFORE adding — see Alg-5. The candidate vector is computed ONCE here and
          #     handed to both the recall and the new node, so no node is ever embedding-less. 【推断】
          cand_vec = ops.embed(cand.name + " " + cand.gloss)
          match = find_existing_node(G, cand, cand_vec, ops)                                  # 【原文 constraint ③】
          if isinstance(match, ConceptNode):
              G.add_edge(coarse=node.id, fine=match.id)        # EQUIVALENT -> reuse, DAG multi-parent 【原文】
              # not re-enqueued: match may already be EXPANDED/ATOMIC
          else:
              child = ConceptNode(name=cand.name, domain=node.domain, depth=node.depth+1,
                                  status=UNEXPLORED, embedding=cand_vec)
              G.add_node(child)
              G.add_edge(coarse=node.id, fine=child.id)        # 【原文: edge always coarse->fine】
              if isinstance(match, AttachUnder):               # judge said `match.parent` is COARSER than cand
                  G.add_edge(coarse=match.parent.id, fine=child.id)   # second parent -> DAG multi-parent 【原文 constraint ③】
              elif isinstance(match, AttachOver):              # judge said `match.child` is FINER than cand 【推断】
                  try_add_edge(G, coarse=child.id, fine=match.child.id)   # skip if it would create a cycle
              for r in match.related_ids if match else []:     # record RELATED verdicts as side-links 【推断】
                  G.related_edges.add(frozenset({child.id, r}))
              frontier.push(child)                             # 【原文: new nodes keep being explored】
      node.status = EXPANDED
  ```
  - Boundary conditions: `expand_node` on an ATOMIC node is a no-op; duplicate seed name → first wins, later skipped; `AttachUnder(parent)` / `AttachOver(child)` are the Alg-5 sentinels — **both still create the candidate node** (they say where else to hang it, not "drop it"); the `AttachUnder` edge can never cycle because `child` is brand new, while the `AttachOver` edge can, hence `try_add_edge` (log-and-skip on rejection); an exhausted budget → return the partial graph, never raise (Alg-14 keeps sampling from it).

- **Inference / prediction procedure (runtime execution flow)** —
  1. Seed nodes (depth 0) are enqueued (reconstruction §3 lines 111–114).
  2. Each `expand_node` is "one agent instance per node" doing multiple web searches, then summarize/keyword/embed (reconstruction §3 lines 122–127; §3 line 118).
  3. Atomic concepts stop the branch (reconstruction §3 lines 129–131).
  4. Non-atomic nodes propose finer concepts; each candidate is embedded once, deduped (Alg-5), and then either reused (edge only, no new node) or created with the edges the judge implies — `node→child` always, plus `parent→child` on `AttachUnder`, plus `child→existing` on `AttachOver`, plus any `RELATED` side-links (reconstruction §3 lines 133–148 + §3 line 158).
  5. Every created node carries an embedding immediately, so the very next candidate's Top-k recall can already see it — without this, sibling agents proposing the same concept both create it and 【原文 constraint ③ "minimize duplication"】 is silently violated for the whole frontier 【推断 ordering fix】.
  6. The expanded node is checkpointed (`G.save`) before the next pop, making the background job resumable (reconstruction §11 line 353).
  7. Loop continues until the frontier empties OR the 【推断】 budget is exhausted — graph grows in background, decoupled from the B–F sampling loop (reconstruction §2 line 95; §11 line 353).

- **Appendix cross-check** — the 5 原文 expansion constraints (§3 lines 101–106) are each mapped to a code line above; the 【推断】 queue/scheduling/budget/checkpoint glue is flagged advisory. The one place this plan departs from the reconstruction's literal code is the dedup branch structure: reconstruction §3 lines 138–147 writes `if match is not None: add_edge(...)`, which type-errors on its own `None_but_attach(c)` sentinel (line 158) and would drop the candidate entirely. The plan implements the sentinel's stated INTENT — "挂到已存在的更粗父下" = create the candidate and give it the coarser existing node as an additional parent — which is also what 【原文】 DAG multi-parent support exists for. No conflict with any 【原文】 constraint.

---

### Alg-5 — Phase A dedup subprocess (`find_existing_node`: vector recall + agent semantic judge) 【原文约束③ + 推断实现 — "本节最能体现 Kimi 与 WebSailor 的分野"】

- **File / function** — `→ §5 / kimi-k3/src/pipeline/phase_a_dedup.py::find_existing_node`.
- **Implemented in** — `kimi-k3/src/pipeline/phase_a_dedup.py`.
- **Paper citation** — reconstruction §3 lines 150–166 (dedup subprocess + Kimi-vs-WebSailor contrast); §11 line 354; §12 line 370.
- **Method hyperparameters**
  - `recall_k = 10` — reconstruction §3 line 153 【推断】 (`nn_by_embedding(..., k=10)`).
  - `agent_judge_relation` label set = `{EQUIVALENT, PARENT, CHILD, RELATED, NONE}` — reconstruction §3 line 156 【原文 constraint ③ + 推断】.
- **Implementation-ready pseudocode (REQUIRED)**:

  Faithful to reconstruction §3 lines 151–159; the vector is passed IN (computed once by Alg-4), and the `RELATED`/`CHILD` verdicts — which the reconstruction computes and discards — are carried back to the caller 【推断】.
  ```
  find_existing_node(G, cand, cand_vec, ops) -> ConceptNode | AttachUnder | AttachOver | Verdicts | None:
      # 1) vector recall Top-k nearest existing nodes (nn_by_embedding returns NODES, not indices — Alg-3.6)
      cands = G.nn_by_embedding(cand_vec, k=10)                                     # 【推断 §3 line 153】
      # 2) agent semantic judge with ancestor-path disambiguation
      related_ids = []
      attach_over = None
      for c in cands:
          rel = agent_judge_relation(cand, c, G, ops)   # {EQUIVALENT,PARENT,CHILD,RELATED,NONE}
          if rel == "EQUIVALENT":
              return c                                             # reuse existing node        【原文 constraint ③】
          if rel == "PARENT":                                      # c is COARSER than cand
              return AttachUnder(parent=c, related_ids=related_ids) # create cand, give it c as an extra parent
          if rel == "CHILD" and attach_over is None:               # c is FINER than cand       【推断】
              attach_over = c                                      # remember; keep scanning for an EQUIVALENT/PARENT
          if rel == "RELATED":
              related_ids.append(c.id)                             # non-hierarchical side-link 【推断】
      if attach_over is not None:
          return AttachOver(child=attach_over, related_ids=related_ids)
      return Verdicts(related_ids=related_ids) if related_ids else None   # genuinely new -> caller creates node
  ```
  - Sentinels (all pattern-matched by Alg-4; all except the bare `ConceptNode` mean "**create** the candidate"): `AttachUnder(parent, related_ids)` — also add `parent → cand`; `AttachOver(child, related_ids)` — also add `cand → child` if acyclic; `Verdicts(related_ids)` — new node plus side-links; `None` — plain new node. All sentinels expose `.related_ids` so Alg-4's loop can read it uniformly.
  - Precedence: `EQUIVALENT` (reuse) > `PARENT` (extra parent) > `CHILD` (extra child) > `RELATED` (side-link only). `EQUIVALENT` and `PARENT` short-circuit on first hit — recall is in descending cosine order, so the first hit is the closest; `CHILD` does not short-circuit, because a later recall may still be `EQUIVALENT` and reuse always wins.
  - Boundary conditions: empty graph or all-unembedded graph → `cands = []` → return `None`; multiple `PARENT` matches → first wins; the `AttachOver` edge is the only one that can create a cycle, and Alg-4 guards it with `try_add_edge`; a judge refusal propagates as an error (Alg-2 convention), it is never silently treated as `NONE`.

- **Inference / prediction procedure (runtime execution flow)** —
  1. Alg-4 embeds the candidate name+gloss once and passes the vector in (reconstruction §3 line 153).
  2. Recall Top-10 existing nodes by cosine similarity (reconstruction §3 line 153; §11 line 354 "向量召回 Top-k≈10").
  3. An agent judges equivalence / hypernymy / relatedness for each recall, using ancestor paths to disambiguate same-name concepts (reconstruction §3 lines 154–157; §11 line 354 "判等 prompt 要给祖先路径消歧").
  4. Result drives Kimi's "reuse-first, minimize duplication" behavior (reconstruction §3 lines 162–166) — the structural opposite of WebSailor's density-maximizing random walk.
  5. The `RELATED` verdicts become `G.related_edges`, which Alg-3's `related()` prefers over cosine when serving Phase B joint sampling — closing the loop between the paper's construction step ("identify equivalent **or related** concepts", paper §4.2.2) and its sampling step ("individually or in related combinations") 【推断 plumbing, 原文 endpoints】.

- **Appendix cross-check** — 【原文】 constraint ③ (dedup/reuse) is the requirement; the two-layer (vector + agent) implementation is 【推断】 per §3 line 150. The `CHILD` branch and the `RELATED` side-links are additions beyond the reconstruction's code, which computes those two labels and then discards them; both are tagged 【推断】 and can be disabled without touching any 【原文】 behaviour (disable → the code degenerates to the reconstruction's EQUIVALENT/PARENT-only form). No conflict.

---

### Alg-6 — Phase B: target-distribution node sampling (`sample_nodes`) 【原文】

- **File / function** — `→ §5 / kimi-k3/src/pipeline/phase_b_sample.py::sample_nodes`.
- **Implemented in** — `kimi-k3/src/pipeline/phase_b_sample.py`.
- **Paper citation** — reconstruction §4 lines 170–191; §0 line 16; §12 line 374.
- **Method hyperparameters**
  - `target_dist` (input distribution) — reconstruction §4 line 176 calls it the joint over `domains × granularity_by_depth × task_types` 【原文 "control granularity & coverage"】, but the pipeline only ever consumes **three independent marginals**: `domains` and `granularity_by_depth` here in Phase B, `task_types` later in Phase E (Alg-9). Implement it as three weight dicts, NOT a 3-D joint table 【推断 clarification】. Configurable input; the method requires it to be non-degenerate so sampling does not collapse to shallow nodes.
  - `p_joint` (Bernoulli probability of joint / related-combination sampling) = `0.4` default, inside the reconstruction's advisory `0.3–0.5` range (§11 line 356) 【推断 — the source gives only the range; the exact value is a config knob, not a paper constant】.
  - `related_k = random integer in [1, 3]` — reconstruction §4 line 184 【推断】.
- **Implementation-ready pseudocode (REQUIRED)**:

  Faithful to reconstruction §4 lines 175–188.
  ```
  sample_nodes(G, target_dist, rng) -> list[ConceptNode]:       # -> Fig.9 "Keyword Set"
      domain       = sample(target_dist.domains)                # coverage: across domains      【原文】
      granularity  = sample(target_dist.granularity_by_depth)   # granularity: depth-weighted    【原文】
      anchor = weighted_pick(G.nodes, filter=(domain, granularity))
      if rng.bernoulli(p_joint):                                # related combinations            【原文】
          k = rng.randint(1, 3)
          related = G.related(anchor.id, k)                     # semantic nbrs / siblings / cross-domain
          node_set = [anchor] + related                         # -> joint keyword group (e.g. RoPE + GPU kernel)
      else:
          node_set = [anchor]                                   # single node                     【原文】
      return node_set
  ```
  - Boundary conditions: no node matches `(domain, granularity)` → relax granularity one level, then re-draw `(domain, granularity)` up to `max_resample` times, then fall back to an unfiltered weighted pick; **never raise** — a transient filter miss (e.g. a depth the background Phase A has not reached yet) must not kill a long-running job 【推断】. `G.related` returns fewer than `k` → return what is available. Empty graph → return `[]`, and Alg-14 waits for Phase A rather than synthesizing.

- **Inference / prediction procedure (runtime execution flow)** —
  1. Sample a domain and a granularity (depth) from `target_dist` (reconstruction §4 lines 177–178).
  2. `weighted_pick` an anchor node among nodes matching both (reconstruction §4 line 180).
  3. With probability `p_joint`, augment with `k ∈ [1,3]` related nodes via `ConceptGraph.related` (reconstruction §4 lines 183–185) → joint keyword set; otherwise single node (reconstruction §4 line 187).
  4. Motivation (cite): fine-grained sampling surfaces specialized/under-represented knowledge; cross-concept sampling expands coverage and forces combinatorial/cross-type tasks (reconstruction §4 line 191).

- **Appendix cross-check** — `target_dist`, `p_joint`, `related_k`, and the depth field are 【推断】/config (reconstruction §12 line 381); the single-vs-related and granularity-sampling requirements are 【原文】. No conflict.

---

### Alg-7 — Phase C: keyword + ancestor-context → web query (`formulate_queries`) 【原文】

- **File / function** — `→ §5 / kimi-k3/src/pipeline/phase_c_query.py::formulate_queries`.
- **Implemented in** — `kimi-k3/src/pipeline/phase_c_query.py`.
- **Paper citation** — reconstruction §5 lines 195–211; §12 line 375; §11 line 357.
- **Method hyperparameters**
  - Ancestor-path join separator = `" > "` — reconstruction §5 line 203 【原文】 (formatting constant, e.g. `"CS/AI > Deep Learning > Positional Encoding"`).
- **Implementation-ready pseudocode (REQUIRED)**:

  Faithful to reconstruction §5 lines 200–210.
  ```
  formulate_queries(G, node_set, ops) -> list[str]:
      queries = []
      for n in node_set:
          anc_ctx = " > ".join(a.name for a in G.ancestors(n.id))      # disambiguation context 【原文】
          base_kw = n.keywords or [n.name]
          for kw in base_kw:
              queries.append(f"{kw} ({anc_ctx})")                      # keyword + ancestor path  【原文】
      if len(node_set) > 1:                                            # joint sample -> cross query
          queries.append(agent_compose_cross_query(node_set, G, ops))  # 【借鉴 §5 line 209】
      return queries
  ```
  - Boundary conditions: seed node (no ancestors) → `anc_ctx = ""` → query is just the keyword; empty `keywords` → fall back to `[n.name]` (reconstruction §5 line 204).

- **Inference / prediction procedure (runtime execution flow)** —
  1. For each sampled node, join its ancestor names with `" > "` into a disambiguation context (reconstruction §5 line 203; motivation §5 line 197 — "Transformer" under CS/AI vs under electrical engineering).
  2. Emit one query per node keyword, suffixed with the ancestor context (reconstruction §5 line 207).
  3. For multi-node sets, append a single cross-concept query so retrieved material jointly covers all nodes (reconstruction §5 lines 208–209).
  4. Outputs feed Phase D retrieval (reconstruction §2 line 80).

- **Appendix cross-check** — keyword+ancestor assembly is 【原文】; `agent_compose_cross_query` is 【借鉴】. No conflict.

---

### Alg-8 — Phase D: real-web material retrieval (`retrieve_materials`) 【原文 + 借鉴 WebSailor search/visit tooling】

- **File / function** — `→ §5 / kimi-k3/src/pipeline/phase_d_retrieve.py::retrieve_materials, dedup_by_url`.
- **Implemented in** — `kimi-k3/src/pipeline/phase_d_retrieve.py`.
- **Paper citation** — reconstruction §6 lines 215–229; §0 line 16; §12 line 376.
- **Method hyperparameters**
  - `web_search_topk = 10` — reconstruction §6 line 221 【借鉴】.
  - `material types = {academic, blog, code_repo}` — reconstruction §6 line 227 【原文 Fig.9】.
- **Implementation-ready pseudocode (REQUIRED)**:

  Faithful to reconstruction §6 lines 220–228.
  ```
  retrieve_materials(queries, ops) -> list[Material]:
      hits = ops.searcher.search(queries, topk=10)                 # 【借鉴 WebSailor Search, multi-query, top-10】
      materials = []
      for h in dedup_by_url(hits):                                 # deterministic util
          full = ops.fetcher.fetch(h.url)                          # 【借鉴 WebSailor Visit + Jina full text】
          doc  = ops.summarizer.summarize_to_goal(full, goal=h.query)   # goal-directed summary
          doc.type = ops.summarizer.classify(h.url, full.markdown)      # academic | blog | code_repo  【原文 Fig.9】
          doc.query = h.query
          doc.image_urls = scan_image_urls(full.markdown)               # deterministic markdown scan 【推断】
          materials.append(doc)
      return materials

  dedup_by_url(hits) -> list[SearchHit]:        # deterministic; keep first occurrence per URL
      seen = set(); out = []
      for h in hits:
          if h.url in seen: continue
          seen.add(h.url); out.append(h)
      return out

  scan_image_urls(markdown) -> list[str]:       # deterministic; `![alt](url)` + bare <img src=...>
      ...                                       # populates Material.image_urls, read by Alg-9 + Alg-12 【推断】
  ```
  - Boundary conditions: fetch non-2xx → skip that hit (logged), continue; empty markdown → `summarize_to_goal` returns an empty summary and `classify` is still called (it is an LLM structured-output call per Alg-1, given the URL plus whatever markdown exists — there is no separate URL-heuristic path); all hits fail → return `[]`, and Alg-9's `feasible_types` then falls back to `Knowledge`, whose synthesizer returns a `RejectedTask` that Phase F drops.

- **Inference / prediction procedure (runtime execution flow)** —
  1. Multi-query web search returns up to `topk=10` hits per query (reconstruction §6 line 221).
  2. URL-deduplicate hits (deterministic).
  3. Fetch full content per URL via the Jina-Reader fetcher (reconstruction §6 line 223).
  4. Goal-directed summarization scopes each doc to the originating query (reconstruction §6 line 224).
  5. Classify each material as `academic` / `blog` / `code_repo` (reconstruction §6 line 227; Fig.9 material types).
  6. Scan the markdown for image/chart URLs into `Material.image_urls`, so Vision feasibility (Alg-9) and image extraction (Alg-12) read a field instead of re-parsing — this also keeps the dependency direction clean (Phase D → Phase E, never the reverse) 【推断】.
  7. Outputs feed Phase E task-type choice (reconstruction §2 line 83).

- **Appendix cross-check** — retrieval of real materials + the 3 material types are 【原文】/Fig.9; the search+visit+Jina+summarize tool mechanics are 【借鉴 WebSailor】. No conflict.

---

### Alg-9 — Phase E: per-instance task-type choice + synthesis dispatch (`choose_task_type`, `synthesize_task`) 【原文骨架 + 推断 feasibility routing】

- **File / function** — `→ §5 / kimi-k3/src/pipeline/phase_e_dispatch.py::choose_task_type, synthesize_task, feasible_types`.
- **Implemented in** — `kimi-k3/src/pipeline/phase_e_dispatch.py`; `kimi-k3/src/tasks.py` (task-type union).
- **Paper citation** — reconstruction §7 lines 233–251; §0 line 16; §12 lines 377–378.
- **Method hyperparameters**
  - `task_types = {Coding, Knowledge, Vision, ...}` — reconstruction §7 line 235 【原文 Fig.9】 (open set; the 3 synthesizers in Alg-10/11/12 are implemented, "..." is extensible).
- **Implementation-ready pseudocode (REQUIRED)**:

  Faithful to reconstruction §7 lines 238–251.
  ```
  choose_task_type(node_set, materials, target_dist, rng) -> str:
      feas = feasible_types(materials)                  # code_repo present -> Coding feasible;
                                                       # text-only -> Knowledge; images/charts -> Vision
      return weighted_choice(target_dist.task_types, feasibility=feas)   # 【原文 + 推断 §7 line 240-241】

  synthesize_task(task_type, node_set, materials, G, ops) -> Task:
      if task_type == "Knowledge": return synth_knowledge_qa(node_set, materials, G, ops)   # Alg-10
      if task_type == "Coding":    return synth_coding_task(node_set, materials, G, ops)    # Alg-11
      if task_type == "Vision":    return synth_vision_task(node_set, materials, G, ops)    # Alg-12
      raise UnsupportedTaskType(task_type)

  feasible_types(materials) -> set[str]:        # 【推断 §7 line 239】
      types = {m.type for m in materials}
      out = set()
      if "code_repo" in types: out.add("Coding")
      if types & {"academic","blog"}: out.add("Knowledge")
      if any(m.image_urls for m in materials): out.add("Vision")   # == Material.has_images_or_charts (Alg-1)
      return out or {"Knowledge"}               # always at least Knowledge-feasible
  ```
  - **Feasibility is authoritative HERE, not in the synthesizers.** `feasible_types` is the single gate that decides whether a type may be chosen; the `RejectedTask` returns inside Alg-10/11/12 are a defensive second line for the case where the materials pass the coarse type check but turn out unusable (e.g. `code_repo` present but no extractable spec). Phase F drops any `RejectedTask` 【推断 — the reconstruction states neither mechanism】.
  - Boundary conditions: infeasible chosen type (empty materials of needed type) → `weighted_choice` must respect `feasibility`; if `feas` is empty, default to `Knowledge` (text-grounded); unsupported type → raise `UnsupportedTaskType`; a synthesizer returning `RejectedTask` is passed through unchanged to Phase F (never raised, never retried here).

- **Inference / prediction procedure (runtime execution flow)** —
  1. `choose_task_type` picks exactly ONE task type per instance, constrained by material feasibility and the target task-type distribution (reconstruction §7 line 235 "choose one task type per instance"; §7 line 239).
  2. `synthesize_task` dispatches to the matching synthesizer (reconstruction §7 lines 243–250).
  3. Each synthesizer returns a typed task object (Alg-10/11/12) consumed by Phase F.

- **Appendix cross-check** — "choose one type per instance" and the multi-type synthesizer agent are 【原文】; the feasibility routing is 【推断】. No conflict.

---

### Alg-10 — Knowledge / information-retrieval QA synthesizer (`synth_knowledge_qa` + `build_local_fact_graph` + `obfuscate`) 【借鉴 WebSailor SailorFog-QA, documented in source】

- **File / function** — `→ §5 / kimi-k3/src/pipeline/phase_e_knowledge.py::synth_knowledge_qa, build_local_fact_graph, obfuscate`.
- **Implemented in** — `kimi-k3/src/pipeline/phase_e_knowledge.py`; `kimi-k3/src/tasks.py::QATask`.
- **Paper citation** — reconstruction §7.1 lines 253–269; §11 line 358; §12 line 378.
- **Method hyperparameters**
  - Obfuscation policy table (applied by the `obfuscate` LLM rewrite) — reconstruction §7.1 line 265 【借鉴 WebSailor】:
    - `date → fuzzy time period` (e.g. "early 2010s").
    - `proper name → initial / side-description` (e.g. "an institution founded by someone whose surname starts with F").
    - `quantity → qualitative` (e.g. "market share under 1%").
  - No scalar knobs; the obfuscation is a prompted LLM rewrite with the above policy.
- **Implementation-ready pseudocode (REQUIRED)**:

  Faithful to reconstruction §7.1 lines 258–266.
  ```
  synth_knowledge_qa(node_set, materials, G, ops) -> QATask:
      # 1) extract fact triples / relations from material (== WebSailor subgraph)  【借鉴 §7.1 line 260】
      facts    = agent_extract_facts(node_set, materials, ops)
      subgraph = build_local_fact_graph(facts)        # concept graph is the skeleton/entry; fact graph is the QA material
      # 2) propose (question, answer) from the local fact graph                        【借鉴 §7.1 line 263】
      q, a = agent_write_qa(subgraph, ops)
      # 3) information obfuscation: precise -> fuzzy, raising initial uncertainty      【借鉴 WebSailor §7.1 line 265】
      q = obfuscate(q, ops)
      return QATask(question=q, answer=a, evidence=materials)

  build_local_fact_graph(facts: list[Fact]) -> FactGraph:        # deterministic builder
      # nodes = entities appearing in facts; edges = (s,p,o) triples
      ...

  obfuscate(question: str, ops) -> str:                         # LLM rewrite per the policy table
      return ops.llm.chat(OBFUSCATION_PROMPT.format(question=question),
                          response_format=ObfuscatedQuestion)
  ```
  - Boundary conditions: no facts extracted (or empty `materials`) → return `RejectedTask(reason="no_facts", node_set=..., task_type="Knowledge")` — a real type from `tasks.py`, part of the `Task` union, which `quality_gate` rejects on sight 【推断】; `obfuscate` must preserve answerability (the answer `a` still resolves the obfuscated `q`) — Phase F re-checks groundedness/solvability.

- **Inference / prediction procedure (runtime execution flow)** —
  1. Extract fact triples from the retrieved material (reconstruction §7.1 line 260) — the concept graph is the entry point, the fact graph is the actual QA substrate.
  2. Author a multi-hop `(question, answer)` from the local fact graph (reconstruction §7.1 line 263).
  3. Obfuscate the question per the WebSailor policy table to raise initial uncertainty (reconstruction §7.1 line 265).
  4. Return `QATask(question, answer, evidence=materials)` (reconstruction §7.1 line 266) for Phase F.
  5. Alignment note: the persistent concept graph replaces WebSailor's per-question temporary random-walk graph, but the "extract entities/relations → write QA → obfuscate" back-half is reused verbatim (reconstruction §7.1 line 269).

- **Appendix cross-check** — wholly 【借鉴 WebSailor SailorFog-QA Appendix A.2】 as documented; the reconstruction flags the obfuscation table and fact-graph mechanics as borrowed (§12 line 381). No conflict.

---

### Alg-11 — Coding task synthesizer (`synth_coding_task` + `pick_code_materials`) 【原文 "coding domain" + 推断 verifier wiring】

- **File / function** — `→ §5 / kimi-k3/src/pipeline/phase_e_coding.py::synth_coding_task, pick_code_materials`.
- **Implemented in** — `kimi-k3/src/pipeline/phase_e_coding.py`; `kimi-k3/src/tasks.py::CodingTask`.
- **Paper citation** — reconstruction §7.2 lines 271–281; §11 line 359; §12 line 378.
- **Method hyperparameters**
  - `sandbox = True` on produced `CodingTask` — reconstruction §7.2 line 280 【推断】 (verifier executes tests in a sandbox).
- **Implementation-ready pseudocode (REQUIRED)**:

  Faithful to reconstruction §7.2 lines 276–280.
  ```
  synth_coding_task(node_set, materials, G, ops) -> CodingTask:
      repo_ctx = pick_code_materials(materials)                       # materials of type == "code_repo"
      spec     = agent_write_coding_problem(node_set, repo_ctx, ops)  # function / module / optimization objective
      tests    = agent_generate_verifiable_tests(spec, repo_ctx, ops) # executable tests + reference impl -> verifiable reward 【呼应 §4.2.3/§4.2.4】
      return CodingTask(spec=spec, tests=tests, sandbox=True)

  pick_code_materials(materials) -> list[Material]:                   # deterministic filter
      return [m for m in materials if m.type == "code_repo"]
  ```
  - Boundary conditions: no `code_repo` material → `feasible_types` (Alg-9) should already have excluded Coding; if this synthesizer is reached anyway, return `RejectedTask(reason="no_code_material", task_type="Coding")` rather than fabricating a spec 【推断】; tests must be executable (Phase F runs `verifier_valid`).

- **Inference / prediction procedure (runtime execution flow)** —
  1. Select `code_repo`-typed materials (reconstruction §7.2 line 277).
  2. Author a coding problem spec (function/module/optimization objective) grounded in the repo context (reconstruction §7.2 line 278).
  3. Generate executable tests / reference implementation for verifiable reward (reconstruction §7.2 line 279).
  4. Return `CodingTask(spec, tests, sandbox=True)` (reconstruction §7.2 line 280).

- **Appendix cross-check** — coding-domain coverage and code-repo material are 【原文】/Fig.9; the verifier/sandbox wiring is 【推断】 motivated by §4.2.3/§4.2.4 verifiability (out of scope to implement, only referenced). No conflict.

---

### Alg-12 — Vision task synthesizer (`synth_vision_task` + `extract_images_charts`) 【原文 lists Vision + 推断 verifier wiring】

- **File / function** — `→ §5 / kimi-k3/src/pipeline/phase_e_vision.py::synth_vision_task, extract_images_charts`.
- **Implemented in** — `kimi-k3/src/pipeline/phase_e_vision.py`; `kimi-k3/src/tasks.py::VisualReasoningTask`.
- **Paper citation** — reconstruction §7.3 lines 283–293; §11 line 359; §12 line 378.
- **Method hyperparameters**
  - `verifier = ops.code_exec_verifier` on produced `VisualReasoningTask` — reconstruction §7.3 line 292 【呼应 §4.2.3】; the callable is a config-injected `Ops` field (Alg-1), `[UNRESOLVED — no sandbox implementation is in scope; §4.2.3's visual-reasoning environment is referenced, not implemented]`.
- **Implementation-ready pseudocode (REQUIRED)**:

  Faithful to reconstruction §7.3 lines 288–292.
  ```
  synth_vision_task(node_set, materials, G, ops) -> VisualReasoningTask:
      imgs = extract_images_charts(materials)                        # images / charts from material markdown
      if not imgs:
          return RejectedTask(reason="no_images", task_type="Vision")          # 【推断】
      return VisualReasoningTask(
          images=imgs,
          question=agent_write_visual_q(node_set, imgs, ops),        # multi-step verifiable visual reasoning
          verifier=ops.code_exec_verifier)                           # crop/scale/transform + code-exec verification 【呼应 §4.2.3】
                                                                     # injected via Ops (Alg-1), not a free variable

  extract_images_charts(materials) -> list[Image]:                   # deterministic; reads Material.image_urls
      # Phase D already scanned the fetched markdown (Alg-8 scan_image_urls); this wraps the URLs as Image records
      ...
  ```
  - Boundary conditions: no images/charts → `RejectedTask` (Alg-9's `feasible_types` should have excluded Vision first); `ops.code_exec_verifier` is a callable injected from `config.local.py` through `build_ops` — when it is `None`, `verifier_valid` (Alg-13) fails the task with a descriptive reason instead of the pipeline emitting an unverifiable Vision task (same injectable convention as Alg-1's search backend: loud, never silent).

- **Inference / prediction procedure (runtime execution flow)** —
  1. Extract images/charts from material (reconstruction §7.3 line 289).
  2. Author a multi-step verifiable visual-reasoning question over them (reconstruction §7.3 line 291).
  3. Attach a code-execution verifier (crop/scale/transform + code execution) consistent with §4.2.3's visual-reasoning environment (reconstruction §7.3 lines 285, 292).
  4. Return `VisualReasoningTask` for Phase F.

- **Appendix cross-check** — Vision is a 【原文】 task type; the specific verifier mechanics are 【推断】 aligned to §4.2.3 (referenced, not implemented). No conflict.

---

### Alg-13 — Phase F: quality / verifiability gate (`quality_gate`) 【推断, 呼应全章 "robustly verifiable"】

- **File / function** — `→ §5 / kimi-k3/src/pipeline/phase_f_gate.py::quality_gate, is_grounded, is_solvable, is_trivial_or_leaked, verifier_valid`.
- **Implemented in** — `kimi-k3/src/pipeline/phase_f_gate.py`.
- **Paper citation** — reconstruction §8 lines 297–308; §11 line 359; §12 line 381 (flagged 推断).
- **Method hyperparameters**
  - The four checks are policy predicates, not scalars (reconstruction §8 lines 303–306). No numeric knobs.
- **Implementation-ready pseudocode (REQUIRED)**:

  Faithful to reconstruction §8 lines 302–307. The `ops` argument is a 【推断】 addition: three of the four predicates are LLM judges and cannot run without a client — the reconstruction's bare `quality_gate(task)` elides the plumbing it also elides everywhere else.
  ```
  quality_gate(task, ops) -> bool:
      if isinstance(task, RejectedTask): return False  # synthesizer already declined (Alg-10/11/12)  【推断】
      if not is_grounded(task, ops):     return False  # answer traceable in material -> anti-hallucination
      if not is_solvable(task, ops):     return False  # a feasible solution trajectory exists
      if is_trivial_or_leaked(task, ops):return False  # not one-step-lookup / no answer leakage (esp. Knowledge)
      if not verifier_valid(task, ops):  return False  # verifier (rule / LLM / code-exec) can score
      return True
  ```
  - `is_grounded(task, ops)` — for `QATask`, the answer must be supported by `task.evidence`; for `CodingTask`, the spec must trace to repo material; for `VisualReasoningTask`, the question must reference extracted images. LLM judge over the material.
  - `is_solvable(task, ops)` — an LLM judge (`ops.llm`) confirms a feasible solution trajectory exists.
  - `is_trivial_or_leaked(task, ops)` — rejects one-step-lookup answers and detected answer leakage in the question/evidence. LLM judge + deterministic substring check of the answer against the obfuscated question.
  - `verifier_valid(task, ops)` — deterministic, no LLM: `CodingTask.tests` non-empty and executable; `VisualReasoningTask.verifier is not None` (i.e. `ops.code_exec_verifier` was wired); `QATask` answer non-empty and unique.
  - Boundary conditions: each predicate must be total (never raise on a well-formed task); a predicate that cannot be evaluated → return `False` (conservative drop); the gate takes the `Ops` bundle rather than a bare client so `phase_f_gate.py` depends on `interfaces.py`, never on the concrete `llm_client.py` (keeps the locked pluggable-client architecture intact).

- **Inference / prediction procedure (runtime execution flow)** —
  1. `RejectedTask`s from the synthesizers are dropped immediately; every other synthesized task passes through the four predicates in order (reconstruction §8 lines 303–306).
  2. Groundedness prevents hallucination; solvability ensures a solution exists; the trivial/leak check protects Knowledge QA; verifier-validity ensures the task is "robustly verifiable" (reconstruction §8 line 299 — whole chapter §4.2.3–§4.2.7 emphasis).
  3. Only tasks passing ALL four enter the training-task pool (reconstruction §2 lines 90–91).

- **Appendix cross-check** — Phase F is entirely 【推断】 (reconstruction §8 line 297 "原文本节没细写过滤"); it is the conservative reading of the chapter-wide verifiability requirement. Flagged advisory/replaceable. No conflict.

---

### Alg-14 — Top-level orchestration (`kg_guided_task_synthesis`): Phase A background self-evolution + Phase B–F sample–synthesize loop 【原文骨架】

- **File / function** — `→ §5 / kimi-k3/src/pipeline/pipeline.py::kg_guided_task_synthesis`; `→ §5 / kimi-k3/src/main.py` (entrypoint wiring).
- **Implemented in** — `kimi-k3/src/pipeline/pipeline.py`; `kimi-k3/src/main.py`.
- **Paper citation** — reconstruction §2 lines 65–95; §0 line 14; §9 Mermaid (full flow); §11 lines 351–353; §12 lines 367–379.
- **Method hyperparameters**
  - `N_tasks` (target task count, input) — reconstruction §2 lines 70, 75 (loop termination `while len(tasks) < N_tasks`). Configurable input, not a fixed constant.
  - Phase A / B–F decoupling = queue/DB snapshot; Phase A append-only background, B–F sample from current snapshot — reconstruction §2 line 95; §11 line 353 【原文 self-evolving + 推断 decoupling】.
  - `min_nodes_before_sampling` (warm-up: how many nodes the graph must hold before Phase B starts drawing) and `max_consecutive_drops` (Phase-F drop cap) — `[UNRESOLVED — neither value is stated anywhere in the source]` 【推断 guards】.
- **Implementation-ready pseudocode (REQUIRED)**:

  Faithful to reconstruction §2 lines 70–92. The two 【推断】 departures from the source's literal code are marked inline: Phase A runs **concurrently** (the source's `build_concept_graph` is an unbounded `while not frontier.empty()`, so calling it synchronously would never reach Phase B), and the loop carries a drop cap.
  ```
  kg_guided_task_synthesis(seed_concepts, target_dist, N_tasks, ops, budget, store=None):
      # ===== Phase A: build / continuously evolve the concept graph (offline, long-running) =====  【原文】
      G = ConceptGraph.load(store)                                 # resume if a checkpoint exists 【推断 §11 line 353】
      phase_a = start_background(build_concept_graph,              # Alg-4; append-only, self-evolving 【原文 §2 line 95】
                                 seed_concepts, ops, budget, store, graph=G)
      wait_until(lambda: len(G.nodes) >= min_nodes_before_sampling or phase_a.done())   # warm-up 【推断】
      # (single-process alternative: run Alg-4 to `budget` first, then loop — same code, sequential schedule)
      tasks, drops = [], 0
      while len(tasks) < N_tasks:
          snapshot = G.snapshot()                                  # consistent read view, not a deep copy 【推断 decoupling】
          # ===== Phase B: sample nodes per target distribution (single or related combination) ===== 【原文】
          node_set = sample_nodes(snapshot, target_dist, ops.rng)  # Alg-6  -> Fig.9 "Keyword Set"
          # ===== Phase C: keywords + ancestor context -> web query =====                              【原文】
          queries  = formulate_queries(snapshot, node_set, ops)    # Alg-7
          # ===== Phase D: retrieve real web material =====                                           【原文】
          materials = retrieve_materials(queries, ops)             # Alg-8 -> academic / blog / code_repo
          # ===== Phase E: choose ONE task type and synthesize =====                                   【原文】
          task_type = choose_task_type(node_set, materials, target_dist, ops.rng)   # Alg-9
          task      = synthesize_task(task_type, node_set, materials, snapshot, ops) # Alg-10/11/12
          # ===== Phase F: quality / verifiability gate =====                                          【推断】
          if quality_gate(task, ops):                                               # Alg-13
              tasks.append(task); drops = 0
          else:
              drops += 1
              if drops >= max_consecutive_drops: raise SynthesisStalled(...)        # loud, not silent 【推断】
      phase_a.stop()                                               # graph stays on disk for the next run
      return tasks
  ```
  - Boundary conditions: Phase A runs as a concurrent thread/process appending to the shared `ConceptGraph`, and the B–F loop reads a consistent snapshot to avoid mid-expansion races (reconstruction §11 line 353); because Phase A is append-only, a snapshot can never observe a deletion. Empty `node_set` (graph still too small) → skip the iteration and wait on Phase A rather than counting a drop. Empty `materials` → `feasible_types` falls back to `Knowledge`, the synthesizer returns `RejectedTask`, Phase F drops it, and the drop cap eventually raises `SynthesisStalled` — the loop can never spin silently forever. If `budget` exhausts Phase A while `len(tasks) < N_tasks`, the loop keeps sampling from the finished graph (this is legitimate: the graph is reusable across batches by construction).

- **Inference / prediction procedure (runtime execution flow)** —
  1. Phase A constructs and continuously expands the persistent hierarchical concept DAG in the background (reconstruction §2 lines 71–72; §2 line 95 "self-evolving").
  2. The B–F loop samples nodes from the current snapshot per `target_dist` (Phase B, reconstruction §2 lines 76–77).
  3. Formulates queries from keywords + ancestor context (Phase C, §2 lines 79–80).
  4. Retrieves real web materials (Phase D, §2 lines 82–83).
  5. Chooses one task type and synthesizes via the matching synthesizer (Phase E, §2 lines 85–87).
  6. Filters through the quality/verifiability gate (Phase F, §2 lines 89–91), which also absorbs the synthesizers' `RejectedTask`s.
  7. Loop terminates when `len(tasks) >= N_tasks` (§2 line 75), or raises `SynthesisStalled` after `max_consecutive_drops` 【推断】.
  8. Across runs, the checkpointed graph is reloaded rather than rebuilt, which is what makes the graph "持久 / 跨 batch 复用" in the reconstruction's §0 comparison table (line 22) real rather than nominal 【推断 §11 line 353】.

- **Appendix cross-check** — Phase A and the B–F skeleton are 【原文】; the background scheduling, snapshot-decoupling, warm-up, drop-cap, and checkpoint/resume are 【推断】 (reconstruction §2 line 95; §11 line 353). No conflict: with the 【推断】 guards disabled (`budget=None`, no warm-up, no cap) the code reduces exactly to reconstruction §2 lines 70–92.

---

## §5 — Implementation order

> Package `__init__.py` markers (`kimi-k3/src/__init__.py`, `operators/__init__.py`, `graph/__init__.py`, `pipeline/__init__.py`) are trivial package markers included alongside their first sibling file and not listed separately. Files are grouped into 4 phases; within a phase, ordered by dependency. All file paths are relative to the paper folder, i.e. `kimi-k3/src/...`.

#### Phase 1 — Config + operator stack (interfaces & default clients)

`kimi-k3/src/config.py`
- **Purpose** — config module that reads `config.local.py` (gitignored) and exposes `api_key`, `base_url`, `llm_model`, `embed_model`, `jina_reader_base`, `fetch_timeout`, `search_backend`, the default `seed_concepts` / `target_dist` placeholders, and the 【推断】 runtime knobs introduced by §2: `graph_store_dir` (checkpoint path, Alg-3/Alg-4), `budget{max_nodes, max_depth, max_expansions, wall_clock_s}` (Alg-4), `p_joint = 0.4` and `max_resample` (Alg-6), `min_nodes_before_sampling` / `max_consecutive_drops` (Alg-14), `code_exec_verifier` (callable or `None`, Alg-12), and `seed` (RNG seed, default 0, wired into `Ops.rng` by `main.py` for deterministic Alg-6/Alg-14 sampling). No hardcoded keys or absolute paths; matches the repo convention (`kimi-k2-agentci-tool-data-synthesis/2407.03502_AgentInstruct/config.local.py`).
- **Public interface** — `load_config() -> Config`; `Config` dataclass with the fields above; missing-key/URL → empty string and the dependent default client raises a descriptive error at construction. Every 【推断】 knob defaults to the value cited in its §2 entry and may be set to `None` to recover the source's unbounded behaviour.
- **Depends on** — none.
- **Consumed by** — every operator default client and `main.py`.
- **Plan references** — `§1 / openai, httpx` (substrate whose keys/URLs it carries).

`kimi-k3/src/operators/interfaces.py`
- **Purpose** — `Protocol`/`ABC` definitions for `LLMClient`, `Embedder`, `WebSearcher`, `WebFetcher`, `MaterialSummarizer`, plus the shared dataclasses `SearchHit`, `FetchedDoc`, `Material` (incl. `image_urls` + the derived `has_images_or_charts`), **and the `Ops` bundle** that every operator and phase receives. `Ops` is declared here — not in `main.py` — because all 17 downstream modules type-annotate it and none of them may import the entrypoint.
- **Public interface** — `LLMClient.chat(...)`, `Embedder.embed(...)`, `WebSearcher.search(queries, topk)`, `WebFetcher.fetch(url)`, `MaterialSummarizer.summarize_to_goal(doc, goal)` / `.classify(url, markdown)`; `Ops{llm, embedder, searcher, fetcher, summarizer, code_exec_verifier, rng}` with the delegate `Ops.embed(text)`.
- **Depends on** — none (pure typing; `pydantic` for dataclasses).
- **Consumed by** — all default-client files, `agent_ops.py`, every pipeline phase, `main.py` (constructs `Ops`).
- **Plan references** — `§2 / Alg-1`.

`kimi-k3/src/operators/llm_client.py`
- **Purpose** — OpenAI-compatible `OpenAILLMClient(LLMClient)` (chat + structured output via `.parse`) and `OpenAIEmbedder(Embedder)` (`embeddings.create`), sharing one `openai.OpenAI` client built from config.
- **Public interface** — `OpenAILLMClient(config)`, `OpenAIEmbedder(config)`; `.chat(messages, *, response_format, temperature, tools)`, `.embed(text_or_list)`.
- **Depends on** — `config.py`, `interfaces.py`.
- **Consumed by** — `summarizer.py`, `agent_ops.py`, `main.py`.
- **Plan references** — `§1 / openai, pydantic`; `§2 / Alg-1`.

`kimi-k3/src/operators/web_fetcher.py`
- **Purpose** — Jina-Reader-style `JinaReaderWebFetcher(WebFetcher)` that GETs `JINA_READER_BASE + url` via `httpx` and returns page markdown.
- **Public interface** — `JinaReaderWebFetcher(config).fetch(url) -> FetchedDoc`.
- **Depends on** — `config.py`, `interfaces.py`, `httpx`.
- **Consumed by** — `phase_d_retrieve.py`, `main.py`.
- **Plan references** — `§1 / httpx`; `§2 / Alg-1`.

`kimi-k3/src/operators/web_searcher.py`
- **Purpose** — pluggable `WebSearcher` default; `DefaultWebSearcher` issues `httpx` calls against a configurable search backend and returns `SearchHit` lists; raises descriptively when no backend is configured.
- **Public interface** — `DefaultWebSearcher(config).search(queries, topk=10) -> list[SearchHit]`.
- **Depends on** — `config.py`, `interfaces.py`, `httpx`.
- **Consumed by** — `phase_d_retrieve.py`, `agent_ops.py` (`agent_web_search`).
- **Plan references** — `§1 / httpx`; `§2 / Alg-1`.

`kimi-k3/src/operators/summarizer.py`
- **Purpose** — `LLMMaterialSummarizer(MaterialSummarizer)` built on an `LLMClient`; goal-directed summary + `{academic, blog, code_repo}` classification.
- **Public interface** — `.summarize_to_goal(doc, goal) -> Material`, `.classify(url, markdown) -> str`.
- **Depends on** — `interfaces.py`, `llm_client.py`.
- **Consumed by** — `phase_d_retrieve.py`.
- **Plan references** — `§1 / openai`; `§2 / Alg-1`.

`kimi-k3/src/operators/vector_recall.py`
- **Purpose** — `embed(text, embedder)` and `nn_by_embedding(matrix, query_vec, k)` (numpy cosine Top-k over an in-memory matrix).
- **Public interface** — `embed(text, embedder) -> list[float]`; `nn_by_embedding(matrix: ndarray, query_vec: list[float], k: int) -> list[int]`.
- **Depends on** — `interfaces.py` (`Embedder`), `numpy`.
- **Consumed by** — `graph/concept_graph.py`, `phase_a_dedup.py`.
- **Plan references** — `§1 / numpy`; `§2 / Alg-1`.

`kimi-k3/src/operators/agent_ops.py`
- **Purpose** — all `agent_*` operators (Alg-2 catalog) as prompt-wrappers over the `Ops` bundle: `agent_web_search`, `agent_summarize`, `agent_extract_keywords`, `agent_is_atomic`, `agent_propose_finer_concepts`, `agent_judge_relation`, `agent_compose_cross_query`, `agent_extract_facts`, `agent_write_qa`, `agent_write_coding_problem`, `agent_generate_verifiable_tests`, `agent_write_visual_q`. Each returns a typed/pydantic result and raises on structured-output refusal.
- **Public interface** — the 12 functions above with the signatures in Alg-2; uniformly `(..., ops)` as the last positional argument — no operator takes a bare `llm`/`searcher`.
- **Depends on** — `interfaces.py`, `llm_client.py`, `web_searcher.py`, `tasks.py` (shared helper models `Candidate` / `Fact` / `CodingSpec` / `Test`), `pydantic`.
- **Consumed by** — `phase_a_build.py`, `phase_a_dedup.py`, `phase_c_query.py`, `phase_e_knowledge.py`, `phase_e_coding.py`, `phase_e_vision.py`.
- **Plan references** — `§1 / openai, pydantic`; `§2 / Alg-2`.

#### Phase 2 — Concept-graph data structures + task types

`kimi-k3/src/graph/concept_graph.py`
- **Purpose** — `ConceptNode` + persistent hierarchical `ConceptGraph(DAG)` with `add_node`, `add_edge` (cycle-checked, coarse→fine invariant), the non-hierarchical `related_edges` side-set, `ancestors`, `related` (side-links ∪ siblings ∪ cosine), `nn_by_embedding` (returns nodes), `snapshot` (read view), and `save`/`load` (append-only JSONL checkpoint of nodes + edges + related_edges + frontier).
- **Public interface** — `ConceptNode(...)`; `ConceptGraph()` / `ConceptGraph.load(dir)` with the methods above; `snapshot() -> GraphView` (consistent read view, not a deep copy); `save(dir)`.
- **Depends on** — `vector_recall.py`, `numpy`.
- **Consumed by** — all Phase A–E pipeline files.
- **Plan references** — `§1 / numpy`; `§2 / Alg-3`.

`kimi-k3/src/tasks.py`
- **Purpose** — pydantic/dataclass task types returned by the synthesizers: `QATask{question, answer, evidence}`, `CodingTask{spec, tests, sandbox}`, `VisualReasoningTask{images, question, verifier}`, `RejectedTask{reason, task_type, node_set}` (【推断】 — the "marker" the Alg-10/11/12 boundaries return when materials are unusable; a member of the `Task` union so `synthesize_task` stays total and `quality_gate` can drop it without special-casing `None`), plus the `Task` union and `Fact`/`Candidate`/`CodingSpec`/`Test`/`Image` helper models used across synthesizers and the gate.
- **Public interface** — the dataclasses above; `Task = QATask | CodingTask | VisualReasoningTask | RejectedTask`.
- **Depends on** — `pydantic`.
- **Consumed by** — `phase_e_dispatch.py`, `phase_e_knowledge.py`, `phase_e_coding.py`, `phase_e_vision.py`, `phase_f_gate.py`, `pipeline.py`.
- **Plan references** — `§1 / pydantic`; `§2 / Alg-9, Alg-10, Alg-11, Alg-12` (output schemas).

#### Phase 3 — Pipeline phases (deterministic orchestration)

`kimi-k3/src/pipeline/phase_a_dedup.py`
- **Purpose** — Phase A dedup subprocess: `find_existing_node(G, cand, cand_vec, ops)` (vector recall Top-10 over nodes + `agent_judge_relation` with ancestor-path disambiguation), returning an existing node to reuse or one of the create-the-candidate sentinels; also defines those sentinels.
- **Public interface** — `find_existing_node(G, cand, cand_vec, ops) -> ConceptNode | AttachUnder | AttachOver | Verdicts | None`; the sentinel dataclasses `AttachUnder{parent, related_ids}`, `AttachOver{child, related_ids}`, `Verdicts{related_ids}`.
- **Depends on** — `graph/concept_graph.py`, `operators/agent_ops.py`, `operators/vector_recall.py`.
- **Consumed by** — `phase_a_build.py`.
- **Plan references** — `§2 / Alg-5`.

`kimi-k3/src/pipeline/phase_a_build.py`
- **Purpose** — Phase A agentic graph build: `build_concept_graph(seed_concepts, ops, budget, store)` + `expand_node(G, node, frontier, ops)` (one agent per node; multiple web searches; atomicity stop; embed-at-creation; dedup with the three attach branches; enqueue new nodes; per-node checkpoint).
- **Public interface** — `build_concept_graph(seed_concepts, ops, budget=None, store=None, graph=None) -> ConceptGraph`; `expand_node(G, node, frontier, ops)`; `try_add_edge(G, coarse, fine) -> bool` (log-and-skip on cycle rejection).
- **Depends on** — `graph/concept_graph.py`, `operators/agent_ops.py`, `phase_a_dedup.py` (calls `find_existing_node`).
- **Consumed by** — `pipeline.py`.
- **Plan references** — `§2 / Alg-4`.

`kimi-k3/src/pipeline/phase_b_sample.py`
- **Purpose** — Phase B target-distribution sampling: `sample_nodes(G, target_dist, rng)` (domain × granularity weighted pick; Bernoulli `p_joint` joint sampling with `related_k ∈ [1,3]`).
- **Public interface** — `sample_nodes(G, target_dist, rng) -> list[ConceptNode]`.
- **Depends on** — `graph/concept_graph.py`.
- **Consumed by** — `pipeline.py`.
- **Plan references** — `§2 / Alg-6`.

`kimi-k3/src/pipeline/phase_c_query.py`
- **Purpose** — Phase C query formulation: `formulate_queries(G, node_set, ops)` (keyword + `" > "`-joined ancestor context; cross-concept query for multi-node sets).
- **Public interface** — `formulate_queries(G, node_set, ops) -> list[str]`.
- **Depends on** — `graph/concept_graph.py`, `operators/agent_ops.py`.
- **Consumed by** — `pipeline.py`.
- **Plan references** — `§2 / Alg-7`.

`kimi-k3/src/pipeline/phase_d_retrieve.py`
- **Purpose** — Phase D material retrieval: `retrieve_materials(queries, ops)` (multi-query search top-10, URL-dedup, Jina fetch, goal-directed summarize, type classify, image-URL scan) + `dedup_by_url` + `scan_image_urls`.
- **Public interface** — `retrieve_materials(queries, ops) -> list[Material]`; `dedup_by_url(hits) -> list[SearchHit]`; `scan_image_urls(markdown) -> list[str]`.
- **Depends on** — `operators/web_searcher.py`, `operators/web_fetcher.py`, `operators/summarizer.py`, `operators/interfaces.py` (`Material` / `SearchHit` / `FetchedDoc` types).
- **Consumed by** — `pipeline.py`.
- **Plan references** — `§2 / Alg-8`.

`kimi-k3/src/pipeline/phase_e_knowledge.py`
- **Purpose** — Knowledge QA synthesizer: `synth_knowledge_qa(...)` + `build_local_fact_graph(facts)` + `obfuscate(question, ops)` (WebSailor policy table).
- **Public interface** — `synth_knowledge_qa(node_set, materials, G, ops) -> QATask`; `build_local_fact_graph(facts) -> FactGraph`; `obfuscate(question, ops) -> str`.
- **Depends on** — `tasks.py`, `operators/agent_ops.py`.
- **Consumed by** — `phase_e_dispatch.py`.
- **Plan references** — `§2 / Alg-10`.

`kimi-k3/src/pipeline/phase_e_coding.py`
- **Purpose** — Coding synthesizer: `synth_coding_task(...)` + `pick_code_materials(materials)`.
- **Public interface** — `synth_coding_task(node_set, materials, G, ops) -> CodingTask`; `pick_code_materials(materials) -> list[Material]`.
- **Depends on** — `tasks.py`, `operators/agent_ops.py`.
- **Consumed by** — `phase_e_dispatch.py`.
- **Plan references** — `§2 / Alg-11`.

`kimi-k3/src/pipeline/phase_e_vision.py`
- **Purpose** — Vision synthesizer: `synth_vision_task(...)` + `extract_images_charts(materials)`; attaches `code_exec_verifier`.
- **Public interface** — `synth_vision_task(node_set, materials, G, ops) -> VisualReasoningTask`; `extract_images_charts(materials) -> list[Image]`.
- **Depends on** — `tasks.py`, `operators/agent_ops.py`.
- **Consumed by** — `phase_e_dispatch.py`.
- **Plan references** — `§2 / Alg-12`.

`kimi-k3/src/pipeline/phase_e_dispatch.py`
- **Purpose** — Phase E dispatch: `choose_task_type(node_set, materials, target_dist, rng)` + `synthesize_task(...)` router + `feasible_types(materials)`.
- **Public interface** — `choose_task_type(...) -> str`; `synthesize_task(task_type, node_set, materials, G, ops) -> Task`; `feasible_types(materials) -> set[str]`.
- **Depends on** — `tasks.py`, `phase_e_knowledge.py`, `phase_e_coding.py`, `phase_e_vision.py`.
- **Consumed by** — `pipeline.py`.
- **Plan references** — `§2 / Alg-9`.

`kimi-k3/src/pipeline/phase_f_gate.py`
- **Purpose** — Phase F quality/verifiability gate: `quality_gate(task, ops)` (drops `RejectedTask` first) + `is_grounded`, `is_solvable`, `is_trivial_or_leaked`, `verifier_valid`.
- **Public interface** — `quality_gate(task, ops) -> bool` and the four predicates, each `(task, ops) -> bool`.
- **Depends on** — `tasks.py`, `operators/interfaces.py` (the `Ops` bundle / `LLMClient` Protocol for the solvability + leak judges — NOT the concrete `llm_client.py`, so the client stays pluggable per the locked architecture decision).
- **Consumed by** — `pipeline.py`.
- **Plan references** — `§2 / Alg-13`.

`kimi-k3/src/pipeline/pipeline.py`
- **Purpose** — top-level orchestration `kg_guided_task_synthesis(seed_concepts, target_dist, N_tasks, ops, budget, store)`: starts Phase A as a background, budget-bounded, checkpointing build, waits for the warm-up threshold, then runs the B–F sample–synthesize loop with snapshot decoupling and a conservative drop cap.
- **Public interface** — `kg_guided_task_synthesis(seed_concepts, target_dist, N_tasks, ops, budget=None, store=None) -> list[Task]`; raises `SynthesisStalled` after `max_consecutive_drops`.
- **Depends on** — `phase_a_build.py`, `phase_b_sample.py`, `phase_c_query.py`, `phase_d_retrieve.py`, `phase_e_dispatch.py`, `phase_f_gate.py`, `graph/concept_graph.py`, `tasks.py`.
- **Consumed by** — `main.py`.
- **Plan references** — `§2 / Alg-14`.

#### Phase 4 — Entrypoint

`kimi-k3/src/main.py`
- **Purpose** — CLI/library entrypoint (realizes the §2 / Alg-14 entrypoint wiring): loads `config.local.py`, wires the default clients from ONE shared `openai.OpenAI` substrate (`OpenAILLMClient(config, client=shared)`, `OpenAIEmbedder(config, client=shared)` via `build_openai_client`, plus `JinaReaderWebFetcher(config)`, `DefaultWebSearcher(config)`, `LLMMaterialSummarizer(llm)`), the seeded `rng = random.Random(config.seed)`, and `code_exec_verifier = config.code_exec_verifier` into one `Ops` instance (the dataclass is declared in `operators/interfaces.py` — constructed, not redeclared), then runs `kg_guided_task_synthesis` forwarding the config's `budget` / `store` / `min_nodes_before_sampling` / `max_consecutive_drops` / `p_joint` / `max_resample`, with `concurrent = not args.sequential`. Serializes returned tasks to JSONL at `--out` via each task's pydantic `.model_dump()` with a `task_kind` discriminator (cross-module payloads — `Material` evidence dataclasses, the verifier callable — handled by a JSON `default` fallback). Degrades loudly (clear errors from operator constructors/calls propagated, never silent success) when keys/network/search backend are absent.
- **Public interface** — `main(argv: list[str] | None = None) -> int` (CLI: `--n-tasks`, `--config`, `--store`, `--seed-concepts`, `--seed`, `--sequential`, `--out`; returns 0 on success, non-zero on error / `SynthesisStalled`); `build_ops(config) -> Ops` (wiring helper — constructs, does not declare, `Ops`). `if __name__ == "__main__": sys.exit(main())` guard.
- **Depends on** — `config.py`, all operator default-client files, `pipeline.py`.
- **Consumed by** — the user / test harness.
- **Plan references** — `§2 / Alg-14`.
