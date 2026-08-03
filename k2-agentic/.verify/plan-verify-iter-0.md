# Plan-verify audit — `k2-agentic` — iteration 0

## Plan-verify audit — algorithm & method-component fidelity

**Expected algorithm count** (re-enumerated from the full ground-truth spec — `pipeline_reconstruction.md` §0–§7, which IS the `paper.md` for this reconstructed pipeline; every algorithm box, every formula block, every named method component): **14** (Alg-1 `ToolSpec` schema · Alg-2 `State`/`Obs`/`Rubric`/`Agent`/`Trajectory` data structures · Alg-3 `ingest_real_mcp` · Alg-4 `build_context_tree` · Alg-5 `synthesize_tools` · Alg-6 `assemble_repository`+coverage · Alg-7 `outcome_dist` · Alg-8 `generate_agents` · Alg-9 `generate_tasks` · Alg-10 `user_simulator` · Alg-11 `WorldModelSimulator.execute` · Alg-12 `execute_real`+`generate_trajectory` · Alg-13 `rejection_sample` · Alg-14 `kimi_k2_agentic_synthesis` driver).
**§2 algorithm count in plan**: **14** (Alg-1..Alg-14, plan.md §2 lines 62–653).

> **Scope note.** This is a reconstructed data-synthesis pipeline — 100% algorithms + data structures + an end-to-end driver; there are NO experiments/metrics/baselines (do not flag their absence). The ground-truth spec is `pipeline_reconstruction.md`; its §7 + inline `[inf:reason]`/`[inf:⟨ancestor⟩]`/`[paper]` tags ARE the spec. A default the doc states with its own justification is a *cited value* (NOT a silent fill). Genuinely-unresolved slots (doc names them "speculative"/"reasonable defaults, not recovered facts" OR leaves a numeric threshold unnamed) MUST carry `[UNRESOLVED — search target: …]` in the plan; a missing marker there is a blocker. Borrowed algorithms are verified against the cited ancestor `paper.md` sections on disk.

**Walk list (15 items)**: `Alg-1 ToolSpec` · `Alg-2 State/Obs/Rubric/Agent/Trajectory` · `Alg-3 ingest_real_mcp` · `Alg-4 build_context_tree` · `Alg-5 synthesize_tools` · `Alg-6 assemble_repository` · `Alg-7 outcome_dist` · `Alg-8 generate_agents` · `Alg-9 generate_tasks` · `Alg-10 user_simulator` · `Alg-11 WorldModelSimulator.execute` · `Alg-12 execute_real+generate_trajectory` · `Alg-13 rejection_sample` · `Alg-14 kimi_k2_agentic_synthesis` · `§5 — Algorithm-implementing files`.

---

### Walkthrough — one mini-section per paper algorithm anchor, then the §5 aggregate

#### Paper anchor — Alg-1 — `ToolSpec` canonical schema (data structure)

##### Paper evidence

`pipeline_reconstruction.md §1.2 lines 135–147` (the `[inf:reason]` field reconstruction) defines `ToolSpec` verbatim as:

```python
ToolSpec = {
  "name": str, "description": str,
  "interface": {"parameters": {p: type, ...}, "required": [...], "returns": schema},
  "preconditions":  [predicate(state, args), ...],    # [inf:reason] needed for stateful execution
  "effect":         [state_mutation, ...],            # [inf:reason] the declarative transition δ
  "failure_modes":  [partial_failure_spec, edge_case_spec]   # [inf:reason] seeds the stochasticity
}
```

Doc's own annotation (§1.2 line 147): "The `preconditions` / `effect` / `failure_modes` fields are **my reconstruction** — K2 never enumerates them, but the simulator in §4.2 cannot exist without them, and 'operational semantics' is exactly the slot they fill." `[paper, kimi-k2.md §3.1.1, line 262]` is the anchor: "clear interfaces, descriptions, and operational semantics". §7 row "tool-spec `effect` / `failure_modes` schema" classifies this slot as a doc-stated default with justification (NOT an unresolved numeric).

`ROOT_CATEGORIES = ["financial_trading", "software_applications", "robot_control", ...]` — doc §1.2 line 103, `[paper]` names exactly 3 categories ("financial trading, software applications, robot control"); the `...` is the doc's own open-ended annotation.

##### Plan entry

`plan.md §2 / Alg-1`, lines 62–114. `Implemented in`: `src/k2_agentic/schemas/tool_spec.py`.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| `ToolSpec` fields = `name`, `description`, `interface{parameters, required, returns}`, `preconditions`, `effect`, `failure_modes` (doc §1.2 lines 138–144) | Plan Alg-1 lines 100–112: `ToolSpec(name, description, interface, preconditions, effect, failure_modes)` with `Interface{parameters, required, returns}`, `StateMutation{kind,target_var,value_expr,condition}`, `FailureMode{outcome_tag,trigger_predicate,response_template}` — all 6 doc fields present, operational-semantics sub-structs concretized | Plan reproduces all 6 doc fields and makes the `effect`/`failure_modes` sub-schemas explicit (consistent with doc §3.2 step 5 `apply_effect` and Alg-11's per-tool failure-mode override) → match |
| `preconditions`/`effect`/`failure_modes` are `[inf:reason]` reconstruction (doc §1.2 line 147) | Plan Method hyperparameters (lines 68–69): `operational_semantics_fields = {preconditions, effect, failure_modes}` tagged `[inf:reason, pipeline_reconstruction.md §1.2 lines 140–147]` with the doc's justification quoted | Plan carries the doc's own provenance tag and justification verbatim — a doc-stated default with citation, not a silent fill → match |
| `ROOT_CATEGORIES` = 3 named domains + open `...` (doc §1.2 line 103, `[paper]`) | Plan Alg-1 line 68: `ROOT_CATEGORIES = ["financial_trading", "software_applications", "robot_control", ...]` tagged `[paper, kimi-k2.md §3.1.1, lines 262]`, notes the `...` is the doc's own annotation and the 3 named values are the cited floor | Plan reproduces the 3 `[paper]`-named categories verbatim and preserves the doc's open-ended marker → match |
| Pseudocode integrity — every paper formula copied verbatim (no paraphrasing as prose); inputs/outputs declared with shapes/dtypes; boundary conditions annotated | Plan pseudocode (lines 71–113): pydantic v2 classes with typed fields, `Field(default_factory=list)` for optional lists, boundary-conditions comment block (lines 107–112) covering name-non-empty, `required ⊆ parameters`, empty-`failure_modes` semantics | Math-free data structure; integrity is schema completeness + boundary annotations, both present → match |
| Inference / prediction procedure — present where the algorithm needs one | Plan line 114: "N/A (data structure)" + enumerated consumption sites (teacher_model tool schema, simulator precondition/effect, rule-layer name/required/format source) — the structure is consumed, not run | Data structure needs no inference procedure; plan correctly marks N/A and lists consumers → match |
| Method hyperparameters — every symbol resolves to a value or `[UNRESOLVED]` | `ROOT_CATEGORIES` (cited), `operational_semantics_fields` (cited) — both resolve; no unresolved numeric in this algorithm | All symbols resolved → match |
| Cross-refs resolve: `File/function` → §5 entry; `Implemented in` symmetry; `Paper citation` present | `→ §5 / src/k2_agentic/schemas/tool_spec.py::ToolSpec` (line 64); §5 file (lines 663–668) `Plan references: §2 / Alg-1 (implements)`; citation block present (line 66) | Bidirectional pointer resolves; §5 file names Alg-1 back → match |

**Status**: OK

---

#### Paper anchor — Alg-2 — `State`, `Obs`, `Rubric`, `Agent`, `Trajectory` data structures

##### Paper evidence

**State** (doc §3.2 "Primitive A" lines 240–247, `[inf:ACEBench §3.1.1 / §B.1]`):
```python
State = {
    "vars":      {<name>: <typed_value>, ...},     # e.g. balance, order_status, cart[]
    "instances": {<id>: {<attr>: <value>, ...}},   # ACEBench "intrinsic property sets"
    "clock":     t,                                 # turn counter, indexes the schedule
}
```
ACEBench §3.1.1 (ancestor paper.md lines 67–69): "specify each scenario's core state variables (e.g., order status, account balance) and intrinsic property sets"; ACEBench §B.1 (sandbox): "standardized functional interfaces with well-defined input/output specifications and preconditions, a dynamic attribute management system for real-time state transition monitoring, and an execution monitoring module that logs invocation processes."

**Rubric** (doc §2.2 lines 191–196):
```python
Rubric = {
  "success_criteria":  [TargetState(...), ...],   # ACEBench EA: all must exact-match final state
  "expected_tool_use": [ExpectedCall(...), ...],  # → Process Accuracy n/m  [inf:ACEBench§3.2.3]
  "checkpoints":       [Checkpoint(at_turn, predicate), ...],   # mid-trajectory gates
  "difficulty":        level ∈ {simple, ..., complex}
}
```
ACEBench §3.2.3 (ancestor paper.md lines 110–113): "End-to-End Accuracy is evaluated by comparing the instance attributes of the corresponding class with the target. If all attributes match exactly, the Accuracy is 1; otherwise, the Accuracy is 0." / "Process Accuracy is determined by the consistency between the actual function call process and the ideal process. It is expressed as n/m, where m represents the ideal function call process, and n represents the degree of match."

**Agent** (doc §2.1 lines 165–179): `Agent = (system_prompt, tool_subset)`; `[paper]`: "thousands of distinct agents by synthesizing various system prompts and equipping them with different combinations of tools."

**Trajectory** (doc §3.4 lines 348–362): `Trajectory(traj, final_state=state, task=task)` where `traj` is a ToolLLM §2.3 turn-structured message list. ToolLLM §2.3 (ancestor paper.md lines 89–97): action format "Thought: …, API Name: …, Parameters: …" with `r_*` real API responses interleaved.

**Obs** — implicit in doc §3.2 composite (lines 296, 310) and §3.3 line 339: `Obs(error, response, ...)` carrying the StableToolBench `{"error":"", "response":"…"}` JSON contract (StableToolBench §3.1, ancestor paper.md line 86) plus K2's outcome tag and the real-sandbox `pass_rate`.

`[paper, kimi-k2.md §3.1.1, lines 266]`: rubric "specifies success criteria, expected tool-use patterns, and evaluation checkpoints"; `lines 264`: state "maintained and updated."

`difficulty_levels = {simple, ..., complex}` — `[paper, kimi-k2.md §3.1.1, lines 266]` ("range from simple to complex"); doc does not enumerate intermediate levels.

`tau` (PA threshold) — doc §4 line 399 names `process_accuracy(...) >= tau` but does NOT fix τ; doc §7 row "judge vote threshold & criteria" leaves τ unnamed. ACEBench §3.2.3 reports PA as raw n/m without a pass/fail cut.

##### Plan entry

`plan.md §2 / Alg-2`, lines 116–170. `Implemented in`: `schemas/state.py`, `observation.py`, `rubric.py`, `agent.py`, `trajectory.py`.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| `State{vars, instances, clock}` (doc §3.2 lines 241–246) | Plan lines 127–132: `State(vars: dict[str, Any], instances: dict[str, dict[str, Any]], clock: int = 0)` + init/transition annotations | All 3 ACEBench-generalized fields present with correct typing; `clock` indexes `outcome_dist` per doc §3.2 line 301 → match |
| ACEBench sandbox = standardized I/O + dynamic attribute mgmt + execution log (ACEBench §B.1) | Plan Alg-2 `State` carries `instances` for "intrinsic property sets"; Alg-11 (lines 462, 496) carries `self.log` execution-monitoring log; `apply_effect` is the dynamic-attribute-mgmt step | All three ACEBench sandbox components present across Alg-2/Alg-11 → match |
| `Rubric{success_criteria, expected_tool_use, checkpoints, difficulty}` (doc §2.2 lines 191–196) | Plan lines 141–159: `Rubric(success_criteria: list[TargetState], expected_tool_use: list[ExpectedCall], checkpoints: list[Checkpoint], difficulty: str)` with `TargetState{instance_id, attribute, expected_value}`, `ExpectedCall{tool_name, arg_match, order}`, `Checkpoint{at_turn, predicate}` | All 4 rubric fields + the EA-target/PA-ideal-sequence/checkpoint sub-structs present, ACEBench-anchored → match |
| EA = all target attributes exact-match (ACEBench §3.2.3); PA = n/m (ACEBench §3.2.3) | Plan Alg-13 lines 589–600: `target_matches` = exact-match of instance attribute; `process_accuracy` = n/m over `expected_tool_use`; Alg-2 line 170 restates EA/PA scorer contracts | EA/PA definitions faithful to ancestor → match |
| `Agent{system_prompt, tools}` (doc §2.1); `[paper]` persona/expertise/behavior | Plan lines 161–163: `Agent(system_prompt: str, tools: list[str])` | Verbatim field shape; tools are name-strings (repo indices) per doc → match |
| `Trajectory{messages, final_state, task}` (doc §3.4); ToolLLM §2.3 turn structure | Plan lines 165–168: `Trajectory(messages: list[dict], final_state: State, task: "Task")` with role/content/tool_calls annotation citing ToolLLM §2.3 | Structure faithful → match |
| `Obs` carries StableToolBench `{error, response}` + K2 outcome + real `pass_rate` (doc §3.2, §3.3) | Plan lines 134–138: `Obs(error: str = "", response: str = "", outcome: str | None, pass_rate: float | None)` | All three sources (StableToolBench JSON, K2 outcome tag, real-sandbox reward) present → match |
| `difficulty_levels = {simple, ..., complex}` `[paper]` (doc §2.2 line 195) | Plan Alg-2 line 123: `difficulty_levels = {simple, ..., complex}` tagged `[paper, kimi-k2.md §3.1.1, lines 266]`, notes the doc does not enumerate intermediate levels; recorded as the named floor | Reproduces the `[paper]`-named floor without inventing intermediates → match |
| `tau` PA threshold — doc names but does not fix (§4 line 399, §7 row) | Plan Alg-2 line 123: `[UNRESOLVED — pipeline_reconstruction.md §7 row "outcome-class mixture & schedule params": the doc does not fix the τ process-accuracy threshold for PA] → tau_process_accuracy`; Alg-13 line 571 repeats `[UNRESOLVED]` | Doc explicitly leaves τ unnamed → plan correctly carries `[UNRESOLVED]` with the §7 search target → acknowledged (advisory #1) |
| Pseudocode integrity | Plan pseudocode lines 126–169: typed pydantic classes with forward refs, default factories, consumption annotations | Data-structure integrity (typed fields, init/transition annotations) present → match |
| Inference / prediction procedure | Plan line 170: "N/A (data structures)" + enumerated consumers (EA scorer, PA scorer, checkpoint gate, rollout loop) | Correct N/A with consumer list → match |
| Method hyperparameters | `difficulty_levels` (cited floor), `tau_process_accuracy` (`[UNRESOLVED]`) | All symbols resolved or marked → match |
| Cross-refs resolve | `→ §5` 5 schema files (line 118); §5 files (lines 670–703) each name `§2 / Alg-2`; citation block (line 120) carries main + ancestor anchors | Bidirectional; all 5 §5 files name Alg-2 back → match |

**Status**: OK

---

#### Paper anchor — Alg-3 — `ingest_real_mcp` (Stage-1 real-MCP tool ingestion)

##### Paper evidence

`pipeline_reconstruction.md §1.1 lines 60–75` (verbatim pseudocode):
```python
# [inf:reason] K2 gives no fetch/normalize detail; this is the obvious pipeline.
def ingest_real_mcp(github_repos):
    repo = []
    for repo_url in github_repos:
        for spec in scrape_mcp_manifests(repo_url):       # *.json tool definitions
            if valid_schema(spec) and has_semantics(spec):
                repo.append(normalize_to_canonical(spec)) # uniform {name, desc, iface, semantics}
    return repo                                            # → 3000+ [paper]
```
`[paper, kimi-k2.md §3.1.1, line 262]`: "directly fetch 3000+ real MCP (Model Context Protocol) tools from GitHub repositories, leveraging existing high-quality tool specs."

`targets_real = 3000+` — `[paper]`. `GITHUB_MCP_REPOS` — `[paper]` (curated list; K2 does not enumerate). The `has_semantics` gate is the doc's load-bearing "operational semantics" requirement (§1.2 line 135). The doc does NOT specify what happens to MCP tools lacking operational semantics; the plan must fill this slot.

##### Plan entry

`plan.md §2 / Alg-3`, lines 172–198. `Implemented in`: `src/k2_agentic/stage1/ingest_real_mcp.py`.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| `ingest_real_mcp(github_repos)` loops repos, scrapes manifests, validates `valid_schema ∧ has_semantics`, normalizes to canonical, returns `3000+` (doc §1.1 lines 67–74) | Plan pseudocode lines 184–192: `for repo_url in github_repos: for spec_json in scrape_mcp_manifests(repo_url): if valid_schema and has_semantics: repo.append(normalize_to_canonical(spec_json))` with `assert len(repo) >= TARGETS_REAL` | Plan pseudocode reproduces the doc's verbatim control flow and adds the `[paper]` 3000-floor assert → match |
| `targets_real = 3000+` `[paper]` (doc §1.1 line 74) | Plan line 178: `targets_real = 3000` tagged `[paper, kimi-k2.md §3.1.1, lines 262]` ("3000+ real MCP tools"); assert at line 191 uses `>= TARGETS_REAL` | Faithful to the `[paper]` "3000+" floor (the `+` is captured by `>=`) → match |
| `GITHUB_MCP_REPOS` — `[paper]` curated list, not enumerated | Plan line 179: `GITHUB_MCP_REPOS` tagged `[paper]`, "K2 does not enumerate them"; recorded as a required input parameter | Correctly recorded as required external input, not invented → match |
| `has_semantics` requires operational semantics (doc §1.2 line 135, the load-bearing addition) | Plan line 194: `has_semantics` "requires a non-empty description AND at least one operational-semantics field (`preconditions`/`effect`/`failure_modes`)" — the doc's load-bearing requirement | Faithful to the doc's emphasis on operational semantics → match |
| MCP tools lacking operational semantics — doc is silent on backfill (no ancestor specifies) | Plan line 194: MCP tools lacking operational semantics "are filled with LLM-synthesised defaults via the `ToolSpecSynthesizer` protocol (Alg-4's interface, single-shot mode)"; Plan inference procedure step 2 (line 197): "Missing operational-semantics fields trigger one `ToolSpecSynthesizer.complete(spec_partial)` call" | Paper-silent slot → plan fills with an explicit `[inf:reason]`-style reconstruction tagged to the Alg-4 protocol interface; the fill is reasonable (single-shot LLM completion validated as `ToolSpec`) and disclosed, not silently invented → match |
| Pseudocode integrity | Verbatim doc shape + boundary-conditions block (line 194) + the 3000-floor assert | Control flow and boundary conditions preserved → match |
| Inference / prediction procedure | Plan lines 196–198: 3-step procedure (seed acquisition, per-spec normalization with backfill, dedup output) | Present and covers the algorithm's stages (acquire → validate → normalize → output) → match |
| Method hyperparameters | `targets_real=3000` (cited), `GITHUB_MCP_REPOS` (cited external input) | All symbols resolved → match |
| Cross-refs resolve | `→ §5 / src/k2_agentic/stage1/ingest_real_mcp.py::ingest_real_mcp` (line 174); §5 file (lines 721–726) `Plan references: §2 / Alg-3`; citation (line 176) | Bidirectional → match |

**Status**: OK

---

#### Paper anchor — Alg-4 — `build_context_tree` (ToolACE Speciation)

##### Paper evidence

`pipeline_reconstruction.md §1.2 lines 99–114` (reconstructed algorithm, `[ToolACE §2.1]`):
```python
def build_context_tree(api_related_docs):                 # SPECIATION  [ToolACE §2.1]
    tree = {}
    for doc in api_related_docs:                          # ← grows FROM pretraining-data docs
        domain, functionalities = LLM_agent_extract_domain_and_funcs(doc)  # one (domain,[funcs]) per doc
        tree.setdefault(domain, [])
        for f in functionalities:
            tree[domain].append(recursively_expand(f, doc))   # children = finer functionalities
    return tree
```

ToolACE §2.1 Speciation (ancestor paper.md lines 52–54): "Starting with API-related raw documents from the pretraining data (e.g., technical manuals, API documentation, product specifications, user guides, and tutorials), we prompt an agent powered by a frontier LLM to extract an API domain along with all possible API functionalities or use cases from each document. Children nodes of the context tree are recursively generated at each step, with each node denoting a possible API functionality (e.g., get the weather forecast, get the stock price, send an email)."

Doc §1.2 line 112–113: "`ROOT_CATEGORIES` are the top-level domains — predefined seeds `[paper "begin with key categories"]` and/or the extracted domains themselves (the two are reconcilable: seeds anchor, docs expand)."

`[paper, kimi-k2.md §3.1.1, line 262]`: "hierarchical domain generation process: begin with key categories … then evolve multiple specific application domains."

Doc §7 row "context-tree source": "**resolved by ToolACE** — API-related docs from pretraining data"; the exact pretraining corpus slice is NOT available (doc §7 confidence map: "Speculative: … the env-routing predicate, the outcome-class mixture — these are reasonable defaults, not recovered facts" — context-tree source is resolved, not speculative, but the concrete corpus is unavailable).

##### Plan entry

`plan.md §2 / Alg-4`, lines 200–229. `Implemented in`: `src/k2_agentic/stage1/context_tree.py`.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| `build_context_tree(api_related_docs)` loops docs, extracts (domain, functionalities) per doc, recursively expands children (doc §1.2 lines 105–114; ToolACE §2.1 lines 52–54) | Plan pseudocode lines 214–221: `for doc in api_related_docs: domain, functionalities = llm_agent.extract_domain_and_funcs(doc); bucket = tree.setdefault(domain, {}); for f in functionalities: bucket[f] = recursively_expand(f, doc, llm_agent)` | Verbatim ToolACE Speciation loop; per-doc extraction + recursive expansion preserved → match |
| Source docs = pretraining API-related docs (ToolACE §2.1: manuals, API docs, product specs, user guides, tutorials) | Plan pseudocode comment lines 210–211 enumerate the same 5 doc kinds verbatim from ToolACE §2.1; Method hyperparameter (line 207): `[UNRESOLVED — … the exact pretraining corpus slice is not available]`, function takes `api_related_docs` as a required input | Ancestor doc kinds preserved verbatim; the unavailable-corpus slot correctly carries `[UNRESOLVED]` with the §7 search target → acknowledged (advisory #2) |
| `ROOT_CATEGORIES` = seeds that anchor, docs expand (doc §1.2 lines 112–113) | Plan line 215: `tree = {root: {} for root in ROOT_CATEGORIES}` + boundary condition (line 224): "A doc whose domain is not in `ROOT_CATEGORIES` is added as a new top-level key (the doc's own note: 'seeds anchor, docs expand')" | Faithful to the doc's reconciliation of seeds + extracted domains → match |
| `recursively_expand` until LLM returns empty (no fixed `k_evol`) | Plan line 223: "prompt the LLM agent to enumerate the children functionalities of `node` conditioned on `doc`; recurse until the agent returns an empty list"; boundary (line 224): "Recursion depth bounded by the LLM agent's own termination signal (no fixed `k_evol`)" | Verbatim ToolACE recursive expansion with no fixed depth → match |
| Each tree node = one API functionality (ToolACE §2.1) | Plan line 223: "Each tree node is a single API functionality (e.g. 'get_weather', 'send_email')" | Faithful → match |
| Pseudocode integrity | Plan pseudocode + `recursively_expand` helper spec + boundary conditions | Control flow and termination preserved → match |
| Inference / prediction procedure | Plan lines 226–229: 4-step procedure (doc stream ingest → per-doc extraction → recursive expansion → output ContextTree) | Present and ordered → match |
| Method hyperparameters | `ROOT_CATEGORIES` (cited, see Alg-1), context-tree source `[UNRESOLVED]` | All symbols resolved or marked → match |
| Cross-refs resolve | `→ §5 / src/k2_agentic/stage1/context_tree.py::build_context_tree` (line 202); §5 file (lines 728–733) `Plan references: §2 / Alg-4`; citation (line 204) carries `[ToolACE §2.1, Speciation]` | Bidirectional; ancestor citation present → match |

**Status**: OK

---

#### Paper anchor — Alg-5 — `synthesize_tools` (ToolACE Adaptation + Evolution, incl. 4 mutation operators and example-buffer loop)

##### Paper evidence

`pipeline_reconstruction.md §1.2 lines 116–131` (reconstructed algorithm):
```python
def synthesize_tools(tree, example_buffer, targets=20000):   # ADAPTATION + EVOLUTION  [ToolACE §2.1]
    repo = []
    while len(repo) < targets:
        subtree = sample_subtree(tree)                       # ADAPTATION: unique functionalities/tool
        example = sample(example_buffer) if example_buffer else seed_example(subtree)
        spec = LLM_synthesize_tool(subtree, example)         # EVOLUTION: clear, thorough definition
        spec = apply_diversity_indicators(spec,              # the 4 mutation operators:
                  ops=[ADD_FUNCTIONALITY_OR_PARAM,            #  [ToolACE §2.1]
                       ADD_CONSTRAINT,
                       MUTATE_PARAM_TYPE,
                       UPDATE_RETURN])
        if rule_layer_valid(spec):                           # ToolACE DLV rule layer (§2.3, see §4)
            repo.append(spec)
            example_buffer.append(spec)                      # feed the evolutionary population
    return repo                                              # → 20000+ synthetic tools  [paper]
```

ToolACE §2.1 Adaptation (ancestor paper.md line 56): "We sample a subtree and obtain unique functionalities from the API context tree for each individual API, so that different APIs possess distinct functionalities. For example, some APIs may cover more nodes, thereby acquiring more domain-specific and detailed capabilities. Whereas some APIs may only include a single node from the context tree, focusing on an easy, straightforward purpose."

ToolACE §2.1 Evolution (ancestor paper.md line 58): "An LLM is instructed to synthesize new APIs according to a sampled subtree of the API context tree and an API example. The generated definitions of new APIs are required to be clear and thorough. We then apply a set of diversity indicators, e.g., adding new functionalities or parameters, including additional constraints, mutating parameter type, and updating returned results, to diversify the generated APIs. We maintain an API example buffer containing various API examples. Iteratively, we sample an example from the buffer, adapt it to the current subtree of functionalities, and generate the next generation of the APIs."

The 4 diversity indicators (ToolACE §2.1, verbatim): (1) adding new functionalities or parameters; (2) including additional constraints; (3) mutating parameter type; (4) updating returned results.

`targets_synth = 20000+` — `[paper]`. `rule_layer_valid` delegates to the ToolACE DLV rule layer (doc §4 lines 387–401, see Alg-13). Doc §7 row "evolution mechanism": "**resolved by ToolACE §2.1** — … no fixed `k_evol`." Doc §7 confidence map: the per-operator application probability and subtree-sampling distribution are NOT fixed by ToolACE.

##### Plan entry

`plan.md §2 / Alg-5`, lines 231–273. `Implemented in`: `src/k2_agentic/stage1/synthesize_tools.py`.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Buffer-based loop `while len(repo) < 20000` (doc §1.2 lines 117–130) | Plan pseudocode lines 249–261: `while len(repo) < targets: subtree = sample_subtree; example = random_choice(example_buffer) if example_buffer else seed_example; spec = synthesizer.synthesize; spec = apply_diversity_indicators; if rule_layer_valid: repo.append; example_buffer.append` | Verbatim ToolACE Adaptation+Evolution loop; buffer write-back only on accept (ToolACE §2.1 "iteratively … generate the next generation") → match |
| 4 diversity indicators verbatim (ToolACE §2.1 line 58; doc §1.2 lines 122–126) | Plan line 238: `ADD_FUNCTIONALITY_OR_PARAM`, `ADD_CONSTRAINT`, `MUTATE_PARAM_TYPE`, `UPDATE_RETURN` tagged `[ToolACE §2.1, ancestor paper.md line 58]`; pseudocode lines 254–257 list the same 4 ops; helper (line 263) describes each op's mutation semantics | All 4 ToolACE mutation operators present verbatim; semantics concretized consistently → match |
| `sample_subtree` implements "some APIs cover many nodes, some a single node" (ToolACE §2.1 Adaptation line 56) | Plan line 264: "`sample_subtree(tree)`: pick a random root, descend to a random non-leaf depth, return the subtree rooted there — implements ToolACE's 'some APIs cover many nodes, some a single node' diversity" | Faithful to ToolACE's variable-coverage Adaptation → match |
| `targets_synth = 20000+` `[paper]` (doc §1.2 line 130) | Plan line 237: `targets_synth = 20000` tagged `[paper]`; pseudocode line 246 default `targets=TARGETS_SYNTH` (20000) | Faithful to the `[paper]` 20000+ target → match |
| `rule_layer_valid` delegates to ToolACE DLV rule layer (doc §1.2 line 127; §4) | Plan line 233: "`rule_layer_valid` (the latter delegates to Alg-13's rule layer, single-shot form)"; pseudocode line 258 calls `rule_layer_valid(spec)`; §5 file (line 738) notes the rule layer's core checks live in `stage4/rule_layer.py` shared by both `synthesize_tools` and `rejection_sample` | Delegation correctly traced to Alg-13's rule layer; the shared-helper architecture is disclosed → match |
| Per-operator application probability / subtree-sampling distribution — doc/ToolACE do not fix (§7 confidence map) | Plan line 239: `[UNRESOLVED — … does not fix the per-operator application probability or the subtree-sampling distribution]`; defaults uniform-over-operators and uniform-over-subtrees tagged as reconstruction-doc defaults (§7), NOT paper-stated | Genuinely-unresolved slot correctly carries `[UNRESOLVED]` with the §7 search target → acknowledged (advisory #3) |
| Pseudocode integrity | Plan pseudocode reproduces the doc's verbatim loop + helper specs for `apply_diversity_indicators` and `sample_subtree` | Buffer loop + 4-op mutation + rule-layer gate preserved → match |
| Inference / prediction procedure | Plan lines 267–273: 7-step procedure (loop-until-target → selection → population draw → synthesis → mutation → rule-layer gate → buffer write-back) | Present, ordered, covers every stage → match |
| Method hyperparameters | `targets_synth=20000` (cited), 4 mutation ops (cited verbatim), per-op probability / subtree dist `[UNRESOLVED]` | All symbols resolved or marked → match |
| Cross-refs resolve | `→ §5 / src/k2_agentic/stage1/synthesize_tools.py::synthesize_tools` (line 233); §5 file (lines 735–740) `Plan references: §2 / Alg-5`; citation (line 235) carries `[ToolACE §2.1, Adaptation + Evolution]` | Bidirectional → match |

**Status**: OK

---

#### Paper anchor — Alg-6 — `assemble_repository` + coverage filter

##### Paper evidence

`pipeline_reconstruction.md §1.3 lines 153–158` (verbatim pseudocode):
```python
def assemble_repository(real, synth):
    repo = dedup_by_embedding(real + synth)             # [inf:SelfInstruct§2.2] embedding-ROUGE analog
    coverage = tsne_coverage_check(repo)                # [paper, Fig 9] complementary-region check
    assert coverage.balanced                             # reject if one source dominates a region
    return repo                                          # 3000 MCP + 20000 synth [paper]
```
`[paper, kimi-k2.md §3.1.1, lines 256–260]` (Fig 9): "both MCP and synthetic tools cover complementary regions of the tool space."

SelfInstruct §2.2 Filtering (ancestor paper.md line 45): "a new instruction is added to the task pool only when its ROUGE-L similarity with any existing instruction is less than 0.7." Doc §1.3 line 155 annotates `dedup_by_embedding` as the "[inf:SelfInstruct§2.2] embedding-ROUGE analog."

`coverage.balanced` — doc §1.3 line 157 asserts but does NOT give the numeric balance ratio (§7 confidence map: "Speculative: … the outcome-class mixture"). StableToolBench Appendix E uses `all-mpnet-base-v2` for the embedding backend of the same role.

##### Plan entry

`plan.md §2 / Alg-6`, lines 275–301. `Implemented in`: `src/k2_agentic/stage1/assemble_repository.py`.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| `assemble_repository(real, synth)` = dedup_by_embedding + tsne_coverage_check + assert balanced (doc §1.3 lines 154–158) | Plan pseudocode lines 287–291: `repo = dedup_by_embedding(real + synth, threshold=DEDUP_SIMILARITY_THRESHOLD); coverage = tsne_coverage_check(repo, sources=("real","synth")); assert coverage.balanced; return repo` | Verbatim doc control flow → match |
| `dedup_by_embedding` = SelfInstruct §2.2 ROUGE-L 0.7 analog (doc §1.3 line 155; SelfInstruct line 45) | Plan line 281: `dedup_similarity_threshold = 0.7` tagged `[inf:SelfInstruct §2.2, lines 44–45]` ("ROUGE-L similarity … less than 0.7"), "Recorded as an ancestor-cited value, retargeted from ROUGE-L to cosine-on-embeddings"; helper (line 293) uses `sentence-transformers all-mpnet-base-v2` + cosine-similarity + greedy drop above 0.7 | Ancestor threshold (0.7) cited verbatim and retargeted faithfully (ROUGE-L → cosine-on-embeddings, the doc's stated analog) → match |
| `coverage.balanced` — doc asserts but gives no numeric ratio (§1.3 line 157; §7) | Plan line 282: `[UNRESOLVED — pipeline_reconstruction.md §1.3 line 157 "coverage.balanced": the doc asserts assert coverage.balanced but does not give the numeric balance ratio]`; `coverage_balance_ratio` left as a parameter; default `0.5±epsilon` tagged as reconstruction-doc default | Genuinely-unresolved numeric correctly carries `[UNRESOLVED]` with the §1.3/§7 search target → acknowledged (advisory #4) |
| t-SNE coverage check implements Fig 9 "complementary regions" (doc §1.3 line 156) | Plan helper (line 294): "`tsne_coverage_check`: t-SNE the embeddings to 2-D; cluster (KMeans/HDBSCAN); for each cluster compute the real/synth ratio; `balanced` iff every cluster's ratio is within `[0.5−ε, 0.5+ε]`" | Faithful to the Fig 9 complementary-region test → match |
| Embedding backend = StableToolBench §E `all-mpnet-base-v2` (doc §1.3 ancestor annotation) | Plan §1 `sentence-transformers` entry (lines 32–38) records `all-mpnet-base-v2` tagged `StableToolBench §E` | Ancestor backbone cited → match |
| Pseudocode integrity | Verbatim doc shape + helper specs + boundary (line 295: `CoverageImbalanceError` on imbalance, no silent drop) | Control flow + boundary preserved → match |
| Inference / prediction procedure | Plan lines 296–301: 5-step procedure (embed → dedup → project → cluster+balance → output) | Present and ordered → match |
| Method hyperparameters | `dedup_similarity_threshold=0.7` (ancestor-cited), `coverage_balance_ratio` `[UNRESOLVED]` | All symbols resolved or marked → match |
| Cross-refs resolve | `→ §5 / src/k2_agentic/stage1/assemble_repository.py::assemble_repository` (line 277); §5 file (lines 742–747) `Plan references: §1 / scikit-learn, sentence-transformers, numpy | §2 / Alg-6`; citation (line 279) carries SelfInstruct §2.2 + StableToolBench §E | Bidirectional → match |

**Status**: OK

---

#### Paper anchor — Alg-7 — `outcome_dist` (ZeroSearch Eq.1 annealing, generalized 3-way)

##### Paper evidence

ZeroSearch §3.4 Eq.1 (ancestor paper.md line 91, verbatim):
$$p_i = p_s + \frac{b^{\,i/m}-1}{b-1}\,(p_e - p_s), \qquad b=4,\; m=200$$
ZeroSearch §3.4 (ancestor paper.md line 94): "Here, `p_s` and `p_e` represent the initial and final noise probabilities, `i` and `m` denote the current and total number of training steps, and `b` is the exponential base, with a default value of 4." ZeroSearch §F (ancestor paper.md line 382): for Qwen-7B `p_s=0, p_e=0.75`; for Qwen-3B `p_s=0, p_e=0.25`; for LLaMA-3.2-3B `p_s=0.25, p_e=0.5`.

`pipeline_reconstruction.md §3.2 "Primitive C" lines 254–269` — K2's 3-way generalization (verbatim):
```python
SUCCESS, PARTIAL, EDGE = "success", "partial_failure", "edge_case"

def outcome_dist(i, m, p_succ_s=0.7, p_succ_e=0.4, b=4):
    # anneal success-prob: easy (success-heavy) early → harder (failure/edge-heavy) later
    p_succ   = p_succ_s + (b**(i/m) - 1)/(b - 1) * (p_succ_e - p_succ_s)
    rem      = 1 - p_succ
    return {SUCCESS: p_succ, PARTIAL: 0.6*rem, EDGE: 0.4*rem}    # split the non-success mass
```
Doc §3.2 line 259: "ZeroSearch anneals over *RL training steps*; K2 is **SFT data generation**, so the index `i` runs over the **dataset**, controlling the *marginal mixture* of outcome classes in the generated corpus."

Doc §7 row "outcome-class mixture & schedule params": "ZeroSearch gives binary; K2 gives the trichotomy only → 3-way `{0.7→0.4 success, 0.6·rem partial, 0.4·rem edge}`, `b=4` — ZeroSearch defaults, retargeted." Doc §7 confidence map: "Speculative: the exact schedule constants, the `effect`/`failure_modes` schema, the env-routing predicate, the outcome-class mixture — these are reasonable defaults, not recovered facts."

`[paper, kimi-k2.md §3.1.1, line 272]`: "controlled stochasticity … successes, partial failures, and edge cases."

##### Plan entry

`plan.md §2 / Alg-7`, lines 303–337. `Implemented in`: `src/k2_agentic/stage3/outcome_dist.py`.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| ZeroSearch Eq.1: `p_i = p_s + (b^(i/m) - 1)/(b-1) * (p_e - p_s)` (ancestor paper.md line 91) | Plan pseudocode comment lines 315–316: `# ZeroSearch Eq.1 (ancestor paper.md §3.4 line 91), verbatim:` followed by `# p_i = p_s + ( b^(i/m) - 1 ) / ( b - 1 ) * ( p_e - p_s ), b=4, m=200` | Formula copied VERBATIM (no paraphrasing as prose); ancestor §+line cited → match |
| `outcome_dist` 3-way formula (doc §3.2 lines 265–269) | Plan pseudocode comment lines 318–321: `# K2's 3-way generalization (pipeline_reconstruction.md §3.2 lines 265–269), verbatim:` then `# p_succ = p_succ_s + ( b**(i/m) - 1 ) / ( b - 1 ) * ( p_succ_e - p_succ_s ); rem = 1 - p_succ; { SUCCESS: p_succ, PARTIAL: 0.6*rem, EDGE: 0.4*rem }`; executable lines 329–331 implement exactly this | `outcome_dist` 3-way formula copied VERBATIM from the doc; executable code matches the comment → match |
| `b = 4` (ZeroSearch §3.4 line 94) | Plan line 309: `b = 4` tagged `[inf:ZeroSearch §3.4, Eq.1, ancestor paper.md line 94]` ("b is the exponential base, with a default value of 4") | Ancestor default cited verbatim → match |
| `m = 200` (ZeroSearch §3.4 line 94 — "total number of training steps") | Plan line 310: `m = 200` tagged `[inf:ZeroSearch §3.4, Eq.1, ancestor paper.md line 94]` with retargeting note: ZeroSearch anneals over RL steps; K2 is SFT data-gen so `i` runs over dataset index (doc §3.2 line 259, §7 row "schedule index domain") | Ancestor default cited; retargeting (RL steps → dataset index) faithfully recorded per doc → match |
| `p_succ_s = 0.7`, `p_succ_e = 0.4` (doc §3.2 lines 265–269, §7 row) — doc-stated defaults ("ZeroSearch defaults, retargeted"), speculative per §7 confidence map | Plan line 311: `p_succ_s = 0.7, p_succ_e = 0.4` tagged `[pipeline_reconstruction.md §3.2 lines 265–269, §7 row]` — "reconstruction-doc defaults ('ZeroSearch defaults, retargeted'). The ancestor ZeroSearch gives binary `{useful, noisy}` with model-specific `p_s`/`p_e` (paper.md §F line 382: e.g. 0/0.75 for Qwen-7B); the doc's 0.7→0.4 is the 3-way generalization's success-probability, recorded as a reconstruction-doc default WITH the doc's own justification." | Doc-stated default with the doc's own justification = a cited value (NOT a silent fill); the ancestor's per-model `p_s`/`p_e` values are correctly distinguished from the doc's 3-way retargeting → match |
| 3-way split `PARTIAL = 0.6·(1−p_succ)`, `EDGE = 0.4·(1−p_succ)` (doc §3.2 line 269) | Plan line 312: `PARTIAL = 0.6 · (1 − p_succ)`, `EDGE = 0.4 · (1 − p_succ)` tagged `[pipeline_reconstruction.md §3.2 line 269]` | Verbatim doc split → match |
| Schedule semantics: success-heavy early → failure/edge-heavy tail (doc §3.2 line 272) | Plan boundary conditions (line 333): "at `i=0`, `p_succ = p_succ_s = 0.7` (success-heavy early …); At `i=m−1`, `p_succ → p_succ_e = 0.4` (failure/edge-heavy tail …)" | Faithful to the doc's pedagogical reading → match |
| Schedule index domain: dataset index in K2 (doc §3.2 line 259) | Plan inference step 1 (lines 335–336): "the rollout loop (Alg-12) passes `state.clock` (turn-within-trajectory) or the global dataset index `global_idx()` … as `i`. The doc uses `state.clock` in `WorldModelSimulator.execute` step 3 (§3.2 line 301) — both readings are consistent; the plan implements `i = state.clock` inside the simulator (per-trajectory schedule) and exposes `m = DATASET_SIZE` as the constructor parameter." | The doc's two index readings (§3.2 line 259 dataset-level vs §3.2 line 301 trajectory-clock) are both disclosed; plan picks the simulator-internal reading and exposes the constructor param — reasonable and disclosed → match |
| Pseudocode integrity — ZeroSearch Eq.1 + outcome_dist VERBATIM | Plan carries both formulas as verbatim comments + executable code that matches | Paraphrased math would be a mismatch; plan copies verbatim → match |
| Inference / prediction procedure | Plan lines 334–337: 3-step procedure (index acquisition → sample → inject directive) | Present and covers the algorithm's runtime use → match |
| Method hyperparameters | `b=4`, `m=200`, `p_succ_s=0.7`, `p_succ_e=0.4`, split ratios — all cited from doc/ancestor | All symbols resolved with citations → match |
| Cross-refs resolve | `→ §5 / src/k2_agentic/stage3/outcome_dist.py::outcome_dist` (line 305); §5 file (lines 765–770) `Plan references: §1 / numpy | §2 / Alg-7`; citation (line 307) carries `[ZeroSearch §3.3–§3.4, Eq.1]` | Bidirectional; ancestor citation present → match |

**Status**: OK

---

#### Paper anchor — Alg-8 — `generate_agents` (ToolLLM I1/I2/I3 sampling + system-prompt synthesis)

##### Paper evidence

`pipeline_reconstruction.md §2.1 lines 165–179` (reconstructed pseudocode):
```python
# [inf:ToolLLM§2.2 I1/I2/I3 sampling + AgentInstruct persona prompts]
def generate_agents(repo, n_agents=1000):
    agents = []
    for _ in range(n_agents):
        subset = sample_tool_subset(repo, setting=choice([I1, I2, I3]))
            # I1: single tool;  I2: 2-5 tools same domain;  I3: cross-domain  [inf:ToolLLM§2.2]
        sysp = LLM_synthesize_system_prompt(subset)    # persona + expertise + behavior pattern [paper]
        agents.append(Agent(system_prompt=sysp, tools=subset))
    return agents
```

ToolLLM §2.2 (ancestor paper.md lines 84–85): "for the single-tool instructions (I1), we iterate over each tool … we randomly select 2-5 tools from the same category / collection and sample at most 3 APIs from each tool to generate the instructions. We denote the generated instructions as intra-category multi-tool instructions (I2) and intra-collection multi-tool instructions (I3), respectively."

`[paper, kimi-k2.md §3.1.1, line 264]`: "thousands of distinct agents by synthesizing various system prompts and equipping them with different combinations of tools." Doc driver §5 line 412 uses `n_agents=1000` as the concrete default.

##### Plan entry

`plan.md §2 / Alg-8`, lines 339–374. `Implemented in`: `src/k2_agentic/stage2/generate_agents.py`.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| `generate_agents(repo, n_agents)` loops, samples subset per I1/I2/I3, synthesizes persona prompt, returns Agents (doc §2.1 lines 171–179) | Plan pseudocode lines 354–362: `for _ in range(n_agents): setting = random_choice([I1, I2, I3]); subset = sample_tool_subset(repo, setting=setting); sysp = prompt_synthesizer.synthesize(subset); agents.append(Agent(...))` | Verbatim doc loop → match |
| I1 = single tool; I2 = 2-5 tools same category; I3 = cross-category (ToolLLM §2.2 lines 84–85) | Plan lines 347–349: `I1` (single-tool, iterate one tool), `I2` (intra-category multi-tool, 2-5 tools same category), `I3` (intra-collection/cross-category multi-tool), each tagged `[inf:ToolLLM §2.2, paper.md line 84/84-85/85]`; helper (lines 364–367) gives per-setting sampling semantics | All 3 ToolLLM settings cited verbatim with the 2-5 range for I2 → match |
| `n_agents = 1000` — doc driver §5 line 412 default; `[paper]` says "thousands" | Plan line 345: `n_agents = 1000` tagged `[paper, kimi-k2.md §3.1.1, lines 264]` ("thousands"; "the reconstruction doc's driver §5 line 412 uses `n_agents=1000` as the concrete default — a reconstruction-doc default tagged in §5") | Correctly recorded as the doc's concrete instantiation of `[paper]`'s "thousands" → match |
| System prompt = persona + expertise + behavior (doc §2.1 line 176; `[paper]`) | Plan pseudocode line 360 comment + inference step 4 (line 373): "persona + expertise + behavior-pattern prompt (the `[paper]` wording)" | Faithful → match |
| Pseudocode integrity | Verbatim doc loop + per-setting helper + boundary (line 368: duplicate subsets allowed with distinct personas if space exhausted) | Control flow preserved → match |
| Inference / prediction procedure | Plan lines 370–374: 5-step procedure (per-agent loop → setting draw → subset sampling → prompt synthesis → output) | Present and ordered → match |
| Method hyperparameters | `n_agents=1000` (doc default), I1/I2/I3 settings (ancestor-cited) | All symbols resolved → match |
| Cross-refs resolve | `→ §5 / src/k2_agentic/stage2/generate_agents.py::generate_agents` (line 341); §5 file (lines 751–756) `Plan references: §2 / Alg-8`; citation (line 343) carries `[ToolLLM §2.2, I1/I2/I3]` | Bidirectional → match |

**Status**: OK

---

#### Paper anchor — Alg-9 — `generate_tasks` (ToolACE self-guided complication + rubric building + hallucinated-tool filter)

##### Paper evidence

`pipeline_reconstruction.md §2.2 lines 198–214` (reconstructed pseudocode):
```python
# [inf:AgentInstruct§2 + ACEBench§3.2.3 + ToolLLM A.5]
def generate_tasks(agent, n_tasks, student_model):
    tasks = []
    seed_insts = LLM_seed_instructions(agent.tools, n=3)       # [inf:ToolLLM§2.2] 3 seed examples
    for inst in seed_insts:
        # Self-Guided Complication  [ToolACE §2.2.2–§2.2.3]
        loss = H_M(student_model, inst)                        # student's own loss = difficulty proxy
        while loss < LOSS_LOWER:                              # too easy → student already knows it
            inst = user_agent_complicate(inst)                # add APIs / diverge from descriptions
            loss = H_M(student_model, inst)
        while loss > LOSS_UPPER:                              # too hard → out of learnable band
            inst = user_agent_simplify(inst)
            loss = H_M(student_model, inst)
        rubric = LLM_build_rubric(inst, agent.tools)          # success_criteria + tool_use + checkpoints [paper]
        if not hallucinated_tools(rubric, agent.tools):       # [inf:ToolLLM§2.2] drop hallucinated APIs
            tasks.append(Task(inst, rubric, level=loss))
    return tasks
```

ToolACE §2.2.2 Eq.1 (ancestor paper.md lines 82–86): `H_M(x, y) = -(1/n_y) Σ_{i=1..n_y} log p(t_i | x, t_1..t_{i-1})` — "A higher loss implies that the data sample `(x, y)` has been found harder to learn for the model M."

ToolACE §2.2.2 (ancestor paper.md lines 100–102): "To establish an appropriate complexity range for the given LLM M, we create a small, prior data set that spans various levels of complexity. A data sample that is correctly generated by M indicates that the model has already mastered the corresponding tool usage case … The associated loss serves as a reference lower bound … if the loss of a data sample remains high after fine-tuning … this loss serves as a reference upper bound."

ToolACE §2.2.3 Self-Guided Complication (ancestor paper.md lines 104–106): "If the data sample is too simple for the LLM, the user agent is instructed to generate a more complex query–one that either requires additional APIs or diverges further from the API description to increase complexity. Conversely, if the data sample exceeds the LLM's capacity, the user agent is prompted to produce a simpler query."

ToolLLM §2.2 (ancestor paper.md lines 79–87): "three in-context seed examples … Each seed example is an ideal instruction generation written by human experts"; "we further filter those with the hallucinated relevant APIs by assessing whether they exist in `S_N^sub`."

`[paper, kimi-k2.md §3.1.1, line 266]`: "tasks that range from simple to complex … paired with an explicit rubric that specifies success criteria, expected tool-use patterns, and evaluation checkpoints."

`LOSS_LOWER`, `LOSS_UPPER` — doc §2.2 lines 204–209 names the band but does NOT give numeric thresholds; ToolACE §2.2.2 (lines 100–102) says the bounds are calibrated per-student-model from a prior dataset (not paper-stated constants). Per-task rubric target counts (success_criteria / expected_tool_use / checkpoints) — doc §2.2 lines 191–196 does not fix.

##### Plan entry

`plan.md §2 / Alg-9`, lines 376–417. `Implemented in`: `src/k2_agentic/stage2/generate_tasks.py`.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| `generate_tasks` = 3 seed insts → H_M loss → complicate/simplify loop → rubric → hallucination filter (doc §2.2 lines 198–214) | Plan pseudocode lines 391–406: `seed_insts = task_generator.seed_instructions(agent.tools, n=N_SEED_INSTRUCTIONS); for inst in seed_insts: loss = H_M(...); while loss < LOSS_LOWER: complicate; while loss > LOSS_UPPER: simplify; rubric = build_rubric; if not hallucinated_tools: tasks.append(Task(inst, rubric, level=loss))` | Verbatim doc loop → match |
| ToolACE Eq.1 `H_M` (ancestor paper.md §2.2.2 line 83) | Plan pseudocode comment lines 387–388: `# ToolACE Eq.1 (ancestor paper.md §2.2.2 line 83), the student-loss difficulty proxy H_M:` then `# H_M(x, y) = - (1/n_y) * sum_{i=1..n_y} log p( t_i | x, t_1..t_{i-1} )`; helper (line 408) gives the per-token-logprob implementation | Formula copied VERBATIM; helper semantics faithful ("Higher loss ⇒ harder for the student") → match |
| `n_seed_instructions = 3` (ToolLLM §2.2 line 79: "three in-context seed examples") | Plan line 382: `n_seed_instructions = 3` tagged `[inf:ToolLLM §2.2, paper.md lines 79]` ("three in-context seed examples") | Ancestor value cited verbatim → match |
| `LOSS_LOWER`/`LOSS_UPPER` — doc names band, no numeric; ToolACE §2.2.2 calibrates per-student (lines 100–102) | Plan line 383: `[UNRESOLVED — … the doc names the band but does not give numeric thresholds; ToolACE §2.2.2 (paper.md lines 100–102) says the bounds come from "a small, prior data set that spans various levels of complexity" — i.e. they are calibrated per-student-model, not paper-stated constants]`; recorded as constructor parameters populated by a calibration step | Genuinely-unresolved numeric correctly carries `[UNRESOLVED]` with the ToolACE §2.2.2 search target + the calibration procedure → acknowledged (advisory #5) |
| Self-Guided Complication: complicate = add APIs / diverge from descriptions; simplify = reverse (ToolACE §2.2.3 lines 104–106) | Plan helper (line 409): "`complicate` rewrites the query to require additional APIs or diverge further from the API descriptions; `simplify` does the reverse. Both are single `TaskGenerator` LLM calls." tagged `[ToolACE §2.2.3 self-guided complication, paper.md lines 104–106]` | Verbatim ToolACE mechanism → match |
| Rubric = success_criteria + tool_use + checkpoints triplet `[paper]` (doc §2.2 line 210; `[paper]` line 266) | Plan pseudocode line 403 + inference step 3 (lines 414–415): rubric built with `success_criteria` (EA targets), `expected_tool_use` (PA ideal sequence), `checkpoints` (mid-trajectory gates) — the `[paper]` triplet | Faithful → match |
| Hallucination filter (ToolLLM §2.2 line 87) | Plan helper (line 410): "`hallucinated_tools(rubric, agent.tools)`: drop the task if any name in `rubric.expected_tool_use` is not in `agent.tools` (ToolLLM §2.2 line 87: 'filter those with the hallucinated relevant APIs by assessing whether they exist in the sampled set')" | Verbatim ToolLLM filter → match |
| Per-task rubric target counts — doc does not fix (§2.2 lines 191–196) | Plan line 384: `[UNRESOLVED — … the doc does not fix the per-task count of success_criteria / expected_tool_use / checkpoints]`; "Left as LLM-decided (the rubric-builder prompt emits as many as the task warrants); floor of 1 success criterion and 1 expected call." | Genuinely-unresolved correctly carries `[UNRESOLVED]` with the §2.2 search target → acknowledged (advisory #6) |
| Boundary: avoid infinite loop if loss never enters band | Plan line 411: "If the loss never enters `[LOSS_LOWER, LOSS_UPPER]` within a max-iteration cap, drop the seed (avoid infinite loops). Empty `tasks` list for an agent is valid." | Reasonable boundary not contradicted by doc → match |
| Pseudocode integrity — ToolACE Eq.1 verbatim + doc loop | Plan carries Eq.1 as a verbatim comment + the loss-band loop | Math copied verbatim, control flow preserved → match |
| Inference / prediction procedure | Plan lines 412–417: 5-step procedure (seed generation → loss band loop → rubric construction → hallucination filter → output with `level=loss`) | Present, ordered, covers every stage → match |
| Method hyperparameters | `n_seed_instructions=3` (ancestor-cited), `LOSS_LOWER/UPPER` `[UNRESOLVED]`, rubric target counts `[UNRESOLVED]` | All symbols resolved or marked → match |
| Cross-refs resolve | `→ §5 / src/k2_agentic/stage2/generate_tasks.py::generate_tasks` (line 378); §5 file (lines 758–763) `Plan references: §1 / numpy | §2 / Alg-9`; citation (line 380) carries ToolACE §2.2.2–§2.2.3 + ToolLLM §2.2 + ACEBench §3.2.3 + AgentInstruct §2 | Bidirectional; all 4 ancestor citations present → match |

**Status**: OK

---

#### Paper anchor — Alg-10 — `user_simulator` (Stage-3 user simulation)

##### Paper evidence

`pipeline_reconstruction.md §3.1 lines 222–228` (reconstructed pseudocode):
```python
# [inf:ACEBench§3.2.3] gpt-4o-class user simulator; [paper] personas with styles/preferences
def user_simulator(task, persona):
    return LLM(persona_prompt(persona), open_or_react(task))   # multi-turn, distinct styles [paper]
```
`[paper, kimi-k2.md §3.1.1, line 270]`: "LLM-generated user personas with distinct communication styles and preferences engage in multi-turn dialogues."

ACEBench §3.2.3 + Appendix D.4 Figure 29 (ancestor paper.md lines 109, 590): gpt-4o user simulator with rules "Break down your inquiries and only raise one question per exchange", "Provide all the necessary information for the current step", "generate a 'finish conversation' message … to end the discussion."

`persona_axes = {communication_style, expertise_level, preference_set}` — `[paper, kimi-k2.md §3.1.1, line 270]` ("distinct communication styles and preferences"); doc does not enumerate axis values.

##### Plan entry

`plan.md §2 / Alg-10`, lines 419–442. `Implemented in`: `src/k2_agentic/stage3/user_simulator.py`.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| `user_simulator(task, persona)` returns LLM(persona_prompt, open_or_react(task)) (doc §3.1 lines 226–228) | Plan pseudocode lines 430–434: opening turn `user_model.generate(persona_prompt(persona), open_or_react(task))`; reactive turn `user_model.react(persona_prompt, trajectory_so_far)` | Verbatim doc shape with the opening/reactive split → match |
| ACEBench gpt-4o user simulator + persona styles/preferences (doc §3.1 line 225; ACEBench §3.2.3 + D.4 Fig 29) | Plan citation (line 423): `[ACEBench §3.2.3 / Appendix D.4 Figure 29]`; helper (line 436) renders the persona into the ACEBench-style system prompt quoting the "Break down your inquiries / one question per exchange", "Provide all the necessary information", "finish conversation" rules | Ancestor rules quoted verbatim → match |
| `persona_axes = {communication_style, expertise_level, preference_set}` `[paper]` (doc §3.1; `[paper]` line 270) | Plan line 425: `persona_axes = {communication_style, expertise_level, preference_set}` tagged `[paper, kimi-k2.md §3.1.1, lines 270]`, "The doc does not enumerate axis values; recorded as the named floor." | Reproduces the `[paper]`-named axes without inventing values → match |
| Multi-turn reactive (doc §3.1; `[paper]`) | Plan pseudocode + inference steps 2–3 (lines 440–441): opening turn then reactive turns after each assistant/tool turn | Faithful → match |
| Termination: "finish conversation" (ACEBench D.4) | Plan line 437: "The 'finish conversation' token ends the rollout (Alg-12 detects it and breaks the turn loop)"; inference step 4 (line 442): "Emit 'finish conversation' when the rubric's checkpoints are all satisfied (the ACEBench rule)" | Faithful to ACEBench termination rule → match |
| Pseudocode integrity | Verbatim doc shape + helper spec + boundary | Control flow preserved → match |
| Inference / prediction procedure | Plan lines 438–442: 4-step procedure (persona sample → opening turn → reactive turns → termination) | Present and ordered → match |
| Method hyperparameters | `persona_axes` (cited floor) | All symbols resolved → match |
| Cross-refs resolve | `→ §5 / src/k2_agentic/stage3/user_simulator.py::user_simulator` (line 421); §5 file (lines 772–776) `Plan references: §2 / Alg-10`; citation (line 423) carries ACEBench §3.2.3 / D.4 Fig 29 | Bidirectional → match |

**Status**: OK

---

#### Paper anchor — Alg-11 — `WorldModelSimulator.execute` (the 6-step composite)

##### Paper evidence

`pipeline_reconstruction.md §3.2 lines 281–318` (the composite reconstruction, verbatim 6-step pseudocode):
```python
class WorldModelSimulator:
    def __init__(self, repo, cache=None):
        self.repo  = repo
        self.cache = cache or {}                # [inf:StableToolBench§3.1] cache→simulator chain
        self.state = None
        self.log   = []                         # [inf:ACEBench§B.1] execution-monitoring log

    def init_state(self, task):
        self.state = State(vars=task.init_vars, instances=task.init_instances, clock=0)
        return self.state

    def execute(self, call, dataset_index, m):
        spec = self.repo[call.tool]
        # (1) PRECONDITION — [inf:ACEBench§B.1] standardized interface + preconditions
        if not all(p(self.state, call.args) for p in spec.preconditions):
            return Obs(error="precondition_failed"), self.state        # no transition
        # (2) CACHE lookup — [inf:StableToolBench§3.1] (state-signature in key, since stateful)
        key = (call.tool, hash_args(call.args), signature(self.state))
        if key in self.cache: return self.cache[key], self.state
        # (3) CONTROLLED OUTCOME — [inf:ZeroSearch Eq.1, 3-way]
        o = sample(outcome_dist(self.state.clock, m))
        # (4) OUTCOME-CONDITIONED RESPONSE — [inf:StableToolBench Table 13] + state + outcome
        obs = LLM_generate(
                system  = API_SERVER_PROMPT,
                context = [spec.description, spec.interface,
                           few_shot(self.cache, call.tool, k=5),   # ≤5 cached pairs
                           summarize(self.state),             # K2's added state conditioning
                           outcome_directive(o)],             # "respond as if {o}"
                user    = serialize(call.args),
                schema  = {"error": "", "response": "..."},
                T       = 0.1 if o == SUCCESS else 0.7)       # more temp for failure/edge
        # (5) STATE TRANSITION — [inf:ACEBench§B.1] dynamic attribute management
        self.state = apply_effect(spec.effect, self.state, call.args, obs, o)
        # (6) CACHE write-back + LOG
        self.cache[key] = obs
        self.log.append({"call": call, "obs": obs, "outcome": o, "state": self.state})
        self.state.clock += 1
        return obs, self.state
```

StableToolBench §3.1 (ancestor paper.md lines 86, 78): "We keep the maximum number of examples at five. When less than five examples exist in the cache, all of them will be used." / "we ask gpt-4-turbo to simulate the API behaviour based on the original documentation … we use real API calls in the caching system as few-shot examples." Caching system key = "category, tool, API name, and arguments" (line 78).

ACEBench §3.1.1/§B.1 (ancestor paper.md lines 67–69): state = core state variables + intrinsic property sets; sandbox = standardized I/O + dynamic attribute management + execution log.

ZeroSearch §3.4 Eq.1 (see Alg-7). `[paper, kimi-k2.md §3.1.1, line 272]`: "sophisticated tool simulator (functionally equivalent to a world model) executes tool calls … maintains and updates state … controlled stochasticity … successes, partial failures, and edge cases."

Doc §3.2 line 311 `T=0.1` for SUCCESS, `T=0.7` for failure/edge — `[inf:reason]` ("more temp for failure/edge"). `cache_few_shot_k = 5` — `[inf:StableToolBench §3.1]`.

##### Plan entry

`plan.md §2 / Alg-11`, lines 444–503. `Implemented in`: `src/k2_agentic/stage3/world_model.py`.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| 6-step composite: precondition → cache → outcome → outcome-conditioned response → state transition → cache+log (doc §3.2 lines 281–318) | Plan pseudocode lines 456–498: `__init__` with repo/cache/state/log/response_emitter/m; `init_state`; `execute` with the same 6 numbered steps in the same order, each citing its ancestor | Verbatim 6-step composite preserved in order → match |
| Step 1 PRECONDITION — ACEBench §B.1; failure ⇒ no transition (doc §3.2 lines 294–295) | Plan lines 472–474: `if not all(eval_predicate(p, self.state, call.args) for p in spec.preconditions): return Obs(error="precondition_failed"), self.state` with comment "no transition"; boundary (line 502): "Precondition failure ⇒ … **no state transition**, **no cache write**" | Verbatim → match |
| Step 2 CACHE — StableToolBench §3.1; state-signature in key (doc §3.2 lines 297–299) | Plan lines 476–478: `key = (call.tool, hash_args(call.args), signature(self.state)); if key in self.cache: return self.cache[key], self.state`; boundary (line 502): "Cache hit ⇒ returns the cached `Obs` but still increments `clock` … State signature includes a hash of `vars` + `instances` + `clock` so that identical args at different states are distinct cache keys" | Faithful to StableToolBench cache + the stateful generalization the doc highlights → match |
| Step 3 CONTROLLED OUTCOME — ZeroSearch Eq.1, 3-way (doc §3.2 line 301) | Plan lines 480–481: `i = dataset_index if dataset_index is not None else self.state.clock; outcome = sample_from(outcome_dist(i, self.m))` | Delegates to Alg-7 verbatim → match |
| Step 4 OUTCOME-CONDITIONED RESPONSE — StableToolBench Table 13 + state + outcome (doc §3.2 lines 303–311) | Plan lines 483–491: `obs = self.response_emitter.generate(system=API_SERVER_PROMPT, context=[spec.description, spec.interface, few_shot(self.cache, call.tool, k=CACHE_FEW_SHOT_K), summarize(self.state), outcome_directive(outcome)], user=serialize(call.args), schema={"error":"","response":"..."}, T=TEMPERATURE_SUCCESS if outcome=="success" else TEMPERATURE_FAILURE)` | Verbatim doc step 4 (API_SERVER_PROMPT, ≤5 few-shot, state conditioning, outcome directive, T schedule) → match |
| Step 5 STATE TRANSITION — ACEBench §B.1 dynamic attribute mgmt (doc §3.2 lines 313) | Plan line 493: `self.state = apply_effect(spec.effect, self.state, call.args, obs, outcome)`; helper (line 500) describes `apply_effect` evaluating each `StateMutation`'s `condition` + `value_expr` + the failure-mode override | Verbatim → match |
| Step 6 CACHE write-back + LOG (doc §3.2 lines 315–317) | Plan lines 495–497: `self.cache[key] = obs; self.log.append({"call": call, "obs": obs, "outcome": outcome, "state": self.state.copy(deep=True)}); self.state.clock += 1` | Verbatim; deep-copy for log snapshot is a reasonable implementation detail → match |
| `cache_few_shot_k = 5` (StableToolBench §3.1 line 86: "maximum number of examples at five") | Plan line 450: `cache_few_shot_k = 5` tagged `[inf:StableToolBench §3.1, ancestor paper.md line 86]` ("We keep the maximum number of examples at five") | Ancestor value cited verbatim → match |
| `T = 0.1` SUCCESS, `T = 0.7` failure/edge (doc §3.2 line 311, `[inf:reason]`) | Plan line 451: `temperature_success = 0.1`, `temperature_failure = 0.7` tagged `[inf:reason, pipeline_reconstruction.md §3.2 line 311]` ("more temp for failure/edge"). Reconstruction-doc default. | Doc-stated default with the doc's `[inf:reason]` justification = a cited value → match |
| `m = DATASET_SIZE` (see Alg-7); `outcome_dist` params (see Alg-7) | Plan lines 452–453: cross-ref to Alg-7 | Correctly delegated → match |
| Pseudocode integrity — 6-step composite verbatim | Plan pseudocode reproduces the doc's verbatim 6-step structure with per-step ancestor citations | Verbatim → match |
| Inference / prediction procedure | Plan line 503: "the simulator is itself an inference procedure invoked once per tool call inside the rollout (Alg-12). The 6 steps above ARE the procedure; cited per step" | Correctly identifies the 6 steps as the procedure, with per-step citations → match |
| Method hyperparameters | `cache_few_shot_k=5`, `temperature_success=0.1`, `temperature_failure=0.7`, `m`/`outcome_dist` params (all cited) | All symbols resolved → match |
| Cross-refs resolve | `→ §5 / src/k2_agentic/stage3/world_model.py::WorldModelSimulator` (line 446); §5 file (lines 779–784) `Plan references: §1 / numpy | §2 / Alg-11`; citation (line 448) carries ACEBench §3.1.1/§B.1 + StableToolBench §3.1/Table 13 + ZeroSearch §3.3–§3.4 Eq.1 | Bidirectional; all 3 ancestor citations present → match |

**Status**: OK

---

#### Paper anchor — Alg-12 — `execute_real` (hybrid real-sandbox routing) and `generate_trajectory` (the rollout loop)

##### Paper evidence

`pipeline_reconstruction.md §3.3 lines 328–343` (`execute_real`):
```python
# [paper] + [inf:reason: reuse §3.2.1 sandbox infra]
def execute_real(call, task):
    if task.domain in {CODING, SWE}:
        run_in_k8s_sandbox(call.code, task.tests)        # >10k concurrent instances [paper §3.2.1]
        return Obs(pass_rate=run_tests(), stdout=...),   # ground-truth reward = test pass-rate [paper]
    # otherwise: fall back to the simulator
```
`[paper, kimi-k2.md §3.1.1, line 276]`: "real execution sandboxes for scenarios where authenticity is crucial, particularly in coding and software engineering … ground-truth feedback through objective metrics such as test suite pass rates." `[paper, kimi-k2.md §3.2.1]`: K8s sandbox, `>10000` concurrent instances.

`pipeline_reconstruction.md §3.4 lines 345–362` (`generate_trajectory`):
```python
# [inf:ACEBench§3.1.1 multi-agent (user/assistant/tool) + ToolLLM§2.3 turn structure]
def generate_trajectory(agent, task, env, max_turns):
    state = env.init_state(task)
    traj  = [SysMsg(agent.system_prompt)]
    traj += [UserMsg(user_simulator(task, persona=sample_persona()))]
    for t in range(max_turns):
        out = teacher_model.generate(traj, tools=agent.tools)
        traj.append(out)
        for call in out.tool_calls:
            obs, state = env.execute(call, global_idx(), m=DATASET_SIZE)
            traj.append(ToolMsg(obs))
        if out.is_final_answer():
            break
        traj.append(UserMsg(user_simulator.react(traj)))
    return Trajectory(traj, final_state=state, task=task)
```
Doc §3.4 lines 364–365: "ToolLLM's DFSDT … is the *ancestor* of trajectory annotation, but K2 has strong teacher models (K1.5 + in-house experts), so it does **not search — it rolls out and filters** (rejection sampling, §4)."

`SANDBOX_DOMAINS = {CODING, SWE}` — `[paper]` ("particularly in coding and software engineering"). `max_concurrent_sandboxes > 10000` — `[paper §3.2.1]`. `max_turns = T` — doc §3.4 line 349 takes `max_turns` but gives no numeric; ToolLLM §2.2.1 uses "target turn length" without a fixed number; ACEBench §3.1.3 reports 1–8 turns in its data but does not fix a synthesis cap. `K` (proposal draws per task) — doc §5 line 412 / §"Complexity profile" line 440: "n_agents × n_tasks × K rollouts"; the doc gives no numeric K.

##### Plan entry

`plan.md §2 / Alg-12`, lines 505–561. `Implemented in`: `src/k2_agentic/stage3/real_sandbox.py`; `src/k2_agentic/stage3/rollout.py`.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| `execute_real(call, task)` routes CODING/SWE to K8s sandbox, returns Obs with pass_rate (doc §3.3 lines 336–340) | Plan pseudocode lines 520–527: `if task.domain not in SANDBOX_DOMAINS: raise RoutingError; result = sandbox.run(code=call.code, tests=task.tests); return Obs(error="" if result.passed else "test_failure", response=result.stdout, pass_rate=result.pass_rate)` | Verbatim doc routing + the `pass_rate` ground-truth reward; the `raise` on non-sandbox domain is the doc's "fall back to the simulator" inverted into a routing guard (functionally equivalent, driver routes) → match |
| `SANDBOX_DOMAINS = {CODING, SWE}` `[paper]` (doc §3.3; `[paper]` line 276) | Plan line 511: `SANDBOX_DOMAINS = {CODING, SWE}` tagged `[paper, kimi-k2.md §3.1.1, lines 276]` ("particularly in coding and software engineering tasks"). Verbatim routing predicate (§7 row) | Verbatim `[paper]` routing predicate → match |
| `max_concurrent_sandboxes > 10000` `[paper §3.2.1]` | Plan line 512: `max_concurrent_sandboxes > 10000` tagged `[paper, kimi-k2.md §3.2.1]` | Verbatim → match |
| `generate_trajectory` rollout loop: init_state → SysMsg → UserMsg → turn loop (teacher generate → tool_calls → env.execute → ToolMsg → user react) → Trajectory (doc §3.4 lines 349–362) | Plan pseudocode lines 533–552: `state = env.init_state(task); traj = [SysMsg]; traj.append(UserMsg(user_simulator(...))); for t in range(max_turns): out = teacher.generate(traj, tools=...); traj.append(out); for call in (out.tool_calls or []): if isinstance(env, RealSandbox): obs, state = execute_real(...) else: obs, state = env.execute(call, dataset_index=global_idx()); traj.append(ToolMsg(obs)); if out.is_final_answer(): break; traj.append(UserMsg(user_simulator(...))); return Trajectory(messages=traj, final_state=state, task=task)` | Verbatim doc rollout loop; the env-type dispatch implements the hybrid routing (sim vs real) the doc describes → match |
| DFSDT NOT used — rollout+filter instead (doc §3.4 lines 364–365) | Plan note (lines 554): "ToolLLM's DFSDT … is the ancestor of trajectory annotation, but K2 has strong teacher models … so it does **not search — it rolls out and filters** (rejection sampling, Alg-13). DFSDT's branching/depth/node caps are therefore **not used** (§7 row …). The pseudocode reflects this: no backtracking, no child-node sorting." | Faithful to the doc's explicit "not search" decision → match |
| `max_turns = T` — doc gives no numeric (§3.4 line 349); ToolLLM/ACEBench give no fixed synthesis cap | Plan line 513: `[UNRESOLVED — … the doc gives no numeric value; ToolLLM uses "target turn length" without a fixed number; ACEBench reports 1–8 turns in its data but does not fix a synthesis cap]`. `T` left as a required constructor parameter with no invented default. | Genuinely-unresolved numeric correctly carries `[UNRESOLVED]` with the §3.4 + ancestor search targets → acknowledged (advisory #7) |
| `K` (proposal draws per task) — doc gives no numeric (§5 line 412, §"Complexity profile" line 440) | Plan line 514: `[UNRESOLVED — … "n_agents × n_tasks × K rollouts"; the doc gives no numeric K]`. Required parameter, no default. | Genuinely-unresolved correctly carries `[UNRESOLVED]` → acknowledged (advisory #8) |
| Boundary: max_turns exhaustion ⇒ kept as-is; empty tool_calls ⇒ continue; RealSandbox raises on non-sandbox domain (driver routes) | Plan line 555: "max_turns exhaustion ⇒ trajectory kept as-is … Empty tool_calls from the teacher ⇒ no env step that turn … RealSandbox raises if task.domain ∉ SANDBOX_DOMAINS — the driver (Alg-14) is responsible for routing." | Reasonable boundaries consistent with doc → match |
| Pseudocode integrity | Both `execute_real` and `generate_trajectory` reproduce the doc verbatim | Control flow preserved → match |
| Inference / prediction procedure | Plan lines 557–561: 5-step procedure (state init → system+opening user → turn loop → termination → output Trajectory) | Present and ordered → match |
| Method hyperparameters | `SANDBOX_DOMAINS` (cited), `max_concurrent_sandboxes` (cited), `max_turns` `[UNRESOLVED]`, `K` `[UNRESOLVED]` | All symbols resolved or marked → match |
| Cross-refs resolve | `→ §5 / src/k2_agentic/stage3/real_sandbox.py::execute_real` and `rollout.py::generate_trajectory` (line 507); §5 files (lines 786–798) both `Plan references: §1 / kubernetes | §2 / Alg-12` and `§2 / Alg-12`; citation (line 509) carries ToolLLM §2.3 + ACEBench §3.1.1 | Bidirectional; both §5 files name Alg-12 → match |

**Status**: OK

---

#### Paper anchor — Alg-13 — `rejection_sample` (ToolACE DLV rule layer + decomposed model sub-queries with ToolEval ≥4/8 vote + ACEBench EA/PA)

##### Paper evidence

`pipeline_reconstruction.md §4 lines 387–401` (verbatim pseudocode):
```python
# [inf:ToolACE§2.3 (rule+decomposed-model layers)] + [inf:ToolLLM§3.1/A.5 (≥4/8 vote)] + [inf:ACEBench§3.2.3 (EA)]
def rejection_sample(traj, judge, n_votes=8, threshold=4):
    # --- RULE LAYER (ToolACE DLV, no execution) ---
    if not rule_layer(traj):
        return False
    # --- MODEL LAYER: decomposed sub-queries (ToolACE DLV), each a ≥4/8 vote (ToolEval) ---
    votes = {q: [judge.sub_query(traj, q) for _ in range(n_votes)] for q in
             ["hallucination_detection",
              "consistency_validation",
              "tool_response_check"]}
    pass_judge = all(sum(v == PASS for v in votes[q]) >= threshold for q in votes)   # ≥4/8 each
    # --- STATE / PROCESS (ACEBench EA + PA) ---
    pass_state   = all(traj.final_state.matches(t) for t in traj.task.rubric.success_criteria)
    pass_process = process_accuracy(traj, traj.task.rubric.expected_tool_use) >= tau
    return pass_judge and pass_state and pass_process
```

ToolACE §2.3 (ancestor paper.md lines 108–124): rule layer covers 4 aspects (API definition clarity, function calling executability, dialog correctness, data sample consistency); model layer decomposes into 3 sub-queries (Hallucination Detection, Consistency Validation, Tool Response Check), each by an individual expert agent. ToolACE Appendix B Table 4 (ancestor paper.md lines 290–296) lists the rule examples.

ToolLLM §3.1/A.5 (ancestor paper.md lines 344, 360): "generate multiple (≥ 4) predictions and perform a majority vote"; 6 win-rate criteria (lines 348–358): information richness, factuality, reasoning, milestone, exploration, cost.

ACEBench §3.2.3 (ancestor paper.md lines 110–113): EA = all attributes exact-match; PA = n/m.

Doc §4 line 387: `n_votes=8, threshold=4` ("≥4-of-8 majority"); doc §7 row "judge vote threshold & criteria": "ToolEval = ≥4/8 + 6 criteria → same, retargeted to rubric fields." `tau` PA threshold — doc §4 line 399 names `>= tau` but does not fix τ (see Alg-2).

`[paper, kimi-k2.md §3.1.1, lines 274, 278]`: "LLM-based judge evaluates each trajectory against the task rubrics … effectively implements large-scale rejection sampling."

##### Plan entry

`plan.md §2 / Alg-13`, lines 563–602. `Implemented in`: `src/k2_agentic/stage4/rejection_sample.py`; `src/k2_agentic/stage4/rule_layer.py`.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| `rejection_sample` = rule layer → 3 decomposed sub-queries each ≥4/8 vote → EA ∧ PA (doc §4 lines 387–401) | Plan pseudocode lines 577–592: `if not rule_layer(traj): return False; sub_queries = ["hallucination_detection", "consistency_validation", "tool_response_check"]; votes = {q: [judge.sub_query(traj, q) for _ in range(n_votes)] for q in sub_queries}; pass_judge = all(sum(v == PASS for v in votes[q]) >= threshold for q in votes); pass_state = all(target_matches(...) for t in rubric.success_criteria); pass_process = process_accuracy(...) >= tau_process_accuracy; return pass_judge and pass_state and pass_process` | Verbatim doc judge structure → match |
| 3 ToolACE DLV sub-queries (ancestor paper.md §2.3 lines 118–124) | Plan lines 583–585: `hallucination_detection`, `consistency_validation`, `tool_response_check` with the ancestor's aspect descriptions | All 3 ToolACE sub-queries present verbatim → match |
| Rule layer 4 aspects (ToolACE §2.3 + Appendix B Table 4 lines 290–296) | Plan helper (lines 594–598): `check_api_def_clarity`, `check_executability`, `check_dialog_correctness`, `check_sample_consistency` with per-aspect rule descriptions matching Table 4 | All 4 ToolACE rule aspects present, matching Table 4 verbatim → match |
| `n_votes = 8`, `threshold = 4` (doc §4 line 387 + §7 row; ToolLLM §A.5 "≥4 predictions … majority vote") | Plan line 569: `n_votes = 8` tagged `[inf:ToolLLM §3.1/A.5, paper.md lines 344, 360]`; line 570: `threshold = 4` tagged `[inf:ToolLLM §3.1/A.5]; [pipeline_reconstruction.md §4 line 387]` ("≥4-of-8 majority") | Doc-stated values cited → match |
| ToolEval 6 win-rate criteria (ToolLLM §A.5 lines 348–358) | Plan line 572: `information_richness`, `factuality`, `reasoning`, `milestone`, `exploration`, `cost` tagged `[ToolLLM §A.5 paper.md lines 348–358]` | All 6 ToolEval criteria verbatim → match |
| `tau_process_accuracy` — doc names but does not fix (§4 line 399, §7 row) | Plan line 571: `[UNRESOLVED — … the doc names PA ≥ τ but does not fix τ; ACEBench §3.2.3 reports PA as a raw n/m ratio without a pass/fail cut]`. Required parameter, no default. | Genuinely-unresolved correctly carries `[UNRESOLVED]` (already recorded at Alg-2 / advisory #1) → acknowledged (advisory #1, cross-ref) |
| EA exact-match, PA n/m (ACEBench §3.2.3) | Plan helpers (lines 599–600): `process_accuracy(traj, expected_tool_use)` = n/m; `target_matches(state, target)` = exact-match of instance attribute; EA=1 iff all targets match | Faithful to ACEBench §3.2.3 → match |
| Boundary: rule-layer fail ⇒ immediate reject; empty expected_tool_use ⇒ pass_process=True; ties 4/8 count as PASS | Plan line 601: "Rule-layer failure ⇒ immediate reject … `expected_tool_use` empty ⇒ `process_accuracy` undefined; treat as `pass_process = True` … ties (exactly 4/8) count as PASS per the ≥4 rule." | Reasonable boundaries consistent with the ≥4 rule → match |
| Pseudocode integrity — doc judge structure verbatim | Plan pseudocode reproduces the doc's verbatim rule+model+state/process structure | Verbatim → match |
| Inference / prediction procedure | Plan line 602: "the judge runs once per `(trajectory, sub_query)` pair, `n_votes` times; the majority per sub-query; all-three-sub-queries AND EA AND PA must pass. This IS the procedure" | Correctly identifies the procedure with per-stage citations → match |
| Method hyperparameters | `n_votes=8`, `threshold=4` (cited), 6 ToolEval criteria (cited), `tau_process_accuracy` `[UNRESOLVED]` | All symbols resolved or marked → match |
| Cross-refs resolve | `→ §5 / src/k2_agentic/stage4/rejection_sample.py::rejection_sample` (line 565); §5 files (lines 802–814): `rule_layer.py` `Plan references: §2 / Alg-13`; `rejection_sample.py` `Plan references: §1 / numpy | §2 / Alg-13`; citation (line 567) carries ToolACE §2.3 DLV + ToolLLM §3.1/A.5 + ACEBench §3.2.3 | Bidirectional; `rule_layer.py` is a shared helper consumed by Alg-5's file (`synthesize_tools.py`) and Alg-13's file; its `Consumed by` (line 806) lists both, and its owning algorithm is Alg-13 — the symmetry rule holds (Alg-5's `Implemented in` correctly names only `synthesize_tools.py`, the owning file) → match |

**Status**: OK

---

#### Paper anchor — Alg-14 — `kimi_k2_agentic_synthesis` (the unified end-to-end driver §5)

##### Paper evidence

`pipeline_reconstruction.md §5 lines 407–435` (verbatim end-to-end pseudocode):
```python
def kimi_k2_agentic_synthesis(targets=20000, n_agents=1000, n_traj_per_task=K):
    # ---- STAGE 1: tool spec generation  [paper] ----
    real   = ingest_real_mcp(GITHUB_MCP_REPOS)
    tree   = build_context_tree(API_RELATED_PRETRAIN_DOCS)
    synth  = synthesize_tools(tree, example_buffer=[], targets=targets)
    repo   = assemble_repository(real, synth)

    # ---- STAGE 2: agent & task generation  [paper] ----
    agents = generate_agents(repo, n_agents)
    tasks  = [(a, generate_tasks(a, n=N)) for a in agents]

    # ---- STAGE 3 + 4: trajectory generation & rejection sampling  [paper] ----
    sft_corpus = []
    for agent, task_list in tasks:
      for task in task_list:
        env = RealSandbox(task) if task.domain in {CODING, SWE} else WorldModelSimulator(repo)
        for _ in range(K):
            traj = generate_trajectory(agent, task, env, max_turns=T)
            if rejection_sample(traj, LLM_JUDGE):
                sft_corpus.append(traj)
    return sft_corpus
```
Doc §5 lines 437–440 (Complexity profile): Stage 1 LLM-generation-bound (~23k specs); Stage 3 cost center = `n_agents × n_tasks × K` rollouts; acceptance rate `P_Q(A=1)` is the rejection-sampling tax (no number given — §7 row "acceptance rate / corpus size"). `[paper, kimi-k2.md §3.1.1, lines 240–278]`: the whole pipeline.

`targets=20000`, `n_agents=1000`, `K`, `T`, `m` — sourced from their owning algorithms (Alg-5, Alg-8, Alg-12, Alg-7); `K`, `T`, `m` carry `[UNRESOLVED]` tags. `GITHUB_MCP_REPOS`, `API_RELATED_PRETRAIN_DOCS` — required external inputs.

##### Plan entry

`plan.md §2 / Alg-14`, lines 604–653. `Implemented in`: `src/k2_agentic/pipeline.py`.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| End-to-end driver: Stage 1 (Alg-3→4→5→6) → Stage 2 (Alg-8→9) → Stage 3+4 (Alg-12 × K → Alg-13) (doc §5 lines 412–434) | Plan pseudocode lines 617–649: Stage 1 `real = ingest_real_mcp; tree = build_context_tree; synth = synthesize_tools; repo = assemble_repository`; Stage 2 `agents = generate_agents; tasks_by_agent = [(a, generate_tasks(...)) for a in agents]`; Stage 3+4 `for agent, task_list: for task: env = RealSandbox(...) if task.domain in SANDBOX_DOMAINS else WorldModelSimulator(...); for _ in range(n_traj_per_task): traj = generate_trajectory(...); if rejection_sample(...): sft_corpus.append(traj)` | Verbatim doc driver structure → match |
| Hybrid env routing by fidelity-sensitivity (doc §5 line 428) | Plan line 638 comment + pseudocode lines 639–642: `env = (RealSandbox(task, deps.k8s_sandbox) if task.domain in SANDBOX_DOMAINS else WorldModelSimulator(repo_indexed(repo), m=m, response_emitter=...))` | Verbatim routing predicate → match |
| Complexity profile (doc §5 lines 437–440) | Plan line 651: "Stage 1 is LLM-generation-bound (~23k tool specs); Stage 3 is the cost center (`n_agents × n_tasks × K` rollouts, each `O(T)` simulator steps); the acceptance rate `P_Q(A=1)` is the rejection-sampling tax (no number given — §7 row …)" | Faithful → match |
| `targets=20000`, `n_agents=1000`, `K`, `T`, `m=DATASET_SIZE` sourced from owning algorithms (doc §5 line 412) | Plan line 610: all sourced "as above (Alg-5, Alg-8, Alg-12, Alg-7). Defaults recorded in reconstruction §5 line 412; `K`, `T`, `m` carry the `[UNRESOLVED]` tags noted in their owning algorithms." | Correct cross-algorithm resolution; `[UNRESOLVED]` tags inherited → match |
| `GITHUB_MCP_REPOS`, `API_RELATED_PRETRAIN_DOCS` — required external inputs (doc §5) | Plan line 611: "required external inputs (`[paper]`/`[ToolACE §2.1]`)" bundled into `PipelineDeps` | Correctly recorded as external inputs → match |
| Boundary: `repo_indexed(repo)` builds name→ToolSpec map; empty task_list ⇒ agent contributes nothing; RealSandbox only for SANDBOX_DOMAINS | Plan line 652: all three boundaries present | Reasonable and consistent with doc → match |
| Pseudocode integrity — doc driver verbatim | Plan pseudocode reproduces the doc's verbatim end-to-end structure with per-stage algorithm citations | Verbatim → match |
| Inference / prediction procedure | Plan line 653: "the driver IS the end-to-end procedure: Stage 1 → Stage 2 → Stage 3+4 … Output: the accepted-trajectory SFT corpus." | Correctly identifies the driver as the procedure → match |
| Method hyperparameters | `targets`, `n_agents`, `K`, `T`, `m` — all cross-referenced to owning algorithms (with `[UNRESOLVED]` inheritance); external inputs recorded | All symbols resolved or marked → match |
| Cross-refs resolve | `→ §5 / src/k2_agentic/pipeline.py::kimi_k2_agentic_synthesis` (line 606); §5 file (lines 816–821) `Plan references: §2 / Alg-14`; citation (line 608) carries `[paper] §3.1.1 lines 240–278` + doc §5 | Bidirectional → match |

**Status**: OK

---

#### §5 — Algorithm-implementing files

##### Paper evidence

The doc does not name files; what it names is the set of 14 algorithms above that each need an implementing site. The reference set here is the union of algorithms → `File / function` declarations recorded in their plan §2 entries.

##### Plan entry

Every §5 file subsection that implements a §2 algorithm (plan.md §5, lines 661–821): Phase 1 schemas + abstract interfaces + predicates; Phase 2 stage1 files; Phase 3 stage2/stage3 files; Phase 4 stage4 + driver.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Alg-1 → `schemas/tool_spec.py` | §5 file (lines 663–668) exists, `Plan references: §2 / Alg-1 (implements)` | Resolves; symmetry holds (Alg-1 `Implemented in` names this file back) → match |
| Alg-2 → `schemas/state.py`, `observation.py`, `rubric.py`, `agent.py`, `trajectory.py` | §5 files (lines 670–703) all exist, each `Plan references: §2 / Alg-2 (implements)` | Resolves; all 5 files name Alg-2 back → match |
| Alg-3 → `stage1/ingest_real_mcp.py` | §5 file (lines 721–726), `Plan references: §2 / Alg-3` | Resolves; symmetry holds → match |
| Alg-4 → `stage1/context_tree.py` | §5 file (lines 728–733), `Plan references: §2 / Alg-4` | Resolves → match |
| Alg-5 → `stage1/synthesize_tools.py` | §5 file (lines 735–740), `Plan references: §2 / Alg-5` | Resolves → match |
| Alg-6 → `stage1/assemble_repository.py` | §5 file (lines 742–747), `Plan references: §1 / scikit-learn, sentence-transformers, numpy | §2 / Alg-6` | Resolves → match |
| Alg-7 → `stage3/outcome_dist.py` | §5 file (lines 765–770), `Plan references: §1 / numpy | §2 / Alg-7` | Resolves → match |
| Alg-8 → `stage2/generate_agents.py` | §5 file (lines 751–756), `Plan references: §2 / Alg-8` | Resolves → match |
| Alg-9 → `stage2/generate_tasks.py` | §5 file (lines 758–763), `Plan references: §1 / numpy | §2 / Alg-9` | Resolves → match |
| Alg-10 → `stage3/user_simulator.py` | §5 file (lines 772–776), `Plan references: §2 / Alg-10` | Resolves → match |
| Alg-11 → `stage3/world_model.py` | §5 file (lines 779–784), `Plan references: §1 / numpy | §2 / Alg-11` | Resolves → match |
| Alg-12 → `stage3/real_sandbox.py` + `stage3/rollout.py` | §5 files (lines 786–798), both `Plan references: §2 / Alg-12` (real_sandbox also `§1 / kubernetes`) | Resolves; both files name Alg-12 → match |
| Alg-13 → `stage4/rejection_sample.py` + `stage4/rule_layer.py` | §5 files (lines 802–814), both `Plan references: §2 / Alg-13` | Resolves; `rule_layer.py` is a shared helper (consumed by Alg-5's file + Alg-13's file); its owning algorithm is Alg-13 and its `Consumed by` lists both consumers — no symmetry break → match |
| Alg-14 → `pipeline.py` | §5 file (lines 816–821), `Plan references: §2 / Alg-14` | Resolves → match |
| Per-file integrity: required §5 fields filled (`Purpose`, `Public interface`, `Depends on`, `Consumed by`, `Plan references`); `Plan references` includes `§2 / Alg-X`; `Depends on` earlier in §5 (DAG); `Public interface` consistent with `Consumed by` | All §5 file entries (lines 663–821) carry the 5 required fields; `Depends on` entries reference earlier-phase files; `Public interface` signatures match the `Consumed by` caller lists | All §5 files well-formed; DAG holds within phases; the single forward reference (`synthesize_tools` → `stage4/rule_layer`) is explicitly called out in both files' descriptions and resolved by `rule_layer.py`'s minimal dependency surface (only schemas + stdlib `re`) → match |
| Aggregate resolution: every §2 algorithm's `File/function` resolves to a §5 entry; every §2 algorithm named inside another's pseudocode exists in §2; every §5 file's `§2 / Alg-X` resolves to an existing §2 algorithm (symmetry) | All 14 §2 algorithms' `File/function` pointers resolve to §5 entries; cross-algorithm references (`rule_layer_valid` Alg-5→Alg-13; `outcome_dist` Alg-11→Alg-7; `generate_trajectory` Alg-12→Alg-10/11; `rejection_sample` Alg-14→Alg-13; etc.) all point to existing §2 algorithms; every §5 file's `Plan references` points to an existing §2 algorithm | Full aggregate resolution; no orphan §5 file, no dangling §2 pointer → match |

**Status**: OK

---

### Blocker summary

No `mismatch`, `missing-in-plan`, or `unverifiable` Comparison verdicts were recorded. Every genuinely-unresolved slot carries an `[UNRESOLVED — search target: …]` marker with a concrete search target (advisories below).

| # | Plan location | Paper § + lines | Gap type | Description |
|---|---|---|---|---|
| 1 | §2 / Alg-2 line 123 (and Alg-13 line 571) | pipeline_reconstruction.md §4 line 399, §7 row "judge vote threshold & criteria" | acknowledged | `[UNRESOLVED — the doc does not fix the τ process-accuracy threshold for PA]` — search target: ACEBench §3.2.3 (PA reported as raw n/m, no cut) |
| 2 | §2 / Alg-4 line 207 | pipeline_reconstruction.md §7 row "context-tree source" | acknowledged | `[UNRESOLVED — the exact pretraining corpus slice is not available]` — search target: ToolACE §2.1 Speciation (API-related pretraining docs) |
| 3 | §2 / Alg-5 line 239 | pipeline_reconstruction.md §7 row "evolution mechanism" | acknowledged | `[UNRESOLVED — does not fix the per-operator application probability or the subtree-sampling distribution]` — search target: ToolACE §2.1 (no fixed probabilities; uniform defaults tagged as doc defaults) |
| 4 | §2 / Alg-6 line 282 | pipeline_reconstruction.md §1.3 line 157 | acknowledged | `[UNRESOLVED — the doc asserts coverage.balanced but does not give the numeric balance ratio]` — search target: doc §1.3/§7 (default 0.5±ε tagged as doc default) |
| 5 | §2 / Alg-9 line 383 | pipeline_reconstruction.md §2.2 lines 204–209; ToolACE §2.2.2 lines 100–102 | acknowledged | `[UNRESOLVED — the doc names the LOSS_LOWER/LOSS_UPPER band but does not give numeric thresholds]` — search target: ToolACE §2.2.2 (bounds calibrated per-student from prior data) |
| 6 | §2 / Alg-9 line 384 | pipeline_reconstruction.md §2.2 lines 191–196 | acknowledged | `[UNRESOLVED — the doc does not fix the per-task rubric target counts]` — search target: doc §2.2 (LLM-decided; floor 1 success criterion + 1 expected call) |
| 7 | §2 / Alg-12 line 513 | pipeline_reconstruction.md §3.4 line 349; ToolLLM §2.2.1; ACEBench §3.1.3 | acknowledged | `[UNRESOLVED — the doc gives no numeric max_turns T]` — search target: ToolLLM/ACEBench (no fixed synthesis cap; ACEBench data spans 1–8 turns) |
| 8 | §2 / Alg-12 line 514 / Alg-14 line 610 | pipeline_reconstruction.md §5 line 412, §"Complexity profile" line 440 | acknowledged | `[UNRESOLVED — the doc gives no numeric K (proposal draws per task)]` — search target: doc §5/§7 row "acceptance rate / corpus size" (no anchor) |

Gap types: `missing` · `incorrect` · `unverifiable` (all **blockers**) · `acknowledged` (**advisory**, does NOT trigger FAIL).

**Blockers**: 0 · **Advisories**: 8

---

VERDICT: PASS — plan covers every paper-stated algorithm / method component (14 §2 entries Alg-1..Alg-14 + §5 aggregate) with paper-faithful detail; ZeroSearch Eq.1 and the `outcome_dist` 3-way formula copied VERBATIM; ToolACE Eq.1 (`H_M`) copied VERBATIM; every borrowed algorithm verified against the cited ancestor `paper.md` section on disk (ToolACE §2.1/§2.2.2–§2.2.3/§2.3+Table 4, ACEBench §3.1.1/§B.1/§3.2.3, ToolLLM §2.2/§2.3/§A.5, StableToolBench §3.1/Table 13, ZeroSearch §3.4 Eq.1, SelfInstruct §2.2); every doc-stated default carried with the doc's own §7 citation and justification (not a silent fill); every genuinely-unresolved numeric (τ, LOSS band, max_turns T, K, coverage ratio, mutation probabilities, rubric counts, pretraining corpus slice) carries an `[UNRESOLVED — search target]` marker; §2↔§5 cross-ref symmetry holds for all 14 algorithms including the shared `rule_layer.py` helper.
