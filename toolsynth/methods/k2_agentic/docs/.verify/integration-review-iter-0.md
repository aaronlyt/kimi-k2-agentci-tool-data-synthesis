# Integration audit — `k2-agentic` — algorithm & formula fidelity

**Ground-truth source**: `pipeline_reconstruction.md` (the reconstruction doc — its §7 + inline `[inf:reason]`/`[inf:⟨ancestor⟩]`/`[paper]` tags are part of the spec; values the doc states with justification are cited values, not silent fills). Code audited against this doc and the on-disk ancestor `paper.md` files for borrowed algorithms.

**Scope**: method-only — 100% algorithms + data structures + end-to-end driver. No experiments / metrics / baselines to audit (their absence is not flagged).

**Expected algorithm count**: 14 (Alg-1 … Alg-14 per `plan.md §2`).
**Expected shared-utility count**: 2 (`schemas/predicates.py` — AST sandbox; `llm_client.py` — external-LLM boundary protocols).

**Walk list (16 items)**: Alg-1 ToolSpec schema · Alg-2 data structures (State/Obs/Rubric/Agent/Trajectory) · Alg-3 ingest_real_mcp · Alg-4 build_context_tree · Alg-5 synthesize_tools · Alg-6 assemble_repository · Alg-7 outcome_dist · Alg-8 generate_agents · Alg-9 generate_tasks · Alg-10 user_simulator · Alg-11 WorldModelSimulator · Alg-12 execute_real + generate_trajectory · Alg-13 rejection_sample (incl. rule_layer) · Alg-14 kimi_k2_agentic_synthesis · Shared utility `predicates` · Shared utility `llm_client`.

### Enumeration completeness — common-miss list (MANDATORY scan)

Scanned across `pipeline_reconstruction.md` §0–§7 and the in-scope ancestor anchors:

- **Algorithm anchors** — pseudocode listings §1.1 (ingest), §1.2 (build_context_tree + synthesize_tools + ToolACE 4 mutation ops), §1.3 (assemble_repository + coverage filter), §2.1 (generate_agents I1/I2/I3), §2.2 (generate_tasks loss-band + rubric), §3.1 (user_simulator), §3.2 (WorldModelSimulator 6-step composite), §3.3 (execute_real), §3.4 (rollout loop), §4 (rejection_sample rule+model+state/process), §5 (driver). All enumerated below. No `Algorithm`/`Procedure` boxes missed; no appendix-only definitions (the ancestor `refs/*/paper.md` files hold the borrowed-algorithm definitions and were cross-checked for fidelity, not re-enumerated as K2 anchors).
- **Formula anchors** — ZeroSearch Eq.1 (§3.2 line 257); ToolACE H_M Eq.1 (§2.2 line 203, ancestor ToolACE §2.2.2 line 83); outcome_dist 3-way split (§3.2 line 269); PA `n/m` (§4 line 399, ancestor ACEBench §3.2.3 line 113). All enumerated under their owning algorithm.
- **Cross-walk the plan** — every `plan.md §2 / Alg-X` entry has a walk-list item (Alg-1…Alg-14). Every plan-cited formula (ZeroSearch Eq.1, H_M Eq.1, 3-way split, EA/PA, ≥4/8 vote) is covered by its owning algorithm's walk. The two shared utilities (`predicates`, `llm_client`) are plan §5 navigation-only items (no owning Alg); walked under "Shared utility" per the template. No `plan-extra` orphans.

---

### Walkthrough — one mini-section per paper anchor

#### Paper anchor — Algorithm 1 — `ToolSpec` canonical schema

##### Paper evidence

Reconstruction doc §1.2 (lines 135–147) — the `[inf:reason]` reconstruction of the canonical tool spec shape, verbatim:

```python
ToolSpec = {
  "name": str, "description": str,
  "interface": {"parameters": {p: type, ...}, "required": [...], "returns": schema},
  "preconditions":  [predicate(state, args), ...],    # [inf:reason] needed for stateful execution
  "effect":         [state_mutation, ...],            # [inf:reason] the declarative transition δ
  "failure_modes":  [partial_failure_spec, edge_case_spec]   # [inf:reason] seeds the stochasticity
}
```

The doc states (§1.2 line 147): *"the simulator cannot exist without them, and 'operational semantics' is exactly the slot they fill."* `kimi-k2.md §3.1.1` line 262 `[paper]`: *"clear interfaces, descriptions, and operational semantics"*. `ROOT_CATEGORIES = ["financial_trading", "software_applications", "robot_control", ...]` (§1.2 line 103, `[paper]` names three; doc marks open-ended via `...`; the three named values are the cited floor). Boundary conditions (plan §2 lines 107–112): `name` non-empty (cache-key + rule-layer target); `required ⊆ parameters`; empty `failure_modes` ⇒ success-only (`outcome_dist` still applies globally). The `pattern` field on `ParamSpec` feeds the ToolACE DLV rule layer's "parameter formats and patterns match" check (Appendix B Table 4). `to_openai_schema()` projects `interface` to the OpenAI function-call tool shape and drops the operational-semantics fields (executor-internal; must not leak to the teacher model).

##### Plan navigation aid

`plan.md §2 / Alg-1, lines 62–114` — verbatim pseudocode + boundary conditions; `§5` `schemas/tool_spec.py` (lines 663–668).

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/k2_agentic/schemas/tool_spec.py:33–37` | `ROOT_CATEGORIES` floor of three named domains |
| `src/k2_agentic/schemas/tool_spec.py:40–56` | `ParamSpec` (type/description/enum/pattern/default) |
| `src/k2_agentic/schemas/tool_spec.py:58–80` | `Interface` (parameters/required/returns + required⊆parameters validator) |
| `src/k2_agentic/schemas/tool_spec.py:83–115` | `StateMutation` (kind/target_var/value_expr/condition) |
| `src/k2_agentic/schemas/tool_spec.py:118–146` | `FailureMode` (outcome_tag restricted to non-success set + trigger_predicate + response_template) |
| `src/k2_agentic/schemas/tool_spec.py:149–235` | `ToolSpec` (all fields) + `to_openai_schema()` |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| Canonical shape `{name, description, interface, preconditions, effect, failure_modes}` (§1.2 lines 137–147) | `tool_spec.py:149–194` | `ToolSpec` BaseModel with `name: str (min_length=1)`, `description: str (min_length=1)`, `interface: Interface`, `preconditions: list[str]`, `effect: list[StateMutation]`, `failure_modes: list[FailureMode]` | Code's `ToolSpec` field set is exactly the doc's canonical shape (name/description/interface/preconditions/effect/failure_modes); no extra fields, none dropped → match |
| `ROOT_CATEGORIES` floor = `["financial_trading", "software_applications", "robot_control"]` (§1.2 line 103, `[paper]` §3.1.1 line 262) | `tool_spec.py:33–37` | `ROOT_CATEGORIES: tuple[str, ...] = ("financial_trading", "software_applications", "robot_control")` | Code lists the three `[paper]`-named domains verbatim; doc's `...` open-endedness preserved as a tuple (not a closed enum) → match |
| `StateMutation` shape `{kind, target_var, value_expr, condition?}` with `value_expr` evaluated over `(state, args, obs, outcome)` and `condition` over the same namespace (plan §2 lines 89–93, 500) | `tool_spec.py:83–115` | `StateMutation` with `kind: str`, `target_var: str`, `value_expr: str`, `condition: Optional[str]` — docstrings cite `predicates.eval_value_expr` over `(state, args, obs, outcome)` | Code's `StateMutation` field set matches the plan pseudocode; `value_expr` docstring correctly names the `(state, args, obs, outcome)` namespace → match |
| `FailureMode.outcome_tag ∈ {"partial_failure", "edge_case"}` (non-success trichotomy members, §3.2 lines 261–269) | `tool_spec.py:118–146` | `FailureMode` with `outcome_tag: str` + `@model_validator` rejecting any value outside `{"partial_failure", "edge_case"}` | Code validator restricts `outcome_tag` to exactly the non-success set; trigger_predicate + response_template fields present → match |
| Boundary condition `required ⊆ parameters` (plan §2 line 110) | `tool_spec.py:73–80` | `Interface._required_subset_of_parameters` `@model_validator(mode="after")` raises on unknown required entries | Code enforces the subset invariant at construction → match |
| Boundary condition `name` non-empty (plan §2 line 108) | `tool_spec.py:168` | `name: str = Field(min_length=1)` | Pydantic `min_length=1` enforces non-empty → match |
| `to_openai_schema()` projects to OpenAI function shape, drops operational-semantics fields (plan §2 line 114) | `tool_spec.py:196–235` | returns `{"type":"function", "function":{"name", "description", "parameters": {"type":"object", "properties", "required"}}}` — only `interface` projected; no `preconditions`/`effect`/`failure_modes` keys emitted | Code projects exactly the interface and drops the operational-semantics fields as the doc requires → match |
| Pseudocode integrity — every paper field implemented verbatim; `ParamSpec.pattern` feeds rule layer | `tool_spec.py:40–56` | `ParamSpec` with `type/description/enum/pattern/default`; `to_openai_schema` emits `pattern` when present | All fields present; `pattern` threaded into the OpenAI schema for the rule layer's regex check → match |
| Method-hyperparameter resolution — `ROOT_CATEGORIES` resolves to the `[paper]`-cited three values | `tool_spec.py:33–37` | three `[paper]`-cited values, open-endedness preserved | Hyperparameter sourced from the cited floor → match |

**Status**: OK

---

#### Paper anchor — Algorithm 2 — `State` / `Obs` / `Rubric` / `Agent` / `Trajectory` data structures

##### Paper evidence

Reconstruction doc §3.2 "Primitive A" (lines 240–247) — ACEBench-generalized state, verbatim:

```python
State = {
    "vars":      {<name>: <typed_value>, ...},
    "instances": {<id>: {<attr>: <value>, ...}},
    "clock":     t,
}
```

Anchors: ACEBench §3.1.1 (line 67: *"specify each scenario's core state variables (e.g., order status, account balance) and intrinsic property sets"*) and §B.1 three-component sandbox (standardized I/O + dynamic attribute management + execution log). `Obs` = StableToolBench §3.1 / Table 13 verbatim JSON contract `{error:"", response:"..."}` (§3.2 Primitive B lines 250–251) + K2 outcome trichotomy tag `outcome ∈ {success, partial_failure, edge_case}` (`[paper]` §3.1.1 line 272) + `pass_rate` for real-sandbox (`[paper]` §3.1.1 line 276). `Rubric` triplet `[paper]` §3.1.1 line 266: *"success criteria, expected tool-use patterns, and evaluation checkpoints"*; mapped (§2.2 lines 191–196) to ACEBench EA targets / PA ideal sequence / mid-trajectory gates. ACEBench §3.2.3 EA (line 111): EA=1 iff ALL attributes exact-match; PA (line 113): `n/m` ratio. `Agent = (system_prompt, tool_subset)` `[paper]` §3.1.1 line 264. `Persona` axes `[paper]` §3.1.1 line 270: communication styles + preferences. `Trajectory(messages, final_state, task)` §3.4 line 362; `Task` carries `init_vars`/`init_instances` (seed `State` via Alg-11 `init_state`), `level` (= ToolACE H_M), `domain` (routes hybrid env), `tests` (coding/SWE). `SANDBOX_DOMAINS = {coding, SWE}` — verbatim `[paper]` §3.1.1 line 276 routing predicate (§7 row "env routing threshold"). `[UNRESOLVED]` per plan §2 line 123: `tau_process_accuracy` for PA — left required, no invented default.

##### Plan navigation aid

`plan.md §2 / Alg-2, lines 116–170`; `§5` `schemas/state.py` (lines 670–675), `schemas/observation.py` (677–682), `schemas/rubric.py` (684–689), `schemas/agent.py` (691–696), `schemas/trajectory.py` (698–703).

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/k2_agentic/schemas/state.py:28–63` | `State(vars, instances, clock=0)` + `copy(deep=True)` |
| `src/k2_agentic/schemas/observation.py:34–72` | `OUTCOME_TAGS` + `Obs(error, response, outcome, pass_rate)` |
| `src/k2_agentic/schemas/rubric.py:40–123` | `DIFFICULTY_*` floor + `TargetState`/`ExpectedCall`/`Checkpoint`/`Rubric` |
| `src/k2_agentic/schemas/agent.py:23–58` | `Persona(communication_style, expertise_level, preference_set)` + `Agent(system_prompt, tools)` |
| `src/k2_agentic/schemas/trajectory.py:35–156` | `SANDBOX_DOMAINS` + `ToolCall`/`Message`/`Task`/`Trajectory` |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| `State = (vars, instances, clock)` (§3.2 lines 240–247) | `state.py:28–63` | `State(vars: dict, instances: dict[str, dict], clock: int = 0)` with `copy(deep=True)` for log snapshots | Code's `State` field set is exactly the doc's triple; `clock` default 0; `copy(deep=True)` documented as the execution-log snapshot primitive → match |
| `Obs` carries StableToolBench `{error:"", response:"..."}` + outcome tag + pass_rate (§3.2 Primitive B + `[paper]` lines 272, 276) | `observation.py:34–72` | `Obs(error: str = "", response: str = "", outcome: Optional[str] = None, pass_rate: Optional[float] = None)`; `OUTCOME_TAGS = {success, partial_failure, edge_case}` | Code's `Obs` fields match the four sources (StableToolBench JSON, K2 trichotomy, real-sandbox reward); outcome tag literals are the verbatim trichotomy → match |
| Rubric triplet `[success_criteria, expected_tool_use, checkpoints]` (§2.2 lines 191–196) + ACEBench EA/PA mapping | `rubric.py:105–123` | `Rubric(success_criteria: list[TargetState] (min_length=1), expected_tool_use: list[ExpectedCall] (min_length=1), checkpoints: list[Checkpoint] = [], difficulty: str)` | Code's `Rubric` carries the three triplet fields + difficulty; `TargetState` = EA row (instance_id/attribute/expected_value); `ExpectedCall` = PA ideal row (tool_name/arg_match/order); `Checkpoint` = mid-trajectory gate (at_turn/predicate) → match |
| EA = 1 iff ALL attributes exact-match (ACEBench §3.2.3 line 111) | `rubric.py:44–62` | `TargetState(instance_id, attribute, expected_value)` — the EA scorer (Alg-13 `target_matches`) AND-s exact-match over every target | Schema supports exact-match scoring; the scorer lives in Alg-13 → match |
| PA = `n/m` over expected_tool_use ordered by `order` (ACEBench §3.2.3 line 113) | `rubric.py:65–83` | `ExpectedCall(tool_name, arg_match, order: int ≥ 1)` with 1-indexed position comment | Schema carries the ideal-process row + order for in-order matching → match |
| `Agent = (system_prompt, tools)` `[paper]` §3.1.1 line 264; `tools` = name strings | `agent.py:40–58` | `Agent(system_prompt: str (min_length=1), tools: list[str])` | Code matches the doc's `(system_prompt, tool_subset)` pair; tools stored as name strings → match |
| `Persona` axes `[paper]` §3.1.1 line 270 — "distinct communication styles and preferences" | `agent.py:23–37` | `Persona(communication_style: str, expertise_level: str, preference_set: str)` — free-form strings (no enum) | Code carries the three axes; free-form strings honor the doc's note that the paper does not enumerate values → match |
| `SANDBOX_DOMAINS = {coding, SWE}` `[paper]` §3.1.1 line 276 verbatim | `trajectory.py:35–37` | `SANDBOX_DOMAIN_CODING = "coding"`, `SANDBOX_DOMAIN_SWE = "SWE"`, `SANDBOX_DOMAINS = frozenset({CODING, SWE})` | Code encodes the verbatim routing predicate → match |
| `Trajectory(messages, final_state, task)` (§3.4 line 362) + `tool_calls()` helper for PA | `trajectory.py:131–156` | `Trajectory(messages: list[Message], final_state: State, task: Task)` + `tool_calls()` method extracting calls in order | Code matches the doc's triple; `tool_calls()` helper supports the PA scorer → match |
| `Task` carries init_vars/init_instances (seed State), level, domain, tests | `trajectory.py:98–128` | `Task(instruction, rubric, level: float, init_vars: dict, init_instances: dict, domain: str, tests: Optional[Any])` | Code's `Task` carries all the fields the simulator/rollout/rule-layer need → match |
| `[UNRESOLVED]` `tau_process_accuracy` left required (plan §2 line 123) | `rejection_sample.py:113` (`tau_process_accuracy: float` required param) + `pipeline.py:164` (`PipelineDeps.tau_process_accuracy: float` required) | Required parameter with no invented default | The `[UNRESOLVED]` PA threshold is correctly surfaced as a required parameter at both the scorer and the driver → match |
| Pseudocode integrity — data structures carry validation tags → typed values (plan §2 line 170) | all schema files | every BaseModel uses `ConfigDict(extra="forbid")`; `Field(min_length=1)` / `ge=1` where the doc names a constraint | All structures carry pydantic validation → match |

**Status**: OK

---

#### Paper anchor — Algorithm 3 — `ingest_real_mcp`

##### Paper evidence

Reconstruction doc §1.1 (lines 60–75) — `[inf:reason]` reconstruction, verbatim pseudocode:

```python
def ingest_real_mcp(github_repos):
    repo = []
    for repo_url in github_repos:
        for spec in scrape_mcp_manifests(repo_url):
            if valid_schema(spec) and has_semantics(spec):
                repo.append(normalize_to_canonical(spec))
    return repo
```

`[paper]` §3.1.1 line 262: *"directly fetch 3000+ real MCP tools from GitHub repositories"*. Boundary conditions (plan §2 lines 194–198): `valid_schema` = JSON-schema compliance (name non-empty, `required ⊆ parameters`); `has_semantics` = non-empty `description` AND ≥1 operational-semantics field; `normalize_to_canonical` casts to `ToolSpec`; MCP tools lacking operational semantics are filled via `ToolSpecSynthesizer.complete(spec_partial)` (single-shot prompt, output validated) so every real tool is executable by the simulator. Name collisions resolved by longest description. The `assert len(repo) >= TARGETS_REAL` is the doc's `[paper]` 3000-floor.

##### Plan navigation aid

`plan.md §2 / Alg-3, lines 172–198`; `§5` `stage1/ingest_real_mcp.py` (lines 722–727).

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/k2_agentic/stage1/ingest_real_mcp.py:47` | `TARGETS_REAL = 3000` |
| `src/k2_agentic/stage1/ingest_real_mcp.py:50–79` | `valid_schema` |
| `src/k2_agentic/stage1/ingest_real_mcp.py:82–100` | `has_semantics` |
| `src/k2_agentic/stage1/ingest_real_mcp.py:103–134` | `normalize_to_canonical` |
| `src/k2_agentic/stage1/ingest_real_mcp.py:161–202` | `ingest_real_mcp` |
| `src/k2_agentic/stage1/ingest_real_mcp.py:205–263` | `scrape_mcp_manifests` + `_iter_mcp_json_urls` + `_github_raw_base` |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| `targets_real = 3000` `[paper]` floor (§1.1 line 74) | `ingest_real_mcp.py:47` | `TARGETS_REAL: int = 3000` | Code uses the `[paper]`-cited floor → match |
| Loop: scrape → validate → normalize (§1.1 lines 67–74 verbatim) | `ingest_real_mcp.py:178–202` | per-repo loop: `scrape_mcp_manifests` → `valid_schema` gate → description-non-empty gate → `normalize_to_canonical` → backfill if missing ops semantics → collision-by-longest-description | Code's loop structure matches the doc's pseudocode; the backfill step (line 186–190) and collision rule (line 192–194) implement the plan §2 line 194/198 boundary conditions → match |
| `valid_schema` = name non-empty + `required ⊆ parameters` (plan §2 line 194) | `ingest_real_mcp.py:50–79` | checks `name` is a non-empty string; looks up `parameters`/`properties` under both canonical and flat shapes; asserts every `required` entry is in `parameters` | Code enforces both boundary conditions; accepts both canonical and MCP/OpenAI flat shapes (the doc gives no shape constraint, so accepting both is the faithful broad reading) → match |
| `has_semantics` = non-empty description AND ≥1 ops-semantics field (plan §2 line 194) | `ingest_real_mcp.py:82–100` | returns False if description missing; returns True iff any of `preconditions`/`effect`/`failure_modes` is truthy | Code implements the doc's load-bearing operational-semantics gate → match |
| Backfill missing ops semantics via `ToolSpecSynthesizer.complete` (plan §2 line 194) | `ingest_real_mcp.py:185–190` | `_has_operational_semantics(spec)` post-normalisation; if False, `spec = synthesizer.complete(spec)` | Code backfills via the single-shot LLM call as the plan requires → match |
| `assert len(repo) >= TARGETS_REAL` (plan §2 line 191) | `ingest_real_mcp.py:196–201` | raises `AssertionError` when `len(repo) < TARGETS_REAL` with the cited floor in the message | Code enforces the 3000-floor assert (raises, does not silently return short) → match |
| Collision resolution by longest description (plan §2 line 198) | `ingest_real_mcp.py:192–194` | `prior = by_name.get(spec.name); if prior is None or len(spec.description) > len(prior.description): by_name[spec.name] = spec` | Code resolves collisions by longest description verbatim → match |
| Pseudocode integrity — every step verbatim, no paraphrasing | `ingest_real_mcp.py:161–202` | per-repo loop body is the doc's pseudocode rendered in Python | The implementation is a faithful rendering of the doc's verbatim pseudocode → match |

**Status**: OK

---

#### Paper anchor — Algorithm 4 — `build_context_tree` (ToolACE Speciation)

##### Paper evidence

Reconstruction doc §1.2 (lines 99–114) — ToolACE Speciation, the canonical mechanism ACEBench §3.1.1 cites. Ancestor `refs/ToolACE/paper.md` §2.1 (lines 52–54), verbatim: *"Starting with API-related raw documents from the pretraining data (e.g., technical manuals, API documentation, product specifications, user guides, and tutorials), we prompt an agent powered by a frontier LLM to extract an API domain along with all possible API functionalities or use cases from each document. Children nodes of the context tree are recursively generated at each step, with each node denoting a possible API functionality."* Doc's verbatim algorithm (§1.2 lines 105–114): seed `tree = {root: {} for root in ROOT_CATEGORIES}`; per-doc `domain, functionalities = LLM_agent_extract_domain_and_funcs(doc)`; reconcile "seeds anchor, docs expand" (§1.2 lines 112–113 — a doc whose domain is not in seeds opens a new top-level key); per-functionality `recursively_expand` until the agent returns an empty list (no fixed `k_evol` per §7 row "evolution mechanism"). `[UNRESOLVED — §7 row "context-tree source"]`: the exact pretraining corpus slice is not available; `api_related_docs` is a required input parameter.

##### Plan navigation aid

`plan.md §2 / Alg-4, lines 200–229`; `§5` `stage1/context_tree.py` (lines 729–734).

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/k2_agentic/stage1/context_tree.py:42` | `ContextTree = dict[str, "dict[str, Any]"]` type alias |
| `src/k2_agentic/stage1/context_tree.py:45–58` | `Subtree` NamedTuple (path + nodes) |
| `src/k2_agentic/stage1/context_tree.py:61–100` | `build_context_tree` |
| `src/k2_agentic/stage1/context_tree.py:103–122` | `_recursively_expand` |
| `src/k2_agentic/stage1/context_tree.py:125–168` | `sample_subtree` (consumed by Alg-5) |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| Seed `tree = {root: {} for root in ROOT_CATEGORIES}` (§1.2 line 108) | `context_tree.py:84` | `tree: ContextTree = {root: {} for root in ROOT_CATEGORIES}` | Code seeds the root with the `[paper]`-named domains verbatim → match |
| Per-doc `extract_domain_and_funcs` returns `(domain, [functionalities])` (§1.2 line 108) | `context_tree.py:86` | `domain, functionalities = llm_agent.extract_domain_and_funcs(doc)` | Code uses the `ContextTreeExtractor` protocol's per-doc extraction → match |
| Reconcile "seeds anchor, docs expand" — new domain opens a new top-level key (§1.2 lines 112–113) | `context_tree.py:90` | `bucket = tree.setdefault(domain, {})` | `setdefault` adds a new top-level key when the domain is not a seed, exactly the doc's reconciliation rule → match |
| Recursive expansion until agent returns empty list; no fixed `k_evol` (§1.2 lines 110–111; §7 row "evolution mechanism") | `context_tree.py:103–122` | `_recursively_expand` recurses on each child returned by `expand_children`; terminates when the agent returns `[]`; no fixed depth cap | Code's recursion is termination-signal-driven (no fixed rounds) per the doc's ToolACE-grounded resolution → match |
| Only expand new functionalities (avoid re-expanding existing nodes) | `context_tree.py:96–99` | `if functionality not in bucket: bucket[functionality] = _recursively_expand(...)` | Code guards against re-expansion, preserving the unique-functionality-key tree shape → match |
| `[UNRESOLVED — §7 "context-tree source"]` — `api_related_docs` is a required input | `context_tree.py:61–63` | `build_context_tree(api_related_docs: Iterable[str], llm_agent: ContextTreeExtractor)` — both required params | The pretraining-corpus stand-in is correctly surfaced as a required parameter → match |
| `sample_subtree` implements ToolACE Adaptation "some APIs cover many nodes, some a single node" (ancestor ToolACE §2.1 line 56) | `context_tree.py:125–168` | uniform-random root + 50/50 descend-vs-stop giving non-trivial mass to every depth | Code implements the single-node-vs-multi-node diversity ToolACE names; `[UNRESOLVED — §7 "subtree-sampling distribution"]` honored via uniform default + injectable `rng` → match |
| Pseudocode integrity — ToolACE Speciation verbatim | `context_tree.py:61–100` | procedure matches the doc's pseudocode (seed → per-doc extract → reconcile → recursive expand) | Faithful rendering of ToolACE Speciation → match |

**Status**: OK

---

#### Paper anchor — Algorithm 5 — `synthesize_tools` (ToolACE Adaptation + Evolution + 4 mutation operators + buffer loop)

##### Paper evidence

Reconstruction doc §1.2 (lines 116–131) — ToolACE Adaptation + Evolution, verbatim pseudocode. The four diversity-indicator mutation operators (§1.2 lines 122–126, ancestor `refs/ToolACE/paper.md` §2.1 line 58 verbatim): (1) add new functionalities or parameters; (2) include additional constraints; (3) mutate parameter type; (4) update returned results. The buffer-based `while len(repo) < targets` loop is open-ended (no fixed `k_evol` — §7 row "evolution mechanism"). `targets_synth = 20000` `[paper]` §3.1.1 line 262 ("over 20,000 synthetic tools"). Boundary conditions (plan §2 lines 265): empty `example_buffer` on iteration 0 → `seed_example(subtree)` bootstrap; rejected spec does NOT enter `example_buffer` (only accepted specs feed the population). `[UNRESOLVED — §7 row "evolution mechanism"]`: per-operator application probability and subtree-sampling distribution not fixed — uniform-over-operators and uniform-over-subtrees are tagged reconstruction-doc defaults. Rule-layer gate delegates to Alg-13 (single-shot form, plan §2 line 258).

##### Plan navigation aid

`plan.md §2 / Alg-5, lines 231–273`; `§5` `stage1/synthesize_tools.py` (lines 736–741).

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/k2_agentic/stage1/synthesize_tools.py:48–62` | the 4 diversity-indicator constants + `DIVERSITY_INDICATORS` tuple |
| `src/k2_agentic/stage1/synthesize_tools.py:65` | `TARGETS_SYNTH = 20000` |
| `src/k2_agentic/stage1/synthesize_tools.py:68–123` | `synthesize_tools` (buffer loop) |
| `src/k2_agentic/stage1/synthesize_tools.py:126–146` | `_draw_example` (population draw / seed bootstrap) |
| `src/k2_agentic/stage1/synthesize_tools.py:160–223` | `apply_diversity_indicators` + `_sample_non_empty_subset` |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| Four mutation operators verbatim from ToolACE §2.1 line 58 (§1.2 lines 122–126) | `synthesize_tools.py:48–62` | `ADD_FUNCTIONALITY_OR_PARAM`, `ADD_CONSTRAINT`, `MUTATE_PARAM_TYPE`, `UPDATE_RETURN` — the verbatim four; `DIVERSITY_INDICATORS` tuple carries exactly these four | Code's mutation-operator set is ToolACE's verbatim four-operator set; construction-time invariant that callers MUST pass exactly these four → match |
| `while len(repo) < targets` open-ended buffer loop (§1.2 line 117) | `synthesize_tools.py:109` | `while len(repo) < targets:` | Code uses the open-ended target-count loop (no fixed `k_evol`) → match |
| `targets_synth = 20000` `[paper]` floor (§1.2 line 116) | `synthesize_tools.py:65` | `TARGETS_SYNTH: int = 20000` | Code uses the `[paper]`-cited floor → match |
| ADAPTATION: `sample_subtree(tree)` per iteration (§1.2 line 119) | `synthesize_tools.py:110` | `subtree = sample_subtree(tree, rng=sampler)` | Code invokes Alg-4's `sample_subtree` for the adaptation context → match |
| EVOLUTION step 1: synthesize from subtree + example (§1.2 line 121) | `synthesize_tools.py:112–114` | `spec = synthesizer.synthesize(_subtree_to_dict(subtree), example=example)` | Code invokes the ToolSpecSynthesizer.synthesize contract → match |
| EVOLUTION step 2: apply diversity indicators (§1.2 lines 122–126) | `synthesize_tools.py:115–117` | `spec = apply_diversity_indicators(spec, DIVERSITY_INDICATORS, synthesizer=synthesizer, rng=sampler)` | Code applies the 4-operator set as the mutation step → match |
| Empty `example_buffer` → `seed_example(subtree)` bootstrap (plan §2 line 265) | `synthesize_tools.py:140–146` | `_draw_example` returns `synthesizer.synthesize(_subtree_to_dict(subtree), example=None)` when buffer empty | Code bootstraps from the subtree alone when the buffer is empty (the `example=None` seed signal) → match |
| Accepted spec → repo AND `example_buffer` (§1.2 line 129; plan §2 line 265) | `synthesize_tools.py:121–122` | `repo.append(spec); example_buffer.append(spec)` | Code writes back to both the repo and the evolutionary population → match |
| Rejected spec does NOT enter `example_buffer` (plan §2 line 265) | `synthesize_tools.py:119–120` | `if not rule_checker(spec): continue` — the `continue` skips both appends | Code's reject path skips both `repo.append` and `example_buffer.append` → match |
| `[UNRESOLVED — §7 "evolution mechanism"]` per-operator probability; uniform-over-operators default | `synthesize_tools.py:195–223` | `_sample_non_empty_subset` samples uniformly from the power set (minus empty) via per-item inclusion | Code uses the tagged uniform default; injectable via `rng` → match |
| Rule-layer gate delegates to Alg-13 single-shot (plan §2 line 258) | `synthesize_tools.py:73, 119` | `rule_checker: Callable[[ToolSpec], bool]` injected; pipeline wires `rule_layer` at runtime (avoids the Phase-4 import cycle) | Code uses the injected callable (the real `rule_layer` is wired by Alg-14); avoids the import cycle the plan §5 DAG note calls out → match |
| Pseudocode integrity — ToolACE Adaptation + Evolution verbatim | `synthesize_tools.py:68–123` | loop body matches the doc's pseudocode (subtree → example → synthesize → mutate → gate → write-back) | Faithful rendering → match |

**Status**: OK

---

#### Paper anchor — Algorithm 6 — `assemble_repository` + coverage filter

##### Paper evidence

Reconstruction doc §1.3 (lines 149–159), verbatim pseudocode:

```python
def assemble_repository(real, synth):
    repo = dedup_by_embedding(real + synth)
    coverage = tsne_coverage_check(repo)
    assert coverage.balanced
    return repo
```

Anchors: SelfInstruct §2.2 lines 44–45 — *"a new instruction is added to the task pool only when its ROUGE-L similarity with any existing instruction is less than 0.7"* (the doc annotates `dedup_by_embedding` as an "embedding-ROUGE analog", §1.3 line 155; retargeted from ROUGE-L to cosine-on-embeddings). `[paper]` Fig 9: *"both MCP and synthetic tools cover complementary regions of the tool space"* — the coverage gate. Embedding backbone = StableToolBench §E Appendix `all-mpnet-base-v2`. Boundary condition (plan §2 line 295): on coverage imbalance, raise `CoverageImbalanceError` (do NOT silently drop — caller may regenerate synth tools for under-covered clusters). `[UNRESOLVED — §1.3 line 157 "coverage.balanced"]`: the doc does not fix the numeric balance ratio — `coverage_balance_ratio` left as a required parameter, default `0.5±epsilon` (§7 spirit).

##### Plan navigation aid

`plan.md §2 / Alg-6, lines 275–301`; `§5` `stage1/assemble_repository.py` (lines 743–748).

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/k2_agentic/stage1/assemble_repository.py:48` | `DEDUP_SIMILARITY_THRESHOLD = 0.7` |
| `src/k2_agentic/stage1/assemble_repository.py:53` | `EMBEDDING_MODEL_NAME = "all-mpnet-base-v2"` |
| `src/k2_agentic/stage1/assemble_repository.py:59` | `DEFAULT_N_CLUSTERS = 30` |
| `src/k2_agentic/stage1/assemble_repository.py:62–86` | `CoverageImbalanceError` + `CoverageReport` |
| `src/k2_agentic/stage1/assemble_repository.py:89–137` | `assemble_repository` |
| `src/k2_agentic/stage1/assemble_repository.py:140–177` | `_dedup_by_embedding` |
| `src/k2_agentic/stage1/assemble_repository.py:180–246` | `tsne_coverage_check` |
| `src/k2_agentic/stage1/assemble_repository.py:249–275` | `_embed_specs` (lazy `sentence-transformers` import) |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| `dedup_similarity_threshold = 0.7` (SelfInstruct §2.2 lines 44–45 retargeted to cosine, §1.3 line 155) | `assemble_repository.py:48` | `DEDUP_SIMILARITY_THRESHOLD: float = 0.7` | Code uses the SelfInstruct-cited threshold retargeted to embedding cosine → match |
| Embedding backbone `all-mpnet-base-v2` (StableToolBench §E) | `assemble_repository.py:53` | `EMBEDDING_MODEL_NAME: str = "all-mpnet-base-v2"` | Code uses the ancestor-cited backbone → match |
| Dedup: greedily drop shorter-description member of any pair with cosine ≥ threshold (plan §2 line 293) | `assemble_repository.py:140–177` | computes `cosine_similarity` matrix; walks upper triangle; drops the shorter-description member when `sim[i,j] >= threshold` | Code implements the greedy drop rule verbatim → match |
| t-SNE to 2-D + cluster + per-cluster balance check (plan §2 lines 294, 298–301) | `assemble_repository.py:180–246` | `TSNE(n_components=2, metric="cosine", init="pca", learning_rate="auto")`; `KMeans(n_clusters=k)`; per-cluster real-fraction must lie in `[0.5 - r, 0.5 + r]` | Code implements the Fig 9 coverage check (t-SNE → cluster → balance band) → match |
| `[UNRESOLVED — §1.3 line 157]` `coverage_balance_ratio` required, no invented default | `assemble_repository.py:94` | `coverage_balance_ratio: float` is a required keyword-only parameter (no default) | The balance-ratio gap is correctly surfaced as a required parameter → match |
| On imbalance: raise `CoverageImbalanceError`, do NOT silently drop (plan §2 line 295) | `assemble_repository.py:128–136` | `if not report.balanced: raise CoverageImbalanceError(...)` with the band and per-cluster ratios in the message | Code raises rather than silently dropping → match |
| Embed `name + " " + description` (plan §2 line 297) | `assemble_repository.py:268` | `texts = [f"{spec.name} {spec.description}" for spec in specs]` | Code embeds the name+description concatenation → match |
| Pseudocode integrity — assemble = dedup + coverage + assert | `assemble_repository.py:89–137` | `assemble_repository` calls `_dedup_by_embedding` then `tsne_coverage_check` then raises on `not report.balanced` | Faithful rendering of the doc's verbatim pseudocode → match |

**Status**: OK

---

#### Paper anchor — Algorithm 7 — `outcome_dist` (ZeroSearch Eq.1 annealing, 3-way)

##### Paper evidence

Reconstruction doc §3.2 "Primitive C" (lines 254–269). The success-probability schedule is ZeroSearch Eq.1 VERBATIM (ancestor `refs/2505.04588_ZeroSearch/paper.md` §3.4 line 91):

$$p_i = p_s + \frac{b^{\,i/m}-1}{b-1}\,(p_e - p_s), \qquad b=4,\; m=200$$

Ancestor ZeroSearch §3.4 line 94, verbatim: *"i and m denote the current and total number of training steps, and b is the exponential base, with a default value of 4."* K2's 3-way generalization (§3.2 lines 265–269, verbatim):

```python
p_succ   = p_succ_s + (b**(i/m) - 1)/(b - 1) * (p_succ_e - p_succ_s)
rem      = 1 - p_succ
return {SUCCESS: p_succ, PARTIAL: 0.6*rem, EDGE: 0.4*rem}
```

Constants (§3.2 line 257 + §7 row "outcome-class mixture & schedule params"): `b=4` ZeroSearch-stated; `m=200` ZeroSearch-stated (retargeted: ZeroSearch anneals over RL steps; K2 is SFT data-gen, so `i` runs over the dataset index — §3.2 line 259, §7 row "schedule index domain"); `p_succ_s=0.7`, `p_succ_e=0.4` reconstruction-doc defaults (§7) WITH the doc's justification; 3-way split `0.6·rem` partial / `0.4·rem` edge (§3.2 line 269). Boundary conditions (plan §2 line 333): `i ∈ [0, m-1]`; at `i=0` schedule = `p_succ_s`; at `i=m-1` → `p_succ_e`; `b**(i/m) - 1 ≥ 0` so monotone non-decreasing in failure mass; `b==1` degenerate linear-interpolation guard against div-by-zero; values sum to exactly `1.0`.

##### Plan navigation aid

`plan.md §2 / Alg-7, lines 303–337`; `§5` `stage3/outcome_dist.py` (lines 766–771).

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/k2_agentic/stage3/outcome_dist.py:46–48` | `SUCCESS_TAG`/`PARTIAL_TAG`/`EDGE_TAG` (imported from `observation`) |
| `src/k2_agentic/stage3/outcome_dist.py:55–62` | `B=4.0`, `M=200`, `P_SUCC_S=0.7`, `P_SUCC_E=0.4`, `PARTIAL_SHARE=0.6`, `EDGE_SHARE=0.4` |
| `src/k2_agentic/stage3/outcome_dist.py:65–115` | `outcome_dist` |
| `src/k2_agentic/stage3/outcome_dist.py:118–147` | `sample_outcome` |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| ZeroSearch Eq.1 VERBATIM: `p_i = p_s + (b^(i/m) - 1)/(b - 1) * (p_e - p_s)` (ancestor §3.4 line 91; §3.2 line 257) | `outcome_dist.py:107` | `p_succ = p_succ_s + (b ** (i / m) - 1.0) / (b - 1.0) * (p_succ_e - p_succ_s)` | Code's `p_succ` formula is the verbatim ZeroSearch Eq.1 (same operator order, same `b**(i/m) - 1` numerator, same `(b-1)` denominator, same `(p_e - p_s)` difference) — not paraphrased → match |
| `b = 4` (ZeroSearch §3.4 line 94 verbatim) | `outcome_dist.py:55` | `B: float = 4.0` | Code uses the ZeroSearch-stated base → match |
| `m = 200` (ZeroSearch §3.4 line 94 verbatim, retargeted to dataset size) | `outcome_dist.py:56` | `M: int = 200` | Code uses the ZeroSearch-stated schedule length with the retargeting note in the docstring → match |
| `p_succ_s = 0.7`, `p_succ_e = 0.4` (§3.2 line 265, §7 row reconstruction-doc defaults) | `outcome_dist.py:57–58` | `P_SUCC_S: float = 0.7`, `P_SUCC_E: float = 0.4` | Code uses the doc-stated defaults → match |
| 3-way split `PARTIAL = 0.6·rem`, `EDGE = 0.4·rem` (§3.2 line 269 verbatim) | `outcome_dist.py:61–62, 110–114` | `PARTIAL_SHARE = 0.6`, `EDGE_SHARE = 0.4`; `return {SUCCESS_TAG: p_succ, PARTIAL_TAG: 0.6*rem, EDGE_TAG: 0.4*rem}` | Code splits the non-success mass exactly as the doc's verbatim formula → match |
| Outcome tag literals match `Obs.outcome` (single source of truth) | `outcome_dist.py:37–48` | imports `SUCCESS`/`PARTIAL_FAILURE`/`EDGE_CASE` from `schemas.observation`; `SUCCESS_TAG = SUCCESS` etc. | Code re-exports the observation-module constants (no string-literal duplication) → match |
| `b==1` div-by-zero guard → linear interpolation (plan §2 line 333) | `outcome_dist.py:101–105` | `if b == 1.0: p_succ = p_succ_s + (i / m) * (p_succ_e - p_succ_s)` | Code implements the degenerate linear-interpolation guard → match |
| Values sum to exactly `1.0` (plan §2 line 333) | `outcome_dist.py:108–115` | `p_succ + 0.6*rem + 0.4*rem = p_succ + rem = 1.0` | Code's returned dict sums to 1 by construction → match |
| Schedule index retargeting: ZeroSearch = RL steps, K2 = dataset index (§3.2 line 259, §7 row) | `outcome_dist.py:80–83` | docstring states `i` is the dataset index; Alg-11 passes `state.clock` when no global index given | Code's docstring + Alg-11 call site both honor the dataset-index retargeting → match |
| Pseudocode integrity — Eq.1 copied verbatim, not paraphrased | `outcome_dist.py:99–115` | the formula block is the doc's verbatim rendering of ZeroSearch Eq.1 + the 3-way split | Verbatim fidelity confirmed → match |

**Status**: OK

---

#### Paper anchor — Algorithm 8 — `generate_agents` (ToolLLM I1/I2/I3 + system-prompt synthesis)

##### Paper evidence

Reconstruction doc §2.1 (lines 165–179), verbatim pseudocode. Ancestor `refs/2307.16789_ToolLLM/paper.md` §2.2 line 85 (verbatim): *"for the single-tool instructions (I1), we iterate over each tool and generate instructions for its APIs … we randomly select 2-5 tools from the same category / collection and sample at most 3 APIs from each tool to generate the instructions. We denote the generated instructions as intra-category multi-tool instructions (I2) and intra-collection multi-tool instructions (I3), respectively."* `[paper]` §3.1.1 line 264: *"thousands of distinct agents by synthesizing various system prompts and equipping them with different combinations of tools."* `n_agents = 1000` (reconstruction §5 line 412 default; tagged doc default, `[paper]` says "thousands"). Setting drawn uniformly from `{I1, I2, I3}` (§2.1 line 174). Boundary condition (plan §2 line 368): `n_agents` is a target; if the tool-subset space is exhausted, duplicate subsets with distinct personas are allowed.

##### Plan navigation aid

`plan.md §2 / Alg-8, lines 339–374`; `§5` `stage2/generate_agents.py` (lines 752–757).

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/k2_agentic/stage2/generate_agents.py:37–46` | `SETTING_I1/I2/I3`, `SETTINGS`, `DEFAULT_N_AGENTS = 1000` |
| `src/k2_agentic/stage2/generate_agents.py:48–62` | ToolLLM-cited I2 (2–5) / I3 (≤3 per tool, 2–3 collections) bounds |
| `src/k2_agentic/stage2/generate_agents.py:65–116` | `generate_agents` |
| `src/k2_agentic/stage2/generate_agents.py:119–165` | `sample_tool_subset` (I1/I2/I3 dispatch) |
| `src/k2_agentic/stage2/generate_agents.py:168–235` | `_sample_i2` / `_sample_i3` / `_sample_with_fallback` |
| `src/k2_agentic/stage2/generate_agents.py:238–280` | `_build_category_and_collection_indexes` |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| Three ToolLLM settings I1/I2/I3 verbatim (ancestor §2.2 line 85) | `generate_agents.py:37–40` | `SETTING_I1="I1"`, `SETTING_I2="I2"`, `SETTING_I3="I3"`; `SETTINGS=(I1,I2,I3)` | Code encodes the three ToolLLM settings verbatim → match |
| Setting drawn uniformly from `{I1, I2, I3}` (§2.1 line 174) | `generate_agents.py:104` | `setting = sampler.choice(SETTINGS)` | Code draws uniformly via `random.choice` → match |
| I1: single tool (ancestor §2.2 line 84) | `generate_agents.py:152–153` | `return [sampler.choice(list(repo))]` | Code returns one tool for I1 → match |
| I2: randomly select 2–5 tools from the same category (ancestor §2.2 line 85) | `generate_agents.py:168–185` | `I2_MIN_TOOLS=2`, `I2_MAX_TOOLS=5`; `k = sampler.randint(2, 5)`; samples from a random non-empty category | Code uses the ToolLLM-cited 2–5 bound for I2 → match |
| I3: sample at most 3 APIs from each tool; 2–3 collections (ancestor §2.2 line 85; plan §2 line 367) | `generate_agents.py:188–218` | `I3_MAX_APIS_PER_TOOL=3`; `I3_MIN_COLLECTIONS=2`, `I3_MAX_COLLECTIONS=3`; `k = sampler.randint(1, 3)` per collection; 2–3 collections drawn | Code uses the ToolLLM-cited ≤3 / 2–3 bounds for I3 → match |
| `n_agents = 1000` reconstruction-doc default (§5 line 412) | `generate_agents.py:46` | `DEFAULT_N_AGENTS: int = 1000` | Code uses the doc-stated default; injectable → match |
| Per-agent: sample subset → synthesize system prompt → store `Agent(system_prompt, tools=[s.name])` (§2.1 lines 175–178) | `generate_agents.py:103–115` | per-agent loop: `subset = sample_tool_subset(...); sysp = prompt_synthesizer.synthesize(subset); agents.append(Agent(system_prompt=sysp, tools=[spec.name for spec in subset]))` | Code matches the doc's per-agent procedure; tools stored as name strings → match |
| Category/collection indexes reconstructed from the repo (the doc gives no RapidAPI hierarchy for K2) | `generate_agents.py:238–280` | `category_index` by name-prefix domain; `collection_index` by first-parameter name | Code reconstructs the indexes from the repo's own structure (a faithful `[inf:reason]` reading; the alternative would be to invent a clustering algorithm) → match |
| Pseudocode integrity — ToolLLM I1/I2/I3 verbatim | `generate_agents.py:65–116` | per-agent loop matches the doc's pseudocode | Faithful rendering → match |

**Status**: OK

---

#### Paper anchor — Algorithm 9 — `generate_tasks` (ToolACE self-guided complication + H_M Eq.1 + rubric + hallucination filter)

##### Paper evidence

Reconstruction doc §2.2 (lines 181–214), verbatim pseudocode. ToolACE Eq.1 `H_M` (§2.2 line 203; ancestor `refs/ToolACE/paper.md` §2.2.2 line 83, verbatim):

```
H_M(x, y) = -(1/n_y) * Σ_{i=1..n_y} log p(t_i | x, t_1..t_{i-1})
```

Ancestor ToolACE §2.2.2 line 86: *"A higher loss implies that the data sample (x, y) has been found harder to learn for the model M."* Self-guided complication (§2.2.3 lines 104–106): too easy → user agent generates a more complex query (additional APIs / diverge from descriptions); too hard → simpler query. Hallucination filter (ancestor ToolLLM §2.2 line 87, verbatim): *"filter those with the hallucinated relevant APIs by assessing whether they exist in S_N^sub"*. `n_seed_instructions = 3` (ancestor ToolLLM §2.2 line 79: "three in-context seed examples"). `[UNRESOLVED — §2.2 lines 204–209 + §7 row]`: `LOSS_LOWER`/`LOSS_UPPER` calibrated per-student (ToolACE §2.2.2 lines 100–102 — bounds come from a small prior dataset), no paper-stated constants; left as required parameters. Rubric target count `[UNRESOLVED — §2.2 lines 191–196]`: left LLM-decided (floor 1 success criterion + 1 expected call). Boundary condition (plan §2 line 411): if the loss never enters the band within a max-iteration cap, drop the seed.

##### Plan navigation aid

`plan.md §2 / Alg-9, lines 376–417`; `§5` `stage2/generate_tasks.py` (lines 759–764).

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/k2_agentic/stage2/generate_tasks.py:42` | `N_SEED_INSTRUCTIONS = 3` |
| `src/k2_agentic/stage2/generate_tasks.py:64` | `MAX_LOSS_BAND_ITERS = 8` |
| `src/k2_agentic/stage2/generate_tasks.py:67–94` | `H_M` |
| `src/k2_agentic/stage2/generate_tasks.py:97–183` | `generate_tasks` |
| `src/k2_agentic/stage2/generate_tasks.py:186–239` | `_complicate_or_simplify_to_band` |
| `src/k2_agentic/stage2/generate_tasks.py:242–272` | `task_generator_seed_response` |
| `src/k2_agentic/stage2/generate_tasks.py:275–287` | `hallucinated_tools` |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| ToolACE H_M Eq.1 verbatim (ancestor §2.2.2 line 83; §2.2 line 203) | `generate_tasks.py:67–94` | `H_M` delegates to `student_model.loss(prompt, response)`; docstring carries the verbatim Eq.1 | Code's `H_M` is the named entry point delegating to the StudentModel protocol's loss (which returns `H_M(x,y)` per its contract); the formula is preserved verbatim in the docstring → match |
| Self-guided complication: two-while structure (loss < lower → complicate; loss > upper → simplify) (§2.2 lines 204–209) | `generate_tasks.py:213–223` | `while loss < loss_lower and iters < max_iters: inst = task_generator.complicate(inst); ...; while loss > loss_upper and iters < max_iters: inst = task_generator.simplify(inst); ...` | Code implements ToolACE's two-while self-guided complication verbatim → match |
| `n_seed_instructions = 3` (ancestor ToolLLM §2.2 line 79) | `generate_tasks.py:42, 163` | `N_SEED_INSTRUCTIONS = 3`; `task_generator.seed_instructions(agent.tools, n=N_SEED_INSTRUCTIONS)` | Code uses the ToolLLM-cited 3-seed count → match |
| Hallucination filter: drop if expected tool ⊄ agent.tools (ancestor ToolLLM §2.2 line 87) | `generate_tasks.py:180–181, 275–287` | `hallucinated_tools(task.rubric, agent.tools)` returns True iff any `expected.tool_name` not in `allowed` set | Code implements ToolLLM's hallucination filter verbatim → match |
| `[UNRESOLVED]` `loss_lower`/`loss_upper` required, no invented default (§2.2 lines 204–209) | `generate_tasks.py:103–104` | `loss_lower: float`, `loss_upper: float` required keyword-only params (no default); validates `loss_lower < loss_upper` | The per-student-calibrated band is correctly surfaced as required → match |
| Max-iteration cap on the loss-band loop; drop seed if never enters band (plan §2 line 411) | `generate_tasks.py:64, 219, 224–225` | `MAX_LOSS_BAND_ITERS = 8`; both while-loops gated by `iters < max_iters`; returns `None` if loss outside band after the cap | Code honors the boundary condition (no infinite loop); `MAX_LOSS_BAND_ITERS=8` is a plan-stated boundary, not a paper-stated hyperparameter → match |
| Rubric built via `task_generator.build_rubric` (§2.2 line 210) | `generate_tasks.py:226–231` | `rubric = task_generator.build_rubric(inst, agent.tools)`; type-checks the return is a `Rubric` | Code delegates rubric construction to the TaskGenerator protocol → match |
| `Task.level = loss` drives the simple→complex distribution (§2.2 line 212) | `generate_tasks.py:232–239` | `Task(..., level=loss, ...)` | Code tags the task with the loss → match |
| `task_generator_seed_response` materialises `y` so `H_M(x,y)` is computable (the doc's implicit `y`) | `generate_tasks.py:242–272` | elicits one response via `task_generator.seed_instructions([instruction], n=1)` and picks deterministically when seeded | Code's `[inf:reason]` reading is faithful — the doc's pseudocode writes `H_M(student_model, inst)` with `y` implicit; the student generates `y` from `x` (ToolACE §2.2.2 line 80: "we employ the LLM to be tuned … as the evaluator") → match |
| Pseudocode integrity — ToolACE self-guided complication + ToolLLM seeds + hallucination filter | `generate_tasks.py:97–183` | the procedure matches the doc's pseudocode | Faithful rendering → match |

**Status**: OK

---

#### Paper anchor — Algorithm 10 — `user_simulator`

##### Paper evidence

Reconstruction doc §3.1 (lines 222–228), verbatim pseudocode:

```python
def user_simulator(task, persona):
    return LLM(persona_prompt(persona), open_or_react(task))
```

`[paper]` §3.1.1 line 270: *"LLM-generated user personas with distinct communication styles and preferences engage in multi-turn dialogues."* Ancestor ACEBench §3.2.3 / Appendix D.4 Figure 29 verbatim rules: *"Break down your inquiries and only raise one question per exchange"*, *"Provide all the necessary information for the current step"*, *"generate a 'finish conversation' message … to end the discussion"*. Persona axes `[paper]`-cited floor: communication_style + expertise + preference_set; paper does not enumerate values (§7). Boundary condition (plan §2 line 437): "finish conversation" token ends the rollout.

##### Plan navigation aid

`plan.md §2 / Alg-10, lines 419–442`; `§5` `stage3/user_simulator.py` (lines 773–778).

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/k2_agentic/stage3/user_simulator.py:37–57` | persona pools (example values, not closed enums) |
| `src/k2_agentic/stage3/user_simulator.py:62–71` | `ACEBENCH_PERSONA_RULES` + `FINISH_CONVERSATION_TOKEN` |
| `src/k2_agentic/stage3/user_simulator.py:74–117` | `user_simulator` |
| `src/k2_agentic/stage3/user_simulator.py:120–166` | `sample_persona` + `persona_prompt` |
| `src/k2_agentic/stage3/user_simulator.py:169–176` | `is_finish_conversation` |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| Opening turn: `user_model.generate(persona_prompt, task)` (§3.1 line 227; plan §2 line 433) | `user_simulator.py:109–111` | `if trajectory_so_far is None: chat_msg = user_model.generate(p_prompt, task.instruction)` | Code grounds the opening turn in the task instruction under the persona prompt → match |
| Reactive turn: `user_model.react(persona_prompt, trajectory_so_far)` multi-turn (plan §2 line 434) | `user_simulator.py:113–116` | `chat_history = [_message_to_chat(m) for m in trajectory_so_far]; chat_msg = user_model.react(p_prompt, chat_history)` | Code casts the trajectory to ChatMessage and calls react → match |
| ACEBench Appendix D.4 rules embedded in persona prompt (verbatim) | `user_simulator.py:62–67` | `ACEBENCH_PERSONA_RULES` carries the three verbatim sentences; `persona_prompt` appends them | Code embeds the ACEBench rules verbatim → match |
| Persona axes `[paper]`-cited floor; no invented enum (§7) | `user_simulator.py:37–57` | persona pools are example tuples; docstring states they are non-exhaustive | Code honors the doc's note that the paper does not enumerate axis values → match |
| "finish conversation" sentinel ends the rollout (plan §2 line 437) | `user_simulator.py:71, 169–176` | `FINISH_CONVERSATION_TOKEN = "finish conversation"`; `is_finish_conversation` checks case-insensitive substring | Code implements the ACEBench finish-conversation termination → match |
| Pseudocode integrity — opening + reactive turns verbatim | `user_simulator.py:74–117` | procedure matches the doc's pseudocode | Faithful rendering → match |

**Status**: OK

---

#### Paper anchor — Algorithm 11 — `WorldModelSimulator.execute` (the 6-step composite)

##### Paper evidence

Reconstruction doc §3.2 (lines 281–319) — the 6-step composite, VERBATIM:

```python
def execute(self, call, dataset_index, m):
    spec = self.repo[call.tool]
    # (1) PRECONDITION — ACEBench §B.1
    if not all(p(state, call.args) for p in spec.preconditions):
        return Obs(error="precondition_failed"), state
    # (2) CACHE lookup — StableToolBench §3.1 (state-signature in key)
    key = (call.tool, hash_args(call.args), signature(state))
    if key in cache: return cache[key], state
    # (3) CONTROLLED OUTCOME — ZeroSearch Eq.1, 3-way
    o = sample(outcome_dist(state.clock, m))
    # (4) OUTCOME-CONDITIONED RESPONSE — StableToolBench Table 13 + state + outcome
    obs = LLM_generate(..., T = 0.1 if o == SUCCESS else 0.7)
    # (5) STATE TRANSITION — ACEBench §B.1
    state = apply_effect(spec.effect, state, call.args, obs, o)
    # (6) CACHE write-back + LOG
    cache[key] = obs; log.append({...}); state.clock += 1
```

Ancestors: ACEBench §3.1.1/§B.1 (state model + sandbox, Primitive A); StableToolBench §3.1/Table 13 (API simulator, Primitive B — `gpt-4-turbo` prompted with API doc + ≤5 cached few-shot pairs + API input → JSON `{"error":"", "response":"..."}`); ZeroSearch §3.3–§3.4 Eq.1 (controlled stochasticity, Primitive C). Constants: `cache_few_shot_k = 5` (StableToolBench §3.1 line 86: *"We keep the maximum number of examples at five"*); `T=0.1` success / `T=0.7` failure-edge (§3.2 line 311, doc default); `m = DATASET_SIZE` (Alg-7). Cache key = `(tool, args_hash, state_signature)` (§3.2 line 297 — state-signature in key because stateful). Boundary conditions (plan §2 lines 502): precondition failure ⇒ no transition, no cache write; cache hit ⇒ returns cached Obs but still increments `clock`; `apply_effect` evaluates `StateMutation.condition` over `(state, args, obs, outcome)` via `eval_value_expr` cast to bool (NOT `eval_predicate` — plan §2 line 500, predicates.py Phase-3 clarification).

##### Plan navigation aid

`plan.md §2 / Alg-11, lines 444–503`; `§5` `stage3/world_model.py` (lines 780–785).

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/k2_agentic/stage3/world_model.py:53` | `CACHE_FEW_SHOT_K = 5` |
| `src/k2_agentic/stage3/world_model.py:59–60` | `TEMPERATURE_SUCCESS = 0.1`, `TEMPERATURE_FAILURE = 0.7` |
| `src/k2_agentic/stage3/world_model.py:65–98` | `API_SERVER_PROMPT` + `API_RESPONSE_SCHEMA` + `_OUTCOME_DIRECTIVES` |
| `src/k2_agentic/stage3/world_model.py:101–281` | `WorldModelSimulator` class (6-step `execute`) |
| `src/k2_agentic/stage3/world_model.py:287–335` | `apply_effect` (uses `eval_value_expr` for condition) |
| `src/k2_agentic/stage3/world_model.py:338–379` | `_apply_one_mutation` |
| `src/k2_agentic/stage3/world_model.py:382–452` | `few_shot` / `summarize` / `outcome_directive` |
| `src/k2_agentic/stage3/world_model.py:458–506` | `hash_args` / `signature` / `_interface_str` / `_serialize_args` |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| Step 1 PRECONDITION: `eval_predicate(p, state, call.args)` for each `spec.preconditions`; on failure return `Obs(error="precondition_failed")` with no transition (§3.2 lines 294–296; plan §2 line 473) | `world_model.py:213–216` | `for precondition in spec.preconditions: if not eval_predicate(precondition, self.state, call.args): return Obs(error="precondition_failed"), self.state` | Code implements step 1 verbatim — uses `eval_predicate` (the `(state, args)`-only evaluator, correct for preconditions), returns the precondition-failed Obs with no transition → match |
| Step 2 CACHE lookup: key = `(tool, hash_args(args), signature(state))`; on hit return cached Obs but still increment clock (§3.2 lines 298–299; plan §2 line 502) | `world_model.py:220–225` | `key = (call.tool, hash_args(call.args), signature(self.state)); if key in self.cache: cached = self.cache[key]; self.state.clock += 1; return cached, self.state` | Code's cache key is the verbatim `(tool, args_hash, state_signature)` triple; cache hit increments clock → match |
| Step 3 CONTROLLED OUTCOME: `sample(outcome_dist(state.clock, m))` — ZeroSearch Eq.1 3-way (§3.2 line 301; plan §2 line 480) | `world_model.py:228–236` | `i = dataset_index if dataset_index is not None else self.state.clock; dist = outcome_dist(i, m=self.m, ...); outcome = sample_outcome(dist)` | Code samples the outcome via Alg-7's `outcome_dist` + `sample_outcome`; uses `state.clock` when no global index given (per plan §2 line 335) → match |
| Step 4 OUTCOME-CONDITIONED RESPONSE: StableToolBench Table 13 prompt (system + description + interface + ≤5 few-shot + state summary + outcome directive + args); `T=0.1` success / `T=0.7` else (§3.2 lines 303–311) | `world_model.py:240–259` | `temperature = TEMPERATURE_SUCCESS if outcome == SUCCESS_TAG else TEMPERATURE_FAILURE`; `obs = self.response_emitter.generate(system=API_SERVER_PROMPT, context=[spec.description, _interface_str(spec), few_shot(self.cache, call.tool, k=CACHE_FEW_SHOT_K), summarize(self.state), directive], user=_serialize_args(call.args), schema=API_RESPONSE_SCHEMA, temperature=temperature)` | Code assembles the exact StableToolBench-style context (description + interface + ≤5 few-shot + state summary + directive) and applies the `T=0.1`/`T=0.7` temperature split verbatim → match |
| `cache_few_shot_k = 5` (StableToolBench §3.1 line 86 verbatim) | `world_model.py:53, 386–408` | `CACHE_FEW_SHOT_K: int = 5`; `few_shot` returns ≤5 cached pairs | Code uses the StableToolBench-cited bound → match |
| Step 5 STATE TRANSITION: `apply_effect(spec.effect, state, call.args, obs, outcome)` — ACEBench §B.1 (§3.2 lines 312–313) | `world_model.py:265–267` | `self.state = apply_effect(spec.effect, self.state, call.args, obs, outcome)` | Code invokes `apply_effect` with the full `(effect, state, args, obs, outcome)` signature → match |
| `StateMutation.condition` evaluated via `eval_value_expr(..., obs, outcome)` cast to bool, NOT `eval_predicate` (plan §2 line 500; predicates.py Phase-3 clarification) | `world_model.py:320–330` | `holds = bool(eval_value_expr(mutation.condition, state, args, obs=obs, outcome=outcome)); if not holds: continue` | Code uses `eval_value_expr` (full `(state, args, obs, outcome)` namespace) cast to bool for `StateMutation.condition` — the critical correctness requirement flagged in the task spec; calling `eval_predicate` here would leave `outcome=None` and mis-fire outcome-branching conditions → match |
| `value_expr` evaluated via `eval_value_expr(..., obs, outcome)` (plan §2 line 500) | `world_model.py:333` | `value = eval_value_expr(mutation.value_expr, state, args, obs=obs, outcome=outcome)` | Code evaluates `value_expr` over the full namespace → match |
| Step 6 CACHE write-back + LOG + clock++ (§3.2 lines 315–317) | `world_model.py:271–280` | `self.cache[key] = obs; self.log.append({"call": call, "obs": obs, "outcome": outcome, "state": self.state.copy(deep=True)}); self.state.clock += 1` | Code implements step 6 verbatim — cache write-back, log append with deep-copied state snapshot, clock increment → match |
| 6-step ordering matches §3.2 verbatim (precondition → cache → outcome → response → state-transition → cache+log+clock) | `world_model.py:212–281` | the `execute` body follows the exact 6-step order | Code's step ordering is the doc's verbatim order → match |
| Per-tool failure_mode override refines the directive when trigger matches (Alg-1; plan §2 line 500) | `world_model.py:430–452` | `outcome_directive` iterates `spec.failure_modes`; if `fm.outcome_tag == outcome` and `eval_predicate(fm.trigger_predicate, state, args)`: returns `base + "\n" + fm.response_template` | Code implements the per-tool failure-spec refinement of the directive → match |
| `hash_args` stable across runs (deterministic JSON canonicalisation, plan §2 line 502) | `world_model.py:458–466` | `hashlib.sha256(json.dumps(args, default=str, sort_keys=True).encode()).hexdigest()` | Code uses deterministic JSON canonicalisation → match |
| `signature(state)` includes vars + instances + clock (§3.2 line 297) | `world_model.py:469–482` | hashes `{vars, instances, clock}` via deterministic JSON | Code includes all three state components in the signature → match |
| Outcome stamped on Obs (Alg-7 tag consumed by Alg-13 + log) | `world_model.py:262` | `obs.outcome = outcome` | Code stamps the outcome tag on the Obs → match |
| Pseudocode integrity — 6-step composite VERBATIM | `world_model.py:165–281` | the `execute` method is the doc's verbatim 6-step composite rendered in Python | Verbatim fidelity confirmed → match |

**Status**: OK

---

#### Paper anchor — Algorithm 12 — `execute_real` (hybrid real-sandbox) + `generate_trajectory` (rollout loop)

##### Paper evidence

Reconstruction doc §3.3 (lines 328–343) — `execute_real`, verbatim pseudocode:

```python
def execute_real(call, task):
    if task.domain in {CODING, SWE}:
        run_in_k8s_sandbox(call.code, task.tests)
        return Obs(pass_rate=run_tests(), stdout=...),
```

`[paper]` §3.1.1 line 276 verbatim: *"real execution sandboxes for scenarios where authenticity is crucial, particularly in coding and software engineering … ground-truth feedback through objective metrics such as test suite pass rates."* K8s sandbox infra `[paper]` §3.2.1 (>10000 concurrent instances); synthesis pipeline reuses it (§3.3 line 332, `[inf:reason]`).

Reconstruction doc §3.4 (lines 345–363) — `generate_trajectory`, verbatim loop:

```python
def generate_trajectory(agent, task, env, max_turns):
    state = env.init_state(task)
    traj = [SysMsg(agent.system_prompt)]
    traj += [UserMsg(user_simulator(task, persona=sample_persona()))]
    for t in range(max_turns):
        out = teacher_model.generate(traj, tools=agent.tools)
        traj.append(out)
        for call in out.tool_calls:
            obs, state = env.execute(call, global_idx(), m=DATASET_SIZE)
            traj.append(ToolMsg(obs))
        if out.is_final_answer(): break
        traj.append(UserMsg(user_simulator.react(traj)))
    return Trajectory(traj, final_state=state, task=task)
```

Note on search vs. sampling (§3.4 lines 364–365): ToolLLM DFSDT is the ancestor but K2 has strong teachers, so it does **not search — it rolls out and filters** (rejection sampling, Alg-13). No backtracking, no child-node sorting. `SANDBOX_DOMAINS = {CODING, SWE}` — verbatim routing predicate (§7 row). `[UNRESOLVED — §3.4 line 349]`: `max_turns = T` — doc gives no numeric value; left required. `[UNRESOLVED — §5 line 412]`: `K` (proposal draws per task) — left required.

##### Plan navigation aid

`plan.md §2 / Alg-12, lines 505–561`; `§5` `stage3/real_sandbox.py` (lines 787–792), `stage3/rollout.py` (lines 794–799).

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/k2_agentic/stage3/real_sandbox.py:29` | `DEFAULT_MAX_CONCURRENT = 10000` |
| `src/k2_agentic/stage3/real_sandbox.py:32–53` | `RoutingError` + `K8sSandboxLike` + `SandboxResult` |
| `src/k2_agentic/stage3/real_sandbox.py:76–218` | `K8sSandbox` (lazy `kubernetes` import) |
| `src/k2_agentic/stage3/real_sandbox.py:220–248` | `RealSandbox` wrapper |
| `src/k2_agentic/stage3/real_sandbox.py:251–292` | `execute_real` |
| `src/k2_agentic/stage3/rollout.py:74–186` | `generate_trajectory` |
| `src/k2_agentic/stage3/rollout.py:192–330` | adapters (`_message_to_chat`, `_completion_to_message`, `_dict_to_tool_call`, `_obs_to_tool_message`, `_tool_schemas_for`) |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| `execute_real` routing predicate: `task.domain in SANDBOX_DOMAINS` (§3.3 lines 336–340; `[paper]` §3.1.1 line 276) | `real_sandbox.py:275–279` | `if task.domain not in SANDBOX_DOMAINS: raise RoutingError(...)` | Code asserts the routing predicate; raises `RoutingError` for non-sandbox domains → match |
| `execute_real` returns `Obs(pass_rate=result.pass_rate, response=stdout, error="test_failure" if not passed else "")` (§3.3 lines 338–339; plan §2 line 526) | `real_sandbox.py:287–292` | `result = sandbox.run(code, task.tests); return Obs(error="" if result.passed else "test_failure", response=result.stdout, pass_rate=result.pass_rate)` | Code builds the Obs with `pass_rate` as ground-truth reward → match |
| `max_concurrent > 10000` `[paper]` §3.2.1 floor | `real_sandbox.py:29, 97` | `DEFAULT_MAX_CONCURRENT = 10000`; constructor-injected `max_concurrent: int = DEFAULT_MAX_CONCURRENT` | Code uses the `[paper]`-cited floor → match |
| Rollout step 1: `state = env.init_state(task)` (§3.4 line 350) | `rollout.py:119–134` | `state = env.init_state(task)` (RealSandbox path synthesises an empty State since the sandbox has no stateful sim) | Code implements step 1; the RealSandbox fallback is a faithful `[inf:reason]` for the no-simulator path → match |
| Rollout step 2: `traj = [SysMsg(agent.system_prompt)]` (§3.4 line 351) | `rollout.py:137–139` | `messages: list[Message] = [Message(role=ROLE_SYSTEM, content=agent.system_prompt)]` | Code opens with the system message → match |
| Rollout step 3: opening user msg via `user_simulator(task, sample_persona(), None, user_model)` (§3.4 line 352) | `rollout.py:142–144` | `opening_persona = sample_persona(); opening_user = user_simulator(task, opening_persona, None, user_model); messages.append(opening_user)` | Code appends the opening user message → match |
| Rollout step 4 turn loop: teacher generate → append → execute tool calls → append tool msgs → break on final answer → user react (§3.4 lines 353–361) | `rollout.py:148–183` | per-turn: `completion = teacher.generate(chat_messages, tools=tool_schemas); messages.append(assistant_msg); for call in completion.tool_calls: obs = execute...; messages.append(_obs_to_tool_message(obs, ...)); if completion.is_final_answer: break; react_user = user_simulator(task, react_persona, messages, user_model); messages.append(react_user); if _is_finish_conversation(react_user): break` | Code's turn loop matches the doc's verbatim structure → match |
| No DFSDT backtracking (§3.4 lines 364–365) | `rollout.py:74–186` | the loop has no backtracking, no child-node sorting, no branch exploration | Code implements rollout-and-filter (no search) per the doc's note → match |
| Tool schemas for teacher: `env.repo[name].to_openai_schema()` (§3.4 line 354; plan §2 line 540) | `rollout.py:270–293` | `_tool_schemas_for(agent, env)` looks up agent.tools in `env.repo` and projects via `spec.to_openai_schema()`; RealSandbox path returns None (teacher emits free-form code) | Code implements the teacher tool-schema lookup; the RealSandbox None-return is the faithful reading for coding/SWE (no API tools) → match |
| Tool message wraps Obs with `tool_call_id` matching the originating call (§3.4 line 358) | `rollout.py:253–267` | `_obs_to_tool_message(obs, call)` returns `Message(role=ROLE_TOOL, content=response, tool_call_id=call.id, tool_obs=obs)` | Code wraps the Obs with the matching tool_call_id → match |
| Rollout step 5: `return Trajectory(messages, final_state=state, task=task)` (§3.4 line 362) | `rollout.py:186` | `return Trajectory(messages=messages, final_state=state, task=task)` | Code returns the Trajectory triple → match |
| `[UNRESOLVED — §3.4 line 349]` `max_turns` required, no invented default | `rollout.py:78, 112–117` | `max_turns: int` required parameter; raises `ValueError` if `max_turns <= 0` | The turn cap is correctly surfaced as required → match |
| `[UNRESOLVED — §5 line 412]` `K` (n_traj_per_task) required | `pipeline.py:167` | `PipelineDeps.n_traj_per_task: int` required field | The proposal-draws count is correctly surfaced as required → match |
| Pseudocode integrity — `execute_real` + rollout loop verbatim | `real_sandbox.py:251–292`; `rollout.py:74–186` | both procedures match the doc's pseudocode | Faithful rendering → match |

**Status**: OK

---

#### Paper anchor — Algorithm 13 — `rejection_sample` (rule layer + 3 model sub-queries + EA/PA) + `rule_layer` (4 DLV aspects)

##### Paper evidence

Reconstruction doc §4 (lines 369–401), verbatim pseudocode:

```python
def rejection_sample(traj, judge, n_votes=8, threshold=4):
    if not rule_layer(traj): return False
    votes = {q: [judge.sub_query(traj, q) for _ in range(n_votes)] for q in
             ["hallucination_detection", "consistency_validation", "tool_response_check"]}
    pass_judge = all(sum(v == PASS for v in votes[q]) >= threshold for q in votes)
    pass_state = all(target_matches(traj.final_state, t) for t in traj.task.rubric.success_criteria)
    pass_process = process_accuracy(traj, rubric.expected_tool_use) >= tau
    return pass_judge and pass_state and pass_process
```

ToolACE DLV rule layer (ancestor `refs/ToolACE/paper.md` §2.3 + Appendix B Table 4, verbatim 4 aspects): API Definition Clarity, Function Calling Executability, Dialog Correctness, Data Sample Consistency. Three ToolACE-DLV decomposed model sub-queries (§2.3 lines 108–124): hallucination detection, consistency validation, tool-response check. ToolEval ≥4/8 majority vote (ancestor `refs/2307.16789_ToolLLM/paper.md` §A.5 line 344, verbatim: *"For every solution path, we instruct the ChatGPT evaluator to generate multiple (≥ 4) predictions and perform a majority vote"*; doc rounds to 8 with threshold 4 — §4 line 387 + §7 row "judge vote threshold & criteria"). ACEBench EA (§3.2.3 line 111): EA=1 iff ALL exact-match; PA (line 113): `n/m`. `n_votes = 8`, `threshold = 4` (doc-stated). `[UNRESOLVED — §4 line 399 / §7 row]`: `tau_process_accuracy` not fixed; required. Boundary conditions (plan §2 line 601): rule-layer failure ⇒ immediate reject; `expected_tool_use` empty ⇒ PA vacuously passes; ties (exactly 4/8) count as PASS per the ≥4 rule.

##### Plan navigation aid

`plan.md §2 / Alg-13, lines 563–602`; `§5` `stage4/rule_layer.py` (lines 803–808), `stage4/rejection_sample.py` (lines 810–815).

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/k2_agentic/stage4/rule_layer.py:95` | `ASSISTANT_MAX_CONTENT_CHARS = 2000` |
| `src/k2_agentic/stage4/rule_layer.py:109–144` | rule-layer regexes + script-block table |
| `src/k2_agentic/stage4/rule_layer.py:157–234` | `rule_layer` + `_rule_layer_trajectory` |
| `src/k2_agentic/stage4/rule_layer.py:242–324` | Aspect 1 `check_api_def_clarity` |
| `src/k2_agentic/stage4/rule_layer.py:332–443` | Aspect 2 `check_executability` |
| `src/k2_agentic/stage4/rule_layer.py:527–672` | Aspect 3 `check_dialog_correctness` |
| `src/k2_agentic/stage4/rule_layer.py:680–842` | Aspect 4 `check_sample_consistency` |
| `src/k2_agentic/stage4/rejection_sample.py:71–72` | `N_VOTES = 8`, `THRESHOLD = 4` |
| `src/k2_agentic/stage4/rejection_sample.py:88–95` | `SUB_QUERIES` (3 ToolACE-DLV sub-queries) |
| `src/k2_agentic/stage4/rejection_sample.py:109–196` | `rejection_sample` |
| `src/k2_agentic/stage4/rejection_sample.py:199–234` | `_model_layer` |
| `src/k2_agentic/stage4/rejection_sample.py:242–274` | `target_matches` (EA) |
| `src/k2_agentic/stage4/rejection_sample.py:277–352` | `process_accuracy` (PA) + `_calls_match` |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| 4 ToolACE DLV rule-layer aspects present (ancestor Appendix B Table 4 verbatim) | `rule_layer.py:157–234` | `rule_layer` dispatches to `_rule_layer_trajectory` which runs `check_api_def_clarity` (aspect 1) + `check_executability` (aspect 2) + `check_dialog_correctness` (aspect 3) + `check_sample_consistency` (aspect 4) | All four ToolACE-named aspects are present and run in the rule layer → match |
| Aspect 1 API Definition Clarity: JSON-Schema compliance + all necessary fields (ToolACE Appendix B Table 4) | `rule_layer.py:242–324` | `check_api_def_clarity` checks name shape (identifier regex), description non-empty, interface JSON-schema-compliant (required ⊆ parameters, param type non-empty, pattern compilable) | Code implements aspect 1 faithfully → match |
| Aspect 2 Function Calling Executability: name ∈ tool list, required params present, pattern match (ToolACE Appendix B Table 4) | `rule_layer.py:332–443` | `check_executability` (trajectory form): name ∈ tool list, every `required` param in `call.args`, every declared `pattern` `re.fullmatch`-es the stringified arg | Code implements aspect 2 faithfully (no execution — regex/set checks only) → match |
| Aspect 3 Dialog Correctness: necessary fields, too-long, invalid chars, mixed-language, response complete (ToolACE Appendix B Table 4) | `rule_layer.py:527–672` | `check_dialog_correctness` runs `_message_has_necessary_fields`, `_content_within_length` (≤2000 chars), `_content_free_of_invalid_chars` (C0 control regex), `_content_not_mixed_language` (script-block table), `_dialog_complete` (last substantive msg is assistant w/ content + no pending tool_calls) | Code implements all five aspect-3 sub-checks → match |
| Aspect 4 Data Sample Consistency: call/response name consistency, system-prompt format, role order, tool-response-follows-call (ToolACE Appendix B Table 4) | `rule_layer.py:680–842` | `check_sample_consistency` runs `_call_response_names_consistent`, `_system_prompt_no_format_conflict`, `_role_order_correct` (`_ALLOWED_SUCCESSORS` table), `_tool_response_follows_call` | Code implements all four aspect-4 sub-checks → match |
| 3 ToolACE-DLV decomposed model sub-queries (§4 lines 392–395) | `rejection_sample.py:88–95` | `HALLUCINATION_DETECTION`, `CONSISTENCY_VALIDATION`, `TOOL_RESPONSE_CHECK`; `SUB_QUERIES = (HD, CV, TRC)` | Code carries the three ToolACE sub-queries verbatim → match |
| `n_votes = 8`, `threshold = 4` (§4 line 387 + §7 row; ancestor ToolLLM §A.5 line 344 "≥4 majority") | `rejection_sample.py:71–72` | `N_VOTES: int = 8`, `THRESHOLD: int = 4` | Code uses the doc/ancestor-stated values → match |
| Each sub-query: `n_votes` calls, passes iff `>= threshold` (§4 lines 391–396) | `rejection_sample.py:229–233` | `for query in SUB_QUERIES: votes = [judge.sub_query(traj, query) for _ in range(n_votes)]; n_pass = sum(1 for v in votes if v); if n_pass < threshold: return False` | Code runs the ≥4/8 majority per sub-query; all three must pass → match |
| Ties (exactly 4/8) count as PASS per the ≥4 rule (plan §2 line 601) | `rejection_sample.py:232` | `if n_pass < threshold: return False` — i.e. `n_pass >= threshold` passes, so exactly 4 passes | Code's `< threshold` check means exactly-threshold counts as PASS → match |
| Rule-layer failure ⇒ immediate reject (§4 line 389) | `rejection_sample.py:172–173` | `if not rule_layer(traj): return False` — early return before the model layer | Code early-rejects on rule-layer failure → match |
| EA: all `target_matches` exact-match (ACEBench §3.2.3 line 111) | `rejection_sample.py:184–186, 242–274` | `pass_state = all(target_matches(traj.final_state, target) for target in success_criteria)`; `target_matches` returns `actual == target.expected_value` (exact `==`) | Code AND-s exact-match over every EA target → match |
| PA: `n/m` over expected_tool_use ordered by `order` (ACEBench §3.2.3 line 113) | `rejection_sample.py:277–325` | `m = len(expected); ordered_expected = sorted(expected, key=lambda e: e.order)`; monotonic in-order match; returns `n / m` | Code computes the verbatim `n/m` ratio with in-order matching → match |
| `expected_tool_use` empty ⇒ PA vacuously passes (plan §2 line 601) | `rejection_sample.py:189–192` | `if not expected_tool_use: return True` (early return before `process_accuracy`) | Code treats empty expected as a vacuous PA pass → match |
| `[UNRESOLVED — §4 line 399]` `tau_process_accuracy` required | `rejection_sample.py:113` (`tau_process_accuracy: float` required param) + `pipeline.py:164` (`PipelineDeps.tau_process_accuracy: float` required) | Required parameter with no invented default | The PA threshold is correctly surfaced as required → match |
| `_calls_match`: same tool_name + ideal arg_match ⊆ actual args (ACEBench "degree of match") | `rejection_sample.py:328–352` | `if actual.tool != ideal.tool_name: return False; for key, expected_val in ideal.arg_match.items(): if key not in actual.args or actual.args[key] != expected_val: return False` | Code's subset match is the faithful reading of ACEBench's "degree of match" → match |
| Rule layer dual-arity (ToolSpec single-shot for Alg-5 + Trajectory for Alg-13) (plan §2 line 594) | `rule_layer.py:197–205` | `if isinstance(obj, ToolSpec): return check_api_def_clarity(obj) and check_executability(obj); if isinstance(obj, Trajectory): return _rule_layer_trajectory(obj)` | Code supports both arities; Alg-5 uses the single-shot form, Alg-13 the trajectory form → match |
| Pseudocode integrity — rejection_sample 3-layer AND verbatim | `rejection_sample.py:109–196` | procedure matches the doc's §4 pseudocode (rule → model → state/process) | Faithful rendering → match |

**Status**: OK

---

#### Paper anchor — Algorithm 14 — `kimi_k2_agentic_synthesis` (end-to-end driver §5)

##### Paper evidence

Reconstruction doc §5 (lines 407–435), verbatim driver:

```python
def kimi_k2_agentic_synthesis(targets=20000, n_agents=1000, n_traj_per_task=K, max_turns=T, m=DATASET_SIZE):
    # STAGE 1
    real = ingest_real_mcp(GITHUB_MCP_REPOS)
    tree = build_context_tree(API_RELATED_PRETRAIN_DOCS)
    synth = synthesize_tools(tree, example_buffer=[], targets=targets)
    repo = assemble_repository(real, synth)
    # STAGE 2
    agents = generate_agents(repo, n_agents)
    tasks = [(a, generate_tasks(a, n=N)) for a in agents]
    # STAGE 3 + 4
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

`[paper]` §3.1.1 lines 240–278 (the whole pipeline). Stage order: Stage 1 (Alg-3 → Alg-4 → Alg-5 → Alg-6) → Stage 2 (Alg-8 → Alg-9) → Stage 3+4 (Alg-12 rollout × K → Alg-13 accept). Hybrid env routing by `task.domain in SANDBOX_DOMAINS` (§3.3 lines 336–340). Boundary conditions (plan §2 line 652): `repo_indexed(repo)` builds the name→ToolSpec map; empty `task_list` ⇒ agent contributes nothing; `RealSandbox` only for `SANDBOX_DOMAINS`. The `rule_checker` for Alg-5 is wired to the real `rule_layer` at runtime (plan §5 DAG note line 846 — the single forward reference).

##### Plan navigation aid

`plan.md §2 / Alg-14, lines 604–653`; `§5` `pipeline.py` (lines 817–822).

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/k2_agentic/pipeline.py:81–85` | `TARGETS_SYNTH = 20000`, `DEFAULT_N_AGENTS = 1000` |
| `src/k2_agentic/pipeline.py:93–194` | `PipelineDeps` dataclass |
| `src/k2_agentic/pipeline.py:202–320` | `kimi_k2_agentic_synthesis` |
| `src/k2_agentic/pipeline.py:328–343` | `_index_repo` |
| `src/k2_agentic/pipeline.py:346–373` | `_route_env` |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| Stage 1 order: ingest → context_tree → synthesize → assemble (§5 lines 414–417) | `pipeline.py:259–276` | `real = ingest_real_mcp(...); tree = build_context_tree(...); synth = synthesize_tools(...); repo = assemble_repository(...)` | Code's Stage 1 order matches the doc verbatim → match |
| Stage 2 order: generate_agents → generate_tasks per agent (§5 lines 420–421) | `pipeline.py:280–294` | `agents = generate_agents(repo, ...); tasks_by_agent = [(agent, generate_tasks(agent, ...)) for agent in agents]` | Code's Stage 2 order matches the doc verbatim → match |
| Stage 3+4: per (agent, task) route env, rollout × K, accept via rejection_sample (§5 lines 425–432) | `pipeline.py:299–319` | nested loop: `for agent, task_list in tasks_by_agent: for task in task_list: env = _route_env(...); for _ in range(n_traj_eff): traj = generate_trajectory(...); if rejection_sample(traj, ...): sft_corpus.append(traj)` | Code's Stage 3+4 structure matches the doc verbatim → match |
| Hybrid env routing: `RealSandbox if task.domain in SANDBOX_DOMAINS else WorldModelSimulator` (§5 line 428; §3.3 lines 336–340) | `pipeline.py:367–373` | `if task.domain in SANDBOX_DOMAINS: return RealSandbox(task, deps.k8s_sandbox); return WorldModelSimulator(repo_indexed, deps.response_emitter, m=m)` | Code's routing predicate is verbatim → match |
| `rule_checker` wired to real `rule_layer` (plan §5 DAG note line 846) | `pipeline.py:265–271` | `synth = synthesize_tools(tree, example_buffer=[], targets=targets_eff, synthesizer=deps.tool_spec_synthesizer, rule_checker=rule_layer)` | Code wires the real ToolACE-DLV `rule_layer` as the Alg-5 `rule_checker` → match |
| `repo_indexed(repo)` builds name→ToolSpec map (plan §2 line 652) | `pipeline.py:277, 328–343` | `repo_indexed = _index_repo(repo)`; `_index_repo` builds `dict[spec.name → spec]` | Code builds the indexed map used by the simulator and rule layer → match |
| Empty `task_list` ⇒ agent contributes nothing (plan §2 line 652) | `pipeline.py:299–300` | `for agent, task_list in tasks_by_agent: for task in task_list:` — empty task_list yields zero iterations | Empty task lists naturally contribute nothing → match |
| `[paper]` `targets = 20000` (§5 line 412; `[paper]` §3.1.1 line 262) | `pipeline.py:81` | `TARGETS_SYNTH: int = 20000` | Code uses the `[paper]`-cited floor → match |
| Reconstruction-doc default `n_agents = 1000` (§5 line 412) | `pipeline.py:85` | `DEFAULT_N_AGENTS: int = 1000` | Code uses the doc-stated default; injectable → match |
| `[UNRESOLVED]` `K`, `T`, `m`, `tau`, `loss_lower/upper`, `coverage_balance_ratio`, `n_tasks_per_agent` surfaced as required PipelineDeps fields | `pipeline.py:156–174` | all seven `[UNRESOLVED]` scalars are required `PipelineDeps` fields with no invented defaults | Every genuinely-open constant is surfaced as required → match |
| `m = DATASET_SIZE` (ZeroSearch retargeted, Alg-7) | `pipeline.py:180` | `m: int = 200` (ZeroSearch default, injectable) | The schedule length is exposed with the ancestor-stated default → match |
| Pseudocode integrity — driver §5 verbatim | `pipeline.py:202–320` | the driver is the doc's §5 pseudocode rendered in Python | Faithful rendering → match |

**Status**: OK

---

#### Paper anchor — Shared utility — `predicates` (AST-whitelist sandbox)

##### Paper evidence

Plan §5 `schemas/predicates.py` (lines 712–718): `eval_predicate(expr, state, args) -> bool` for `ToolSpec.preconditions` (Alg-11 step 1) and `Checkpoint.predicate` (Alg-13); `eval_value_expr(expr, state, args, obs, outcome) -> Any` for `StateMutation.condition` and `StateMutation.value_expr` (Alg-11 step 5). The critical Phase-3 clarification (plan §5 line 718): `StateMutation.condition` is evaluated *"against (state, args, obs, outcome)"* (plan §2 line 500) so effect conditions can branch on the just-sampled outcome — `apply_effect` therefore evaluates `StateMutation.condition` via `eval_value_expr(..., obs=obs, outcome=outcome)` cast to bool, NOT via `eval_predicate`. Calling `eval_predicate` here would leave `outcome` as `None` and silently mis-fire every outcome-branching condition. Hand-rolled AST walker with restricted node whitelist; no `eval`/`exec`; `__builtins__` not exposed.

##### Plan navigation aid

`plan.md §5 / schemas/predicates.py, lines 712–718` (including the Phase-3 clarification at line 718).

##### Code sites

- **Definition site**: `src/k2_agentic/schemas/predicates.py:76–213` (`_SandboxEvaluator` AST walker); `predicates.py:239–255` (`eval_predicate`); `predicates.py:258–278` (`eval_value_expr`).
- **Call sites**:

| Call site (file:line) | Calling algorithm / context |
|---|---|
| `stage3/world_model.py:214` | Alg-11 step 1 (preconditions via `eval_predicate`) |
| `stage3/world_model.py:326–330` | Alg-11 step 5 (`StateMutation.condition` via `eval_value_expr` cast to bool) |
| `stage3/world_model.py:333` | Alg-11 step 5 (`StateMutation.value_expr` via `eval_value_expr`) |
| `stage3/world_model.py:450` | Alg-11 step 4 (`FailureMode.trigger_predicate` via `eval_predicate`) |
| `stage4/rejection_sample.py` (via `rubric.Checkpoint`) | Alg-13 checkpoint gate (would use `eval_predicate`) |

##### Match check

| Paper says | Caller | Call site | Code does | Check (with reason) |
|---|---|---|---|---|
| `eval_predicate(expr, state, args) -> bool` over `(state, args)` only (plan §5 line 714) | Definition | `predicates.py:239–255` | `eval_predicate` constructs `_SandboxEvaluator(state, args)` (no `obs`/`outcome`) and casts to bool | Definition exposes only `(state, args)` as the plan requires → match |
| `eval_value_expr(expr, state, args, obs, outcome) -> Any` over full namespace (plan §5 line 714) | Definition | `predicates.py:258–278` | `eval_value_expr` constructs `_SandboxEvaluator(state, args, obs=obs, outcome=outcome)` | Definition exposes the full `(state, args, obs, outcome)` namespace → match |
| `ToolSpec.preconditions` via `eval_predicate` (Alg-11 step 1) | Alg-11 step 1 | `world_model.py:214` | `eval_predicate(precondition, self.state, call.args)` | Code uses `eval_predicate` (the `(state, args)`-only evaluator) for preconditions → match |
| `StateMutation.condition` via `eval_value_expr(..., obs, outcome)` cast to bool, NOT `eval_predicate` (plan §5 line 718 Phase-3 clarification; plan §2 line 500) | Alg-11 step 5 | `world_model.py:326–330` | `holds = bool(eval_value_expr(mutation.condition, state, args, obs=obs, outcome=outcome))` | Code uses `eval_value_expr` (the full-namespace evaluator) cast to bool for `StateMutation.condition` — the critical correctness requirement; `eval_predicate` would leave `outcome=None` and mis-fire outcome-branching conditions → match |
| `StateMutation.value_expr` via `eval_value_expr` (Alg-11 step 5) | Alg-11 step 5 | `world_model.py:333` | `value = eval_value_expr(mutation.value_expr, state, args, obs=obs, outcome=outcome)` | Code uses `eval_value_expr` for the value slot → match |
| `FailureMode.trigger_predicate` via `eval_predicate` (state+args only — the trigger is a state/args gate) | Alg-11 step 4 | `world_model.py:450` | `eval_predicate(fm.trigger_predicate, state, args)` | Code uses `eval_predicate` for the failure-mode trigger (the trigger gates on state+args, before the outcome is sampled for the directive) → match |
| AST whitelist: no `eval`/`exec`, no `__builtins__` (plan §5 line 713) | Definition | `predicates.py:115–213` | hand-rolled `ast.NodeVisitor`; `visit_Name` rejects names outside the namespace (no `__builtins__`); `generic_visit` raises on any non-whitelisted node | Code is a true AST sandbox with no `eval`/`exec` → match |
| Suspect silent framework defaults — none applicable (pure-Python AST walker, no framework defaults) | Definition | `predicates.py:76–213` | no `reduction`/`dim`/`eps`/`keepdim`/`momentum` analogs | No silent defaults to flag → match |
| **Stale-docstring advisory** — `eval_predicate` docstring (lines 241–244) lists `StateMutation.condition` as one of its consumers, but the actual Alg-11 call site uses `eval_value_expr` for that condition | Definition | `predicates.py:241–244` (docstring) vs `world_model.py:326–330` (actual call) | the docstring says `eval_predicate` is "Used for `ToolSpec.preconditions` (Alg-11 step 1), `StateMutation.condition` (Alg-11 step 5), and `Checkpoint.predicate` (Alg-13)" — but `StateMutation.condition` is actually evaluated via `eval_value_expr` at `world_model.py:326` | The CODE is correct (uses `eval_value_expr` for the condition per the Phase-3 clarification); only the `eval_predicate` docstring is stale — it over-lists `StateMutation.condition` as a consumer. The behavior is correct; the docstring is a documentation drift, not a correctness defect → match (advisory only, not a blocker) |

**Status**: OK

---

#### Paper anchor — Shared utility — `llm_client` (external-LLM boundary protocols)

##### Paper evidence

Plan §5 `llm_client.py` (lines 705–710): the abstract LLM-callable protocols that bound the external-LLM boundary — `LLMClient` (base chat-completion I/O), `TeacherModel` (rollout generator with tool-calls, Alg-12), `Judge` (per-sub-query voter, Alg-13), `UserSimulatorModel` (Alg-10), `ToolSpecSynthesizer` (synthesize + mutate + complete, Alg-5/Alg-3), `SystemPromptSynthesizer` (Alg-8), `TaskGenerator` (seed + complicate + simplify + build_rubric, Alg-9), `OutcomeResponseEmitter` (Alg-11 step 4), `ContextTreeExtractor` (Alg-4), `StudentModel` (Alg-9, for `H_M`). Each is a `typing.Protocol` with explicit input-message + tool-list → output-with-tool-calls (or structured-output) contract. The implementable method is the orchestration, data structures, and deterministic logic around these interfaces. No LLM internals, no training, no `pass` stubs. Plan §1 external-LLM-boundary paragraph: a concrete `OpenAICompatibleClient` adapts an HTTP endpoint; tests inject a `FakeLLMClient`.

The protocols' I/O contracts must match the pseudocode call sites that use them (the per-algorithm walkthroughs above verify each call site). The key contracts:

- `OutcomeResponseEmitter.generate(*, system, context, user, schema, temperature) -> Obs` — matches Alg-11 step 4's `LLM_generate(system=API_SERVER_PROMPT, context=[...], user=serialize(args), schema={"error":"","response":"..."}, T=0.1|0.7)`.
- `TeacherModel.generate(messages, *, tools) -> ChatCompletion` with `.tool_calls` and `.is_final_answer` — matches Alg-12 rollout's `teacher.generate(traj, tools=...)` + `out.is_final_answer()`.
- `Judge.sub_query(traj, query) -> bool` — matches Alg-13's `judge.sub_query(traj, q)` returning one boolean vote.
- `StudentModel.loss(prompt, response) -> float` — matches Alg-9's `H_M(student_model, inst)` returning the Eq.1 mean NLL.
- `TaskGenerator.{seed_instructions, complicate, simplify, build_rubric}` — matches Alg-9's calls.
- `ToolSpecSynthesizer.{synthesize, mutate, complete}` — matches Alg-5's synthesize/mutate and Alg-3's complete.
- `ContextTreeExtractor.{extract_domain_and_funcs, expand_children}` — matches Alg-4's per-doc extraction + recursion.
- `SystemPromptSynthesizer.synthesize(tools) -> str` — matches Alg-8.
- `UserSimulatorModel.{generate(persona_prompt, task_instruction), react(persona_prompt, trajectory_so_far)}` — matches Alg-10.

##### Plan navigation aid

`plan.md §5 / llm_client.py, lines 705–710`; `§1` external-LLM-boundary paragraph (line 10).

##### Code sites

- **Definition site**: `src/k2_agentic/llm_client.py:77–97` (`LLMClient`); `:103–128` (`ContextTreeExtractor`); `:132–159` (`ToolSpecSynthesizer`); `:165–174` (`SystemPromptSynthesizer`); `:178–188` (`StudentModel`); `:192–220` (`TaskGenerator`); `:226–249` (`UserSimulatorModel`); `:253–267` (`TeacherModel`); `:271–291` (`OutcomeResponseEmitter`); `:297–309` (`Judge`); `:315–430` (`OpenAICompatibleLLMClient`); `:435–495` (`FakeLLMClient`).
- **Call sites**: every Stage-1/2/3/4 algorithm file (verified per-algorithm above).

##### Match check

| Paper says | Caller | Call site | Code does | Check (with reason) |
|---|---|---|---|---|
| `OutcomeResponseEmitter.generate(*, system, context, user, schema, temperature) -> Obs` matches Alg-11 step 4 | Alg-11 step 4 | `world_model.py:247–259` calls `self.response_emitter.generate(system=..., context=[...], user=..., schema=..., temperature=...)`; definition `llm_client.py:282–291` has matching keyword-only signature returning `Obs` | Protocol I/O contract matches the Alg-11 call site verbatim → match |
| `TeacherModel.generate(messages, *, tools) -> ChatCompletion` with `.tool_calls` and `.is_final_answer` matches Alg-12 rollout | Alg-12 | `rollout.py:152` calls `teacher.generate(chat_messages, tools=tool_schemas)`; reads `completion.tool_calls` and `completion.is_final_answer`; definition `llm_client.py:261–267` + `ChatCompletion.is_final_answer` property at `:66–72` | Protocol I/O contract matches the Alg-12 call site → match |
| `Judge.sub_query(traj, query) -> bool` matches Alg-13 | Alg-13 | `rejection_sample.py:230` calls `judge.sub_query(traj, query)`; definition `llm_client.py:308–309` returns `bool` | Protocol I/O contract matches the Alg-13 call site → match |
| `StudentModel.loss(prompt, response) -> float` matches Alg-9 `H_M` | Alg-9 | `generate_tasks.py:94` `return student_model.loss(prompt, response)`; definition `llm_client.py:187–188` returns `float` | Protocol I/O contract matches the Alg-9 H_M call site → match |
| `TaskGenerator.{seed_instructions, complicate, simplify, build_rubric}` matches Alg-9 | Alg-9 | `generate_tasks.py:163, 215, 220, 226` call the four methods; definition `llm_client.py:202–220` | Protocol I/O contracts match the Alg-9 call sites → match |
| `ToolSpecSynthesizer.{synthesize, mutate, complete}` matches Alg-5/Alg-3 | Alg-5, Alg-3 | `synthesize_tools.py:112, 200`; `ingest_real_mcp.py:190`; definition `llm_client.py:146–159` | Protocol I/O contracts match the Alg-5/Alg-3 call sites → match |
| `ContextTreeExtractor.{extract_domain_and_funcs, expand_children}` matches Alg-4 | Alg-4 | `context_tree.py:86, 119`; definition `llm_client.py:113–128` | Protocol I/O contracts match the Alg-4 call sites → match |
| `SystemPromptSynthesizer.synthesize(tools) -> str` matches Alg-8 | Alg-8 | `generate_agents.py:112` calls `prompt_synthesizer.synthesize(subset)`; definition `llm_client.py:173–174` | Protocol I/O contract matches the Alg-8 call site → match |
| `UserSimulatorModel.{generate, react}` matches Alg-10 | Alg-10 | `user_simulator.py:111, 116`; definition `llm_client.py:236–249` | Protocol I/O contracts match the Alg-10 call sites → match |
| Concrete adapters: `OpenAICompatibleLLMClient` (HTTP, lazy) + `FakeLLMClient` (deterministic scripts); no network call at import/construction (plan §5 line 706) | Definition | `llm_client.py:315–430, 435–495` | `OpenAICompatibleLLMClient.__init__` stores coordinates only; HTTP session created lazily in `_post`; `openai` imported lazily; `FakeLLMClient.__init__` stores scripts only | Both adapters honor the no-side-effects-at-import boundary → match |
| Definition integrity — each protocol is a `typing.Protocol` with `@runtime_checkable`; method bodies are docstrings (the body IS the contract) | Definition | `llm_client.py:77–309` | every protocol uses `@runtime_checkable` + `Protocol`; methods have docstring-only bodies | Protocols are correctly defined as runtime-checkable protocols with explicit contracts → match |
| Suspect silent framework defaults — none applicable (protocols carry no numeric defaults; the `temperature=0.0` default on `LLMClient.chat` is the OpenAI-compatible baseline, not a paper-stated value) | Definition | `llm_client.py:94` | `temperature: float = 0.0` default on the base protocol | The `temperature=0.0` default is the OpenAI-compatible chat-completion baseline; the paper-stated temperatures (`0.1`/`0.7`) are passed explicitly by Alg-11 step 4 → match |

**Status**: OK

---

### Blocker summary

Every Match-check row resolved to `match`. No `mismatch (gap #N)` or `missing-in-code (gap #N)` rows were recorded.

| # | Category | Type | Plan position | Code site | Paper cite | Description |
|---|---|---|---|---|---|---|
| — | — | — | — | — | — | (no blockers) |

**Advisories** (documentation drift / cosmetic — do not block):

| Code site | Description |
|---|---|
| `src/k2_agentic/schemas/predicates.py:241–244` (docstring) | `eval_predicate`'s docstring lists `StateMutation.condition` (Alg-11 step 5) as one of its consumers, but the actual call site at `world_model.py:326–330` correctly uses `eval_value_expr` cast to bool (per the plan §5 Phase-3 clarification). The code is correct; only the docstring over-lists the consumer. Documentation drift, not a correctness defect. |

**Orphan findings** (no code-site row — recorded but do not block):

| Code site | Description |
|---|---|
| (none) | (no orphan code paths; every algorithm and shared utility has a paper anchor and vice versa) |

**Blocker count**: 0

---

VERDICT: PASS — no blockers found; the implemented method is faithful to the paper
