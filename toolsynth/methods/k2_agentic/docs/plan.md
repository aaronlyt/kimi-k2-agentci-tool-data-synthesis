# Plan — Kimi-K2 Agentic Data-Synthesis Pipeline

> **Scope.** This plan implements the **method** of `kimi-k2.md §3.1.1` as reconstructed in `pipeline_reconstruction.md` (the authoritative method spec — its §0–§7 are the algorithm map). There are **no experiments to reproduce**: the deliverable is 100% algorithms + data structures + an end-to-end driver that emits an SFT corpus of tool-use trajectories. Experiments, benchmarks, downstream SFT/RL training of the K2 model itself, and reported numbers are **out of scope**.
>
> **Provenance tags** carried verbatim from the reconstruction doc:
> - `[paper]` = `kimi-k2.md §3.1.1`, lines 234–278.
> - `[inf:⟨ancestor⟩]` = primitive K2 inherited from that ancestor (the reconstruction doc's §6 genealogy and the ancestor `paper.md` are the anchor).
> - `[inf:reason]` = the reconstruction doc's own reconstruction where no ancestor specifies a mechanism — recorded WITH the doc's §7 citation and justification (faithful, not invented).
>
> **External-LLM boundary.** `teacher_model`, `LLM_JUDGE`, the `user_simulator`, the tool-spec synthesizer, and the outcome-conditioned response emitter are modelled as **abstract callable protocols** (`LLMClient` / `TeacherModel` / `Judge` / `UserSimulatorModel` / `ToolSpecSynthesizer`) with explicit I/O contracts. The implementable method is the orchestration, data structures, and deterministic logic around these interfaces. No LLM internals, no training, no `pass` stubs.

---

## §1 — Packages

### `pydantic` — v2.x (latest stable, `>=2.5`)

- **Version pin** — `pydantic>=2.5,<3.0`.
- **Usage in paper** — provides the validated `ToolSpec` canonical schema (with `preconditions` / `effect` / `failure_modes` operational-semantics fields the reconstruction requires, §1.2 of the reconstruction doc), the `State` / `Rubric` / `Agent` / `Trajectory` / `Obs` data structures (§1–§3 of the doc), and the structured-output contract that the abstract LLM protocols bind to (the StableToolBench `{"error": "", "response": "..."}` JSON, §3.2 of the doc). All method data structures carry validation tags → typed values, the basis for the ACEBench EA exact-match and the ToolACE rule layer. [pipeline_reconstruction.md §1.2 (ToolSpec, lines 137–147); §2.2 (Rubric, lines 191–196); §3.2 (State/Obs, lines 241–318); §4 (judge I/O, lines 386–401)]
- **API usage summary** — `pydantic.BaseModel` (subclass for every structured object); `pydantic.Field(...)` for required/optional params with JSON-schema-compatible types; `model_validate_json(s)` / `model_dump_json()` for round-trip serialization across the LLM-tool-call boundary (the StableToolBench simulator prompt requires JSON output, reconstruction §3.2 step 4); `model_json_schema()` to emit the OpenAI-style `input_schema` for each `ToolSpec` so it can be fed to `teacher_model.generate(..., tools=...)` (reconstruction §3.4 line 354). For lists of polymorphic state-mutation effects, `typing.Annotated` + `pydantic.Field(discriminator=...)` distinguishes `state_mutation` variants.
- **Paper / addendum citation** — `kimi-k2.md §3.1.1, lines 262, 272` ("operational semantics"; "maintains and updates state"); `pipeline_reconstruction.md §1.2 lines 137–147`, `§3.2 lines 241–318`, `§4 lines 386–401`.
- **Source** — `context7` library ID `/pydantic/pydantic` (docs → "Concepts / Models / Fields / JSON Schema").

### `scikit-learn` — `>=1.4,<2.0`

- **Version pin** — `scikit-learn>=1.4`.
- **Usage in paper** — provides the t-SNE embedding + coverage check the reconstruction names for Stage-1 repository assembly (the "complementary regions of the tool space" test, the `[paper, Fig 9]` coverage gate) and the dedup-by-embedding primitive the reconstruction borrows from Self-Instruct §2.2 (an embedding-ROUGE analog). [pipeline_reconstruction.md §1.3 lines 153–158; ancestor SelfInstruct §2.2 (ROUGE-L 0.7 filter, lines 44–45)]
- **API usage summary** — `sklearn.manifold.TSNE(n_components=2, metric="cosine", init="pca", learning_rate="auto").fit_transform(emb_matrix)` → `(N,2)` for the Fig 9 coverage visualisation; the **coverage check itself** clusters the 2-D projection (or pre-cluster in raw embedding space) with `sklearn.cluster.KMeans` / `HDBSCAN`-equivalent, then asserts neither real nor synthetic tools dominate each cluster beyond a balance ratio. For dedup, `sklearn.metrics.pairwise.cosine_similarity` + a similarity threshold (default mirrors SelfInstruct's 0.7, recorded as a reconstruction-doc default).
- **Paper / addendum citation** — `kimi-k2.md §3.1.1, lines 256–260` (Fig 9); `pipeline_reconstruction.md §1.3 lines 153–158`, `§7 row "context-tree source"`; SelfInstruct §2.2 lines 44–45.
- **Source** — `context7` library ID `/scikit-learn/scikit-learn` (docs → "modules/manifold", "modules/clustering", "modules/metrics").

### `sentence-transformers` — `>=2.7,<4.0`

- **Version pin** — `sentence-transformers>=2.7`.
- **Usage in paper** — provides the embedding backbone for the dedup-by-embedding and coverage-filter step above. Reconstruction doc annotates `dedup_by_embedding(real + synth)` as a Self-Instruct embedding-ROUGE analog (SelfInstruct §2.2); the StableToolBench `all-mpnet-base-v2` choice (StableToolBench Appendix E) is the concrete backbone the ancestor uses for the same role. Used to embed tool `name+description` for similarity. [pipeline_reconstruction.md §1.3 lines 153–158; ancestor StableToolBench §E / Fig 9 backend]
- **API usage summary** — `SentenceTransformer("all-mpnet-base-v2").encode(list[str], normalize_embeddings=True, convert_to_numpy=True)` → `(N, 768)` matrix; fed to the cosine-similarity and t-SNE stages. The model is a frozen inference artifact — no training.
- **Paper / addendum citation** — `kimi-k2.md §3.1.1, lines 256–260`; `pipeline_reconstruction.md §1.3 lines 153–158`; StableToolBench §E (Appendix "Configurations of API Diversity Analysis", `all-mpnet-base-v2`).
- **Source** — `context7` library ID `/UKPLab/sentence-transformers` (docs → "usage/encoding").

### `kubernetes` (python client) — `>=29.0,<32.0` (only for the hybrid real-execution path)

- **Version pin** — `kubernetes>=29.0`.
- **Usage in paper** — the hybrid real-execution sandbox routes coding/SWE tasks to the K2 §3.2.1 K8s sandbox infra (>10000 concurrent instances). The synthesis pipeline reuses it (`[inf:reason: reuse §3.2.1 sandbox infra]`, reconstruction §3.3). The Python client provides the programmatic submit/poll interface. This dependency is required only by `execute_real` (Alg-12); files that do not touch the real-sandbox path do not import it. [pipeline_reconstruction.md §3.3 lines 332–343; ancestor `kimi-k2.md §3.2.1`]
- **API usage summary** — `kubernetes.client.CoreV1Api` / `BatchV1Api` for pod/job creation with resource limits and a timeout; `create_namespaced_pod(...)` / `read_namespaced_pod_log(name, namespace)` → poll `pod.status.phase` until `Succeeded`/`Failed`, then read stdout and the test-runner's exit code as the `pass_rate` ground-truth reward. All connection config (kubeconfig path, image, namespace, instance cap `>10000`) is constructor-injected; no hard-coded credentials.
- **Paper / addendum citation** — `kimi-k2.md §3.2.1, lines 284+` (sandbox infra, >10k concurrent); `pipeline_reconstruction.md §3.3 lines 332–343`.
- **Source** — `context7` library ID `/kubernetes-client/python` (README + "Examples / pods").

### `numpy` — `>=1.26,<3.0`

- **Version pin** — `numpy>=1.26`.
- **Usage in paper** — numeric backbone for the ZeroSearch annealing schedule (`outcome_dist`, the `b**(i/m)` exponential curve), the per-cluster balance ratios in the coverage filter, and `process_accuracy` (the n/m ratio of expected tool calls matched). Also used to vectorise the `cosine_similarity` matrix in the dedup stage. [pipeline_reconstruction.md §3.2 "Primitive C" lines 261–269; §4 line 399]
- **API usage summary** — `numpy.power(b, numpy.arange(m)/m)` for the schedule vectorisation; standard arithmetic and `numpy.mean` over per-cluster counts. Pure computation, no I/O.
- **Paper / addendum citation** — `pipeline_reconstruction.md §3.2 lines 261–269` (ZeroSearch Eq.1 retargeted), `§7 row "outcome-class mixture & schedule params"`.
- **Source** — `context7` library ID `/numpy/numpy` (reference docs).

> **No heavy ML training framework (torch / jax / transformers) is in §1.** The pipeline never trains a model. LLM calls go through the abstract `LLMClient` protocol; a concrete implementation that wraps an OpenAI-compatible HTTP endpoint lives in `src/k2_agentic/llm_client.py` (§5) and pulls its own light HTTP dependency at runtime, but the method itself is framework-agnostic.

---

## §2 — Algorithms

### Alg-1 — `ToolSpec` canonical schema (data structure)

- **File / function** — `→ §5 / src/k2_agentic/schemas/tool_spec.py::ToolSpec`.
- **Implemented in** — `src/k2_agentic/schemas/tool_spec.py`.
- **Paper citation** — `kimi-k2.md §3.1.1, lines 262` ("clear interfaces, descriptions, and operational semantics"); `pipeline_reconstruction.md §1.2 lines 135–147` (the `[inf:reason]` field reconstruction; "`preconditions` / `effect` / `failure_modes` fields are my reconstruction").
- **Method hyperparameters**
  - `ROOT_CATEGORIES = ["financial_trading", "software_applications", "robot_control", ...]` — top-level seed domains. `[paper, kimi-k2.md §3.1.1, lines 262]` names three; doc notes the list is open-ended (the `...` is the doc's own annotation). The three named values are the cited floor.
  - `operational_semantics_fields = {preconditions, effect, failure_modes}` — `[inf:reason, pipeline_reconstruction.md §1.2 lines 140–147]`; justification (doc's own): "the simulator cannot exist without them, and 'operational semantics' is exactly the slot they fill."
- **Implementation-ready pseudocode (pydantic v2)**
  ```python
  # Inputs: a raw JSON tool spec (from MCP scrape or from LLM synthesis)
  # Outputs: a validated ToolSpec instance
  from typing import Any, Optional
  from pydantic import BaseModel, Field

  class ParamSpec(BaseModel):
      type: str                      # JSON-schema type string
      description: Optional[str] = None
      enum: Optional[list[str]] = None
      pattern: Optional[str] = None  # regex constraint (used by rule layer, Alg-13)
      default: Any = None

  class Interface(BaseModel):
      parameters: dict[str, ParamSpec]
      required: list[str] = Field(default_factory=list)
      returns: dict[str, Any]        # JSON-schema-shaped return contract

  class StateMutation(BaseModel):    # the declarative transition δ
      kind: str                      # e.g. "set", "increment", "append", "delete"
      target_var: str                # which State.vars or State.instances key
      value_expr: str                # expr referencing args/obs/outcome, evaluated by executor
      condition: Optional[str] = None  # only apply if predicate holds

  class FailureMode(BaseModel):
      outcome_tag: str               # "partial_failure" | "edge_case"
      trigger_predicate: str         # state/args predicate
      response_template: str         # the outcome-conditioned directive (Alg-11 step 4)

  class ToolSpec(BaseModel):
      name: str
      description: str
      interface: Interface
      preconditions: list[str] = Field(default_factory=list)   # predicate strings over (state, args)
      effect: list[StateMutation] = Field(default_factory=list)
      failure_modes: list[FailureMode] = Field(default_factory=list)
      # Boundary conditions:
      #  - name MUST be a non-empty identifier; used as the cache key component
      #    (Alg-11 step 2) and the rule-layer name check (Alg-13).
      #  - required MUST be ⊆ parameters.keys(); pydantic validator asserts.
      #  - When failure_modes is empty the tool is success-only (outcome_dist
      #    still applies globally; per-tool failure_modes refine the directive).
  ```
- **Inference / prediction procedure** — N/A (data structure). It is consumed as: (1) a JSON-schema object emitted to `teacher_model.generate(..., tools=[spec.to_openai_schema()])` during rollout (Alg-11); (2) the precondition/effect table consulted by `WorldModelSimulator.execute` (Alg-11 steps 1,5); (3) the name/required/format source for the ToolACE rule layer (Alg-13). `to_openai_schema()` projects `interface` to the OpenAI function-call tool shape and drops the operational-semantics fields (they are executor-internal).

### Alg-2 — `State`, `Obs`, `Rubric`, `Agent`, `Trajectory` data structures

- **File / function** — `→ §5 / src/k2_agentic/schemas/state.py::State`; `.../schemas/observation.py::Obs`; `.../schemas/rubric.py::Rubric`; `.../schemas/agent.py::Agent`; `.../schemas/trajectory.py::Trajectory`.
- **Implemented in** — `src/k2_agentic/schemas/state.py`; `src/k2_agentic/schemas/observation.py`; `src/k2_agentic/schemas/rubric.py`; `src/k2_agentic/schemas/agent.py`; `src/k2_agentic/schemas/trajectory.py`.
- **Paper citation** — `kimi-k2.md §3.1.1, lines 264–272` (state maintained/updated; rubric success criteria/tool-use/checkpoints); `pipeline_reconstruction.md §3.2 "Primitive A" lines 240–247` (State), `§2.2 lines 191–196` (Rubric), `§3.4 lines 348–362` (Trajectory). Ancestor anchors: ACEBench §3.1.1 / §B.1 (state = core vars + intrinsic property sets + clock; three-component sandbox), ACEBench §3.2.3 (EA/PA scoring), ToolLLM §2.3 (action/observation turn structure).
- **Method hyperparameters**
  - `difficulty_levels = {simple, ..., complex}` — `[paper, kimi-k2.md §3.1.1, lines 266]` ("range from simple to complex"). The doc does not enumerate intermediate levels; recorded as the named floor.
  - `[UNRESOLVED — pipeline_reconstruction.md §7 row "outcome-class mixture & schedule params": the doc does not fix the τ process-accuracy threshold for PA]` → `tau_process_accuracy`.
- **Implementation-ready pseudocode**
  ```python
  # State — generalized ACEBench scenario state (Primitive A)
  class State(BaseModel):
      vars: dict[str, Any]            # e.g. {"balance": 1000.0, "order_status": "shipped"}
      instances: dict[str, dict[str, Any]]  # ACEBench "intrinsic property sets", keyed by id
      clock: int = 0                  # turn counter; indexes outcome_dist (Alg-11 step 3)
      # Initialization (Alg-11 init_state): vars/instances from task.init_*, clock=0.
      # Transition: apply_effect (Alg-11 step 5) writes here; clock += 1 each call.

  class Obs(BaseModel):               # observation returned by execute (sim or real)
      error: str = ""                 # StableToolBench JSON contract, "" on success
      response: str = ""              # the LLM-emitted or sandbox-emitted response payload
      outcome: Optional[str] = None   # "success" | "partial_failure" | "edge_case" (sim only)
      pass_rate: Optional[float] = None  # ground-truth reward, real sandbox only (Alg-12)

  # Rubric — ToolACE-DLV sub-queries + ACEBench EA/PA targets
  class TargetState(BaseModel):       # one ACEBench EA target attribute
      instance_id: Optional[str] = None
      attribute: str
      expected_value: Any

  class ExpectedCall(BaseModel):      # one row of the PA n/m denominator
      tool_name: str
      arg_match: dict[str, Any]       # ACEBench "ideal process" entry
      order: int                      # 1-indexed position in the ideal sequence

  class Checkpoint(BaseModel):        # mid-trajectory gate (rubric "evaluation checkpoints")
      at_turn: int
      predicate: str                  # over State at that turn

  class Rubric(BaseModel):
      success_criteria: list[TargetState]
      expected_tool_use: list[ExpectedCall]
      checkpoints: list[Checkpoint] = Field(default_factory=list)
      difficulty: str                 # in difficulty_levels

  class Agent(BaseModel):
      system_prompt: str              # [paper] persona + expertise + behavior
      tools: list[str]                # tool names (indices into repo)

  class Trajectory(BaseModel):
      messages: list[dict]            # role/content/tool_calls (ToolLLM §2.3 turn structure)
      final_state: State
      task: "Task"                    # forward ref; carries the Rubric
  ```
- **Inference / prediction procedure** — N/A (data structures). Consumed by: ACEBench EA scorer (`all(final_state attribute == target for target in rubric.success_criteria)`, Alg-13), PA scorer (compute `n/m` over `rubric.expected_tool_use`, Alg-13), checkpoint gate (evaluate each `predicate` against `state` at the recorded `at_turn`), and the rollout loop (Alg-12 appends `messages` and reads `Obs`).

### Alg-3 — `ingest_real_mcp` (Stage-1 real-MCP tool ingestion)

- **File / function** — `→ §5 / src/k2_agentic/stage1/ingest_real_mcp.py::ingest_real_mcp`.
- **Implemented in** — `src/k2_agentic/stage1/ingest_real_mcp.py`.
- **Paper citation** — `kimi-k2.md §3.1.1, lines 262` ("directly fetch 3000+ real MCP tools from GitHub repositories, leveraging existing high-quality tool specs"); `pipeline_reconstruction.md §1.1 lines 60–75`.
- **Method hyperparameters**
  - `targets_real = 3000` — `[paper, kimi-k2.md §3.1.1, lines 262]` ("3000+ real MCP tools").
  - `GITHUB_MCP_REPOS` — `[paper]` (a curated list of MCP GitHub repo URLs; K2 does not enumerate them). Recorded as a required input parameter.
- **Implementation-ready pseudocode** (reconstruction §1.1 lines 67–74, verbatim shape)
  ```python
  # Inputs:  github_repos: Iterable[str]   — MCP repo URLs
  # Outputs: list[ToolSpec]                — ~3000 validated specs
  def ingest_real_mcp(github_repos: Iterable[str]) -> list[ToolSpec]:
      repo: list[ToolSpec] = []
      for repo_url in github_repos:
          for spec_json in scrape_mcp_manifests(repo_url):     # *.json tool definitions
              if not (valid_schema(spec_json) and has_semantics(spec_json)):
                  continue                                       # skip malformed / semantic-less
              repo.append(normalize_to_canonical(spec_json))     # → ToolSpec (Alg-1)
      assert len(repo) >= TARGETS_REAL                          # ≥3000 [paper]
      return repo
  ```
  - **Boundary conditions.** `valid_schema` enforces JSON-schema compliance (name non-empty, `required ⊆ parameters`); `has_semantics` requires a non-empty `description` AND at least one operational-semantics field (`preconditions`/`effect`/`failure_modes`) — the doc's load-bearing "operational semantics" requirement. `normalize_to_canonical` casts raw MCP fields to `ToolSpec`; MCP tools that lack operational semantics are filled with LLM-synthesised defaults via the `ToolSpecSynthesizer` protocol (Alg-4's interface, single-shot mode) so every real tool is also executable by the simulator.
- **Inference / prediction procedure**
  1. **Seed acquisition.** Walk each `GITHUB_MCP_REPOS` URL, parse `manifest.json` / `tools/*.json` (MCP convention). Cite: `kimi-k2.md §3.1.1, lines 262`.
  2. **Per-spec normalisation.** Validate → coerce to `ToolSpec`. Missing operational-semantics fields trigger one `ToolSpecSynthesizer.complete(spec_partial)` call to fill `preconditions`/`effect`/`failure_modes` from `name`+`description` (single-shot prompt; output validated). Cite: `pipeline_reconstruction.md §1.2 lines 135–147`.
  3. **Output.** Return the deduplicated list (`name` is the natural key; collisions resolved by longest description). The 3000-floor assert is the doc's `[paper]` target.

### Alg-4 — `build_context_tree` (ToolACE Speciation)

- **File / function** — `→ §5 / src/k2_agentic/stage1/context_tree.py::build_context_tree`.
- **Implemented in** — `src/k2_agentic/stage1/context_tree.py`.
- **Paper citation** — `kimi-k2.md §3.1.1, lines 262` ("hierarchical domain generation process: begin with key categories … then evolve multiple specific application domains"); `pipeline_reconstruction.md §1.2 lines 99–114`; ancestor `[ToolACE §2.1, Speciation]` (the doc's authoritative mapping).
- **Method hyperparameters**
  - `ROOT_CATEGORIES` — see Alg-1. `[paper]` floor of three named domains.
  - `[UNRESOLVED — pipeline_reconstruction.md §7 row "context-tree source": doc resolves to "API-related docs from pretraining data", but the exact pretraining corpus slice is not available]`. The function takes `api_related_docs` as a required input (a curated stand-in for the pretraining-API-docs slice).
- **Implementation-ready pseudocode** (reconstruction §1.2 lines 105–114; ToolACE §2.1 Speciation, ancestor paper.md lines 52–54)
  ```python
  # Inputs:  api_related_docs: Iterable[Document]   # technical manuals, API docs, product specs,
  #                                                # user guides, tutorials [ToolACE §2.1]
  #          llm_agent: ContextTreeExtractor       # frontier-LLM agent protocol
  # Outputs: ContextTree (nested dict: domain → [functionality → [sub_func → ...]])
  def build_context_tree(api_related_docs, llm_agent: ContextTreeExtractor) -> ContextTree:
      tree: ContextTree = {root: {} for root in ROOT_CATEGORIES}   # seeds anchor [paper]
      for doc in api_related_docs:
          domain, functionalities = llm_agent.extract_domain_and_funcs(doc)  # one (d,[f]) per doc
          bucket = tree.setdefault(domain, {})                  # seeds + extracted domains reconciled
          for f in functionalities:
              bucket[f] = recursively_expand(f, doc, llm_agent) # children = finer functionalities
      return tree
  ```
  - **`recursively_expand(node, doc, llm_agent)`**: at each step, prompt the LLM agent to enumerate the children functionalities of `node` conditioned on `doc`; recurse until the agent returns an empty list. Each tree node is a single API functionality (e.g. "get_weather", "send_email") per `[ToolACE §2.1]`.
  - **Boundary conditions.** A doc whose domain is not in `ROOT_CATEGORIES` is added as a new top-level key (the doc's own note: "seeds anchor, docs expand"). Empty functionalities → leaf node. Recursion depth bounded by the LLM agent's own termination signal (no fixed `k_evol`, per `§7 row "evolution mechanism" — resolved: ToolACE's target-count loop, not fixed rounds`).
- **Inference / prediction procedure**
  1. **Doc stream ingest.** Receive `api_related_docs` (pretraining-API-docs stand-in). Cite: ToolACE §2.1 (ancestor paper.md lines 52–54).
  2. **Per-doc extraction.** One `(domain, [functionalities])` tuple per doc via the `ContextTreeExtractor` protocol; system prompt enumerates the doc's API use-cases.
  3. **Recursive expansion.** Children nodes generated depth-first; the tree grows until no doc/agent yields new children.
  4. **Output.** The `ContextTree` is a serialised nested dict consumed by Alg-5 (`sample_subtree`).

### Alg-5 — `synthesize_tools` (ToolACE Adaptation + Evolution, incl. 4 mutation operators and example-buffer loop)

- **File / function** — `→ §5 / src/k2_agentic/stage1/synthesize_tools.py::synthesize_tools`; helpers `sample_subtree`, `apply_diversity_indicators`, `rule_layer_valid` (the latter delegates to Alg-13's rule layer, single-shot form).
- **Implemented in** — `src/k2_agentic/stage1/synthesize_tools.py`.
- **Paper citation** — `kimi-k2.md §3.1.1, lines 262` ("systematically evolve synthetic tools … over 20,000 synthetic tools"); `pipeline_reconstruction.md §1.2 lines 99–131`; ancestor `[ToolACE §2.1, Adaptation + Evolution]` (paper.md lines 56–58).
- **Method hyperparameters**
  - `targets_synth = 20000` — `[paper, kimi-k2.md §3.1.1, lines 262]` ("over 20,000 synthetic tools").
  - Diversity-indicator mutation operators (the fixed 4-operator set, verbatim from ToolACE §2.1): `ADD_FUNCTIONALITY_OR_PARAM`, `ADD_CONSTRAINT`, `MUTATE_PARAM_TYPE`, `UPDATE_RETURN`. `[ToolACE §2.1, ancestor paper.md line 58]`. The reconstruction doc's §6 row "Domain evolution" carries these as the canonical mutation set.
  - `[UNRESOLVED — pipeline_reconstruction.md §7 row "evolution mechanism": doc resolves the *mechanism* (ToolACE buffer loop, no fixed `k_evol`), but does not fix the per-operator application probability or the subtree-sampling distribution]`. Defaults: uniform-over-operators and uniform-over-subtrees; tagged as reconstruction-doc defaults (§7), NOT paper-stated.
- **Implementation-ready pseudocode** (reconstruction §1.2 lines 116–131; ancestor ToolACE §2.1 Adaptation+Evolution)
  ```python
  # Inputs:  tree: ContextTree
  #          example_buffer: list[ToolSpec]   # evolutionary population; may start empty
  #          targets: int = TARGETS_SYNTH     # 20000 [paper]
  # Outputs: list[ToolSpec]                   # ≥20000 synthetic specs
  def synthesize_tools(tree, example_buffer, targets=TARGETS_SYNTH,
                       synthesizer: ToolSpecSynthesizer) -> list[ToolSpec]:
      repo: list[ToolSpec] = []
      while len(repo) < targets:
          subtree   = sample_subtree(tree)                       # ADAPTATION
          example   = random_choice(example_buffer) if example_buffer else seed_example(subtree)
          spec      = synthesizer.synthesize(subtree, example)   # EVOLUTION: clear, thorough def
          spec      = apply_diversity_indicators(spec,
                        ops=[ADD_FUNCTIONALITY_OR_PARAM,          # ToolACE §2.1's 4 ops
                             ADD_CONSTRAINT,
                             MUTATE_PARAM_TYPE,
                             UPDATE_RETURN])
          if rule_layer_valid(spec):                              # ToolACE DLV rule layer (Alg-13)
              repo.append(spec)
              example_buffer.append(spec)                         # feed the evolutionary population
      return repo                                                 # → 20000+ synthetic tools
  ```
  - **`apply_diversity_indicators(spec, ops)`**: select a non-empty subset of `ops` (uniform by default; the doc does not fix probabilities); for each chosen op, mutate the spec in place — `ADD_FUNCTIONALITY_OR_PARAM` adds a new parameter or extends `returns`; `ADD_CONSTRAINT` adds a `pattern`/`enum`/`required`; `MUTATE_PARAM_TYPE` swaps a parameter's JSON-schema type to a compatible-but-different one; `UPDATE_RETURN` reshapes the `returns` schema. Each mutation is a single `ToolSpecSynthesizer.mutate(spec, op)` call (LLM-in-the-loop); the output is re-validated as a `ToolSpec`.
  - **`sample_subtree(tree)`**: pick a random root, descend to a random non-leaf depth, return the subtree rooted there — implements ToolACE's "some APIs cover many nodes, some a single node" diversity (ancestor ToolACE §2.1 Adaptation, paper.md line 56).
  - **Boundary conditions.** Empty `example_buffer` on iteration 0 → `seed_example(subtree)` synthesises a spec from the subtree alone (bootstrap). `rule_layer_valid` rejecting a spec does not increment `repo` but the spec is also NOT appended to `example_buffer` (only accepted specs enter the population — ToolACE §2.1 "iteratively … generate the next generation").
- **Inference / prediction procedure**
  1. **Loop until target.** `while len(repo) < 20000`.
  2. **Selection (Adaptation).** `sample_subtree` → one context.
  3. **Population draw.** `example = sample(example_buffer)` (or seed).
  4. **Synthesis (Evolution step 1).** `ToolSpecSynthesizer.synthesize(subtree, example)` emits a candidate JSON spec; validate as `ToolSpec`.
  5. **Mutation (Evolution step 2).** Apply the 4-operator diversity-indicator set; re-validate.
  6. **Rule-layer gate (DLV rule layer).** Reject if name/required/format/consistency checks fail (Alg-13 single-shot form).
  7. **Buffer write-back.** Accepted spec → `repo` and `example_buffer`.

### Alg-6 — `assemble_repository` + coverage filter

- **File / function** — `→ §5 / src/k2_agentic/stage1/assemble_repository.py::assemble_repository`; helper `tsne_coverage_check`.
- **Implemented in** — `src/k2_agentic/stage1/assemble_repository.py`.
- **Paper citation** — `kimi-k2.md §3.1.1, lines 262, 256–260` ("both MCP and synthetic tools cover complementary regions of the tool space"; Fig 9); `pipeline_reconstruction.md §1.3 lines 153–158`; ancestors SelfInstruct §2.2 (ROUGE-L 0.7 filter, lines 44–45), StableToolBench §E (embedding backend).
- **Method hyperparameters**
  - `dedup_similarity_threshold = 0.7` — `[inf:SelfInstruct §2.2, lines 44–45]` ("ROUGE-L similarity … less than 0.7"). The reconstruction doc annotates `dedup_by_embedding` as "embedding-ROUGE analog" (§1.3 line 155). Recorded as an ancestor-cited value, retargeted from ROUGE-L to cosine-on-embeddings.
  - `[UNRESOLVED — pipeline_reconstruction.md §1.3 line 157 "coverage.balanced": the doc asserts `assert coverage.balanced` but does not give the numeric balance ratio]`. `coverage_balance_ratio` left as a parameter; default 0.5±epsilon (reconstruction-doc §7 spirit), tagged as a reconstruction-doc default.
- **Implementation-ready pseudocode** (reconstruction §1.3 lines 153–158)
  ```python
  # Inputs:  real: list[ToolSpec], synth: list[ToolSpec]
  # Outputs: list[ToolSpec]   # deduped, coverage-balanced repository
  def assemble_repository(real, synth) -> list[ToolSpec]:
      repo = dedup_by_embedding(real + synth, threshold=DEDUP_SIMILARITY_THRESHOLD)
      coverage = tsne_coverage_check(repo, sources=("real","synth"))
      assert coverage.balanced        # reject if one source dominates a region [paper, Fig 9]
      return repo
  ```
  - **`dedup_by_embedding(specs, threshold)`**: embed each `name + " " + description` with `sentence-transformers all-mpnet-base-v2`; compute the cosine-similarity matrix; greedily drop the shorter-description member of any pair with similarity ≥ `threshold` (SelfInstruct §2.2 analog).
  - **`tsne_coverage_check(repo, sources)`**: t-SNE the embeddings to 2-D; cluster (KMeans/HDBSCAN); for each cluster compute the real/synth ratio; `balanced` iff every cluster's ratio is within `[0.5−ε, 0.5+ε]` (reconstruction-doc default) — implements `[paper, Fig 9]`'s "complementary regions" claim.
  - **Boundary conditions.** If `coverage.balanced` is False, the doc says "reject if one source dominates a region"; concretely raise `CoverageImbalanceError` (do not silently drop — caller may regenerate synth tools for under-covered clusters).
- **Inference / prediction procedure**
  1. **Embed.** `SentenceTransformer.encode([spec.name+" "+spec.description for spec in real+synth])`.
  2. **Dedup.** Greedy pairwise drop above threshold 0.7.
  3. **Project.** `TSNE(metric="cosine").fit_transform(emb)` → 2-D.
  4. **Cluster + balance check.** Per-cluster real/synth ratio within band.
  5. **Output.** The deduped `repo`, indexed by `name` for downstream lookup.

### Alg-7 — `outcome_dist` (ZeroSearch Eq.1 annealing, generalized 3-way)

- **File / function** — `→ §5 / src/k2_agentic/stage3/outcome_dist.py::outcome_dist`.
- **Implemented in** — `src/k2_agentic/stage3/outcome_dist.py`.
- **Paper citation** — `kimi-k2.md §3.1.1, lines 272` ("controlled stochasticity … successes, partial failures, and edge cases"); `pipeline_reconstruction.md §3.2 "Primitive C" lines 254–269`; ancestor `[ZeroSearch §3.3–§3.4, Eq.1]` (paper.md lines 88–94).
- **Method hyperparameters** (all explicitly stated in the reconstruction doc §3.2 lines 257–269 and §7 row "outcome-class mixture & schedule params")
  - `b = 4` — exponential base. `[inf:ZeroSearch §3.4, Eq.1, ancestor paper.md line 94]` ("b is the exponential base, with a default value of 4"); `[pipeline_reconstruction.md §3.2 line 257, §7 row]`.
  - `m = 200` — total schedule length (dataset size in K2's SFT-data retargeting). `[inf:ZeroSearch §3.4, Eq.1, ancestor paper.md line 94]` ("i and m denote the current and total number of training steps"); `[pipeline_reconstruction.md §3.2 line 257]`. **Retargeting note**: ZeroSearch anneals over RL training *steps*; K2 is SFT *data generation*, so `i` runs over the dataset index (doc §3.2 line 259, §7 row "schedule index domain").
  - `p_succ_s = 0.7`, `p_succ_e = 0.4` — success-probability start/end. `[pipeline_reconstruction.md §3.2 lines 265–269, §7 row]` — reconstruction-doc defaults ("ZeroSearch defaults, retargeted"). The ancestor ZeroSearch gives binary `{useful, noisy}` with model-specific `p_s`/`p_e` (paper.md §F line 382: e.g. 0/0.75 for Qwen-7B); the doc's 0.7→0.4 is the 3-way generalization's success-probability, recorded as a reconstruction-doc default WITH the doc's own justification.
  - 3-way split of the non-success mass: `PARTIAL = 0.6 · (1 − p_succ)`, `EDGE = 0.4 · (1 − p_succ)`. `[pipeline_reconstruction.md §3.2 line 269]` — reconstruction-doc default.
- **Implementation-ready pseudocode** — the ZeroSearch Eq.1 formula and the outcome_dist formula copied VERBATIM from the reconstruction doc (§3.2 lines 257–269)
  ```python
  # ZeroSearch Eq.1 (ancestor paper.md §3.4 line 91), verbatim:
  #     p_i = p_s + ( b^(i/m) - 1 ) / ( b - 1 ) * ( p_e - p_s ),    b=4, m=200
  #
  # K2's 3-way generalization (pipeline_reconstruction.md §3.2 lines 265–269), verbatim:
  #     p_succ   = p_succ_s + ( b**(i/m) - 1 ) / ( b - 1 ) * ( p_succ_e - p_succ_s )
  #     rem      = 1 - p_succ
  #     { SUCCESS: p_succ,  PARTIAL: 0.6*rem,  EDGE: 0.4*rem }

  SUCCESS, PARTIAL, EDGE = "success", "partial_failure", "edge_case"

  def outcome_dist(i: int, m: int = M, p_succ_s: float = P_SUCC_S,
                   p_succ_e: float = P_SUCC_E, b: float = B) -> dict[str, float]:
      # Inputs:  i — dataset index (0..m-1); m — total dataset size (200 default)
      # Outputs: dict mapping each outcome tag to its probability; sums to 1.0
      p_succ = p_succ_s + (b ** (i / m) - 1) / (b - 1) * (p_succ_e - p_succ_s)
      rem    = 1.0 - p_succ
      return {SUCCESS: p_succ, PARTIAL: 0.6 * rem, EDGE: 0.4 * rem}
  ```
  - **Boundary conditions.** `i ∈ [0, m-1]`; at `i=0`, `p_succ = p_succ_s = 0.7` (success-heavy early; lets the model first learn canonical tool flows, doc §3.2 line 272). At `i=m−1`, `p_succ → p_succ_e = 0.4` (failure/edge-heavy tail; injects recoverable perturbations for error-correction demonstrations, doc §3.2 line 272). `b**(i/m) − 1 ≥ 0` for `i ≥ 0`, so the schedule is monotone non-decreasing in failure mass. Numerical stability: when `b == 1` the formula is the linear interpolation `p_s + (i/m)·(p_e−p_s)` (guard against div-by-zero, though `b=4` by default). The returned dict's values sum to exactly `p_succ + 0.6·rem + 0.4·rem = p_succ + rem = 1.0`.
- **Inference / prediction procedure**
  1. **Index acquisition.** The rollout loop (Alg-12) passes `state.clock` (turn-within-trajectory) or the global dataset index `global_idx()` (reconstruction §3.4 line 357) as `i`. The doc uses `state.clock` in `WorldModelSimulator.execute` step 3 (§3.2 line 301) — both readings are consistent; the plan implements `i = state.clock` inside the simulator (per-trajectory schedule) and exposes `m = DATASET_SIZE` as the constructor parameter.
  2. **Sample.** `numpy.random.choice([SUCCESS, PARTIAL, EDGE], p=[...])` using the returned probability vector.
  3. **Inject directive.** The sampled `outcome` feeds Alg-11 step 4's `outcome_directive(o)` and the temperature schedule (`T=0.1` for SUCCESS, `T=0.7` otherwise, reconstruction §3.2 line 311).

### Alg-8 — `generate_agents` (ToolLLM I1/I2/I3 sampling + system-prompt synthesis)

- **File / function** — `→ §5 / src/k2_agentic/stage2/generate_agents.py::generate_agents`; helper `sample_tool_subset`.
- **Implemented in** — `src/k2_agentic/stage2/generate_agents.py`.
- **Paper citation** — `kimi-k2.md §3.1.1, lines 264` ("thousands of distinct agents by synthesizing various system prompts and equipping them with different combinations of tools"); `pipeline_reconstruction.md §2.1 lines 165–179`; ancestor `[ToolLLM §2.2, I1/I2/I3]` (paper.md lines 72–85).
- **Method hyperparameters**
  - `n_agents = 1000` — `[paper, kimi-k2.md §3.1.1, lines 264]` ("thousands"; the reconstruction doc's driver §5 line 412 uses `n_agents=1000` as the concrete default — a reconstruction-doc default tagged in §5).
  - Tool-subset sampling settings (verbatim from ToolLLM §2.2):
    - `I1` (single-tool): iterate one tool. `[inf:ToolLLM §2.2, paper.md line 84]`.
    - `I2` (intra-category multi-tool, 2–5 tools same category). `[inf:ToolLLM §2.2, paper.md lines 84–85]`.
    - `I3` (intra-collection / cross-category multi-tool). `[inf:ToolLLM §2.2, paper.md line 85]`.
- **Implementation-ready pseudocode** (reconstruction §2.1 lines 171–179)
  ```python
  # Inputs:  repo: list[ToolSpec], n_agents: int = N_AGENTS
  # Outputs: list[Agent]
  def generate_agents(repo, n_agents: int = N_AGENTS,
                      prompt_synthesizer: SystemPromptSynthesizer) -> list[Agent]:
      agents: list[Agent] = []
      for _ in range(n_agents):
          setting = random_choice([I1, I2, I3])
          subset  = sample_tool_subset(repo, setting=setting)   # ToolLLM §2.2 I1/I2/I3
          sysp    = prompt_synthesizer.synthesize(subset)        # persona + expertise + behavior [paper]
          agents.append(Agent(system_prompt=sysp, tools=[s.name for s in subset]))
      return agents
  ```
  - **`sample_tool_subset(repo, setting)`**:
    - `I1`: `random_choice(repo)` (one tool).
    - `I2`: pick a random category (from `ToolSpec.domain` if populated, else from a category-clustering of the repo), then `random_sample(category_tools, k=randint(2,5))`.
    - `I3`: pick a random collection (cross-category cluster), then sample up to 3 tools from each of 2–3 tools in that collection (ToolLLM §2.2 line 85).
  - **Boundary conditions.** `n_agents` is a target; if the tool-subset space is exhausted, allow duplicate subsets with distinct personas. Each `Agent.tools` is a list of `ToolSpec.name` strings (repo lookups downstream).
- **Inference / prediction procedure**
  1. **Per-agent loop.** `for _ in range(n_agents)`.
  2. **Setting draw.** Uniform over `{I1, I2, I3}`.
  3. **Subset sampling.** As above.
  4. **System-prompt synthesis.** `SystemPromptSynthesizer.synthesize(subset)` emits a persona + expertise + behavior-pattern prompt (the `[paper]` wording).
  5. **Output.** The `Agent` list, consumed by Alg-9.

### Alg-9 — `generate_tasks` (ToolACE self-guided complication + rubric building + hallucinated-tool filter)

- **File / function** — `→ §5 / src/k2_agentic/stage2/generate_tasks.py::generate_tasks`; helpers `H_M` (student-loss difficulty), `user_agent_complicate`, `user_agent_simplify`, `LLM_build_rubric`, `hallucinated_tools`.
- **Implemented in** — `src/k2_agentic/stage2/generate_tasks.py`.
- **Paper citation** — `kimi-k2.md §3.1.1, lines 266` ("tasks that range from simple to complex … paired with an explicit rubric that specifies success criteria, expected tool-use patterns, and evaluation checkpoints"); `pipeline_reconstruction.md §2.2 lines 181–214`; ancestors `[ToolACE §2.2.2–§2.2.3]` (Eq.1 + self-guided complication, paper.md lines 78–106), `[ToolLLM §2.2]` (3 seed instructions, hallucination filter, paper.md lines 79–87), `[ACEBench §3.2.3]` (EA/PA, paper.md lines 108–113), `[AgentInstruct §2]` (seed/refinement, paper.md lines 53–76).
- **Method hyperparameters**
  - `n_seed_instructions = 3` — `[inf:ToolLLM §2.2, paper.md lines 79]` ("three in-context seed examples").
  - `LOSS_LOWER`, `LOSS_UPPER` — the student-loss learnable band. `[UNRESOLVED — pipeline_reconstruction.md §2.2 lines 204–209: the doc names the band but does not give numeric thresholds; ToolACE §2.2.2 (paper.md lines 100–102) says the bounds come from "a small, prior data set that spans various levels of complexity" — i.e. they are calibrated per-student-model, not paper-stated constants]`. Recorded as constructor parameters populated by a calibration step (run the student on the prior set, take the loss at "already-mastered" as `LOSS_LOWER` and the loss that stays high after fine-tuning as `LOSS_UPPER`).
  - Rubric target count `[UNRESOLVED — pipeline_reconstruction.md §2.2 lines 191–196: the doc does not fix the per-task count of success_criteria / expected_tool_use / checkpoints]`. Left as LLM-decided (the rubric-builder prompt emits as many as the task warrants); floor of 1 success criterion and 1 expected call.
- **Implementation-ready pseudocode** (reconstruction §2.2 lines 198–214; ToolACE §2.2.2–§2.2.3 + Eq.1)
  ```python
  # ToolACE Eq.1 (ancestor paper.md §2.2.2 line 83), the student-loss difficulty proxy H_M:
  #     H_M(x, y) = - (1/n_y) * sum_{i=1..n_y} log p( t_i | x, t_1..t_{i-1} )
  # Inputs:  agent: Agent, n_tasks: int, student_model: StudentModel
  # Outputs: list[Task]
  def generate_tasks(agent: Agent, n_tasks: int, student_model: StudentModel,
                     task_generator: TaskGenerator) -> list[Task]:
      tasks: list[Task] = []
      seed_insts = task_generator.seed_instructions(agent.tools, n=N_SEED_INSTRUCTIONS)  # 3 seeds
      for inst in seed_insts:
          loss = H_M(student_model, inst)                       # ToolACE §2.2.2 Eq.1
          while loss < LOSS_LOWER:                              # too easy
              inst = task_generator.complicate(inst)            # add APIs / diverge from descriptions
              loss = H_M(student_model, inst)
          while loss > LOSS_UPPER:                              # too hard
              inst = task_generator.simplify(inst)
              loss = H_M(student_model, inst)
          rubric = task_generator.build_rubric(inst, agent.tools)   # success_criteria + tool_use + checkpoints
          if not hallucinated_tools(rubric, agent.tools):       # ToolLLM §2.2 hallucination filter
              tasks.append(Task(inst, rubric, level=loss))
      return tasks
  ```
  - **`H_M(student_model, inst)`**: prompt the student model with `inst`; collect the per-token log-probs of its (ground-truth or self-generated) response `y = [t_1..t_n_y]`; return `-mean(log p(t_i | x, t_1..t_{i-1}))`. Higher loss ⇒ harder for the student (ToolACE §2.2.2 paper.md lines 86–87). This is the data-synthesis analog of K2 §3.2.1's `pass@k` difficulty selection (reconstruction §2.2 line 187).
  - **`complicate` / `simplify`** (ToolACE §2.2.3 self-guided complication, paper.md lines 104–106): `complicate` rewrites the query to require additional APIs or diverge further from the API descriptions; `simplify` does the reverse. Both are single `TaskGenerator` LLM calls.
  - **`hallucinated_tools(rubric, agent.tools)`**: drop the task if any name in `rubric.expected_tool_use` is not in `agent.tools` (ToolLLM §2.2 line 87: "filter those with the hallucinated relevant APIs by assessing whether they exist in the sampled set").
  - **Boundary conditions.** If the loss never enters `[LOSS_LOWER, LOSS_UPPER]` within a max-iteration cap, drop the seed (avoid infinite loops). Empty `tasks` list for an agent is valid (the agent is skipped downstream).
- **Inference / prediction procedure**
  1. **Seed generation.** 3 seed instructions per agent (ToolLLM §2.2).
  2. **Loss band loop.** Complicate/simplify until `LOSS_LOWER ≤ loss ≤ LOSS_UPPER` (ToolACE §2.2.3).
  3. **Rubric construction.** LLM builds `success_criteria` (EA targets), `expected_tool_use` (PA ideal sequence), `checkpoints` (mid-trajectory gates) — `[paper]` triplet.
  4. **Hallucination filter.** Drop if expected tools ⊄ agent tools.
  5. **Output.** `list[Task]` tagged with `level = loss` (drives the simple→complex distribution).

### Alg-10 — `user_simulator` (Stage-3 user simulation)

- **File / function** — `→ §5 / src/k2_agentic/stage3/user_simulator.py::user_simulator`.
- **Implemented in** — `src/k2_agentic/stage3/user_simulator.py`.
- **Paper citation** — `kimi-k2.md §3.1.1, lines 270` ("LLM-generated user personas with distinct communication styles and preferences engage in multi-turn dialogues"); `pipeline_reconstruction.md §3.1 lines 222–228`; ancestor `[ACEBench §3.2.3 / Appendix D.4 Figure 29]` (gpt-4o user simulator with the "break down inquiries / one question per exchange / finish-conversation" rules).
- **Method hyperparameters**
  - `persona_axes = {communication_style, expertise_level, preference_set}` — `[paper, kimi-k2.md §3.1.1, lines 270]` ("distinct communication styles and preferences"). The doc does not enumerate axis values; recorded as the named floor.
- **Implementation-ready pseudocode** (reconstruction §3.1 lines 226–228)
  ```python
  # Inputs:  task: Task, persona: Persona, trajectory_so_far: list[Message] | None
  # Outputs: Message (user turn)
  def user_simulator(task, persona, trajectory_so_far=None,
                     user_model: UserSimulatorModel) -> Message:
      if trajectory_so_far is None:                # opening turn
          return user_model.generate(persona_prompt(persona), open_or_react(task))
      return user_model.react(persona_prompt(persona), trajectory_so_far)   # multi-turn [paper]
  ```
  - **`persona_prompt(persona)`**: renders the persona's `communication_style`, `expertise_level`, `preference_set` into the ACEBench-style user-simulator system prompt (ACEBench Appendix D.4 Figure 29: "Break down your inquiries and only raise one question per exchange", "Provide all the necessary information for the current step", "generate a 'finish conversation' message … to end the discussion").
  - **Boundary conditions.** The "finish conversation" token ends the rollout (Alg-12 detects it and breaks the turn loop). `open_or_react(task)` produces the first-turn user message grounded in `task.instruction` + `task.rubric`.
- **Inference / prediction procedure**
  1. **Persona sample.** `sample_persona()` draws a `Persona` from the persona pool.
  2. **Opening turn.** `user_model.generate(persona_prompt, task)` → first `UserMsg`.
  3. **Reactive turns.** After each assistant/tool turn, `user_model.react(persona_prompt, trajectory_so_far)` produces the next `UserMsg` (multi-turn).
  4. **Termination.** Emit "finish conversation" when the rubric's checkpoints are all satisfied (the ACEBench rule).

### Alg-11 — `WorldModelSimulator.execute` (the 6-step composite: precondition → cache → outcome → outcome-conditioned response → state transition → cache+log)

- **File / function** — `→ §5 / src/k2_agentic/stage3/world_model.py::WorldModelSimulator` (class; methods `__init__`, `init_state`, `execute`).
- **Implemented in** — `src/k2_agentic/stage3/world_model.py`.
- **Paper citation** — `kimi-k2.md §3.1.1, lines 272` ("sophisticated tool simulator (functionally equivalent to a world model) executes tool calls … maintains and updates state … controlled stochasticity … successes, partial failures, and edge cases"); `pipeline_reconstruction.md §3.2 lines 230–321` (the composite reconstruction). Ancestors: `[ACEBench §3.1.1 / §B.1]` (state model + sandbox, Primitive A), `[StableToolBench §3.1 / Table 13]` (API simulator, Primitive B), `[ZeroSearch §3.3–§3.4 Eq.1]` (controlled stochasticity, Primitive C).
- **Method hyperparameters**
  - `cache_few_shot_k = 5` — `[inf:StableToolBench §3.1, ancestor paper.md line 86]` ("We keep the maximum number of examples at five").
  - `temperature_success = 0.1`, `temperature_failure = 0.7` — `[inf:reason, pipeline_reconstruction.md §3.2 line 311]` ("more temp for failure/edge"). Reconstruction-doc default.
  - `m = DATASET_SIZE` — see Alg-7 (`m=200` ZeroSearch default, retargeted to dataset size).
  - `outcome_dist` params (`p_succ_s`, `p_succ_e`, `b`) — see Alg-7.
- **Implementation-ready pseudocode** (reconstruction §3.2 lines 281–318, verbatim 6-step composite)
  ```python
  class WorldModelSimulator:
      def __init__(self, repo: dict[str, ToolSpec], cache: dict | None = None,
                   response_emitter: OutcomeResponseEmitter, m: int = DATASET_SIZE):
          self.repo  = repo                              # name → ToolSpec
          self.cache = cache or {}                        # StableToolBench §3.1 cache→simulator chain
          self.state: State | None = None
          self.log: list[dict] = []                       # ACEBench §B.1 execution-monitoring log
          self.response_emitter = response_emitter
          self.m = m

      def init_state(self, task: Task) -> State:
          self.state = State(vars=task.init_vars, instances=task.init_instances, clock=0)
          return self.state

      def execute(self, call: ToolCall, dataset_index: int | None = None) -> tuple[Obs, State]:
          spec = self.repo[call.tool]
          # (1) PRECONDITION — ACEBench §B.1 standardized interface + preconditions
          if not all(eval_predicate(p, self.state, call.args) for p in spec.preconditions):
              return Obs(error="precondition_failed"), self.state        # no transition
          # (2) CACHE lookup — StableToolBench §3.1 (state-signature in key, since stateful)
          key = (call.tool, hash_args(call.args), signature(self.state))
          if key in self.cache:
              return self.cache[key], self.state
          # (3) CONTROLLED OUTCOME — ZeroSearch Eq.1, 3-way (Alg-7)
          i = dataset_index if dataset_index is not None else self.state.clock
          outcome = sample_from(outcome_dist(i, self.m))
          # (4) OUTCOME-CONDITIONED RESPONSE — StableToolBench Table 13 + state + outcome
          obs = self.response_emitter.generate(
                    system   = API_SERVER_PROMPT,            # "you are an API server…"
                    context  = [spec.description, spec.interface,
                                few_shot(self.cache, call.tool, k=CACHE_FEW_SHOT_K),
                                summarize(self.state),
                                outcome_directive(outcome)],
                    user     = serialize(call.args),
                    schema   = {"error": "", "response": "..."},
                    T        = TEMPERATURE_SUCCESS if outcome == "success" else TEMPERATURE_FAILURE)
          # (5) STATE TRANSITION — ACEBench §B.1 dynamic attribute management
          self.state = apply_effect(spec.effect, self.state, call.args, obs, outcome)
          # (6) CACHE write-back + LOG
          self.cache[key] = obs
          self.log.append({"call": call, "obs": obs, "outcome": outcome, "state": self.state.copy(deep=True)})
          self.state.clock += 1
          return obs, self.state
  ```
  - **`apply_effect(effect, state, args, obs, outcome)`**: for each `StateMutation` in `spec.effect`, evaluate `condition` (if present) against `(state, args, obs, outcome)`; if it holds, execute the mutation (`set`/`increment`/`append`/`delete`) by evaluating `value_expr` in a sandboxed namespace over `(state, args, obs, outcome)`. This is the declarative transition `δ` (reconstruction §3.2 line 321). On `outcome != "success"`, a `failure_mode` whose `trigger_predicate` matches overrides the response (the per-tool failure spec seeds the stochasticity, Alg-1).
  - **`outcome_directive(outcome)`**: "respond as if {outcome}" — for `partial_failure`, instruct the LLM to emit a recoverable error (e.g. "insufficient funds"); for `edge_case`, an unusual-but-plausible response; for `success`, the canonical response.
  - **Boundary conditions.** Precondition failure ⇒ `Obs(error="precondition_failed")`, **no state transition**, **no cache write** (the call is retried with corrected args or routed around). Cache hit ⇒ returns the cached `Obs` but still increments `clock` (the call still consumed a turn). State signature includes a hash of `vars` + `instances` + `clock` so that identical args at different states are distinct cache keys (the stateful generalization the doc highlights in §3.2 line 297). Numerical instability: `hash_args` is stable across runs (deterministic JSON canonicalisation).
- **Inference / prediction procedure** — the simulator is itself an inference procedure invoked once per tool call inside the rollout (Alg-12). The 6 steps above ARE the procedure; cited per step: (1) ACEBench §B.1, (2) StableToolBench §3.1, (3) ZeroSearch Eq.1, (4) StableToolBench Table 13 + `[inf:reason]` state+outcome conditioning, (5) ACEBench §B.1, (6) ACEBench §B.1 log + StableToolBench §3.1 cache write-back.

### Alg-12 — `execute_real` (hybrid real-sandbox routing) and `generate_trajectory` (the rollout loop)

- **File / function** — `→ §5 / src/k2_agentic/stage3/real_sandbox.py::execute_real` and `→ §5 / src/k2_agentic/stage3/rollout.py::generate_trajectory`.
- **Implemented in** — `src/k2_agentic/stage3/real_sandbox.py`; `src/k2_agentic/stage3/rollout.py`.
- **Paper citation** — `kimi-k2.md §3.1.1, lines 276` ("real execution sandboxes for … coding and software engineering … ground-truth feedback through objective metrics such as test suite pass rates"); `kimi-k2.md §3.2.1` (K8s sandbox, >10000 concurrent); `pipeline_reconstruction.md §3.3 lines 328–343` (execute_real) and `§3.4 lines 345–365` (rollout). Ancestors: `[ToolLLM §2.3]` (turn structure, paper.md lines 89–97), `[ACEBench §3.1.1]` (multi-agent user/assistant/tool).
- **Method hyperparameters**
  - `SANDBOX_DOMAINS = {CODING, SWE}` — `[paper, kimi-k2.md §3.1.1, lines 276]` ("particularly in coding and software engineering tasks"). Verbatim routing predicate (§7 row "env routing threshold": "domain ∈ {coding, SWE} → sandbox").
  - `max_concurrent_sandboxes > 10000` — `[paper, kimi-k2.md §3.2.1]`.
  - `max_turns = T` — `[UNRESOLVED — pipeline_reconstruction.md §3.4 line 349: the rollout takes `max_turns` but the doc gives no numeric value; ToolLLM uses "target turn length" without a fixed number (ToolLLM §2.2.1 paper.md line 74); ACEBench reports 1–8 turns in its data (ACEBench §3.1.3 paper.md line 93) but does not fix a synthesis cap]`. `T` left as a required constructor parameter with no invented default.
  - `K` (proposal draws per task) — `[UNRESOLVED — pipeline_reconstruction.md §5 line 412 / §"Complexity profile" line 440: "n_agents × n_tasks × K rollouts"; the doc gives no numeric K]`. Required parameter, no default.
- **Implementation-ready pseudocode**
  - `execute_real` (reconstruction §3.3 lines 336–340)
    ```python
    # Inputs:  call: ToolCall (carrying code), task: Task
    # Outputs: Obs with pass_rate as ground-truth reward
    def execute_real(call: ToolCall, task: Task, sandbox: K8sSandbox) -> Obs:
        if task.domain not in SANDBOX_DOMAINS:
            raise RoutingError("execute_real called for non-sandbox domain")
        result = sandbox.run(code=call.code, tests=task.tests)   # >10k concurrent [paper §3.2.1]
        return Obs(error="" if result.passed else "test_failure",
                   response=result.stdout,
                   pass_rate=result.pass_rate)                    # ground-truth reward [paper]
    ```
  - `generate_trajectory` (reconstruction §3.4 lines 349–362)
    ```python
    # Inputs:  agent: Agent, task: Task, env: Environment (WorldModelSimulator | RealSandbox),
    #          max_turns: int, user_model: UserSimulatorModel, teacher: TeacherModel
    # Outputs: Trajectory
    def generate_trajectory(agent, task, env, max_turns: int,
                            user_model: UserSimulatorModel, teacher: TeacherModel) -> Trajectory:
        state = env.init_state(task)
        traj: list[Message] = [SysMsg(agent.system_prompt)]
        traj.append(UserMsg(user_simulator(task, persona=sample_persona(),
                                           trajectory_so_far=None, user_model=user_model)))
        for t in range(max_turns):
            out = teacher.generate(traj, tools=[env.repo[name].to_openai_schema() for name in agent.tools])
            traj.append(out)
            for call in (out.tool_calls or []):
                if isinstance(env, RealSandbox):
                    obs, state = execute_real(call, task, env.sandbox)
                else:
                    obs, state = env.execute(call, dataset_index=global_idx())
                traj.append(ToolMsg(obs))
            if out.is_final_answer():
                break
            traj.append(UserMsg(user_simulator(task, persona=sample_persona(),
                                               trajectory_so_far=traj, user_model=user_model)))  # multi-turn
        return Trajectory(messages=traj, final_state=state, task=task)
    ```
  - **Note on search vs. sampling** (reconstruction §3.4 lines 364–365): ToolLLM's DFSDT (depth-first backtracking, ancestor ToolLLM §2.3 + §A.4 paper.md lines 89–97, 290–302) is the ancestor of trajectory annotation, but K2 has strong teacher models (K1.5 + in-house experts, `kimi-k2.md §3.1`), so it does **not search — it rolls out and filters** (rejection sampling, Alg-13). DFSDT's branching/depth/node caps are therefore **not used** (§7 row "DFSDT-style caps": "not used — rollout+filter instead"). The pseudocode reflects this: no backtracking, no child-node sorting.
  - **Boundary conditions.** `max_turns` exhaustion ⇒ trajectory kept as-is (judged in Alg-13; likely rejected for incompleteness). Empty `tool_calls` from the teacher ⇒ no env step that turn; the loop continues to the next user turn. `RealSandbox` raises if `task.domain ∉ SANDBOX_DOMAINS` — the driver (Alg-14) is responsible for routing.
- **Inference / prediction procedure**
  1. **State init.** `env.init_state(task)`.
  2. **System + opening user.** Persona-grounded.
  3. **Turn loop.** Teacher generate → tool calls → env execute → tool messages → next user turn. Up to `max_turns`.
  4. **Termination.** Final-answer token or `max_turns`.
  5. **Output.** `Trajectory` (messages + final_state + task).

### Alg-13 — `rejection_sample` (ToolACE DLV rule layer + decomposed model sub-queries with ToolEval ≥4/8 vote + ACEBench EA/PA)

- **File / function** — `→ §5 / src/k2_agentic/stage4/rejection_sample.py::rejection_sample`; helpers `rule_layer`, `process_accuracy`.
- **Implemented in** — `src/k2_agentic/stage4/rejection_sample.py`; `src/k2_agentic/stage4/rule_layer.py` (the `rule_layer` helper lives here and is shared by Alg-5).
- **Paper citation** — `kimi-k2.md §3.1.1, lines 274, 278` ("LLM-based judge evaluates each trajectory against the task rubrics … effectively implements large-scale rejection sampling"); `pipeline_reconstruction.md §4 lines 369–401`; ancestors `[ToolACE §2.3 DLV]` (rule + decomposed-model layers, paper.md lines 108–124 + Appendix B Table 4), `[ToolLLM §3.1/A.5 ToolEval]` (≥4/8 majority vote, paper.md lines 304–360), `[ACEBench §3.2.3]` (EA/PA, paper.md lines 108–113).
- **Method hyperparameters**
  - `n_votes = 8` — `[inf:ToolLLM §3.1/A.5, paper.md lines 344, 360]` ("generate multiple (≥ 4) predictions and perform a majority vote"; the reconstruction doc rounds to 8 with threshold 4, §4 line 387 + §7 row "judge vote threshold & criteria"). Recorded as the doc's stated value.
  - `threshold = 4` — `[inf:ToolLLM §3.1/A.5]`; `[pipeline_reconstruction.md §4 line 387]` ("≥4-of-8 majority").
  - `tau_process_accuracy` — `[UNRESOLVED — pipeline_reconstruction.md §4 line 399 / §7 row "judge vote threshold & criteria": the doc names PA ≥ τ but does not fix τ; ACEBench §3.2.3 reports PA as a raw n/m ratio without a pass/fail cut (ACEBench paper.md line 113)]`. Required parameter, no default.
  - ToolEval win-rate criteria (6, verbatim from ToolLLM §A.5 paper.md lines 348–358): `information_richness`, `factuality`, `reasoning`, `milestone`, `exploration`, `cost`. These are the per-vote criteria the judge scores; the ≥4/8 majority is per ToolACE-DLV sub-query.
- **Implementation-ready pseudocode** (reconstruction §4 lines 387–401, verbatim judge structure)
  ```python
  # Inputs:  traj: Trajectory, judge: Judge, n_votes: int = N_VOTES, threshold: int = THRESHOLD
  # Outputs: bool  (accept into SFT corpus)
  def rejection_sample(traj: Trajectory, judge: Judge,
                       n_votes: int = N_VOTES, threshold: int = THRESHOLD) -> bool:
      # --- RULE LAYER (ToolACE DLV, no execution) ---
      if not rule_layer(traj):                                    # Alg-13 helper
          return False
      # --- MODEL LAYER: decomposed sub-queries (ToolACE DLV), each a ≥4/8 vote (ToolEval) ---
      sub_queries = ["hallucination_detection",                  # ToolACE sub-query 1
                     "consistency_validation",                   # ToolACE sub-query 2 (completes task? meets constraints?)
                     "tool_response_check"]                      # ToolACE sub-query 3 (results match API def?)
      votes = {q: [judge.sub_query(traj, q) for _ in range(n_votes)] for q in sub_queries}
      pass_judge = all(sum(v == PASS for v in votes[q]) >= threshold for q in votes)   # ≥4/8 each
      # --- STATE / PROCESS (ACEBench EA + PA) ---
      pass_state   = all(target_matches(traj.final_state, t)
                         for t in traj.task.rubric.success_criteria)               # EA exact-match
      pass_process = process_accuracy(traj, traj.task.rubric.expected_tool_use) >= tau_process_accuracy  # n/m
      return pass_judge and pass_state and pass_process
  ```
  - **`rule_layer(traj)`** (ToolACE DLV rule layer, ancestor paper.md §2.3 + Appendix B Table 4 lines 290–296): four aspects, no execution:
    1. **API definition clarity** — each tool called has a valid JSON-schema-compliant `ToolSpec`.
    2. **Function calling executability** — `call.tool ∈ agent.tools`; all `required` params present; param `format`/`pattern` match (regex check against `ParamSpec.pattern`).
    3. **Dialog correctness** — messages contain all necessary fields; no over-long assistant responses; no invalid characters; no mixed-language; responses complete.
    4. **Data sample consistency** — API names in call and tool-response agree; no format conflicts with the system prompt; dialogue role order is correct; tool response follows the function call.
  - **`process_accuracy(traj, expected_tool_use)`** (ACEBench §3.2.3 PA, ancestor paper.md line 113): `n/m` where `m = len(expected_tool_use)` (the ideal process) and `n =` number of ideal calls matched (in order) by the trajectory's actual tool calls.
  - **`target_matches(state, target)`** (ACEBench §3.2.3 EA, ancestor paper.md lines 110–111): exact match of the instance attribute's value in `state` against `target.expected_value`; EA = 1 iff all targets match.
  - **Boundary conditions.** Rule-layer failure ⇒ immediate reject (skip the expensive model layer). `expected_tool_use` empty ⇒ `process_accuracy` undefined; treat as `pass_process = True` (the task had no process constraint). The judge's per-vote result is a categorical `{PASS, FAIL}`; ties (exactly 4/8) count as PASS per the ≥4 rule.
- **Inference / prediction procedure** — the judge runs once per `(trajectory, sub_query)` pair, `n_votes` times; the majority per sub-query; all-three-sub-queries AND EA AND PA must pass. This IS the procedure (Alg-13 is the inference-time acceptance test). Cite per stage: rule layer → ToolACE §2.3 + Appendix B; model layer → ToolACE §2.3 (decomposed) + ToolEval §A.5 (≥4/8); state/process → ACEBench §3.2.3.

### Alg-14 — `kimi_k2_agentic_synthesis` (the unified end-to-end driver §5)

- **File / function** — `→ §5 / src/k2_agentic/pipeline.py::kimi_k2_agentic_synthesis`.
- **Implemented in** — `src/k2_agentic/pipeline.py`.
- **Paper citation** — `kimi-k2.md §3.1.1, lines 240–278` (the whole pipeline); `pipeline_reconstruction.md §5 lines 407–435`.
- **Method hyperparameters**
  - `targets = 20000` (synth tools), `n_agents = 1000`, `n_traj_per_task = K`, `max_turns = T`, `DATASET_SIZE = m` (ZeroSearch schedule length) — all sourced as above (Alg-5, Alg-8, Alg-12, Alg-7). Defaults recorded in reconstruction §5 line 412; `K`, `T`, `m` carry the `[UNRESOLVED]` tags noted in their owning algorithms.
  - `GITHUB_MCP_REPOS`, `API_RELATED_PRETRAIN_DOCS` — required external inputs (`[paper]`/`[ToolACE §2.1]`).
- **Implementation-ready pseudocode** (reconstruction §5 lines 412–434, verbatim shape)
  ```python
  # Inputs:  targets=20000, n_agents=1000, n_traj_per_task=K, max_turns=T, m=DATASET_SIZE
  #          + all the protocol instances (synthesizer, teacher, judge, user_model, ...)
  # Outputs: list[Trajectory]  → SFT corpus
  def kimi_k2_agentic_synthesis(targets=TARGETS_SYNTH, n_agents=N_AGENTS,
                                n_traj_per_task=K, max_turns=T, m=DATASET_SIZE,
                                deps: PipelineDeps) -> list[Trajectory]:
      # ---- STAGE 1: tool spec generation  [paper] ----
      real  = ingest_real_mcp(deps.github_mcp_repos)                              # Alg-3   → 3000+ MCP tools
      tree  = build_context_tree(deps.api_related_pretrain_docs, deps.extractor)  # Alg-4   ToolACE Speciation
      synth = synthesize_tools(tree, example_buffer=[], targets=targets,
                               synthesizer=deps.tool_spec_synthesizer)            # Alg-5   → 20000+ synth tools
      repo  = assemble_repository(real, synth)                                    # Alg-6   + coverage filter

      # ---- STAGE 2: agent & task generation  [paper] ----
      agents = generate_agents(repo, n_agents, deps.prompt_synthesizer)           # Alg-8
      tasks_by_agent = [(a, generate_tasks(a, n=deps.n_tasks_per_agent,
                                           student_model=deps.student_model,
                                           task_generator=deps.task_generator))   # Alg-9
                        for a in agents]

      # ---- STAGE 3 + 4: trajectory generation & rejection sampling  [paper] ----
      sft_corpus: list[Trajectory] = []
      for agent, task_list in tasks_by_agent:
          for task in task_list:
              # route environment by fidelity-sensitivity  [paper, hybrid]
              env = (RealSandbox(task, deps.k8s_sandbox)
                     if task.domain in SANDBOX_DOMAINS
                     else WorldModelSimulator(repo_indexed(repo), m=m,
                                              response_emitter=deps.response_emitter))     # Alg-11
              for _ in range(n_traj_per_task):                                     # proposal draws ~ Q
                  traj = generate_trajectory(agent, task, env, max_turns,
                                             user_model=deps.user_model,
                                             teacher=deps.teacher_model)           # Alg-12
                  if rejection_sample(traj, deps.judge):                           # Alg-13 acceptance test A
                      sft_corpus.append(traj)                                      # accepted ~ Q(·|A=1)
      return sft_corpus                                                            # → SFT [paper §3.1.1 close]
  ```
  - **Complexity profile** (reconstruction §5 lines 437–440): Stage 1 is LLM-generation-bound (~23k tool specs); Stage 3 is the cost center (`n_agents × n_tasks × K` rollouts, each `O(T)` simulator steps); the acceptance rate `P_Q(A=1)` is the rejection-sampling tax (no number given — §7 row "acceptance rate / corpus size").
  - **Boundary conditions.** `repo_indexed(repo)` builds the `name → ToolSpec` map used by the simulator and the rule layer. Empty `task_list` for an agent ⇒ that agent contributes nothing. `RealSandbox` only constructed for `SANDBOX_DOMAINS`; all other domains use the simulator.
- **Inference / prediction procedure** — the driver IS the end-to-end procedure: Stage 1 ( Alg-3 → Alg-4 → Alg-5 → Alg-6 ) → Stage 2 ( Alg-8 → Alg-9 ) → Stage 3+4 ( Alg-12 rollout × K → Alg-13 accept ). Output: the accepted-trajectory SFT corpus. Each stage cites its component algorithms above; no separate post-processing beyond the reject/accept decision.

---

## §5 — Implementation order

> Files grouped into 4 phases. Within each phase, files are ordered by dependency. Every `§2 / Alg-X` named in a file's `Plan references` appears in that algorithm's `Implemented in` list (symmetry).

#### Phase 1 — Schemas and abstract interfaces (no upstream deps)

`src/k2_agentic/schemas/tool_spec.py`
- **Purpose** — define the canonical `ToolSpec` schema with operational-semantics fields (`preconditions` / `effect` / `failure_modes`) plus `ParamSpec`, `Interface`, `StateMutation`, `FailureMode`. Provides `to_openai_schema()` projecting to the OpenAI function-call tool shape.
- **Public interface** — `ToolSpec`, `ParamSpec`, `Interface`, `StateMutation`, `FailureMode`; method `ToolSpec.to_openai_schema() -> dict`.
- **Depends on** — none (only `pydantic`).
- **Consumed by** — `schemas/state.py` (forward ref only), `stage1/ingest_real_mcp.py`, `stage1/synthesize_tools.py`, `stage1/assemble_repository.py`, `stage2/generate_agents.py`, `stage3/world_model.py`, `stage4/rejection_sample.py`, `pipeline.py`.
 - **Plan references** — §1 / pydantic | §2 / Alg-1 (implements).

`src/k2_agentic/schemas/state.py`
- **Purpose** — define the ACEBench-generalized `State` (vars / instances / clock) with `copy(deep=True)` for log snapshots.
- **Public interface** — `State(vars: dict, instances: dict, clock: int = 0)`, `State.copy()`.
- **Depends on** — `schemas/tool_spec.py` (forward references only, no runtime import cycle).
- **Consumed by** — `schemas/observation.py`, `schemas/trajectory.py`, `stage3/world_model.py`, `stage4/rejection_sample.py`.
 - **Plan references** — §1 / pydantic | §2 / Alg-2 (implements).

`src/k2_agentic/schemas/observation.py`
- **Purpose** — define `Obs` carrying `error`, `response`, `outcome` (sim) and `pass_rate` (real sandbox), per the StableToolBench JSON contract plus K2's outcome tag.
- **Public interface** — `Obs(error: str = "", response: str = "", outcome: str | None = None, pass_rate: float | None = None)`.
- **Depends on** — `schemas/state.py`.
- **Consumed by** — `stage3/world_model.py`, `stage3/real_sandbox.py`, `stage3/rollout.py`, `stage4/rejection_sample.py`.
 - **Plan references** — §1 / pydantic | §2 / Alg-2 (implements).

`src/k2_agentic/schemas/rubric.py`
- **Purpose** — define `Rubric`, `TargetState`, `ExpectedCall`, `Checkpoint` — the `[paper]` rubric triplet (success criteria / expected tool use / checkpoints) crossed with ACEBench EA/PA targets.
- **Public interface** — `Rubric(success_criteria: list[TargetState], expected_tool_use: list[ExpectedCall], checkpoints: list[Checkpoint] = [], difficulty: str)`.
- **Depends on** — none (only `pydantic`).
- **Consumed by** — `schemas/trajectory.py`, `stage2/generate_tasks.py`, `stage4/rejection_sample.py`.
 - **Plan references** — §1 / pydantic | §2 / Alg-2 (implements).

`src/k2_agentic/schemas/agent.py`
- **Purpose** — define `Agent(system_prompt, tools)` and `Persona(communication_style, expertise_level, preference_set)`.
- **Public interface** — `Agent`, `Persona`.
- **Depends on** — none.
- **Consumed by** — `stage2/generate_agents.py`, `stage2/generate_tasks.py`, `stage3/rollout.py`, `pipeline.py`.
 - **Plan references** — §1 / pydantic | §2 / Alg-2 (implements).

`src/k2_agentic/schemas/trajectory.py`
- **Purpose** — define `Trajectory(messages, final_state, task)` and `Task(instruction, rubric, level, init_vars, init_instances, domain, tests)`.
- **Public interface** — `Trajectory`, `Task`, `ToolCall`, `Message` (role/content/tool_calls).
- **Depends on** — `schemas/state.py`, `schemas/rubric.py`.
- **Consumed by** — `stage2/generate_tasks.py`, `stage3/rollout.py`, `stage4/rejection_sample.py`, `pipeline.py`.
 - **Plan references** — §1 / pydantic | §2 / Alg-2 (implements).

`src/k2_agentic/llm_client.py`
- **Purpose** — define the abstract LLM-callable protocols that bound the external-LLM boundary: `LLMClient` (base chat-completion I/O), `TeacherModel` (rollout generator with tool-calls), `Judge` (per-sub-query voter), `UserSimulatorModel`, `ToolSpecSynthesizer` (synthesize + mutate + complete), `SystemPromptSynthesizer`, `TaskGenerator` (seed + complicate + simplify + build_rubric), `OutcomeResponseEmitter` (Alg-11 step 4), `ContextTreeExtractor` (Alg-4), `StudentModel` (Alg-9, for `H_M`). Each is a `typing.Protocol` with explicit input-message + tool-list → output-with-tool-calls (or structured-output) contract. A concrete `OpenAICompatibleClient` adapts an HTTP endpoint; tests can inject a `FakeLLMClient` with deterministic scripted responses.
- **Public interface** — the protocols above; `OpenAICompatibleLLMClient(base_url, api_key, model_id)`; `FakeLLMClient(script)`.
- **Depends on** — `schemas/*` (for structured-output types).
- **Consumed by** — every Stage-1/2/3/4 algorithm file and `pipeline.py`.
 - **Plan references** — §2 / — (infrastructure: no owning algorithm; consumer relationships tracked via Depends on / Consumed by).

`src/k2_agentic/schemas/predicates.py`
- **Purpose** — safe predicate-expression evaluator (`eval_predicate`, `eval_value_expr`) for `preconditions`, `StateMutation.condition`, `Checkpoint.predicate`, `FailureMode.trigger_predicate`. Sandboxed evaluation over a `(state, args, obs, outcome)` namespace; no arbitrary code execution.
- **Public interface** — `eval_predicate(expr: str, state, args) -> bool`; `eval_value_expr(expr: str, state, args, obs, outcome) -> Any`.
- **Depends on** — `schemas/state.py`, `schemas/observation.py` (types only).
- **Consumed by** — `stage3/world_model.py` (Alg-11 steps 1, 5), `stage4/rejection_sample.py` (checkpoint gate), `stage2/generate_tasks.py` (rubric checkpoint validation).
 - **Plan references** — §1 / pydantic | §2 / — (infrastructure: no owning algorithm; consumer relationships tracked via Depends on / Consumed by).
 - **Phase-3 clarification (discovered implementing Alg-11)** — `eval_predicate` exposes only `(state, args)` and is the right call for `ToolSpec.preconditions` (Alg-11 step 1) and `Checkpoint.predicate` (those are state+args-only by construction). `StateMutation.condition` is different: plan §2 line 500 explicitly says it is evaluated *"against (state, args, obs, outcome)"* so effect conditions can branch on the just-sampled outcome (e.g. `condition="outcome == 'success'"` gating the canonical balance decrement). Alg-11 `apply_effect` therefore evaluates `StateMutation.condition` via `eval_value_expr(..., obs=obs, outcome=outcome)` cast to `bool`, NOT via `eval_predicate`. Calling `eval_predicate` here would leave `outcome` as `None` and silently mis-fire every outcome-branching condition. Recorded in place so Phase 4 (`rejection_sample` checkpoint gate) keeps using `eval_predicate` for the state+args-only checkpoint predicates while Alg-11 uses the value-expr path for effect conditions.

#### Phase 2 — Stage 1 (tool spec generation)

`src/k2_agentic/stage1/ingest_real_mcp.py`
- **Purpose** — implement `ingest_real_mcp`: scrape MCP manifests, validate, normalise to `ToolSpec`, backfill operational semantics via `ToolSpecSynthesizer.complete` when missing.
- **Public interface** — `ingest_real_mcp(github_repos: Iterable[str], synthesizer: ToolSpecSynthesizer) -> list[ToolSpec]`; plus helpers `valid_schema`, `has_semantics`, `normalize_to_canonical`, `scrape_mcp_manifests` (URL → JSON iterator), and the constant `TARGETS_REAL = 3000`.
- **Depends on** — `schemas/tool_spec.py`, `llm_client.py` (`ToolSpecSynthesizer`); plus the `scrape_mcp_manifests` helper (URL → JSON iterator; **implemented with stdlib `urllib.request` (lazy import) — equivalent to the `requests`/`httpx` wrapper the plan sketched, kept out of §1 since no extra dep is needed**).
- **Consumed by** — `pipeline.py`.
 - **Plan references** — §2 / Alg-3 (implements).

`src/k2_agentic/stage1/context_tree.py`
- **Purpose** — implement `build_context_tree` (ToolACE Speciation) over pretraining-API-docs using the `ContextTreeExtractor` protocol; recursive expansion.
- **Public interface** — `ContextTree` (typed nested dict); `build_context_tree(api_related_docs, llm_agent: ContextTreeExtractor) -> ContextTree`; `sample_subtree(tree, *, rng: random.Random | None = None) -> Subtree`.
- **Depends on** — `schemas/tool_spec.py` (`ROOT_CATEGORIES`), `llm_client.py` (`ContextTreeExtractor`).
- **Consumed by** — `stage1/synthesize_tools.py`, `pipeline.py`.
 - **Plan references** — §2 / Alg-4 (implements).

`src/k2_agentic/stage1/synthesize_tools.py`
- **Purpose** — implement `synthesize_tools` (ToolACE Adaptation + Evolution): the buffer-based loop with the 4 diversity-indicator mutation operators and the rule-layer gate.
- **Public interface** — `synthesize_tools(tree, example_buffer: list[ToolSpec], targets: int, synthesizer: ToolSpecSynthesizer, rule_checker: Callable[[ToolSpec], bool], *, rng: random.Random | None = None) -> list[ToolSpec]`; `apply_diversity_indicators(spec, ops, synthesizer, *, rng=None) -> ToolSpec`; constants `ADD_FUNCTIONALITY_OR_PARAM`/`ADD_CONSTRAINT`/`MUTATE_PARAM_TYPE`/`UPDATE_RETURN`, `DIVERSITY_INDICATORS`, `TARGETS_SYNTH = 20000`.
- **Depends on** — `schemas/tool_spec.py`, `stage1/context_tree.py` (`sample_subtree`), `llm_client.py` (`ToolSpecSynthesizer`), `stage4/rule_layer.py` (`rule_layer` reused in single-shot form — see Phase 4 note; to avoid a circular import, `rule_checker` is passed in as a `Callable[[ToolSpec], bool]` parameter; the pipeline wires the real `stage4.rule_layer.rule_layer` at runtime; no top-level `stage4` import in this module).
- **Consumed by** — `pipeline.py`.
 - **Plan references** — §2 / Alg-5 (implements).

`src/k2_agentic/stage1/assemble_repository.py`
- **Purpose** — implement `assemble_repository` + `tsne_coverage_check` + `dedup_by_embedding` (SelfInstruct §2.2 analog).
- **Public interface** — `assemble_repository(real, synth, *, coverage_balance_ratio: float, ...) -> list[ToolSpec]` (the `coverage_balance_ratio` parameter is **required** — it is the `[UNRESOLVED — pipeline_reconstruction.md §1.3 line 157` value the doc does not fix; no invented default); `CoverageImbalanceError`; `CoverageReport`; `tsne_coverage_check(...)`; constants `DEDUP_SIMILARITY_THRESHOLD = 0.7`, `EMBEDDING_MODEL_NAME = "all-mpnet-base-v2"`, `DEFAULT_N_CLUSTERS = 30`.
- **Depends on** — `schemas/tool_spec.py`; `scikit-learn`, `sentence-transformers` (lazy import inside `_embed_specs` so the module is importable without it), `numpy` (§1).
- **Consumed by** — `pipeline.py`.
 - **Plan references** — §1 / scikit-learn, sentence-transformers, numpy | §2 / Alg-6 (implements).

#### Phase 3 — Stage 2 + Stage 3 (agents, tasks, environment, rollout)

`src/k2_agentic/stage2/generate_agents.py`
- **Purpose** — implement `generate_agents` with ToolLLM I1/I2/I3 subset sampling and `SystemPromptSynthesizer` persona synthesis.
- **Public interface** — `generate_agents(repo, n_agents: int, prompt_synthesizer: SystemPromptSynthesizer) -> list[Agent]`; `sample_tool_subset(repo, setting)`.
- **Depends on** — `schemas/tool_spec.py`, `schemas/agent.py`, `llm_client.py` (`SystemPromptSynthesizer`).
- **Consumed by** — `pipeline.py`.
 - **Plan references** — §2 / Alg-8 (implements).

`src/k2_agentic/stage2/generate_tasks.py`
- **Purpose** — implement `generate_tasks` (ToolACE self-guided complication + Eq.1 `H_M` loss band + rubric building + ToolLLM hallucination filter).
- **Public interface** — `generate_tasks(agent, n_tasks, student_model: StudentModel, task_generator: TaskGenerator) -> list[Task]`; `H_M(student_model, inst) -> float`; `hallucinated_tools(rubric, agent_tools) -> bool`.
- **Depends on** — `schemas/agent.py`, `schemas/rubric.py`, `schemas/trajectory.py` (`Task`), `llm_client.py` (`StudentModel`, `TaskGenerator`), `numpy`.
- **Consumed by** — `pipeline.py`.
 - **Plan references** — §1 / numpy | §2 / Alg-9 (implements).

`src/k2_agentic/stage3/outcome_dist.py`
- **Purpose** — implement `outcome_dist` (ZeroSearch Eq.1 annealing, 3-way). Self-contained pure function.
- **Public interface** — `outcome_dist(i, m=200, p_succ_s=0.7, p_succ_e=0.4, b=4) -> dict[str, float]`; constants `SUCCESS/PARTIAL/EDGE`.
- **Depends on** — `numpy` (only for `numpy.random.choice` sampling helper).
- **Consumed by** — `stage3/world_model.py`, `pipeline.py`.
 - **Plan references** — §1 / numpy | §2 / Alg-7 (implements).

`src/k2_agentic/stage3/user_simulator.py`
- **Purpose** — implement `user_simulator` (opening turn + reactive multi-turn) with ACEBench-style persona prompt.
- **Public interface** — `user_simulator(task, persona, trajectory_so_far, user_model: UserSimulatorModel) -> Message`; `sample_persona() -> Persona`.
- **Depends on** — `schemas/agent.py` (`Persona`), `schemas/trajectory.py` (`Message`), `llm_client.py` (`UserSimulatorModel`).
- **Consumed by** — `stage3/rollout.py`.
 - **Plan references** — §2 / Alg-10 (implements).

`src/k2_agentic/stage3/world_model.py`
- **Purpose** — implement `WorldModelSimulator` (the 6-step composite: precondition → cache → outcome → outcome-conditioned response → state transition → cache+log).
- **Public interface** — `WorldModelSimulator(repo: dict[str, ToolSpec], cache, response_emitter: OutcomeResponseEmitter, m: int)`; `.init_state(task) -> State`; `.execute(call, dataset_index) -> tuple[Obs, State]`; helpers `apply_effect`, `few_shot`, `summarize`, `outcome_directive`.
- **Depends on** — `schemas/tool_spec.py`, `schemas/state.py`, `schemas/observation.py`, `schemas/predicates.py`, `stage3/outcome_dist.py`, `llm_client.py` (`OutcomeResponseEmitter`), `numpy`.
- **Consumed by** — `stage3/rollout.py`, `pipeline.py`.
 - **Plan references** — §1 / numpy | §2 / Alg-11 (implements).

`src/k2_agentic/stage3/real_sandbox.py`
- **Purpose** — implement `execute_real` + `RealSandbox` wrapper (K8s submission for coding/SWE; `pass_rate` ground-truth reward).
- **Public interface** — `RealSandbox(task, k8s_client)`, `.run(code, tests) -> SandboxResult`; `execute_real(call, task, sandbox) -> Obs`.
- **Depends on** — `schemas/observation.py`, `schemas/trajectory.py` (`ToolCall`, `Task`); `kubernetes` (§1, lazy import so non-sandbox runs don't require the client).
- **Consumed by** — `stage3/rollout.py`, `pipeline.py`.
 - **Plan references** — §1 / kubernetes | §2 / Alg-12 (implements).

`src/k2_agentic/stage3/rollout.py`
- **Purpose** — implement `generate_trajectory` (the rollout loop: teacher generate → tool calls → env execute → user react → repeat; no DFSDT backtracking).
- **Public interface** — `generate_trajectory(agent, task, env, max_turns, user_model, teacher) -> Trajectory`.
- **Depends on** — `schemas/agent.py`, `schemas/trajectory.py`, `stage3/user_simulator.py`, `stage3/world_model.py`, `stage3/real_sandbox.py`, `llm_client.py` (`TeacherModel`).
- **Consumed by** — `pipeline.py`.
 - **Plan references** — §2 / Alg-12 (implements).

#### Phase 4 — Stage 4 (quality) + driver

`src/k2_agentic/stage4/rule_layer.py`
- **Purpose** — the ToolACE-DLV rule checker (4 aspects: API-def clarity, executability, dialog correctness, sample consistency). Shared by `synthesize_tools` (Alg-5 single-shot) and `rejection_sample` (Alg-13 trajectory-level).
- **Public interface** — `rule_layer(traj_or_spec) -> bool`; aspect-specific checks `check_api_def_clarity`, `check_executability`, `check_dialog_correctness`, `check_sample_consistency`.
- **Depends on** — `schemas/tool_spec.py`, `schemas/trajectory.py`; standard-library `re` for pattern checks.
- **Consumed by** — `stage1/synthesize_tools.py`, `stage4/rejection_sample.py`.
 - **Plan references** — §2 / Alg-13 (implements).

`src/k2_agentic/stage4/rejection_sample.py`
- **Purpose** — implement `rejection_sample` (rule layer + decomposed model sub-queries with ToolEval ≥4/8 vote + ACEBench EA/PA).
- **Public interface** — `rejection_sample(traj, judge: Judge, n_votes=8, threshold=4, tau_process_accuracy) -> bool`; `process_accuracy(traj, expected) -> float`; `target_matches(state, target) -> bool`.
- **Depends on** — `schemas/trajectory.py`, `schemas/rubric.py`, `stage4/rule_layer.py`, `llm_client.py` (`Judge`), `numpy`.
- **Consumed by** — `pipeline.py`.
 - **Plan references** — §1 / numpy | §2 / Alg-13 (implements).

`src/k2_agentic/pipeline.py`
- **Purpose** — implement `kimi_k2_agentic_synthesis` (the unified end-to-end driver §5): Stage 1 → Stage 2 → Stage 3+4 with hybrid env routing.
- **Public interface** — `PipelineDeps` (dataclass bundling every protocol instance + external input); `kimi_k2_agentic_synthesis(targets, n_agents, n_traj_per_task, max_turns, m, deps) -> list[Trajectory]`.
- **Depends on** — every Stage-1/2/3/4 file; `schemas/*`.
- **Consumed by** — the top-level CLI / test harness (out of scope for the plan).
 - **Plan references** — §2 / Alg-14 (implements).

---

### Self-verification (run before ending)

- [x] **Top-level skeleton**: §1 (Packages) → §2 (Algorithms) → §5 (Implementation order). No §3/§4 (template allows 3–4 phases; the template's §3/§4 sections are not required for a method-only plan with no experiments).
- [x] **Every §2 algorithm entry has**: File/function (→ §5) ✓ · Implemented in (back-link) ✓ · Paper citation (main + ancestor) ✓ · Method hyperparameters (each `<symbol> = <value> — <paper § + lines>` or `[UNRESOLVED — ...]`) ✓ · Implementation-ready pseudocode (math inline, ZeroSearch Eq.1 + outcome_dist formula copied verbatim from reconstruction §3.2 lines 257–269) ✓ · Inference/prediction procedure ✓.
- [x] **Every `§2 / Alg-X` pointer in §5 resolves**, and the §2 `Implemented in` list names that §5 file back (symmetry):
  - Alg-1 → `schemas/tool_spec.py` ↔ Plan references §2/Alg-1 ✓
  - Alg-2 → `schemas/state.py`, `observation.py`, `rubric.py`, `agent.py`, `trajectory.py` ↔ each names Alg-2 ✓
  - Alg-3 → `stage1/ingest_real_mcp.py` ↔ names Alg-3 ✓
  - Alg-4 → `stage1/context_tree.py` ↔ names Alg-4 ✓
  - Alg-5 → `stage1/synthesize_tools.py` ↔ names Alg-5 ✓
  - Alg-6 → `stage1/assemble_repository.py` ↔ names Alg-6 ✓
  - Alg-7 → `stage3/outcome_dist.py` ↔ names Alg-7 ✓
  - Alg-8 → `stage2/generate_agents.py` ↔ names Alg-8 ✓
  - Alg-9 → `stage2/generate_tasks.py` ↔ names Alg-9 ✓
  - Alg-10 → `stage3/user_simulator.py` ↔ names Alg-10 ✓
  - Alg-11 → `stage3/world_model.py` ↔ names Alg-11 ✓
  - Alg-12 → `stage3/real_sandbox.py` + `stage3/rollout.py` ↔ both name Alg-12 ✓
  - Alg-13 → `stage4/rejection_sample.py` + `stage4/rule_layer.py` ↔ both name Alg-13 ✓
  - Alg-14 → `pipeline.py` ↔ names Alg-14 ✓
- [x] **Every named value carries a paper/ancestor/reconstruction-doc citation** (no invented numeric defaults; `[UNRESOLVED — ...]` with a search target for every genuinely open constant: `tau_process_accuracy`, `LOSS_LOWER/UPPER`, `max_turns T`, `K`, `m` retargeting note, `coverage_balance_ratio`, per-operator mutation probabilities, `n_tasks_per_agent`).
- [x] **§5 DAG holds** (Depends-on earlier files within each phase, no cycles): Phase 1 (schemas + protocols + predicates, no intra-phase cycle) → Phase 2 (stage1 files depend on schemas + llm_client; `synthesize_tools` imports `stage4/rule_layer` which is Phase 4 — broken by extracting `rule_layer.py` into Phase 4 with the interface declared in Phase 1's `llm_client.py`/`schemas`, so the import is forward-but-resolvable; confirmed no runtime cycle because `rule_layer.py` depends only on schemas + stdlib `re`) → Phase 3 (stage2/stage3 depend on schemas + llm_client + outcome_dist) → Phase 4 (rule_layer, rejection_sample, pipeline). The single forward reference (`synthesize_tools` → `rule_layer`) is called out explicitly in both files' descriptions and resolved by `rule_layer.py`'s minimal dependency surface.
- [x] **Reconstruction-doc defaults recorded WITH the doc's own citation and justification** (§7 rows: outcome-class mixture, schedule constants, env-routing predicate, DFSDT-not-used, ToolEval ≥4/8). None mis-tagged as paper-stated; none invented without the doc's anchor.