# Reconstructing the Kimi K2 Agentic Data-Synthesis Pipeline

> Goal: turn the **prose** of `kimi-k2.md §3.1.1` into a **reconstructable algorithm** with pseudocode. K2's own text names every component but specifies none of their mechanisms. I fill each mechanism from the ancestor paper K2 inherited it from, and tag every claim so the seams are auditable.
>
> Tags: **`[paper]`** = verbatim from `kimi-k2.md §3.1.1`. **`[inf:⟨ancestor⟩]`** = a primitive K2 inherited from that ancestor (anchor given). **`[inf:reason]`** = my own reconstruction where no ancestor specifies a mechanism.
>
> Ancestors: **SelfInstruct** (`2212.10560`), **ToolLLM** (`2307.16789`), **StableToolBench** (`2403.07714`), **AgentInstruct** (`2407.03502`), **ACEBench** (`2501.12851`), **ZeroSearch** (`2505.04588`).
>
> **Grandparent (via ACEBench):** **ToolACE** (`Liu et al., 2024`, "Tool Self-Evolution Synthesis", §2.1). ToolACE is the "Liu et al., 2024b" that ACEBench §3.1.1 cites for its "hierarchical self-evolving context tree." K2 never names ToolACE directly, but it inherits the tree algorithm *through* ACEBench — so ToolACE is the authoritative source for Stage-1 mechanism wherever K2/ACEBench give only prose.

---

## 0. The backbone (what K2 actually says)

K2 states three stages `[paper, §3.1.1]`:

1. **Tool spec generation** — build a large repository of tool specs from real-world tools **and** LLM-synthetic tools.
2. **Agent and task generation** — for each tool-set sampled from the repo, generate an agent to use that set, plus corresponding tasks.
3. **Trajectory generation** — for each (agent, task), generate trajectories where the agent finishes the task by invoking tools.

And six named components `[paper]`:

| Component | K2's one-line spec | Mechanism K2 gives |
|---|---|---|
| Domain Evolution & Tool Generation | 3000+ real MCP tools + hierarchical domain evolution → 20000+ synthetic tools; categories named: financial trading, software applications, robot control | none |
| Agent Diversification | thousands of agents = system-prompt + tool-subset combination | none |
| Rubric-Based Task Generation | tasks simple→complex; each carries a rubric (success criteria, expected tool-use patterns, evaluation checkpoints) | none |
| User Simulation | LLM-generated user personas, distinct communication styles/preferences, multi-turn | none |
| Tool Execution Environment | **"tool simulator (functionally equivalent to a world model)"** — executes calls, **maintains/updates state**, **controlled stochasticity** → successes / partial failures / edge cases | none |
| Quality Evaluation & Filtering | LLM-judge grades each trajectory against the rubric; keep only successes = **"large-scale rejection sampling"** | none |
| Hybrid Real Execution | real sandboxes for fidelity-critical cases (coding/SWE), test-suite pass-rate as ground truth | none |

That is the **entire** mechanism specification. Everything below is reconstruction.

### Data-flow (reconstructed)

```
            ┌──────────── STAGE 1: tool spec generation ────────────┐
 real MCP repos ──► normalize ──┐
                                ├──► TOOL REPOSITORY (3000 MCP + 20000 synth) ──► coverage filter (t-SNE dedup)
 hierarchical domain evolution ──┘   (real + synthetic cover complementary regions [paper, Fig 9])

            ┌──────────── STAGE 2: agent & task generation ─────────┐
 repo ──sample tool-set──► AGENT = (system_prompt, tool_subset) ──► TASKS = [(instruction, rubric), …]  simple→complex

            ┌──────────── STAGE 3: trajectory generation ───────────┐
 (agent, task) ──► user_sim ◄──► teacher_model ──tool_calls──► WORLD-MODEL SIMULATOR (stateful, controlled noise)
                                          │                              │  (or REAL SANDBOX for coding/SWE)
                                          ▼                              ▼
                                   raw trajectory + final state ──► LLM-JUDGE vs rubric ──► accept / reject
                                                                          │
                                                                          ▼
                                                            accepted trajectories ──► SFT corpus
```

---

## 1. STAGE 1 — Tool spec generation

### 1.1 Real MCP tools `[paper]`

> "directly fetch 3000+ real MCP (Model Context Protocol) tools from GitHub repositories, leveraging existing high-quality tool specs."

MCP = Model Context Protocol `[paper]` — an open tool-calling protocol; each tool is a JSON spec (`name`, `description`, `input_schema`, semantics). Reconstruction is mechanical:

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

### 1.2 Hierarchical domain evolution of synthetic tools `[paper]` → 20000+ tools

K2 names a **three-level hierarchy** — key categories (financial trading, software applications, robot control) → specific application domains → specialized tools per domain `[paper]` — and cites `[83]` for "evolve."

**Authoritative source = ToolACE** (`Tool Self-Evolution Synthesis`, §2.1). ToolACE is the "Liu et al., 2024b" ACEBench §3.1.1 cites for its "hierarchical self-evolving context tree." K2 never names ToolACE, but it inherits the algorithm *through* ACEBench, so ToolACE's three steps — **Speciation / Adaptation / Evolution** — are the canonical mechanism; K2/ACEBench only restate it in prose.

**ToolACE's three steps** `[ToolACE §2.1]` mapped onto K2's wording:

| ToolACE step | Mechanism `[ToolACE §2.1]` | K2's wording `[paper]` |
|---|---|---|
| **Speciation** | Build a **hierarchical API context tree**. Source = **API-related raw docs from pretraining data** (technical manuals, API docs, product specs, user guides, tutorials). A frontier-LLM agent extracts, **from each document**, an API domain + all possible functionalities/use-cases; **children nodes are recursively generated**, each node = one functionality (e.g., get weather, get stock price, send email). | "begin with key categories … then evolve multiple specific application domains" |
| **Adaptation** | For each tool, **sample a subtree** and assign its unique functionalities. Different tools draw different subtrees — some cover many nodes (detailed, domain-specific), some a single node (simple, focused). | "Specialized tools are then synthesized for each domain" |
| **Evolution** | LLM synthesizes a new tool from (**sampled subtree** + **an example drawn from an API example buffer**); apply **diversity indicators**; add the new tool to the buffer; iterate. | "systematically evolve … synthetic tools" + `[83]` |

**Diversity indicators — ToolACE's concrete mutation set** `[ToolACE §2.1]`:
1. add new functionalities or parameters
2. include additional constraints
3. mutate parameter type
4. update returned results

The API example buffer is the evolutionary **population**; the sampled subtree is the **selection context**; the diversity indicators are **mutation**. This is a genuine open-ended evolutionary loop, **not** a fixed-round Suggester-Editor.

**Reconstructed algorithm (ToolACE-faithful):**

```python
# [ToolACE §2.1] — the canonical algorithm ACEBench cites and K2 inherits.
ROOT_CATEGORIES = ["financial_trading", "software_applications", "robot_control", ...]  # [paper] names 3

def build_context_tree(api_related_docs):                 # SPECIATION  [ToolACE §2.1]
    tree = {}
    for doc in api_related_docs:                          # ← grows FROM pretraining-data docs
        domain, functionalities = LLM_agent_extract_domain_and_funcs(doc)  # one (domain,[funcs]) per doc
        tree.setdefault(domain, [])
        for f in functionalities:
            tree[domain].append(recursively_expand(f, doc))   # children = finer functionalities
    # ROOT_CATEGORIES are the top-level domains — predefined seeds [paper "begin with key categories"]
    # and/or the extracted domains themselves (the two are reconcilable: seeds anchor, docs expand)
    return tree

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

> **Correction note.** My first draft leaned on AgentInstruct's bottom-up *library reconstruction from one seed API* + Suggester-Editor rounds. ToolACE supersedes both: the tree is **document-driven and top-down** (Speciation extracts domains+functionalities per doc), and evolution is a **buffer-based loop with a fixed 4-operator mutation set**. AgentInstruct's library-reconstruction stays only as a *parallel* influence (it explains sibling-tool proliferation within one domain); the backbone is ToolACE.

**Key inference `[inf:reason]`:** K2 says each synthetic tool has "clear interfaces, descriptions, **and operational semantics**." The **operational semantics** is the load-bearing addition — it is what lets a tool be *executed* by the simulator later (§4.2). So a canonical tool spec in K2 is:

```python
ToolSpec = {
  "name": str, "description": str,
  "interface": {"parameters": {p: type, ...}, "required": [...], "returns": schema},
  "preconditions":  [predicate(state, args), ...],    # [inf:reason] needed for stateful execution
  "effect":         [state_mutation, ...],            # [inf:reason] the declarative transition δ
  "failure_modes":  [partial_failure_spec, edge_case_spec]   # [inf:reason] seeds the stochasticity
}
```

The `preconditions` / `effect` / `failure_modes` fields are **my reconstruction** — K2 never enumerates them, but the simulator in §4.2 cannot exist without them, and "operational semantics" is exactly the slot they fill.

### 1.3 Repository assembly + coverage filter `[paper, Fig 9]`

> "both MCP and synthetic tools cover complementary regions of the tool space."

```python
def assemble_repository(real, synth):
    repo = dedup_by_embedding(real + synth)             # [inf:SelfInstruct§2.2] embedding-ROUGE analog
    coverage = tsne_coverage_check(repo)                # [paper, Fig 9] complementary-region check
    assert coverage.balanced                             # reject if one source dominates a region
    return repo                                          # 3000 MCP + 20000 synth [paper]
```

---

## 2. STAGE 2 — Agent & rubric-based task generation

### 2.1 Agent diversification `[paper]`

> "thousands of distinct agents by synthesizing various system prompts and equipping them with different combinations of tools."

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

### 2.2 Rubric-based task generation `[paper]`

> "tasks that range from simple to complex … each paired with an explicit rubric that specifies success criteria, expected tool-use patterns, and evaluation checkpoints."

**Genealogy:** the simple→complex escalation is ToolACE's **Self-Guided Complication** `[ToolACE §2.2.3]` — a model-in-the-loop loop where the LLM-to-be-tuned scores a candidate's difficulty via its own loss `H_M(x,y)` `[ToolACE §2.2.2, Eq.1]` and the user agent rewrites the query harder (more APIs / more dissimilar to descriptions) or easier until the loss lands in the model's learnable band. (AgentInstruct's Seed-Instruction + Refinement Flow is the secondary, taxonomy-routing influence `[inf:AgentInstruct§2]`.) The **rubric structure** = ACEBench's state-transition scoring (End-to-End Accuracy = all target attributes exact-match `[inf:ACEBench§3.2.3]`) crossed with ToolEval's pass/win criteria `[inf:ToolLLM§3.1/A.5]`.

> **Why ToolACE's loss-based difficulty is the faithful primitive here.** K2 §3.2.1 already uses the SFT model's `pass@k` to pick *moderate-difficulty* RL prompts — the data-synthesis analog is exactly ToolACE's "use the student's own loss to keep data in the learnable band, reject what it already knows (too easy) or can't learn (too hard)." K2's "tasks range from simple to complex" is best read as difficulty-targeted sampling, not a fixed ladder.

```python
# [inf:AgentInstruct§2 + ACEBench§3.2.3 + ToolLLM A.5]
Rubric = {
  "success_criteria":  [TargetState(...), ...],   # ACEBench EA: all must exact-match final state
  "expected_tool_use": [ExpectedCall(...), ...],  # → Process Accuracy n/m  [inf:ACEBench§3.2.3]
  "checkpoints":       [Checkpoint(at_turn, predicate), ...],   # mid-trajectory gates
  "difficulty":        level ∈ {simple, ..., complex}
}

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

---

## 3. STAGE 3 — Multi-turn trajectory generation

This stage has three sub-components. The **Tool Execution Environment** is K2's single novel contribution — every ancestor supplies *one* of its three required pieces, none supplies the composite. It gets its own deep section (§3.2).

### 3.1 User simulation `[paper]`

```python
# [inf:ACEBench§3.2.3] gpt-4o-class user simulator; [paper] personas with styles/preferences
def user_simulator(task, persona):
    return LLM(persona_prompt(persona), open_or_react(task))   # multi-turn, distinct styles [paper]
```

### 3.2 The world-model tool simulator `[paper]` — deep reconstruction

> "A sophisticated tool simulator (**functionally equivalent to a world model**) executes tool calls and provides realistic feedback. The simulator **maintains and updates state** after each tool execution … It introduces **controlled stochasticity** to produce varied outcomes including successes, partial failures, and edge cases."

**This sentence is three primitives fused. I reconstruct each from a different ancestor, then show the composite is literally a world model.**

#### Primitive A — state model (from ACEBench)

ACEBench §3.1.1 / §B.1 specifies a scenario state as **(core state variables, intrinsic property sets)** and a three-component sandbox (standardized I/O + dynamic attribute management + execution log). It gives the *contract*, not the implementation `[inf:ACEBench§3.1.1]`.

```python
# [inf:ACEBench§3.1.1] — generalized so any tool repo domain can instantiate it
State = {
    "vars":      {<name>: <typed_value>, ...},     # e.g. balance, order_status, cart[]
    "instances": {<id>: {<attr>: <value>, ...}},   # ACEBench "intrinsic property sets"
    "clock":     t,                                 # turn counter, indexes the schedule
}
```

#### Primitive B — outcome-conditioned response generation (from StableToolBench)

StableToolBench §3.1 / Table 13: a stateless `API Simulator` = `gpt-4-turbo` prompted with **(API doc + ≤5 cached few-shot (input,response) pairs + API input)** → JSON `{"error":"", "response":"…"}` `[inf:StableToolBench§3.1]`. This is K2's *response emitter*.

#### Primitive C — controlled stochasticity (from ZeroSearch)

ZeroSearch §3.3–§3.4: turn a frozen LLM into a *controllable* environment by (i) SFT'ing it to honor a one-token `[useful|noisy]` switch, and (ii) annealing the noisy-probability on an exponential schedule `[inf:ZeroSearch Eq.1]`:

$$p_i = p_s + \frac{b^{\,i/m}-1}{b-1}\,(p_e - p_s), \qquad b=4,\; m=200$$

**K2's generalization `[inf:reason]`:** the binary `{useful, noisy}` becomes a **3-way outcome distribution** `{success, partial_failure, edge_case}` `[paper]` — K2's verbatim trichotomy. ZeroSearch anneals over *RL training steps*; K2 is **SFT data generation**, so the index `i` runs over the **dataset**, controlling the *marginal mixture* of outcome classes in the generated corpus.

```python
# [inf:ZeroSearch§3.4 Eq.1, generalized to 3-way]
SUCCESS, PARTIAL, EDGE = "success", "partial_failure", "edge_case"

def outcome_dist(i, m, p_succ_s=0.7, p_succ_e=0.4, b=4):
    # anneal success-prob: easy (success-heavy) early → harder (failure/edge-heavy) later
    p_succ   = p_succ_s + (b**(i/m) - 1)/(b - 1) * (p_succ_e - p_succ_s)
    rem      = 1 - p_succ
    return {SUCCESS: p_succ, PARTIAL: 0.6*rem, EDGE: 0.4*rem}    # split the non-success mass
```

**Why this curve `[inf:reason]`:** for SFT you want trajectories that *demonstrate error correction*. A success-heavy early dataset lets the model first learn canonical tool flows; a failure/edge-heavy tail injects recoverable perturbations so the model learns to detect-and-recover. This is the pedagogical reading of K2's "iteratively refine actions through reasoning, execution, **and error correction**" `[paper, §3.1.1 lead-in]`.

#### The composite — why it is "functionally equivalent to a world model"

A world model in RL is `s_{t+1}, o_t = f(s_t, a_t)` with stochastic dynamics. K2's simulator is exactly that, with the transition function **encoded declaratively in each tool spec's operational semantics** (§1.2) and **executed by an LLM**:

```python
# [inf:reason] — the composite. No ancestor states this; it is the only construction consistent
# with all three [paper] clauses (stateful + LLM-feedback + controlled-stochasticity) at once.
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
                system  = API_SERVER_PROMPT,                  # "you are an API server…"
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

> **Reading.** The tool spec's `effect` is the declarative transition `δ`; the LLM is `δ`'s executor (it *instantiates* "decrement balance by amount" into a concrete number given the current state); `outcome_dist` is the controlled noise on `δ`. Together they are `S_{t+1} = δ(S_t, a_t) + controlled_noise` — a world model. This is the precise content of K2's "functionally equivalent to a world model" claim, which the paper leaves as rhetoric.

#### Two things this explains that the ancestors could not `[inf:reason]`

- **Persistent multi-step effects** — ZeroSearch's simulator returns one document and forgets; K2's `self.state` carries `balance`/`order_status`/`cart` across turns, so a later call sees the earlier call's effect. This is *why* K2 needs ACEBench's state model on top of ZeroSearch's controllable-LLM idea.
- **Recoverable failure injection** — `outcome=PARTIAL_FAILURE` mid-trajectory produces an observation the agent must diagnose and route around, yielding the error-correction demonstrations K2 wants. StableToolBench's simulator only ever emitted success-shaped responses.

### 3.3 Hybrid real execution sandbox `[paper]`

> "real execution sandboxes for scenarios where authenticity is crucial, particularly in coding and software engineering … ground-truth feedback through objective metrics such as test suite pass rates."

K2 §3.2.1 separately describes the infra: a Kubernetes sandbox, **>10000 concurrent instances**, used for coding RL. The synthesis pipeline reuses it `[inf:reason]`.

```python
# [paper] + [inf:reason: reuse §3.2.1 sandbox infra]
def execute_real(call, task):
    if task.domain in {CODING, SWE}:
        run_in_k8s_sandbox(call.code, task.tests)        # >10k concurrent instances [paper §3.2.1]
        return Obs(pass_rate=run_tests(), stdout=...),   # ground-truth reward = test pass-rate [paper]
    # otherwise: fall back to the simulator
```

The hybrid is **routed by fidelity-sensitivity** `[inf:reason]`: simulator for breadth (most domains), real sandbox where the simulator's `δ` would be unreliable (code execution has an exact ground truth, so don't approximate it).

### 3.4 The rollout loop

```python
# [inf:ACEBench§3.1.1 multi-agent (user/assistant/tool) + ToolLLM§2.3 turn structure]
def generate_trajectory(agent, task, env, max_turns):
    state = env.init_state(task)
    traj  = [SysMsg(agent.system_prompt)]               # agent persona [paper]
    traj += [UserMsg(user_simulator(task, persona=sample_persona()))]   # [paper] user sim
    for t in range(max_turns):
        out = teacher_model.generate(traj, tools=agent.tools)   # K1.5/expert teacher [paper §3.1]
        traj.append(out)
        for call in out.tool_calls:
            obs, state = env.execute(call, global_idx(), m=DATASET_SIZE)  # world-model step
            traj.append(ToolMsg(obs))
        if out.is_final_answer():
            break
        traj.append(UserMsg(user_simulator.react(traj)))        # multi-turn [paper]
    return Trajectory(traj, final_state=state, task=task)
```

> **Note on search vs. sampling `[inf:reason]`.** ToolLLM's DFSDT (depth-first backtracking until one valid path is found `[inf:ToolLLM§2.3]`) is the *ancestor* of trajectory annotation, but K2 has strong teacher models (K1.5 + in-house experts `[paper §3.1]`), so it does **not** search — it **rolls out and filters** (rejection sampling, §4). This matches extended_reading's claim that K2 upgrades DFSDT+ToolEval into rejection sampling.

---

## 4. Quality filtering = large-scale rejection sampling `[paper]`

> "An LLM-based judge evaluates each trajectory against the task rubrics. Only trajectories that meet the success criteria are retained … effectively implements **large-scale rejection sampling**."

**Formal framing `[inf:reason]`.** Let `Q(trajectory | agent, task)` be the cheap proposal = (teacher rollout × simulator). Let `A(trajectory) ∈ {0,1}` be the expensive acceptance test = (rubric judge ∧ state match). Then the accepted set is

$$\{\,y \sim Q \;:\; A(y)=1\,\} \;\sim\; Q(\,\cdot \mid A=1\,),$$

i.e. exact samples from the proposal **conditioned on passing the rubric** — textbook rejection sampling. The acceptance rate `P_Q(A=1)` is the implicit cost (rejected trajectories are wasted compute); the hybrid real sandbox (§3.3) raises `Q`'s fidelity for coding so `A` measures ground truth instead of an LLM opinion `[inf:reason]`.

**Genealogy of the judge.** K2's "LLM-based judge against task rubrics" is best reconstructed as a **blend of two ancestors**, neither alone matching K2's wording:
- **ToolACE Dual-Layer Verification (DLV)** `[ToolACE §2.3]` — a **rule layer** (API-def clarity, call executability via regex on name/required-params/formats — *no execution needed*, dialog correctness, sample consistency) **+** a **model layer** that decomposes judging into three expert sub-agents: *hallucination detection* (are parameter values fabricated?), *consistency validation* (does the response complete the task under the constraints?), *tool-response check* (do simulated results match the API def). This is the structural/content side of K2's rubric.
- **ToolEval** `[ToolLLM §3.1/A.5]` — the **holistic pass/win vote** (≥4-of-8 majority) on information-richness, factuality, milestone, exploration, cost. This supplies the self-consistency voting and the "meet the success criteria" verdict.

K2's "rubric" = the ToolACE DLV sub-queries **as the rubric's evaluation checkpoints**, scored by a ToolEval-style vote.

```python
# [inf:ToolACE§2.3 (rule+decomposed-model layers)] + [inf:ToolLLM§3.1/A.5 (≥4/8 vote)] + [inf:ACEBench§3.2.3 (EA)]
def rejection_sample(traj, judge, n_votes=8, threshold=4):
    # --- RULE LAYER (ToolACE DLV, no execution) ---
    if not rule_layer(traj):                                   # call executability (regex), param formats,
        return False                                           # name∈tool-list, required-params present, consistency
    # --- MODEL LAYER: decomposed sub-queries (ToolACE DLV), each a ≥4/8 vote (ToolEval) ---
    votes = {q: [judge.sub_query(traj, q) for _ in range(n_votes)] for q in
             ["hallucination_detection",                       # ToolACE sub-query 1
              "consistency_validation",                        # ToolACE sub-query 2 (completes task? meets constraints?)
              "tool_response_check"]}                          # ToolACE sub-query 3 (results match API def?)
    pass_judge = all(sum(v == PASS for v in votes[q]) >= threshold for q in votes)   # ≥4/8 each
    # --- STATE / PROCESS (ACEBench EA + PA) ---
    pass_state   = all(traj.final_state.matches(t) for t in traj.task.rubric.success_criteria)  # EA exact-match
    pass_process = process_accuracy(traj, traj.task.rubric.expected_tool_use) >= tau            # n/m
    return pass_judge and pass_state and pass_process
```

---

## 5. The unified end-to-end algorithm

```python
# ======================================================================
#  Kimi-K2 agentic data synthesis — reconstructed end-to-end
#  [paper] = kimi-k2.md §3.1.1 ;  [inf:⟨x⟩] = inherited from ancestor x
# ======================================================================
def kimi_k2_agentic_synthesis(targets=20000, n_agents=1000, n_traj_per_task=K):
    # ---- STAGE 1: tool spec generation  [paper] ----
    real   = ingest_real_mcp(GITHUB_MCP_REPOS)                            # 3000+ MCP tools  [paper]
    tree   = build_context_tree(API_RELATED_PRETRAIN_DOCS)                # ToolACE Speciation [ToolACE §2.1]
    synth  = synthesize_tools(tree, example_buffer=[], targets=targets)   # Adaptation+Evolution [ToolACE §2.1] → 20000+
    repo   = assemble_repository(real, synth)                             # + coverage filter  [paper Fig 9]

    # ---- STAGE 2: agent & task generation  [paper] ----
    agents = generate_agents(repo, n_agents)                         # system-prompt + tool-subset [paper]
    tasks  = [(a, generate_tasks(a, n=N)) for a in agents]           # simple→complex + rubric [paper]

    # ---- STAGE 3 + 4: trajectory generation & rejection sampling  [paper] ----
    sft_corpus = []
    for agent, task_list in tasks:
      for task in task_list:
        # route environment by fidelity-sensitivity  [paper: hybrid]
        env = RealSandbox(task) if task.domain in {CODING, SWE} else WorldModelSimulator(repo)
        for _ in range(K):                                          # proposal draws ~ Q
            traj = generate_trajectory(agent, task, env, max_turns=T)
            if rejection_sample(traj, LLM_JUDGE):                   # acceptance test A
                sft_corpus.append(traj)                             # accepted ~ Q(·|A=1)

    return sft_corpus   # → supervised fine-tuning  [paper §3.1.1 close]
```

**Complexity profile `[inf:reason]`:**
- Stage 1 is LLM-generation-bound (~23k tool specs).
- Stage 3 is the cost center: `n_agents × n_tasks × K` rollouts, each `O(T)` simulator steps.
- The acceptance rate `P_Q(A=1)` is the rejection-sampling tax; K2 gives no number, but the design (strong teacher + permissive "natural variation" retention `[paper]`) implies a *moderate*, not aggressive, threshold.

---

## 6. Design rationale — what K2 inherited vs. what it had to invent

| K2 component | Inherited mechanism (ancestor) | What K2 had to add (novelty) | Why it had to add it |
|---|---|---|---|
| Tool repo (real + synth) | **ToolACE TSS** (Speciation/Adaptation/Evolution) via ACEBench; (AgentInstruct library-reconstruction as secondary) | **operational semantics** (`preconditions`/`effect`/`failure_modes`) per spec | tools must be *executable* by the simulator, not just describable |
| Domain evolution | **ToolACE context tree** (doc-driven, recursive) + 4 diversity indicators + example buffer; WizardLM `[83]` for the "evolve" verb | 3-level (category → domain → functionality) at 20k scale | coverage of complementary tool-space regions `[paper Fig 9]` |
| Agent config | ToolLLM I1/I2/I3 tool-set sampling | system-prompt × tool-subset cross product | behavioral diversity `[paper]` |
| Rubric tasks | **ToolACE self-guided complication** (loss-based difficulty) + ToolEval pass/win + ACEBench EA/PA | explicit `success_criteria + tool_use + checkpoints` triplet | objective, consistent filtering `[paper]` |
| User sim | ACEBench gpt-4o user simulator + ToolACE user agent | persona-driven styles/preferences | naturalistic multi-turn `[paper]` |
| **Tool simulator** | ToolACE tool-agent (per-call LLM executor) + StableToolBench (response) + ACEBench (state) + ZeroSearch (stochasticity) | **the composite itself** — stateful, outcome-conditioned, scheduled | none alone survives multi-step tool use |
| Rejection sampling | **ToolACE DLV** (rule + decomposed model layers) + ToolEval vote + Self-Instruct filter | dataset-scale accept/reject on rubric | success criteria aren't literal-overlap-measurable `[paper]` |
| Hybrid sandbox | StableToolBench cache→real chain (promoted) | coding/SWE as the *primary* path, test-pass = ground truth | simulation fidelity has a ceiling K2 explicitly admits `[paper]` |

**The single through-line `[inf:reason, consistent with extended_reading §E.3]`:** K2 takes "an LLM can play the environment" (StableToolBench/ZeroSearch) and upgrades it from a *stateless, fidelity-by-luck* simulator into a **stateful world model with controlled failure injection, backed by real sandboxes wherever fidelity is load-bearing** — because it has pushed the simulator from an *evaluation-time fallback* to the **only scalable path for training-data generation**, where the fidelity bar is far higher.

---

## 7. What K2 left unspecified (gaps + my defaults)

These are the degrees of freedom any re-implementation must fix; K2 states none of them.

| Gap | Source of gap | Default I chose | Justification |
|---|---|---|---|
| tool-spec `effect` / `failure_modes` schema | K2 says only "operational semantics" | declarative precond/effect/failure fields | simulator cannot be stateful without them |
| ~~evolution mechanism~~ | **resolved by ToolACE §2.1** — Speciation (doc-driven tree) + Adaptation (subtree/tool) + Evolution (buffer + 4 mutation ops); no fixed `k_evol` | ToolACE's target-count loop | canonical source (ACEBench cites it) |
| context-tree source | **resolved by ToolACE** — API-related docs from pretraining data | use pretraining API docs as the corpus | ToolACE §2.1 Speciation |
| DFSDT-style caps (branching, depth, nodes) | ToolLLM gives none | **not used** — rollout+filter instead | K2 has strong teachers; rejection sampling supersedes search |
| outcome-class mixture & schedule params | ZeroSearch gives binary; K2 gives the trichotomy only | 3-way `{0.7→0.4 success, 0.6·rem partial, 0.4·rem edge}`, `b=4` | ZeroSearch defaults, retargeted |
| schedule index domain (RL steps vs dataset) | ZeroSearch = RL steps; K2 = SFT data | dataset index | K2 is SFT data-gen |
| judge vote threshold & criteria | ToolEval = ≥4/8 + 6 criteria | same, retargeted to rubric fields | direct inheritance |
| acceptance rate / corpus size | K2 gives none | unspecified | no anchor |
| env routing threshold (sim vs sandbox) | K2 says "coding/SWE" | domain ∈ {coding, SWE} → sandbox | verbatim `[paper]` |

> **Confidence map.** High confidence: **Stage-1 tree/evolution mechanism (now ToolACE-grounded, the canonical source ACEBench cites)**, the rejection-sampling formalization, the judge's rule+model-vote mechanism (all directly anchored). Medium: the simulator's *composite* construction (no ancestor states the composite, but it is the unique construction satisfying all three `[paper]` clauses simultaneously), the ToolACE self-guided-complication reading of task difficulty. Speculative: the exact schedule constants, the `effect`/`failure_modes` schema, the env-routing predicate, the outcome-class mixture — these are reasonable defaults, not recovered facts.
