# K2-Agentic Data Synthesis · Overall Reproduction Guide

> This directory reproduces the **Agentic data-synthesis pipeline** of **Kimi K2** (`kimi-k2.md §3.1.1`): starting from real MCP repositories + API-related pretraining documents, it produces an **SFT corpus of tool-call trajectories** (multi-turn dialogues: a teacher agent completes a task and is accepted only when the LLM-judge passes it).
>
> K2 itself gives only a **prose description** of §3.1.1 — it names every component (tool generation, agent diversification, rubric tasks, user simulation, a "world-model" tool simulator, LLM-judge rejection sampling, hybrid real execution) but **provides no mechanism for any of them**. This directory therefore splits the pipeline into 5 "ancestor" sub-projects, each reproduced independently, and then fuses them with `k2-agentic` into a single end-to-end pipeline. Each mechanism is traced back to the ancestor paper K2 inherited it from.

> 🌐 This is the English version. The authoritative (Chinese) document is [`README.md`](./README.md). [中文版](./README.md)

---

## 1. Goals and Positioning

**Goal**: faithfully reproduce the **method** of K2 §3.1.1 (algorithms, data structures, an end-to-end driver + a runnable integration layer) — *not* to reproduce the paper's experimental numbers, benchmarks, ablations, or the SFT/RL training of the K2 model itself.

**Skeleton of K2 §3.1.1 (the object of reproduction)** — the paper gives only prose, naming **3 stages + 7 named components** but **giving no mechanism for any of them**; every mechanism in this directory is filled in from an ancestor paper:

| Stage | K2 one-liner | Mechanism source |
|---|---|---|
| **① Tool Specification Generation** | real tools + LLM synthesis → large tool repository | ToolACE (Speciation/Adaptation/Evolution) + SelfInstruct (dedup/coverage) |
| **② Agent & Task Generation** | one agent per tool-set + a corresponding task | AgentInstruct (persona/seed instructions) + ToolACE (H_M difficulty) |
| **③ Trajectory Generation** | each (agent, task) produces a multi-turn "call tools to complete the task" trajectory | ACEBench (state/user-sim) + ToolACE (tool execution) |

7 named components (K2 gives only one line; mechanisms are entirely reconstructed):

| Component | K2 one-liner | Mechanism source |
|---|---|---|
| Domain Evolution & Tool Generation | 3000+ real MCP + hierarchical domain evolution → 20000+ synthesized tools | ToolACE TSS |
| Agent Diversification | system-prompt + tool-subset combinations → thousands of agents | ToolLLM I1/I2/I3 (refs/, not separately reproduced) + AgentInstruct persona |
| **Rubric-Based Task Generation** | tasks simple→complex; each task carries a **rubric = (success criteria, expected tool-use patterns, evaluation checkpoints)** | ToolACE self-guided complication + ACEBench EA/PA + ToolEval |
| User Simulation | LLM generates user personas, varying communication styles/preferences, multi-turn | ACEBench gpt-4o user-simulator |
| Tool Execution Environment | "a **tool simulator (functionally equivalent to a world model)**" — executes calls, maintains/updates state, controlled randomness → success/partial-failure/edge cases | a **composite** of StableToolBench + ACEBench + ZeroSearch (refs/); K2's only novel contribution |
| Quality Evaluation & Filtering | LLM-judge scores each trajectory by the rubric, keeping only the successful ones = **"large-scale rejection sampling"** | ToolACE DLV + ToolEval voting + SelfInstruct filtering |
| Hybrid Real Execution | coding/SWE uses a real sandbox; test-suite pass-rate as ground truth | §3.2.1 K8s sandbox reuse |

> **The rubric is K2's key evaluation contract**: each task carries a rubric (success criteria, expected tool-use patterns, evaluation checkpoints) that is both the product of Stage-2 task generation and the scoring basis for Stage-4 LLM-judge rejection sampling. `k2-agentic` implements it via `schemas/rubric.py` as `Rubric = {success_criteria, expected_tool_use, checkpoints, difficulty}`, and in Alg-13 uses ACEBench's End-to-End Accuracy (all `success_criteria` exact-matched against the final state) + Process Accuracy (n/m ≥ τ of `expected_tool_use`) for the acceptance decision.

**Honest disclaimer — "completeness not guaranteed"**:
- Except for **ACEBench**, the other 4 sub-projects have all **run the entire pipeline end-to-end on real test samples** (DeepSeek `deepseek-v4-flash` as the generation endpoint; some sub-projects additionally use a local Qwen for NLL scoring).
- But "runs" = small-scale real samples produce the expected artifacts end-to-end (verifying that the mechanisms and wiring are correct); it does **not** mean the paper's scale (3000+ MCP / 20000+ synthesized tools / 1000 agents) or its reported quality metrics were reached.
- All sub-projects are **method-only**: no training, no evaluation numbers, no downstream benchmarks.

**Why these 5 sub-projects** (ancestor lineage — every K2 mechanism is inherited from one of them):

```
                          kimi-k2 §3.1.1 (prose, no pseudocode)
                                      │
   ┌──────────────────┬───────────────┼────────────────┬──────────────────┐
   ▼                  ▼               ▼                ▼                  ▼
 SelfInstruct     AgentInstruct     ACEBench         ToolACE          k2-agentic
 (2212.10560)     (2407.03502)     (2501.12851)      (grandparent)     (fusion driver)
   │                  │               │                │
 dedup/filter       persona/seed     state model/     Speciation/Adaptation/
 (Alg-6 dedup       instr            EA·PA/user-sim   Evolution + H_M + DLV
  ancestor)         (Alg-8/9         (Alg-10/11/13)   (Alg-3/4/5/9/13 backbone)
                    auxiliary)
```

> Note: K2 also inherits ToolLLM (2307.16789), StableToolBench (2403.07714), and ZeroSearch (2505.04588), but these three are **references only**, placed in `k2-agentic/refs/` and **not separately reproduced**. This directory reproduces the 5 in the table above.

---

## 2. Sub-project Overview

| Sub-project dir | Paper (arXiv) | Role in the K2 pipeline | End-to-end on real samples | Entry point |
|---|---|---|---|---|
| `k2-agentic` | Kimi K2 §3.1.1 | **Target pipeline**: fusion driver of 14 algorithms / 4 stages | ✅ runs | `python -m k2_agentic.runner.run` |
| `2212.10560_SelfInstruct` | SelfInstruct 2212.10560 | embedding/ROUGE dedup + filtering heuristics (Alg-6 ancestor); supervised instruction fine-tuning reference | ✅ runs | `run.py` |
| `2407.03502_AgentInstruct` | AgentInstruct 2407.03502 | agent persona + seed instructions + Suggester-Editor refinement (Alg-8/9 auxiliary) | ✅ runs | `run.py` |
| `2501.12851_ACEBench` | ACEBench 2501.12851 | scenario state model + three-component sandbox + EA/PA evaluation + user simulator (Alg-10/11/13) | ⚠️ **not end-to-end** | `python -m src.run` |
| `ToolACE` | ToolACE (the "grandparent" of K2) | Speciation/Adaptation/Evolution tool synthesis + H_M difficulty + DLV two-layer verification (Alg-3/4/5/9/13 backbone) | ✅ runs | `python -m toolace` |

**Ancestor → K2-stage mapping**:

| K2 Stage | Mainly inherited from | Algorithms |
|---|---|---|
| Stage 1 tool generation | **ToolACE** (Speciation/Adaptation/Evolution + DLV rule layer) + SelfInstruct (dedup/coverage-filter ancestor) | Alg-3/4/5/6 |
| Stage 2 agents & tasks | **AgentInstruct** (persona/seed instructions) + **ToolACE** (H_M self-guided complication) | Alg-8/9 |
| Stage 3 trajectory generation | **ACEBench** (state model/user-sim/EA·PA) + ToolACE (per-call tool executor) | Alg-7/10/11/12 |
| Stage 4 quality filtering | **ToolACE** (DLV two-layer) + SelfInstruct (filtering) + ACEBench (EA/PA) | Alg-13 |

---

## 3. Unified Environment (shared by all sub-projects)

| Item | Value |
|---|---|
| Python | **3.12.13** (shared venv) |
| Shared virtual environment | `papers/.venv` (i.e. `../../.venv`, from any sub-project directory) |
| Generation endpoint | OpenAI-compatible; default `https://api.deepseek.com`, model `deepseek-v4-flash` |
| Local NLL scoring model | k2-agentic uses a local Qwen (StudentModel, H_M in Alg-9); ToolACE uses a local Qwen (Alg-3 complexity evaluation) |
| Key convention | **Never hardcoded**: SelfInstruct/AgentInstruct/ACEBench read their own `config.local.py`; ToolACE/k2-agentic read environment variables + CLI flags |

> ⚠️ `deepseek-v4-flash` is a **reasoning model** (it emits `reasoning_content` before `content`); adapters set no output-token cap and retry on the occasional empty/garbled reply from `json_object` calls.

---

## 4. Sub-project Details

> All commands below default to being **run inside the corresponding sub-project directory**, uniformly using the shared venv interpreter `../../.venv/bin/python`. The target pipeline `k2-agentic` is covered first (4.1), then the other 4 in ancestor-lineage order (4.2–4.5).

### 4.1 `k2-agentic` ✅ runs (target pipeline)

**Architecture**: a fusion driver of 14 algorithms / 4 stages at `pipeline.py::kimi_k2_agentic_synthesis`. `pipeline.py` **only orchestrates** (stage order + environment-routing predicates) and contains no algorithm itself — every `Alg-X` lands in exactly one owner module (the `Alg-X → file ↔ file names Alg-X` symmetry is double-audited).
```
PipelineDeps (one object: every protocol instance + external inputs + paper-unspecified scalars)
  │
  ├─ Stage 1 tool generation : Alg-3 ingest_real_mcp → Alg-4 build_context_tree(ToolACE Speciation)
  │                    → Alg-5 synthesize_tools(ToolACE Adaptation+Evolution, 4 operators)
  │                    → Alg-6 assemble_repository(dedup + t-SNE coverage filtering)
  ├─ Stage 2 agents & tasks  : Alg-8 generate_agents(ToolLLM I1/I2/I3) → Alg-9 generate_tasks(H_M difficulty bands + rubric)
  ├─ Stage 3 trajectory gen  : Alg-7 outcome_dist(ZeroSearch Eq.1 annealing) → Alg-10 user_simulator
  │                    → Alg-11 WorldModelSimulator(6-step composite) → Alg-12 generate_trajectory(hybrid routing)
  └─ Stage 4 quality filter  : Alg-13 rejection_sample(rule layer + ToolEval ≥4/8 voting + ACEBench EA/PA)
        ▼ accepted trajectories → SFT corpus
```

**Layering & ownership**:
- **Four stages ↔ four packages**: `stage1/` = tool-spec generation (Alg-3/4/5/6), `stage2/` = agents & tasks (Alg-8/9), `stage3/` = environment + rollout (Alg-7/10/11/12), `stage4/` = quality (Alg-13). The ToolACE-DLV check in `stage4/rule_layer.py` is shared by Alg-5 (single-shot synthesis gate) and Alg-13 (trajectory-level); the only forward reference is resolved by passing `rule_checker` in as a `Callable` (no import cycle — `rule_layer.py` depends only on schemas + stdlib `re`).
- **One orchestration entry, no algorithm in the driver**: `pipeline.py` owns the stage order and environment-routing predicates but names no `Alg-X`; there is **no CLI** — the public surface is `PipelineDeps` + `kimi_k2_agentic_synthesis` (a library, not a command).
- **Inter-stage type contract**: `schemas/` (`ToolSpec`/`State`/`Obs`/`Rubric`/`Agent`/`Trajectory`/`Task`) is the in-memory representation that every artifact flows through; `schemas/predicates.py` is a safe expression evaluator for `preconditions`/`effect.condition`/`Checkpoint.predicate` (sandboxed evaluation over the `(state,args,obs,outcome)` namespace, **no arbitrary code execution**).
- **Hybrid-environment routing**: `task.domain ∈ SANDBOX_DOMAINS` (coding/SWE) goes to `RealSandbox` (K8s submission, `pass_rate` is the ground-truth reward); everything else goes to the stateful `WorldModelSimulator` (6-step composite: precondition → cache → controlled outcome → outcome-conditioned response → state transition → cache+log).
- **Honest hyperparameters**: every paper-silent scalar that the reconstruction doc does not pin (τ, H_M difficulty bands, `max_turns` T, K, coverage-balance ratio, per-operator mutation probabilities, rubric target count, pretraining-doc corpus slicing) is a **required** `PipelineDeps` field with no fabricated default, each carrying `[UNRESOLVED — search target]` in `plan.md`; constants the doc **explicitly** gives (`targets=20000`, `n_agents=1000`, ZeroSearch `m=200`/`b=4`) are module-level overridable constants.

**External-LLM boundary** (10 `typing.Protocol`s with explicit I/O contracts; what the implementations contribute = the orchestration/data-structure/deterministic logic around these interfaces):

| Protocol | Owns | Bound to |
|---|---|---|
| `LLMClient` | basic chat-completion I/O | OpenAI-compatible endpoint |
| `TeacherModel` | rollout generation + tool-calls (Alg-12) | endpoint |
| `Judge` | per-sub-query voting (Alg-13) | endpoint |
| `UserSimulatorModel` | user turns (Alg-10) | endpoint |
| `ToolSpecSynthesizer` | synthesis/mutation/completion (Alg-3,5) | endpoint |
| `ContextTreeExtractor` | domain/function extraction (Alg-4) | endpoint |
| `SystemPromptSynthesizer` | agent persona → prompt (Alg-8) | endpoint |
| `TaskGenerator` | seed/complicate/simplify/rubric (Alg-9) | endpoint |
| `OutcomeResponseEmitter` | outcome-conditioned response (Alg-11) | endpoint |
| `StudentModel` | Eq.1 `H_M` per-token loss (Alg-9) | **local forward** |

8 chat-style protocols are wired into something runnable by the integration layer `src/k2_agentic/adapters/` + `runner/`: each adapter builds a prompt → makes a real DeepSeek call → parses JSON → returns the type object the method algorithm expects (pydantic validation, strips unknown keys so `extra="forbid"` passes); `StudentModel` is a local Qwen computing the mean NLL.

**Test command**:
```bash
cd k2-agentic
# default (reads src/config.local.py + src/sample_seed.json)
PYTHONPATH=src ../../.venv/bin/python -m k2_agentic.runner.run

# explicit small-scale run (bundled seeds + custom scale)
PYTHONPATH=src ../../.venv/bin/python -m k2_agentic.runner.run \
  --seed my_seeds.json --targets 5 --agents 1 --max-turns 3 --out my_corpus.jsonl
```
- **Config** (priority **CLI > environment variables > `src/config.local.py` > defaults**):
  - DeepSeek key: `DEFAULT_API_KEY` in `src/config.local.py`, or `--api-key`, or the environment variable `OPENAI_API_KEY`
  - Local Qwen: `QWEN_STUDENT_PATH` (or `--qwen-path`, or `config.local.py`)
  - `config.local.py` already sets `DEFAULT_BASE_URL`, `DEFAULT_MODEL=deepseek-v4-flash`, and `K2_*` scale/scalar defaults
- **Seed data**: `src/sample_seed.json` (`{"api_docs":[...], "github_repos":[...]}`) feeds Stage 1; empty `github_repos` → 100% synthetic.
- **Output**: `corpus.jsonl` (accepted trajectories) + `debug/rollouts.jsonl` (all rollouts) + `debug/stages.jsonl` (per-stage artifacts).
- **Main flags**: `--targets/--agents/--tasks-per-agent/--traj-per-task/--max-turns/--m/--coverage-balance-ratio/--tau-process-accuracy/--loss-lower/--loss-upper/--teacher-temperature/--device/--out/--debug/--log`.

**Dependencies**: `pydantic>=2.5,<3`, `scikit-learn>=1.4`, `numpy` (t-SNE/KMeans/cosine coverage filtering are top-level imports, mandatory); `sentence-transformers`, `openai>=1`, `torch`/`transformers` (local Qwen) lazily as needed; `kubernetes` is needed **only** on the hybrid real-execution (coding/SWE) path.

**Caveats**:
- **Reconstructed method**: K2 gives no mechanisms; each algorithm is filled in from an ancestor and tagged `[paper]`/`[inf:⟨ancestor⟩]`/`[inf:reason]` in `pipeline_reconstruction.md`. It runs end-to-end, but the **exact wording** of agent prompts is inferred.
- **3 runtime overrides for small-scale smoke** (without touching method source):
  1. `ingest_real_mcp.TARGETS_REAL → 0` (the paper's 3000-real-tool floor is unreachable at small scale; with `github_repos=[]` it is 100% synthetic).
  2. `rejection_sample` is wrapped once to write every rollout to `debug/rollouts.jsonl`, making an empty corpus easy to diagnose.
  3. The Alg-6 embedding backbone (`all-mpnet-base-v2`) is swapped for a **local TF-IDF** (scikit-learn) at small scale/offline, avoiding an HF download; once HF is reachable, delete the patch in `runner.run._apply_smoke_overrides` to use real embeddings.
- **`[UNRESOLVED]` scalars have no fabricated default**: τ (Alg-13 PA threshold), H_M difficulty bands (Alg-9), `max_turns` T, K (Alg-14 sample count), coverage-balance ratio (Alg-6), per-operator mutation probabilities (Alg-5), rubric target count (Alg-9), pretraining-doc corpus slicing (Alg-4) — each with a specific search target in `plan.md`.
- **Hybrid real execution needs infrastructure**: `RealSandbox` (coding/SWE) submits to K8s (the >10000-instance sandbox of §3.2.1); runs that exercise only non-sandbox domains never `import kubernetes`.
- Static audit: `.verify/plan-verify-iter-0.md`, `.verify/integration-review-iter-0.md` both **PASS**; also verified by a live end-to-end run with DeepSeek + local Qwen (every stage was triggered).

---

### 4.2 `2212.10560_SelfInstruct` ✅ runs

**Architecture**: faithful reproduction of SelfInstruct §2. Code is layered into **4 implementation phases** (`plan.md`), each depending only on lower layers; the base LM is injected through an adapter seam, so **method modules are backend-agnostic** (the paper uses the closed `davinci`/Completions; this implementation uses `deepseek-v4-flash`/Chat — a backend swap, not a method change).

- **Phase 1 data model + seed**: `data.py` (`Task`/`Instance` model `M(I_t, X)=Y`, enforcing the `n_t≥1` invariant), `seed.py` (loads 175 human seeds = 25 classification + 150 non-classification, 8-shot context sampler + Table-6 examples).
- **Phase 2 generation (Alg-2/3/4/5)**: `instruction_generation` (Table 5 + Table 4 params) → `classification_identification` (Table 6 few-shot Yes/No) → `instance_generation` (non-classification Table 7 input-first / classification Table 8 output-first).
- **Phase 3 filtering (Alg-6)**: `filtering.py`, ROUGE-L < 0.7 incremental dedup + keyword/length/instance heuristics.
- **Phase 4 fine-tuning (Alg-8)**: `finetune.py`, trl `SFTTrainer` (multi-template, completion-only loss = the paper's `prompt_loss_weight=0`, 2 epochs, greedy inference).
- **Controller**: `pipeline.py::SelfInstructPipeline.run()` (Alg-1) — iterative bootstrapping, looping Phase 2/3 until `target_num_instructions`.
- **Base seam (the only backend joint)**: `lm_client.py::DeepSeekLMClient` adapts the method modules' audited Completions-style calls into DeepSeek Chat calls (the few-shot prompt is wrapped verbatim into a single `user` message) and absorbs 3 DeepSeek behaviors (adds a `continuation` system message, disables thinking, clamps the degenerate `top_p=0` to epsilon), **without modifying any method module**.

Module → algorithm mapping (paper §2 → code):

| Module | Algorithm | Role |
|---|---|---|
| `src/self_instruct/data.py` | Alg-7 | `Task`/`Instance` data model |
| `seed.py` | Alg-1/3 | seed loading + 8-shot context sampling |
| `instruction_generation.py` | Alg-2 | Table 5 generate new instructions |
| `classification_identification.py` | Alg-3 | Table 6 few-shot Yes/No |
| `instance_generation.py` | Alg-4/5 | Table 7 input-first / Table 8 output-first |
| `filtering.py` | Alg-6 | ROUGE-L dedup + heuristics |
| `pipeline.py` | Alg-1 | iterative bootstrap controller |
| `finetune.py` | Alg-8 | trl SFT + greedy inference |
| `lm_client.py` | *(infra)* | `DeepSeekLMClient` backend adapter |

**Runtime data flow**: 175 seeds → 8-shot sampling → Alg-2 generation → Alg-3 classification identification → Alg-4/5 instance generation → Alg-6 filtering → loop to ~52K → Alg-8 fine-tune on (seed ∪ generated). **Instance generation runs before filtering** (keeping the literal §2.2/Fig 2 order, not reordered to save API calls as the reference repo does).

**Test command**:
```bash
cd 2212.10560_SelfInstruct
# single batch (default 175 seeds + 1 = 176 tasks)
PYTHONPATH=src ../../.venv/bin/python -u run.py
# scale up / custom
PYTHONPATH=src ../../.venv/bin/python -u run.py --target 1000 --seed 42 --out data/my_tasks.jsonl
```
- **Input**: `config.local.py` sets `DEFAULT_API_KEY` (or the `DEEPSEEK_API_KEY` env var); `data/seed_tasks.jsonl` (175 seeds).
- **Output**: `data/machine_tasks.jsonl`.

**Dependencies**: `openai>=1`, `rouge-score`, `trl>=0.11`, `transformers>=4.40`, `datasets>=2`, `torch>=2` (the fine-tuning phase needs a GPU; pure data generation needs only the API).

**Caveats**:
- **Backend swap, not a method change**: the paper uses OpenAI `davinci` (Completions); this implementation uses `deepseek-v4-flash` (Chat). `DeepSeekLMClient` handles three differences: adds a `continuation` system message, disables thinking, clamps the degenerate `top_p=0` to epsilon. Same few-shot prompts, same decoding hyperparameters.
- **Literal paper order preserved**: instance generation (Alg-4/5) runs **before** filtering (Alg-6) (matching §2.2/Fig 2), not reordered to save API calls as the reference repo does.
- **Fine-tuning surface deviation**: the paper uses the OpenAI fine-tuning API; this implementation uses HF `trl`, with the base model changing from the closed `davinci` to a configurable HF causal LM (method unchanged: completion-only loss, 2 epochs). Fine-tuning hyperparameters are left at trl defaults (the paper calls them "currently unavailable").
- Static audit: `.verify/plan-verify-iter-1.md`, `.verify/integration-review-iter-1.md` both **PASS**.

---

### 4.3 `2407.03502_AgentInstruct` ✅ runs

**Architecture**: two views — **build-time (module composition)** and **run-time (the Figure-2 loop)**. The whole framework runs on **bare `openai` Chat Completions** and does **not** depend on the OpenAI Agents SDK; multi-turn tool use is driven with explicit `messages` + `tools` + `tool_calls` + `role:"tool"`.

**Build-time — module composition**: `taxonomies/*` build `Agent`s; `flows/*` drive them; `skills/*` bundle flows into a `SkillFlows` bundle (one bundle per skill); `orchestrator.py` registers these bundles and runs them.
```
orchestrator.py
├─ SkillRegistry(Alg-14) ........ 17 Table-1 names; build_default_registry wires 3 case studies
└─ AgentInstructOrchestrator(Alg-5) runs one SkillFlows at a time (registry.get(skill))
        │
        ▼
   SkillFlows (src/types.py) ── one bundle per skill, assembled by skills/*
   ┌────────────────────────────────────────────────────────────┐
   │ content_transformation │ seed_instruction │ refinement     │
   └────┬───────────────────┴────────────────┴──────────────────┘
        ▼  each flow holds/consumes
     Agent (src/agent.py, Alg-1) ── role + system msg (+temp); bare openai Chat Completions
        ▲  built from VERBATIM data by build_*_agents
   taxonomies/* (reading_comprehension: 9 transforms + 15 question types; text_modification: 18 task types;
                tool_use: 7 leaf classes + API-use system msg)
```

**Component responsibilities (ownership)**:
- **Agent (§2/Alg-1)**: an LLM with a role + system message (+ optional temperature); `Agent.run(msg)->str` makes a single `chat.completions.create` — this is the only contract the RC/Text-Mod flows depend on; Tool-Use's multi-turn tool-calling goes through `run_tool_conversation` instead (sharing the same `Backend`).
- **Backend (`src.llm_client.Backend`)**: one `openai.OpenAI` client + model id, built once by `src.pipeline.configure_backend` and threaded through all builders — the whole framework reuses the **same** client (`resolve_backend` returns an already-built Backend as-is).
- **Taxonomies (`taxonomies/*`)**: **verbatim** per-skill data for building agents (RC 9 transform agents + 15 question types App.A.1; Text-Mod 18 task types App.A.2; Tool-Use 7 leaf classes + API-use system msg §2.3).
- **Three flows**: Content Transformation (Alg-2, randomly picks one transform agent) / Seed Instruction (Alg-3, engages taxonomy agents to produce diverse instructions) / Refinement (Alg-4, iterates **Suggester-Editor** pairs: the Suggester proposes a complication, the Editor rewrites).
- **Skill wiring (`skills/*`)**: `build_rc_skill`/`build_textmod_skill`/`build_tooluse_skill` assemble each skill's `SkillFlows` (picking that skill's transform/taxonomy agents and refinement pairs, handing them to the three flows).
- **Registry (`SkillRegistry` Alg-14)**: 17 Table-1 names → `SkillFlows` bundles; `build_default_registry` wires the 3 case studies; the remaining 14 are user-registered.

**3 case-study skills** (the paper fully specifies only these 3):

| Skill | Transform agent | Seed-instruction taxonomy | Refinement pairs | SI engagement |
|---|---|---|---|---|
| Reading Comprehension (§2.1) | 9 (App.A.1) | 15 question types (43 total) | multiple pairs (default 3, paper-silent) | random_one |
| Text Modification (§2.2) | identity no-op | 18 task types (App.A.2) | exactly 1 pair | random_one |
| Tool Use (§2.3) | API synthesis / library rebuild | 7 leaf classes | 1 pair | run all 7 classes |

**Runtime data flow** (Figure-2 loop Alg-5): `for seed in seeds: transformed = content_transformation.run(seed) → instructions = seed_instruction.run(transformed) → refined = refinement.run(instructions) → dataset.extend(filter(refined))`.

**Test command**:
```bash
cd 2407.03502_AgentInstruct
# list available skills
../../.venv/bin/python run.py --list-skills
# three wired skills, same batch of seeds
../../.venv/bin/python run.py --skill all --seed-file samples/seeds.txt --output dataset.json
# single-skill example
../../.venv/bin/python run.py --skill "Reading Comprehension" --seed-file samples/seeds.txt
../../.venv/bin/python run.py --skill "Tool Use" --kind code --seed-file samples/snippet.py --strategy hypothesize
```
- **Input**: `config.local.py` (`DEFAULT_BASE_URL` / `DEFAULT_API_KEY` / `DEFAULT_MODEL`) or `OPENAI_API_KEY`; seed file `samples/seeds.txt` (split on blank lines) / `samples/snippet.py`.
- **Output**: JSON (with `skill` / `strategy` / `num_instructions` / `instructions[]`).

**Dependencies**: `openai>=1.50`, `pydantic>=2.5,<3.0` (only for Tool-Use `ApiSpec` validation). **Does not use** the OpenAI Agents SDK.

**Caveats**:
- **Only 3 of 17 skills are implemented**: the paper fully specifies only Reading Comprehension / Text Modification / Tool Use; the other 14 (Web Agent, Coding, RAG, Fermi…) are tagged `[UNRESOLVED]` and need the user to register them via `SkillRegistry.register()`.
- **Tool-Use backend difference**: the paper's system message (§2.3) assumes a markdown text protocol; this implementation uses **native `tool_calls`**. Two versions are provided: `TOOL_USE_SYSTEM_MESSAGE_TEMPLATE` (verbatim, reference only) and `TOOL_USE_SYSTEM_MESSAGE_NATIVE` (the running version, semantics preserved). API results are simulated by `ApiOutputSimulator` and **do not execute real APIs**.
- Paper-silent defaults (all configurable, with citations): decoding temperature `None`, RC Suggester-Editor pair count `3`, Tool-Use retrieval iterations `5`, Tool-Use conversation turns `10`, validation filter = no-op (keep all).
- Static audit: `.verify/plan-verify-iter-1.md`, `.verify/integration-review-iter-0.md` both **PASS**.

---

### 4.4 `2501.12851_ACEBench` ⚠️ not run end-to-end (the only one)

**Architecture**: a **layered set of pure functions (graders + the Overall formula)** sitting on top of a **small runtime substrate (sandbox + multi-agent loop)**, threaded by a **shared parsing spine**. Each module depends only on lower layers; **no cycles**.

**Layering and dependency direction**:
```
            ┌─ agent/loop.py (Alg-7) ── manual turns + tool-call loop
  entry     ├─ data/construction.py · data/quality.py (Alg-9)
  points    └─ overall.py (Alg-5) ── pure √-weighted formula (no deps)
     │              imports flow downward — each layer depends only on lower layers
     ▼
  model     src/llm.py ── build_client + chat_complete (DeepSeek, OpenAI-compatible)
  spine     ▼
  runtime   ┌─ sandbox/base.py (Alg-6): FunctionalInterface · Instance · ExecutionMonitor · Sandbox
  substrate │  + tool_definitions (exposes the DeepSeek tools list)  +  sandbox/registry.py
            └─ sandbox/scenarios/*.py (Alg-8) —— 4 scenario sandboxes (mobile/food_delivery/financial/travel)
     ▼
  grading   ┌─ eval/ast_utils.py ── Call + parse_function_calls   ◀ shared spine
  core      └─ eval/{normal,special,agent}.py ── graders Alg-1/2/3/4
     ▼
  leaves    prompts/*.py ── verbatim/reconstructed templates (stdlib only)
     │
     ▼
  external boundary (the only third-party import, not instantiated at import time): openai, used only by src/llm.py → https://api.deepseek.com
```

**One line per layer**:
- **Entry points**: `agent/loop.py` drives the Agent evaluation; `data/*` drives data construction; `overall.py` is an independent aggregation entry (depends only on `math`).
- **Model spine**: `src/llm.py` is the **only** model interface (`build_client` + `chat_complete`); the Agent loop and the data pipeline share the same mechanism (the old Agents-SDK vs. bare-chat split has been eliminated).
- **Runtime substrate**: `sandbox/base.py` (Alg-6) holds state and tool dispatch (`tool_definitions` exposes the DeepSeek `tools`); `sandbox/scenarios/*.py` (Alg-8) are the 4 concrete sandboxes.
- **Grading core**: `eval/ast_utils.py` is the shared spine; the three graders build on it, all pure functions, no I/O.
- **Leaves**: 4 prompt modules hold verbatim Figure 9/11/29 + ToolFlow Tables 14/16-18 (+ reconstructed ToolACE §2.1 prompts), depending only on the stdlib.

**Shared spine `Call` + `parse_function_calls`**: a `TypedDict` (`Call={name,arguments}`) + a parser that tries 4 formats in order (① `ast.parse` collecting source-order `Call` nodes / ② Fig9 `<tool_usage>name|{json}</tool_usage>` / ③ ToolFlow bare `name|{json}` pipe format / ④ `json.loads` accepting both the OpenAI `{"name","arguments"}` and the Fig30 `{"<fn>":{...}}` shapes), returning `list[Call]` or `None` (**never returns `[]`**, to distinguish "parsed to empty" from "unparseable"). The Normal/Special/Agent graders and the Alg-9 quality check all share this unified verdict on "what did the model emit".

**Key design seams**:
- `overall_accuracy` takes **scalars** (three accuracies + three sample sizes), not instance lists — graders own per-instance scoring + MICRO aggregation, the formula owns the √-weighting.
- **Manual tool-call loop, no orchestration framework**: assistant ↔ user-simulator are two peers **alternating** (neither permanently hands over control), implemented as an explicit `while` loop running `chat_complete`, not a handoff/delegation framework; inside the assistant turn there is a further tool-call sub-loop.
- **Scoring decoupled from execution**: Agent scoring takes only `{final_instance, actual_process}`, so archived conversations can be scored **fully offline**; only Agent *execution* and data *construction* call DeepSeek.

**Three runtime data flows**: (A) **Grading** (offline-deterministic): `model_output → parse_function_calls → equivalence comparison → per-instance {accuracy} → MICRO aggregation → category accuracy`; (B) **Agent execution** (Alg-6/7/8 produce Alg-3/4's input): `Scenario.build_sandbox → tool_definitions → run_agent_dialogue (assistant tool-call inner loop + user-sim alternation) → {final_instance, actual_process} → evaluate_agent`; (C) **Data construction + quality** (Alg-9): `build_special_data` / `build_normal_data → automated_quality_inspection (4-dimension rule gate + n_judges LLM majority vote)`.

**Normal vs Special difference**: Normal wants **well-formed function-call outputs** (`[ApiName(key='value')]`); Special wants **defect-diagnosis textual declarations** (three template classes: Incomplete / Error / Irrelevant).

**Test command**:
```bash
cd 2501.12851_ACEBench
# unit tests (fake client, no real API needed) — currently the only stable runnable entry
PYTHONPATH=src ../../.venv/bin/python -m pytest tests/ -q        # 76 tests all pass

# the rest are full-pipeline commands (need a real API key, will incur cost):
PYTHONPATH=src ../../.venv/bin/python -m src.run --mode construct --subcategory single_turn --n 5 --languages en zh
PYTHONPATH=src ../../.venv/bin/python -m src.run --mode special  --category incomplete --n 10
PYTHONPATH=src ../../.venv/bin/python -m src.run --mode agent    --scenario financial --max-turns 8
PYTHONPATH=src ../../.venv/bin/python -m src.run --mode grade    --instances data.jsonl --outputs model_out.jsonl
PYTHONPATH=src ../../.venv/bin/python -m src.run --mode overall  --normal-graded g.jsonl --special-graded s.jsonl --agent-results a.jsonl
```
- **Input**: `config.local.py` sets `DEEPSEEK_API_KEY` (endpoint `https://api.deepseek.com`, user-simulator fixed at `gpt-4o`).
- **Dependencies**: only `openai>=1.50` (AST evaluation uses the stdlib).

**Caveats (why not end-to-end)**:
1. **Figure 28 prompt missing**: the Agent-mode assistant scenario prompt is an **image** in Appendix D.3, not machine-readable, tagged `[UNRESOLVED — Appendix D.3 Figure 28]` (`src/agent/loop.py`). → Agent EA/PA can only verify live wiring, **cannot be compared with the paper**; the runtime emits an explicit WARNING.
2. **Real-API cost**: the code is fully runnable, but end-to-end needs many API calls; all 76 tests use a fake client, with **no end-to-end output on real samples**.
3. **ToolACE §2.1 prompt**: reconstructed from prose and tagged `[UNRESOLVED]`.
4. Other `[UNRESOLVED]`: Alg-1 parameter tolerance (strict structural equality), Alg-3 n/m matching (uses LCS), Alg-6 interface signature (minimal contract), Alg-7 Fig28 (passed in as params), Alg-8 state variables (only paper-named variables), Alg-9 judge count (default odd 3 majority vote), Alg-9 ToolACE tree seed (inject 8 domains), Alg-9 ToolFlow embedder (inject or lexical fallback).
5. No stubs / no TODOs; the only `NotImplementedError` is `Scenario.build_task` (an abstract hook). Static audit 0 blockers.

---

### 4.5 `ToolACE` ✅ runs (the "grandparent" of K2)

**Architecture**: three stages chained by one driver. `pipeline.py` is **pure orchestration** — it owns control flow (the Step-G4 self-guided loop + the Alg-5→Alg-6 verification cascade) but implements no algorithm itself; every `Alg-X` lands in exactly one owner module (`tss/`/`sdg/`/`dlv/`).
```
          CLI (run.py: flags+env → PipelineConfig)
           │
           ▼
   ToolACEPipeline.run()   ◄── pipeline.py (pure orchestration; owns the Step-G4 loop + Alg-5→Alg-6 cascade)
           │
   ┌───────┴──────── PHASE 1 — TSS (Alg-1, §2.1) ─────────────────────┐
   │  raw_docs → S1 Speciation(speciation.py) → API context tree        │
   │           → S2 Adaptation(adaptation.py) sample subtree/API         │
   │           → S3 Evolution(evolution.py) → new ApiDef ──┐            │
   └──────────────────────────────────────────────────────┼────────────┘
   ┌───────┴──────── PHASE 2 — SDG (Alg-2/3/4, §2.2) ──────────────────┐
   │  per dialog (type ∈ {single,parallel,dependent,non_tool_use}):     │
   │   A0 sample k APIs (api_sampler) ◄──────────────────────────┘ pool │
   │    Step-G4 loop: Alg-2 multi_agent (UserAgent⇄AssistantAgent(vote)⇄ToolAgent) │
   │    → Alg-3 complexity [local 𝓜, Eq.1] → guidance{}                 │
   │      in_range? yes → break; no → Alg-4 complication rewrite → regenerate whole dialog │
   └───────┬────────────────────────────────────────────────────────────┘
   ┌───────┴──────── PHASE 3 — DLV (Alg-5→Alg-6, §2.3) ────────────────┐
   │  Alg-5 rule_verifier (no LLM, structural): R1 api_def · R2 executability ·│
   │                                       R3 dialog_correctness · R4 consistency│
   │     any fail → drop                                                 │
   │  Alg-6 model_verifier (LLM expert, JSON, conjunctive): M2 hallucination ·│
   │                                       M3 consistency · M4 tool_response│
   │     any fail → drop                                                 │
   │  → verified DialogSample → dataset.jsonl (+ manual review)          │
   └────────────────────────────────────────────────────────────────────┘
```

**Layering & ownership**:
- **Three packages ↔ three stages**: `tss/` = Alg-1 (synthesis), `sdg/` = Alg-2/3/4 (complexity-guided generation), `dlv/` = Alg-5/6 (verification).
- **One orchestration entry, no algorithm in the driver**: `pipeline.py` owns the Step-G4 loop (the `Alg-2 → Alg-3 → Alg-4` regenerate-and-rescore) and the `Alg-5 → Alg-6` cascade, but names no `Alg-X` by the symmetry rule; `run.py` is a thin CLI shell that parses flags+env into `PipelineConfig` and calls the driver.
- **One shared generation client**: all LLM calls of Alg-1/2/4/6 go through the same `LLMClient` (default `deepseek-v4-flash`); the DLV expert additionally requests `response_format=json_object` with best-effort fallback.
- **One LOCAL engine boundary**: the Alg-3 evaluator 𝓜 is the **only** component off the OpenAI-compatible path — `transformers` is loaded once and shared by Eq.1 (Alg-3) and the R3.2 token-length rule (Alg-5); lazily imported, importing the package never pulls `torch`.
- **Inter-stage type contract**: `schemas.py` (`ApiDef`/`Turn`/`ToolCall`/`DialogSample`/`ComplexityGuidance`/`Verdict`) is the in-memory representation every artifact flows through.
- **Single source of truth for inferred scalars**: all paper-silent knobs (temperature, vote count, retries, turn budget, rule thresholds) are named, env-overridable constants in `config.py`, each tagged `[INFERRED — <basis>, §X line Y]`.

**Engine split** (reproduction directive `addendum.md`): the generation + verification LLMs (Alg-1/2/4/6) go through the OpenAI-compatible API (`deepseek-v4-flash`); **the Eq.1 complexity evaluator 𝓜 (Alg-3) goes through a local `transformers` model** (default `Qwen/Qwen3-0.6B`) — per-token log-likelihood needs an exact local forward, not an endpoint.

**Test command** (verified real-sample run, see `examples/run_tss_verify.sh`; 3/3 dialogs pass DLV):
```bash
cd ToolACE
# verified small-scale real run
TOOLACE_MAX_TREE_DEPTH=2 \
TOOLACE_MAX_CHILDREN_PER_NODE=3 \
TOOLACE_DUMP_CANDIDATES=examples/tss_verify_candidates.jsonl \
PYTHONPATH=src ../../.venv/bin/python -m toolace \
  --raw-docs examples/raw_docs_tss.json \
  --target-api-count 4 --n-dialogs 3 \
  --out examples/tss_verify.jsonl --log-level DEBUG --seed 0

# smoke with a bundled 4-API pool
PYTHONPATH=src ../../.venv/bin/python -m toolace \
  --api-pool examples/sample_pool.json --n-dialogs 4 --out smoke.jsonl --log-level DEBUG --seed 0

# skip TSS (use a cached API pool)
PYTHONPATH=src ../../.venv/bin/python -m toolace --api-pool pool.json --n-dialogs 1000 --out dataset.jsonl
```
- **Config (environment variables, no config.local.py)**:
  - `OPENAI_API_KEY` (required), `OPENAI_BASE_URL` (default `https://api.deepseek.com`), `TOOLACE_MODEL` (default `deepseek-v4-flash`)
  - `TOOLACE_EVALUATOR_MODEL` (the local model for Alg-3 complexity evaluation, default `Qwen/Qwen3-0.6B`, **not via API, local forward**)
- **Output**: JSONL, each line containing `api_pool_subset` / `system_prompt` / `dialog` (tool_calls + responses) / `dialog_type` {single, parallel, dependent, non_tool_use} / `guidance` (loss, in_range, ...).

**Dependencies** (`requirements.txt`): `openai>=1`, `transformers>=4`, `torch`, `jsonschema`, `regex`.

**Caveats**:
- **All agent prompts are reconstructed**: Appendix F has only benchmark examples and no real agent prompts; reconstructed from prose per addendum D2 and tagged `[INFERRED from §X, line Y]`. Runs end-to-end; only the wording is inferred.
- **5 diversity operators**: add-function / add-parameter / add-constraint / change-type / change-return (done in a second LLM rewrite pass, since semantic operations cannot be programmatic).
- **Calibration fine-tuning approximation**: Alg-3 Step C5 requires a post-fine-tuning loss as the upper bound in the paper; the implementation provides an optional `finetune_fn` hook, and when it is `None` approximates with a pre-fine-tune quantile, tagged `[APPROXIMATION]`.
- **Manual oversight not automated**: §2.3 requires manual review of DLV output; the run log prompts for it but does not perform it.
- Inferred defaults (all configurable, with references inside `config.py`): `MAX_TREE_DEPTH=4`, `MAX_CHILDREN_PER_NODE=16`, `API_BUFFER_SIZE=512`, `N_CONSISTENCY_VOTES=3`, `TARGET_TURN_LENGTH=8`, H_M band `Q_LOWER=0.90` / `Q_UPPER=0.10` quantiles.
- Integration audit `.verify/integration-review` (iter-2) **PASS**, 0 blockers.

---

## 5. End-to-End Test Commands Summary

| Sub-project | Command (inside the sub-project directory) | End-to-end on real samples | Artifact |
|---|---|---|---|
| k2-agentic | `PYTHONPATH=src ../../.venv/bin/python -m k2_agentic.runner.run` | ✅ | `corpus.jsonl` + `debug/*.jsonl` |
| SelfInstruct | `PYTHONPATH=src ../../.venv/bin/python -u run.py` | ✅ | `data/machine_tasks.jsonl` |
| AgentInstruct | `../../.venv/bin/python run.py --skill all --seed-file samples/seeds.txt --output dataset.json` | ✅ | `dataset.json` |
| ACEBench | `PYTHONPATH=src ../../.venv/bin/python -m pytest tests/ -q` (unit tests only, fake client) | ⚠️ not end-to-end | test report |
| ToolACE | see `examples/run_tss_verify.sh` (`python -m toolace --raw-docs … --n-dialogs 3`) | ✅ | `examples/tss_verify.jsonl` |

> First-time setup: for SelfInstruct/AgentInstruct/ACEBench, create a `config.local.py` in each directory and fill in `DEFAULT_API_KEY` (or `DEEPSEEK_API_KEY`); for ToolACE/k2-agentic, use the environment variable `OPENAI_API_KEY` (+ k2's `QWEN_STUDENT_PATH` / ToolACE's `TOOLACE_EVALUATOR_MODEL`). **Never commit keys.**

---

## 6. Global Caveats

1. **method-only**: all 5 sub-projects reproduce only the **method** — no training / benchmarks / paper-reported numbers. "Runs" means the mechanisms and wiring are correct, **not** that the paper's scale or quality is reached.
2. **Backend uniformly DeepSeek**: all generation endpoints default to `deepseek-v4-flash` (a reasoning model, needs `reasoning_content` handling) — a backend swap, not a method change — same prompts and hyperparameters.
3. **NLL scoring uses local Qwen**: k2-agentic (Alg-9 H_M) and ToolACE (Alg-3 complexity) each have one local Qwen forward, **not via API**; the paper's "LLM to be tuned" is large, and a small local scorer changes the absolute loss scale.
4. **Reconstructed vs verbatim**: most agent prompts in ToolACE/k2-agentic/ACEBench are **reconstructed from prose** (tagged `[INFERRED]`/`[inf:...]`); they run, but the wording is not verbatim-recovered.
5. **ACEBench is the only sub-project not run end-to-end**: the root cause is that the Figure 28 assistant prompt is an un-transcribed image (Agent EA/PA cannot be compared with the paper) + real-API cost; all 76 unit tests pass but use a fake client.
6. **Small-scale smoke overrides**: k2-agentic (3 places) and each sub-project's "default small-scale run" make concessions so that small-scale/offline runs work (e.g. TF-IDF replacing embeddings, TARGETS_REAL → 0); when scaling up, remove the patches per each sub-project's README.
7. **Hybrid real execution (k2-agentic RealSandbox) needs K8s**: triggered only on coding/SWE domains; everything else uses the WorldModelSimulator.
8. **`[UNRESOLVED]` scalars**: paper-silent hyperparameters are, in every sub-project, **required** fields / explicit defaults + references, with no silent fabrication.

---

## 7. Index of Each Sub-project's Own Docs

| Sub-project | Key docs |
|---|---|
| k2-agentic | `README.md`, `pipeline_reconstruction.md` (**authoritative method spec**), `plan.md`, `extended_reading.md`, `kimi-k2.md` |
| SelfInstruct | `README.md`, `plan.md`, `notes.md`, `paper.md` |
| AgentInstruct | `README.md`, `plan.md`, `notes.md`, `paper.md` |
| ACEBench | `README.md`, `normal_data_construction.md`, `normal_special_dialogue_pipeline.md`, `plan.md`, `notes.md` |
| ToolACE | `README.md`, `TEST.md`, `addendum.md`, `plan.md`, `examples/run_tss_verify.sh` |
