# Kimi-K2 Agentic Data-Synthesis Pipeline (method reconstruction)

Faithful reconstruction of the **method** of *Kimi K2*'s agentic data-synthesis
pipeline — `kimi-k2.md §3.1.1` (lines 234–278). Given a curated set of real MCP
GitHub repos and a slice of API-related pretraining docs, the pipeline produces
an **SFT corpus of tool-use trajectories**: multi-turn dialogs in which a
teacher agent finishes a rubric-scored task by calling tools, kept only when an
LLM judge accepts them.

> **Scope.** This repo implements the paper's *method* — the algorithms, the
> data structures, and one end-to-end driver — **plus a runnable integration
> layer** (`src/k2_agentic/adapters/` + `src/k2_agentic/runner/`) that binds the
> abstract LLM protocols to real models: DeepSeek (`deepseek-v4-flash`) for the
> 8 chat-style roles and a local **Qwen3.5-0.8B** for the `StudentModel` NLL
> scorer. Run it end-to-end with `python -m k2_agentic.runner.run` (see
> [Run (end-to-end)](#run-end-to-end)). Experiments, benchmarks, ablations,
> downstream SFT/RL training of the K2 model itself, and the paper's reported
> numbers remain **out of scope**.

> **Verification.** Correctness of the *method* is established by two static
> subagent audits (see [Verification](#verification)); the *runner* is verified
> by a **live end-to-end run** (DeepSeek `deepseek-v4-flash` + local Qwen3.5-0.8B)
> that exercises every stage — tool synthesis, agent/task/rubric generation,
> multi-turn, multi-step rollout with real tool-calling and simulated API responses, and
> LLM-judge rejection sampling — writing `corpus.jsonl` (accepted) and
> `debug/rollouts.jsonl` (all rollouts).

## Why this is a *reconstruction* — read this first

K2's §3.1.1 is **prose**: it names every component (tool generation, agent
diversification, rubric tasks, user simulation, a "world-model" tool simulator,
LLM-judge rejection sampling, hybrid real execution) but specifies **none of
their mechanisms**. There is no pseudocode in the paper.

Every mechanism here is filled from the ancestor paper K2 inherited it from, and
every claim is **provenance-tagged** so the seams are auditable:

- `[paper]` — verbatim from `kimi-k2.md §3.1.1`.
- `[inf:⟨ancestor⟩]` — a primitive K2 inherited from that ancestor.
- `[inf:reason]` — the reconstruction's own construction where no ancestor
  specifies a mechanism (recorded with its §7 citation and justification, not
  invented silently).

**Ancestors** (on disk under `refs/`): **SelfInstruct** (`2212.10560`),
**ToolLLM** (`2307.16789`), **StableToolBench** (`2403.07714`),
**AgentInstruct** (`2407.03502`), **ACEBench** (`2501.12851`),
**ZeroSearch** (`2505.04588`). **Grandparent (via ACEBench): ToolACE**
("Tool Self-Evolution Synthesis", §2.1) — K2 never names it but inherits the
context-tree algorithm *through* ACEBench, so ToolACE is the authoritative
source for Stage-1 mechanism wherever K2/ACEBench give only prose.

The authoritative method spec is **`pipeline_reconstruction.md`** (its §0–§7
are the algorithm map; the `[inf:...]` tags there *are* the spec). `plan.md` is
the implementation plan that turns that spec into the code under `src/`.

## What it builds

An SFT corpus (`list[Trajectory]`), produced by **14 algorithms** wired in four
stages by the driver `pipeline.py::kimi_k2_agentic_synthesis`:

| Algorithm | Paper / ancestor | Module |
|---|---|---|
| **Alg-1** `ToolSpec` canonical schema (+ `preconditions`/`effect`/`failure_modes`) | §3.1.1 l262 | `schemas/tool_spec.py` |
| **Alg-2** `State` / `Obs` / `Rubric` / `Agent` / `Trajectory` data structures | §3.1.1 l264–272 | `schemas/{state,observation,rubric,agent,trajectory}.py` |
| **Alg-3** `ingest_real_mcp` (real MCP ingestion → 3000+ tools) | §3.1.1 | `stage1/ingest_real_mcp.py` |
| **Alg-4** `build_context_tree` (ToolACE Speciation) | ToolACE §2.1 | `stage1/context_tree.py` |
| **Alg-5** `synthesize_tools` (ToolACE Adaptation + Evolution, 4 mutation operators) | ToolACE §2.1 | `stage1/synthesize_tools.py` |
| **Alg-6** `assemble_repository` + t-SNE coverage filter | §3.1.1 l256–260, Fig 9 | `stage1/assemble_repository.py` |
| **Alg-7** `outcome_dist` (ZeroSearch Eq.1 annealing, 3-way) | ZeroSearch §3.4 Eq.1 | `stage3/outcome_dist.py` |
| **Alg-8** `generate_agents` (ToolLLM I1/I2/I3 sampling) | ToolLLM §2.2 | `stage2/generate_agents.py` |
| **Alg-9** `generate_tasks` (self-guided complication + `H_M` loss band + rubric) | ToolACE §2.2, AgentInstruct §2 | `stage2/generate_tasks.py` |
| **Alg-10** `user_simulator` (persona + reactive multi-turn) | ACEBench §3.2.3 | `stage3/user_simulator.py` |
| **Alg-11** `WorldModelSimulator.execute` (6-step composite) | §3.1.1 l272 | `stage3/world_model.py` |
| **Alg-12** `execute_real` + `generate_trajectory` (multi-step rollout; hybrid routing) | §3.1.1 l276, §3.2.1, ToolACE §2.2.1 | `stage3/real_sandbox.py`, `stage3/rollout.py` |
| **Alg-13** `rejection_sample` (rule layer + ToolEval ≥4/8 vote + ACEBench EA/PA) | ToolACE §2.3, ToolLLM §3.1, ACEBench §3.2.3 | `stage4/rejection_sample.py`, `stage4/rule_layer.py` |
| **Alg-14** `kimi_k2_agentic_synthesis` (unified end-to-end driver) | §3.1.1 l240–278 | `pipeline.py` |

The driver owns Stage 1 → 2 → 3 → 4 and the hybrid env-routing predicate; it
implements no algorithm itself — every `Alg-X` lives in exactly one owner
module (the `Alg-X → file ↔ file names Alg-X` symmetry was checked in both
audits).

## External-LLM boundary (reproduction directive — plan §0)

No LLM internals, no training, no `pass` stubs. Every external model
(`teacher_model`, `LLM_judge`, `user_simulator`, the tool-spec synthesizer, the
outcome-conditioned response emitter, the `H_M` student) is modelled as an
abstract `typing.Protocol` with an explicit I/O contract:

| Protocol (`llm_client.py`) | Owns | Bound to |
|---|---|---|
| `LLMClient` | base chat-completion I/O | OpenAI-compatible endpoint |
| `TeacherModel` | rollout generation with tool-calls (Alg-12) | endpoint |
| `Judge` | per-sub-query voter (Alg-13) | endpoint |
| `UserSimulatorModel` | user turns (Alg-10) | endpoint |
| `ToolSpecSynthesizer` | synthesize / mutate / complete (Alg-3,5) | endpoint |
| `ContextTreeExtractor` | domain/func extraction (Alg-4) | endpoint |
| `SystemPromptSynthesizer` | agent persona → prompt (Alg-8) | endpoint |
| `TaskGenerator` | seed / complicate / simplify / rubric (Alg-9) | endpoint |
| `OutcomeResponseEmitter` | outcome-conditioned response (Alg-11) | endpoint |
| `StudentModel` | Eq.1 `H_M` per-token loss (Alg-9) | LOCAL forward pass |

The implementable method is the **orchestration, data structures, and
deterministic logic around these interfaces.** Two concrete adapters ship so the
method has runnable bindings:

- `OpenAICompatibleLLMClient(base_url, api_key, model_id)` — an OpenAI-style
  chat-completion client. The `openai` SDK is imported lazily inside `chat()`, so
  merely importing the package never pulls it.
- `FakeLLMClient(script)` — deterministic scripted responses for tests.

The `StudentModel` (Alg-9's `H_M`, the ToolACE Eq.1 per-token mean-NLL of the
response span) is the one component that is **not** an OpenAI chat call — it
requires a real local forward pass, so the protocol leaves its implementation to
the caller (point it at any local causal-LM scorer).

## Architecture

Four stages wired by one driver. `pipeline.py` is **pure orchestration** — it
owns the control flow (Stage 1 → 2 → 3 → 4 and the env-routing predicate) but
implements no algorithm itself. Control + data flow for one run:

```
   PipelineDeps  (one object: every protocol instance + external input +
   ───────────    every scalar hyperparameter the doc does NOT fix)
        │
        ▼
   kimi_k2_agentic_synthesis(deps)        ◄── pipeline.py (Alg-14; orchestration only)
        │
   ┌────┴─────────────────── STAGE 1 — tool spec generation ───────────────────┐
   │  Alg-3 ingest_real_mcp(github_repos)        ──► 3000+ real ToolSpecs      │
   │  Alg-4 build_context_tree(api_related_docs) ──► ToolACE Speciation tree   │
   │  Alg-5 synthesize_tools(tree, targets=20000) ──► 20000+ synth ToolSpecs   │
   │          └─ rule_checker wired to stage4.rule_layer (ToolACE-DLV)         │
   │  Alg-6 assemble_repository(real, synth)      ──► dedup + t-SNE coverage   │
   └────┬──────────────────────────────────────────────────────────────────────┘
        ▼   unified tool repository (name → ToolSpec)
   ┌────┴───────────────── STAGE 2 — agent & task generation ──────────────────┐
   │  Alg-8 generate_agents(repo, n_agents=1000)   ──► Agent(system_prompt,    │
   │                                                   tool_subset)            │
   │  Alg-9 generate_tasks(agent, N) per agent      ──► [(instruction, rubric)]│
   │          (self-guided complication + H_M loss band + hallucination filter)│
   └────┬──────────────────────────────────────────────────────────────────────┘
        ▼
   ┌────┴────────────────── STAGE 3 — trajectory generation ───────────────────┐
   │  for each (agent, task):                                                  │
   │     env = RealSandbox        if task.domain ∈ SANDBOX_DOMAINS  (Alg-12)   │
   │           WorldModelSimulator otherwise                        (Alg-11)   │
   │     repeat K times:                                                       │
   │        Alg-12 generate_trajectory(..., max_turns=T, max_tool_steps=S)     │
   │           └─ user_sim ◄──► teacher_model ──tool_calls──► env              │
   │              multi-step: a turn may chain dependent calls                 │
   │              (A → tool → A → tool → … → summary) before user re-enters    │
   │     ──► K raw trajectories per (agent, task)                              │
   └────┬──────────────────────────────────────────────────────────────────────┘
        ▼
   ┌────┴────────── STAGE 4 — quality filtering (rejection sampling) ──────────┐
   │  per raw trajectory: Alg-13 rejection_sample(traj, judge) → accept/reject │
   │     (a) rule layer  (ToolACE-DLV, structural)        ── fail ⇒ reject     │
   │     (b) model layer — 3 sub-queries × ToolEval ≥4/8 majority vote         │
   │     (c) ACEBench EA (rubric.success_criteria vs final_state)              │
   │         + PA (rubric.expected_tool_use, n/m ≥ τ)                          │
   │  accepted trajectories ──► SFT corpus   (sample from Q(· | A=1))          │
   └───────────────────────────────────────────────────────────────────────────┘
```

> The driver **interleaves Stage 3 and Stage 4 per trajectory** — each rollout
> is judged immediately (`Alg-12` then `Alg-13` inside one `K`-loop), so accepted
> trajectories accrue incrementally. The two-box split above is the *logical*
> data flow, not the loop structure.

**Layering & ownership**

- **Four stages ↔ four packages.** `stage1/` = tool-spec generation
  (Alg-3/4/5/6), `stage2/` = agent & task generation (Alg-8/9), `stage3/` =
  environment + rollout (Alg-7/10/11/12), `stage4/` = quality (Alg-13). The
  `stage4/rule_layer.py` ToolACE-DLV checker is shared by Alg-5 (single-shot
  synthesis gate) and Alg-13 (trajectory-level); the single forward reference is
  resolved by passing `rule_checker` in as a `Callable` (no import cycle —
  `rule_layer.py` depends only on schemas + stdlib `re`).
- **One orchestration entry point, no algorithm in the driver.** `pipeline.py`
  owns the stage ordering and the env-routing predicate, but names no `Alg-X`;
  every algorithm lives in its owner module. There is **no CLI** — the public
  surface is `PipelineDeps` + `kimi_k2_agentic_synthesis` (a library, not a
  command).
- **Typed contracts between stages.** `schemas/` (`ToolSpec`, `State`, `Obs`,
  `Rubric`, `Agent`, `Trajectory`, `Task`) is the in-memory representation every
  artifact flows as; `schemas/predicates.py` is the safe expression evaluator
  for `preconditions` / `effect.condition` / `Checkpoint.predicate` (sandboxed
  over a `(state, args, obs, outcome)` namespace — no arbitrary code execution).
- **Hybrid env routing.** `task.domain ∈ SANDBOX_DOMAINS` (coding/SWE) routes to
  `RealSandbox` (K8s submission; `pass_rate` is the ground-truth reward);
  everything else uses the stateful `WorldModelSimulator` (the 6-step composite:
  precondition → cache → controlled outcome → outcome-conditioned response →
  state transition → cache+log).
- **Honest hyperparameters.** Every paper-silent scalar the reconstruction doc
  does not fix (τ, the `H_M` loss band, `max_turns` T, `max_tool_steps` S, K, the coverage balance
  ratio, per-operator mutation probabilities, rubric target counts, the
  pretraining-doc corpus slice) is a **required** `PipelineDeps` field with no
  invented default — each carries an `[UNRESOLVED — search target]` marker in
  `plan.md`. The constants the doc *does* state (`targets=20000`, `n_agents=1000`,
  ZeroSearch `m=200`/`b=4`) are module-level constants you can override.

## Install

Python 3.10+, then:

```bash
# core (always imported): schemas + coverage filter + numeric backbone
pip install "pydantic>=2.5,<3.0" "scikit-learn>=1.4,<2.0" "numpy>=1.26,<3.0"

# for the embeddings behind the Alg-6 coverage / dedup filter (lazy import):
pip install "sentence-transformers>=2.7,<4.0"

# to drive a real OpenAI-compatible endpoint (lazy import, adapter only):
pip install "openai>=1"

# ONLY for the hybrid real-execution path (Alg-12, coding/SWE tasks; lazy import):
pip install "kubernetes>=29.0,<32.0"
```

> **No training framework.** `torch` / `jax` / `transformers` are **not**
> dependencies — the pipeline never trains a model. `scikit-learn` *is* a
> top-level import (the Alg-6 t-SNE / KMeans / cosine-similarity coverage
> filter), so it is required even for an import; `sentence-transformers`,
> `openai`, and `kubernetes` are all lazy and only needed on the code path that
> uses them.

## Configure

The generation endpoint is OpenAI-compatible. Construct the concrete client and
inject it as (one of) the protocol instances on `PipelineDeps`:

```python
from k2_agentic.llm_client import OpenAICompatibleLLMClient

llm = OpenAICompatibleLLMClient(
    base_url="https://api.openai.com/v1",   # or any OpenAI-compatible endpoint
    api_key=os.environ["OPENAI_API_KEY"],   # never hard-code keys
    model_id="gpt-4o",                      # whatever id your key serves
    # timeout=180.0, max_retries=5,         # per-request timeout / retry count (defaults)
)
```

The API key is **never** committed — read it from the environment. The same
`llm` (or distinct clients per role) can back every endpoint-bound protocol;
the `StudentModel` for Alg-9's `H_M` is separate and always a local scorer.

## Use

There is no CLI — import the driver, assemble a `PipelineDeps`, and call it.
From the `papers/k2-agentic/` directory, put the package on the path with
`PYTHONPATH=src`:

```python
# run.py (yours to write — not shipped; this repo is method-only)
import os
from k2_agentic.llm_client import OpenAICompatibleLLMClient
from k2_agentic.pipeline import PipelineDeps, kimi_k2_agentic_synthesis

llm = OpenAICompatibleLLMClient(
    base_url=os.environ["OPENAI_BASE_URL"],
    api_key=os.environ["OPENAI_API_KEY"],
    model_id=os.environ["K2_TEACHER_MODEL"],
)

deps = PipelineDeps(
    # external data sources (Stage 1)
    github_repos=[...],            # real MCP repo URLs
    api_related_docs=[...],        # ToolACE Speciation source: API-related docs
    # Stage-1 protocols
    tool_spec_synthesizer=llm,
    context_tree_extractor=llm,
    # Stage-2 protocols
    prompt_synthesizer=llm,
    student_model=<local H_M scorer>,   # Alg-9 — NOT an OpenAI chat call
    task_generator=llm,
    # Stage-3 protocols
    teacher_model=llm,
    user_model=llm,
    response_emitter=llm,
    # Stage-4 protocol
    judge=llm,
    # hybrid real-execution (Alg-12)
    k8s_sandbox=<K8sSandboxLike client>,
    # doc-UNRESOLVED scalars — you set these (no invented defaults)
    loss_lower=..., loss_upper=...,          # Alg-9 H_M band
    coverage_balance_ratio=...,              # Alg-6 Fig 9 balance
    tau_process_accuracy=...,                # Alg-13 PA threshold τ
    n_traj_per_task=...,                     # Alg-14 proposal draws K
    max_turns=...,                           # Alg-12 turn cap T
    max_tool_steps=...,                      # Alg-12 per-turn tool-call cap S
    n_tasks_per_agent=...,                   # Alg-9 tasks per agent N
    # doc-stated defaults (overridable)
    # m=200, n_agents=1000, targets=20000,
)

corpus = kimi_k2_agentic_synthesis(deps)        # -> list[Trajectory]  (the SFT corpus)
```

For tests, swap `OpenAICompatibleLLMClient` for `FakeLLMClient(script)` — no
network, deterministic scripted responses.

## Run (end-to-end)

The integration layer (`src/k2_agentic/adapters/` + `src/k2_agentic/runner/`)
makes the abstract LLM protocols runnable. Each of the 8 chat-style protocols
is a thin adapter that builds a prompt, makes a **real** DeepSeek call, parses
JSON, and returns the typed object the method algorithm expects (validated by
the pydantic schemas, with unknown keys stripped so `extra="forbid"` passes);
the `StudentModel` is a local Qwen3.5-0.8B computing mean neg-log-likelihood.

**One-time setup** — install the runtime deps into the shared venv (core
`pydantic`/`scikit-learn`/`numpy`/`openai` are already present). Use `pip` with
the Tsinghua mirror (`uv` stalls on PyPI from some networks):

```bash
papers/.venv/bin/python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple \
  "scikit-learn>=1.5" "sentence-transformers" "torch" "transformers"
# (the venv ships without pip; bootstrap once with: papers/.venv/bin/python -m ensurepip --upgrade)
```

**Inputs are explicit on the command line** — run `--help` to see every flag.
Each has precedence **CLI > env > `src/config.local.py` > default**, so you can
override anything without editing files. The two things you must supply (once)
are a DeepSeek key and the local Qwen path: put them in `src/config.local.py`
(local, never committed) as `DEFAULT_API_KEY` and `QWEN_STUDENT_PATH`, or pass
`--api-key` / `--qwen-path`, or export `OPENAI_API_KEY` / `QWEN_STUDENT_PATH`.
`config.local.py` already sets `DEFAULT_BASE_URL`, `DEFAULT_MODEL =
deepseek-v4-flash`, and the `K2_*` scale/scalars as starting defaults.

**Seed data is a file, not hardcoded** — `src/sample_seed.json`
(`{"api_docs": [...], "github_repos": [...]}`) feeds Stage 1: `api_docs` drive
Alg-4 tool synthesis; `github_repos` drive Alg-3 real-MCP ingestion (empty →
100% synthetic). Point at your own with `--seed <path>`.

> `deepseek-v4-flash` is a **reasoning model** (it emits `reasoning_content`
> then `content`); the adapters set no output-token cap, so responses populate
> normally, and `json_object` calls retry on the occasional empty/garbage reply.

**Run** from `papers/k2-agentic/`:

```bash
# defaults (reads src/config.local.py + src/sample_seed.json)
PYTHONPATH=src papers/.venv/bin/python -m k2_agentic.runner.run

# explicit inputs — a tiny run with your own seed file and scale
PYTHONPATH=src papers/.venv/bin/python -m k2_agentic.runner.run \
  --seed my_seeds.json --targets 5 --agents 1 --max-turns 3 --max-tool-steps 3 \
  --out my_corpus.jsonl

# -> <out> (accepted trajectories) + <debug> (all rollouts) + <log>
#    (per-stage artifacts: tools / agents / tasks / trajectories / judge votes);
#    defaults corpus.jsonl + debug/rollouts.jsonl + debug/stages.jsonl
```

Defaults are a **real-but-small** run (~20 synthetic tools, 2 agents, 1 task
each, K=1 rollout, ≤3 turns, ≤3 tool-steps/turn). Three runtime smoke overrides keep it runnable at
small scale / offline **without modifying the method source**:

1. `ingest_real_mcp.TARGETS_REAL` → 0 — the paper's 3000-real-tool floor is
   unreachable at small scale, so with `github_repos=[]` the repo is 100%
   synthetic.
2. `rejection_sample` is wrapped to log every rollout to `debug/rollouts.jsonl`
   so an empty corpus is diagnosable.
3. Alg-6's embedding backbone (`sentence-transformers all-mpnet-base-v2`) is
   swapped for a local **TF-IDF embedding** (scikit-learn) so the run needs no
   Hugging Face download. Delete the patch in `runner.run._apply_smoke_overrides`
   to use the real embedding once HF is reachable.

Scale up via CLI flags (`--targets`, `--agents`, …), `K2_*` env vars, or edits
to `config.local.py` — precedence is CLI > env > file > default.

## Output

`kimi_k2_agentic_synthesis` returns `list[Trajectory]` — the accepted-trajectory
SFT corpus. Each accepted trajectory is a sample from `Q(· | A=1)` (textbook
rejection sampling: generate K, keep those the judge accepts). A `Trajectory`
carries:

- `messages` — the multi-turn dialog (`user ⇄ assistant(tool_calls) ⇄ tool`),
- `final_state` — the resulting `State` (vars / instances / clock),
- `task` — the originating `Task` (instruction + rubric + domain + tests).

Serialization to a training format (JSONL etc.) is the caller's responsibility —
this repo stops at the in-memory corpus, consistent with its method-only scope.

## Repository layout

```
papers/k2-agentic/
  README.md                 this file
  kimi-k2.md                parsed source paper (ground truth for §3.1.1)
  kimi-k2.pdf               source PDF
  pipeline_reconstruction.md   AUTHORITATIVE method spec — §0–§7 algorithm map;
                               the [inf:...] provenance tags ARE the spec
  plan.md                   implementation plan (Alg-1..Alg-14 + §5 file map)
  extended_reading.md       reading notes through the ancestor lineage
  refs/                     ancestor papers on disk (SelfInstruct, ToolLLM,
                            StableToolBench, AgentInstruct, ACEBench, ZeroSearch, ToolACE)
  .verify/                  static-audit verdicts (plan + integration)
  src/k2_agentic/
    __init__.py             package marker (method-only; no runner/metrics)
    llm_client.py           the 10 LLM protocols + OpenAICompatibleLLMClient / FakeLLMClient
    pipeline.py             Alg-14 end-to-end driver + PipelineDeps  <-- entry point
    schemas/                Alg-1/2 — tool_spec, state, observation, rubric,
                            agent, trajectory, predicates (safe expr evaluator)
    stage1/                 Alg-3/4/5/6 — ingest_real_mcp, context_tree,
                            synthesize_tools, assemble_repository
    stage2/                 Alg-8/9 — generate_agents, generate_tasks
    stage3/                 Alg-7/10/11/12 — outcome_dist, user_simulator,
                            world_model, real_sandbox, rollout
    stage4/                 Alg-13 — rule_layer, rejection_sample
```

## Verification

Two static subagent audits gate the implementation (code-vs-paper /
code-vs-reconstruction-doc verdicts, one file per iteration):

| Artifact | Outcome |
|---|---|
| `.verify/plan-verify-iter-0.md` | **PASS** — 0 blockers, 8 advisories (acknowledged `[UNRESOLVED]` slots); ZeroSearch Eq.1 + `outcome_dist` and ToolACE `H_M` copied verbatim; every borrowed algorithm verified against the cited ancestor section on disk |
| `.verify/integration-review-iter-0.md` | **PASS** — 0 blockers; implemented method faithful to the paper |

The 8 plan advisories are *not* defects — they are the genuinely paper-silent
scalars surfaced as required `PipelineDeps` fields (see
[Honest hyperparameters](#architecture)). These audits are static
(method-vs-paper / method-vs-reconstruction-doc); the *runner* is separately
verified by a **live end-to-end run** (see the top of this file and
[Run (end-to-end)](#run-end-to-end)).

## Caveats (honest)

- **Reconstructed method.** K2 specifies no mechanism; every algorithm is filled
  from an ancestor and tagged `[paper]` / `[inf:⟨ancestor⟩]` / `[inf:reason]` in
  `pipeline_reconstruction.md`. The reconstruction runs end-to-end as wired; the
  *exact wording* of agent prompts is inferred from the paper's prose + ancestor
  style and tagged `[inf:...]`.
- **End-to-end runs are smoke-scale.** The runner *has* been executed live
  against DeepSeek (`deepseek-v4-flash`) + a local Qwen3.5-0.8B student — all
  four stages run for real (tool synthesis, agent/task/rubric generation,
  multi-step rollout with simulated API responses, LLM-judge rejection
  sampling) — but only at the small default scale (~20 tools, 2 agents, 1 task,
  K=1). Full-scale synthesis, SFT/RL training, benchmarks, and the paper's
  reported numbers remain out of scope; supply the endpoint, key, model id, and
  `[UNRESOLVED]` scalars to run it larger.
- **`[UNRESOLVED]` scalars have no invented defaults.** τ (Alg-13 PA threshold),
  the `H_M` loss band (Alg-9), `max_turns` T (Alg-12), K (Alg-14 draws),
  coverage balance ratio (Alg-6), per-operator mutation probabilities (Alg-5),
  rubric target counts (Alg-9), and the exact pretraining-doc corpus slice
  (Alg-4) are **required** `PipelineDeps` fields — each tagged in `plan.md` with
  a concrete search target (the ancestor section that would fix it).
- **Evaluator size.** Alg-9's `H_M` is a protocol; point your `StudentModel` at
  whichever local causal LM you want complexity calibrated to (the paper's "LLM
  to be tuned" is large; a small local scorer changes the absolute loss scale).
- **Hybrid real-execution needs infra.** The `RealSandbox` path (coding/SWE
  tasks) submits to a K8s cluster (§3.2.1's >10000-instance sandbox infra). A
  run that only touches non-sandbox domains never imports `kubernetes`.
- **Method-only.** No SFT/RL training of the K2 model, no benchmark evaluation,
  no reported numbers — the deliverable ends at the in-memory SFT corpus.
- **Rule layer admits parallel tool calls.** `stage4/rule_layer.py`'s
  `_ALLOWED_SUCCESSORS` admits `tool → tool`, so a teacher turn that emits
  multiple parallel `tool_calls` (each with its own tool message) is accepted.
  ToolACE Appendix B Table 4 only says *"check if the order of the dialogue
  roles is correct"* qualitatively; the strict one-call-per-turn alternation
  (ToolLLM §2.3) was relaxed for modern parallel function-calling. Every tool
  message must still match an originating `tool_call_id`, and the dialog must
  still close on a content-only assistant turn — those checks carry the load.
