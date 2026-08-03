# ToolACE — Winning the Points of LLM Function Calling (method reproduction)

Faithful reproduction of the **method** of *ToolACE* (Liu et al., arXiv
[2409.00920](https://arxiv.org/abs/2409.00920)): a synthetic
tool-calling / function-calling **data-generation** pipeline. Given an API pool,
it produces a JSONL dataset of verified, multi-turn tool-calling dialogs.

> **Scope.** This repo implements the paper's *method* — §2.1–2.3 and Appendix B
> (the rule set). Experiments, benchmarks, ablations, and training
> hyper-parameters (§3, Appendix C / Table 5) are **out of scope** (method only).

## What it builds

A JSONL dataset of verified multi-turn tool-calling dialogs, produced by six
algorithms wired in order by the driver (`pipeline.py`):

| Algorithm | Paper | Module |
|---|---|---|
| **Alg-1** Tool Self-Evolution Synthesis (TSS) | §2.1 | `tss/` |
| **Alg-2** Multi-Agent Dialog Generation | §2.2.1 | `sdg/multi_agent.py`, `sdg/agents.py` |
| **Alg-3** Data Complexity Evaluation (Eq. 1, LOCAL evaluator) | §2.2.2 | `sdg/complexity.py` |
| **Alg-4** Self-Guided Complication (G4 loop) | §2.2.3 | `sdg/complication.py` |
| **Alg-5** Rule Verification (Appendix B / Table 4) | §2.3 + App. B | `dlv/rules/`, `dlv/rule_verifier.py` |
| **Alg-6** Model Verification (3 LLM experts) | §2.3 | `dlv/experts/`, `dlv/model_verifier.py` |

The driver owns the Step-G4 self-guided-complication loop (Alg-2 → Alg-3 → Alg-4
regenerate-and-rescore) and the Alg-5 → Alg-6 verification cascade.

## Engine split (reproduction directive — `addendum.md`)

Two distinct engines, per the user reproduction directive:

| Component | Engine | Default |
|---|---|---|
| All generation + verification LLMs (Alg-1 / Alg-2 / Alg-4 / Alg-6) | OpenAI-compatible API | `deepseek-v4-flash` |
| Eq. 1 complexity evaluator 𝓜 (Alg-3) | **LOCAL** `transformers` model | `Qwen/Qwen3-0.6B` |

Eq. 1's per-token log-likelihoods `log p(t_i | x, t_<i)` require an exact local
forward pass, so Alg-3 loads 𝓜 with `transformers` (`AutoModelForCausalLM` +
`AutoTokenizer`) and computes the mean NLL of the response span directly — it
does **not** route through the OpenAI-compatible endpoint.

## Architecture

The package is three phases wired by one driver. `pipeline.py` is **pure
orchestration** — it owns the control flow but implements no algorithm itself;
each `Alg-X` has exactly one *Implemented-in* owner module under `tss/`,
`sdg/`, or `dlv/`. Control + data flow for one run:

```
          CLI  (run.py: flags + env -> PipelineConfig)
           │
           ▼
   ToolACEPipeline.run()   ◄── pipeline.py  (orchestration only;
           │                  owns the Step-G4 loop and the Alg-5→Alg-6 cascade)
           │
   ┌───────┴─────────────── PHASE 1 — TSS (Alg-1, §2.1) ───────────────────┐
   │  raw_docs ─► S1 Speciation (tss/speciation.py)                          │
   │                │  └─► API context tree (tss/api_context_tree.py)        │
   │                ▼                                                        │
   │            S2 Adaptation  (tss/adaptation.py)   sample a subtree/API    │
   │                ▼                                                        │
   │            S3 Evolution   (tss/evolution.py)   ─► new ApiDef ──┐        │
   └───────────────────────────────────────────────────────────────┼────────┘
                                                                    │
   ┌───────┴─────────────── PHASE 2 — SDG (Alg-2/3/4, §2.2) ──────────────┐
   │  per dialog (type ∈ {single, parallel, dependent, non_tool_use}):     │
   │                                                                       │
   │    A0 sample k APIs (sdg/api_sampler.py) ◄────────────────────┘ pool  │
   │     │                                                                 │
   │     ▼   Step-G4 loop (in pipeline.py, bounded by MAX_COMPLICATION_ROUNDS):
   │   Alg-2 multi_agent.py :  UserAgent ⇄ AssistantAgent(vote) ⇄ ToolAgent │
   │     │   (the three agents share the ONE OpenAI-compatible LLMClient)   │
   │     ▼                                                                 │
   │   Alg-3 complexity.py  [LOCAL transformers 𝓜, Eq. 1] ─► guidance{}     │
   │     │   in_range? ── yes ──► break                                    │
   │     │            └─ no ── Alg-4 complication.py rewrites user instr ──►│
   │     ▼                          (regenerate whole dialog; loop)        │
   │   candidate DialogSample  (keep last, carry loss / in_range)          │
   └───────┬───────────────────────────────────────────────────────────────┘
           ▼
   ┌───────┴─────────────── PHASE 3 — DLV (Alg-5 then Alg-6, §2.3) ────────┐
   │   Alg-5 rule_verifier.py   (NO LLM — structural):                     │
   │      R1 api_definition · R2 executability · R3 dialog_correctness ·   │
   │      R4 consistency                                                    │
   │     │  any rule fails ──► drop                                         │
   │     ▼                                                                  │
   │   Alg-6 model_verifier.py (LLM experts, JSON mode, CONJUNCTIVE):      │
   │      M2 hallucination · M3 consistency · M4 tool_response + auxiliary │
   │     │  any aspect fails ──► drop                                       │
   │     ▼                                                                  │
   │   verified DialogSample ──► dataset.jsonl   (+ human-oversight pass)  │
   └────────────────────────────────────────────────────────────────────────┘
```

**Layering & ownership**

- **Three packages ↔ three phases.** `tss/` = Alg-1 (synthesis), `sdg/` =
  Alg-2/3/4 (generation under complexity guidance), `dlv/` = Alg-5/6
  (verification). The phase→module table is in [*What it builds*](#what-it-builds);
  the file-level map is in [*Repository layout*](#repository-layout).
- **One orchestration entry point, no algorithm in the driver.** `pipeline.py`
  owns the Step-G4 loop (`Alg-2 → Alg-3 → Alg-4` regenerate-and-rescore) and
  the `Alg-5 → Alg-6` cascade, but by the symmetry rule it names no `Alg-X` —
  every algorithm lives in its owner module. `run.py` is a thin CLI shell that
  parses flags+env into a `PipelineConfig` and calls the driver.
- **One shared generation client.** Every LLM call in Alg-1, Alg-2, Alg-4, and
  Alg-6 goes through a single `LLMClient` (default `deepseek-v4-flash`,
  OpenAI-compatible). The DLV experts additionally request `response_format=
  json_object` with best-effort fallback, so JSON parsing is robust.
- **One LOCAL engine boundary.** The Alg-3 evaluator 𝓜 is the *only* component
  off the OpenAI-compatible path — `transformers` loads it once, shared by
  Eq. 1 (Alg-3) and the R3.2 token-length rule (Alg-5). It is imported lazily
  so merely importing the package never pulls `torch`.
- **Typed contracts between phases.** `schemas.py` (`ApiDef`, `Turn`,
  `ToolCall`, `DialogSample`, `ComplexityGuidance`, `Verdict`) is the in-memory
  representation every artifact flows as; the persisted form is the JSONL in
  [*Output*](#output).
- **Single source of truth for inferred scalars.** Every paper-silent knob
  (temperatures, vote counts, retry bounds, turn budgets, rule thresholds) is a
  named, env-overridable constant in `config.py`, each annotated
  `[INFERRED — <basis>, §X line Y]` (see [*Caveats*](#caveats-honest)).

## Install

Python 3.10+, then:

```bash
pip install "openai>=1" "transformers>=4" torch jsonschema regex
```

The first run downloads the local evaluator (`Qwen/Qwen3-0.6B` by default) via
`transformers`; ensure you have disk + network for that one-time pull.

## Configure

The generation endpoint is OpenAI-compatible. Backend settings resolve with
this precedence (highest first): **CLI flag > environment variable > built-in
default** (the defaults live in `src/toolace/config.py`).

The API key is **never** committed — supply it via the `OPENAI_API_KEY` env var
(or the `--api-key` flag). Export your backend settings, or pass them as flags:

```bash
export OPENAI_API_KEY=sk-...            # required for any real run
export OPENAI_BASE_URL=https://...      # OpenAI-compatible endpoint (default: https://api.deepseek.com)
# optional overrides:
# export TOOLACE_MODEL=deepseek-v4-flash
# export TOOLACE_EVALUATOR_MODEL=Qwen/Qwen3-0.6B   # or a local checkpoint dir
```

> **Verify the model id your key serves.** The default `deepseek-v4-flash` was
> used end-to-end against `https://api.deepseek.com` for this reproduction; if
> your key serves a different id, pass it with `--model <id>` (or `TOOLACE_MODEL`).
> The Alg-3 evaluator (`Qwen/Qwen3-0.6B`, or whatever `TOOLACE_EVALUATOR_MODEL`
> points at) is separate and always local — it does not use this endpoint.

## Run

Run as a module from the `papers/ToolACE/` directory. The package lives under
`src/`, so put it on the path with `PYTHONPATH=src`.

```bash
# A run executes the full data-construction pipeline TSS -> SDG -> DLV (Sec. 2):
#   TSS (Alg-1)      synthesize the API pool from raw docs (stage 1)
#   SDG (Alg-2/3/4)  generate dialogs under complexity guidance
#   DLV (Alg-5/6)    rule + model verification, persist survivors
# `--raw-docs` is the faithful entry point: TSS is pure synthesis and needs no
# real APIs (Sec. 2.1 line 27 — "Instead of relying on public APIs").

# 1) Full pipeline from raw docs (TSS synthesis -> SDG -> DLV). NOTE:
#    --target-api-count / --n-dialogs do NOT bound TSS speciation cost — only
#    the tree-depth / children caps do — so set them for any non-tiny run:
TOOLACE_MAX_TREE_DEPTH=4 \
TOOLACE_MAX_CHILDREN_PER_NODE=16 \
PYTHONPATH=src python -m toolace \
  --raw-docs examples/raw_docs.json \
  --target-api-count 1000 \
  --n-dialogs 1000 \
  --out dataset.jsonl

# 2) Shortcut: skip TSS (stage 1) by loading a cached API pool from a prior run:
PYTHONPATH=src python -m toolace \
  --api-pool pool.json \
  --out dataset.jsonl

# 3) Faithful Alg-3 complexity-evaluation run (calibrated suitable range,
#    Sec. 2.2.2 line 100). The OpenAI-compatible key must be in the env
#    (OPENAI_API_KEY); every generation/verification call goes through it.
#      --prior            calibration dataset (JSONL of DialogSample). Alg-3
#                         measures 𝓜's mastered vs too-hard splits off it and
#                         derives the real [lower, upper] range, instead of the
#                         approximate FALLBACK_RANGE_QUANTILES used when omitted.
#      --evaluator-model  LOCAL checkpoint of 𝓜 (default Qwen/Qwen3-0.6B
#                         downloads on first use). The range is valid ONLY for
#                         the 𝓜 it was measured under, so always pair --prior
#                         with the SAME --evaluator-model you intend to tune.
#    Where does prior.jsonl come from? Reuse any earlier run's verified output
#    (e.g. a smoke dataset.jsonl) as a quick prior; for the paper's faithful
#    path it should span varied complexity (Sec. 2.2.2 line 100). Supply a
#    finetune_fn hook in config for the true "remains-high-after-fine-tuning"
#    too-hard split; without it Alg-3 uses the documented [APPROXIMATION]
#    (a pre-tuning quantile).
TOOLACE_EVALUATOR_MODEL=models/Qwen3.5-0.8B \
PYTHONPATH=src python -m toolace \
  --api-pool pool.json \
  --evaluator-model models/Qwen3.5-0.8B \
  --prior prior.jsonl \
  --out dataset.jsonl

# 4) Smoke run (tiny, debug logging, reproducible; bundled 4-API pool):
PYTHONPATH=src python -m toolace \
  --api-pool examples/sample_pool.json \
  --n-dialogs 4 --out smoke.jsonl --log-level DEBUG --seed 0
```

A tiny valid sample pool is bundled at `examples/sample_pool.json` (4 APIs) so
you can run a real smoke test immediately:

```bash
PYTHONPATH=src python -m toolace \
  --api-pool examples/sample_pool.json \
  --n-dialogs 4 --out smoke.jsonl --log-level DEBUG --seed 0
```

Key flags (see `python -m toolace --help` for all):

| Flag | Default | Notes |
|---|---|---|
| `--api-pool PATH` | — | Cached pool (JSON list); skips TSS. |
| `--raw-docs PATH` | — | TSS Speciation seed (stage 1): raw API docs (JSON list of strings or plain text), Sec. 2.1 line 54. Sufficient alone — runs the full TSS→SDG→DLV pipeline; TSS self-bootstraps the Evolution buffer by pure synthesis (Step S1.5). Bundled sample: `examples/raw_docs.json`. |
| `--real-apis PATH` | — | OPTIONAL auxiliary admittance of extra API defs into the pool + Evolution buffer. The paper's main flow is PURE synthesis from `--raw-docs` (it mentions real APIs only in passing, Sec. 2.1 line 50, with no method or split), so this flag is NOT needed for a faithful run. |
| `--prior PATH` | — | Alg-3 calibration prior (JSONL of `DialogSample`); omits → fallback range. |
| `--model`, `--base-url`, `--api-key` | `deepseek-v4-flash` / env / env | OpenAI-compatible endpoint. |
| `--evaluator-model` | `Qwen/Qwen3-0.6B` | LOCAL Eq. 1 evaluator. |
| `--supports-n` / `--no-supports-n` | auto-probe | Force server-side `n` support (Alg-2 vote). |
| `--n-dialogs N` | `25000` | Target dialogs to generate + verify. |
| `--target-api-count N` | `26507` | TSS synthesis target pool size. |
| `--out PATH` | `toolace_dataset.jsonl` | Output JSONL path. |
| `--seed N` | random | Reproducible dialog-type sampling. |

## Output

Each line of the output JSONL is one verified dialog (`DialogSample.to_json()`):

```json
{
  "api_pool_subset": [ { "name": "...", "description": "...", "parameters": {...}, "required": [...], "returns": {...} } ],
  "system_prompt": "...",
  "dialog": [
    { "role": "user", "content": "..." },
    { "role": "assistant", "content": "Calling tool(s): get_weather", "tool_calls": [ { "api_name": "get_weather", "params": {...} } ] },
    { "role": "tool", "content": "...", "tool_responses": [ {...} ] },
    { "role": "assistant", "content": "<summary of tool feedback>" }
  ],
  "dialog_type": "single | parallel | dependent | non_tool_use",
  "guidance": { "loss": 2.341, "in_range": true, "too_simple": false, "too_complex": false, "range": [1.1, 3.0] }
}
```

`guidance.loss` is the Eq. 1 complexity `H_𝓜(x, y)` (mean per-token NLL of the
assistant response under the local evaluator 𝓜); `in_range` flags whether it
falls in the calibrated suitable-complexity range (used for downstream
complexity stratification, §3.3.2).

## Repository layout

```
papers/ToolACE/
  README.md            this file
  paper.md             parsed paper (ground truth for the audit)
  addendum.md          user reproduction directive (engine split, prompt policy)
  plan.md              implementation plan (navigation aid)
  .verify/             static-audit verdicts (plan + integration)
  src/toolace/
    config.py          all inferred constants + PipelineConfig (single source of truth)
    llm_client.py      OpenAI-compatible client (deepseek-v4-flash) for Alg-1/2/4/6
    schemas.py         ApiDef / Turn / ToolCall / DialogSample / ComplexityGuidance
    api_pool_io.py     API-pool + context-tree persistence
    pipeline.py        end-to-end driver (TSS -> SDG -> DLV); owns the G4 loop
    run.py             CLI entry point  <-- run module
    __main__.py        enables `python -m toolace`
    tss/               Alg-1 (api_context_tree, speciation, adaptation, evolution, synthesis)
    sdg/               Alg-2/3/4 (agents, multi_agent, complexity, complication, prompts)
    dlv/               Alg-5/6 (rules/, experts/, rule_verifier, model_verifier)
```

## Verification

Two static subagent audits gate the implementation (fresh-audit, one file per
iteration, code-vs-paper verdicts):

| Artifact | Outcome |
|---|---|
| `.verify/plan-verify-iter-1.md` | **PASS** — 0 blockers |
| `.verify/integration-review-iter-2.md` | **PASS** — 0 blockers, 9 method anchors covered |

## Caveats (honest)

- **Reconstructed prompts.** Appendix F ("Prompting Templates") contains only
  benchmark examples, not the real agent prompts. Per `addendum.md` D2, every
  agent prompt is reconstructed from the paper's own prose and annotated
  `[INFERRED from §X, line Y]`. They run end-to-end; only their exact wording is
  inferred.
- **Evaluator size.** Eq. 1 defaults to `Qwen3-0.6B` — the paper's "LLM to be
  tuned" is larger, so complexity is calibrated to a 0.6B's capacity. Point
  `--evaluator-model` at a different local checkpoint if you have one.
- **Calibration prior.** Without `--prior`, Alg-3 uses
  `FALLBACK_RANGE_QUANTILES` (an approximate range) instead of the faithful
  calibrated bounds.
- **Human oversight.** §2.3 line 110 requires that verified results "are all
  overseen by human experts." That is a manual review pass over the output JSONL
  — flagged in the run log, not automated.
- **Paper-silent scalars** (temperatures, vote counts, retry bounds, turn
  budgets, rule thresholds) are inferred faithful defaults, each annotated at its
  definition in `config.py` with `[INFERRED — <basis>, §X line Y]`, and kept
  configurable.
