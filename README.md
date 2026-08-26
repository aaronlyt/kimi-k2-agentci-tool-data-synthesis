<div align="center">

# toolsynth

**A unified framework for reproducing tool-use data-synthesis methods**

[English](README.md) | [简体中文](README.zh-CN.md)

![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![Methods](https://img.shields.io/badge/methods%20reproduced-6-brightgreen)
![API](https://img.shields.io/badge/LLM%20backend-OpenAI--compatible-orange)

Reproduces **six tool-use / task data-synthesis methods** — the **Kimi K2
agentic pipeline**, the four methods it builds on (**Self-Instruct,
AgentInstruct, ACEBench, ToolACE**), and the **Kimi K3 §4.2.2 KG-guided task
synthesis** — on one set of core abstractions: each paper is a
self-contained package over shared LLM / schema / generation /
verification / evaluation / environment components, and behavior is pinned
by golden tests.

</div>

---

## Highlights

- **6 papers, one framework** — every method lives in `toolsynth/methods/<paper>/` with its own config, pipeline, prompts and paper docs; the algorithmic machinery is shared, not duplicated.
- **Extensible by design** — adding a paper means one `MethodConfig` subclass + one `BasePipeline` subclass (plus its stages) and a single `@register_method`; the rest of the framework needs zero changes.
- **One LLM client for everything** — a single OpenAI-compatible client with retry/backoff, n-sampling fallback, JSON self-repair and reasoning-model handling; a scripted `FakeLLMClient` drives all offline tests.
- **Unified run tracing & logging** — every run records per-stage timing and `Alg-X` provenance tags to `debug/stages.jsonl`; console verbosity is one `--log-level` knob.
- **Fidelity first** — prompts and hyperparameters carry source annotations (`[paper]`, `[INFERRED]`, `[UNRESOLVED]`); paper-silent scalars stay required with no invented defaults.

## Methods

| Method | Paper | Pipeline form |
|---|---|---|
| `self-instruct` | [Self-Instruct (arXiv 2212.10560)](https://arxiv.org/abs/2212.10560) | non-linear bootstrap loop, 4 Alg modules |
| `agent-instruct` | [AgentInstruct (arXiv 2407.03502)](https://arxiv.org/abs/2407.03502) | SkillRegistry (17 skills, 3 wired) + three flows |
| `acebench` | [ACEBench (arXiv 2501.12851)](https://arxiv.org/abs/2501.12851) | single pipeline, five modes (construct / special / agent / grade / overall) |
| `toolace` | [ToolACE (arXiv 2409.00920)](https://arxiv.org/abs/2409.00920) | TSS → SDG (G4 loop) → DLV cascade |
| `k2-agentic` | [Kimi K2 (arXiv 2507.20534)](https://arxiv.org/abs/2507.20534) | 4-stage fusion pipeline, hybrid environment routing |
| `k3-kg` | Kimi K3 §4.2.2 (KG-guided task synthesis) | Phase A concept-DAG build (background thread) + Phase B–F sample → retrieve → synthesize → gate loop |

Each method ships its paper and implementation notes under `toolsynth/methods/<method>/docs/`.
The exact on-disk data formats of all artifacts (with a training-oriented comparison across methods) are documented in [docs/data-formats.md](docs/data-formats.md).

## Installation

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e .        # deps: openai>=1.50, pydantic>=2.5, httpx>=0.27, numpy>=1.26
```

API keys are never hardcoded — read from the environment:

```bash
export DEEPSEEK_API_KEY=sk-...        # or OPENAI_API_KEY (+ OPENAI_BASE_URL, TOOLSYNTH_MODEL)
```

The generation endpoint defaults to DeepSeek `deepseek-v4-flash` (a reasoning
model; `reasoning_content` is handled by the unified client). Local NLL
scoring (ToolACE Eq. 1 / k2 student model) runs a `Qwen` checkpoint forward
pass from `ToolACE/models/` and does not use the API.

## Quickstart

**CLI**

```bash
python -m toolsynth list                     # registered methods
python -m toolsynth config <method> --json   # resolved config (inspect precedence)
python -m toolsynth run <method> [flags]     # end-to-end; per-method flags: --help
python -m toolsynth run <method> --log-level DEBUG
```

**Python API**

```python
from toolsynth import AutoPipeline, list_methods
from toolsynth.cli import configure_logging

print(list_methods())      # ['acebench', 'agent-instruct', 'k2-agentic', ...]
configure_logging("INFO")  # programmatic callers configure logging themselves

# self-instruct works with all defaults; overrides are top-priority explicit params
pipe = AutoPipeline.create("self-instruct", overrides={"target": 181})
result = pipe.run()        # → RunResult
result.run_dir             # runs/<method>/<id>/ (incl. debug/stages.jsonl)
result.artifacts           # on-disk artifact paths (e.g. machine_tasks.jsonl)
result.payload             # method-defined structured result
```

**Per-method entry points**

| Method | Command |
|---|---|
| self-instruct | `python -m toolsynth run self-instruct --target 176 --seed 0 --out runs/self-instruct/machine_tasks.jsonl` (`target` counts the 175 seeds toward the pool total; default 176 is the historical small-scale run) |
| agent-instruct | `python -m toolsynth run agent-instruct --skill "Tool Use" --kind code --strategy hypothesize ...` (`--list-skills` lists all 17 skills) |
| acebench | `python -m toolsynth run acebench --mode {construct\|special\|agent\|grade\|overall} ...` |
| toolace | `python -m toolsynth run toolace --raw-docs <json> --target-api-count N --n-dialogs K --out ...`, or `--api-pool <json>` to inject a prepared API pool and skip TSS (`TOOLACE_*` env overrides supported) |
| k2-agentic | `python -m toolsynth run k2-agentic --seed <seed.json> --targets N --agents 1 --max-turns T ...` (smoke switches: `--smoke-targets-real`, `--embed-backend`) |
| k3-kg | `python -m toolsynth run k3-kg --n-tasks N --sequential --store ./kg_store --out runs/k3-kg/tasks.jsonl` (needs `EMBED_MODEL` + `SEARCH_BACKEND` in `config.local.py`; chat endpoint rides the default `LLMSettings` block) |

## Configuration

Precedence: **CLI flags / `overrides` > environment variables > root
`config.local.py` > method defaults**.

- Environment: `OPENAI_API_KEY` / `OPENAI_BASE_URL` / `TOOLSYNTH_MODEL`, plus per-field `TOOLSYNTH__<FIELD>`.
- `config.local.py` (gitignored): an `UPPERCASE = ...` key binds the same-named config field (e.g. `QWEN_STUDENT_PATH`).
- `python -m toolsynth config <method> --json` prints the fully resolved config.
- Note: `k2-agentic` has several paper-silent hyperparameters that are **required with no defaults** — supply them via CLI / overrides / `config.local.py`.
- Note: `k3-kg` retrieves from the real web — set `SEARCH_BACKEND` (a JSON web-search backend descriptor) and `EMBED_MODEL` (optionally `EMBED_BASE_URL` / `EMBED_API_KEY` for a separate embedding endpoint) in `config.local.py`.

## Architecture

```mermaid
flowchart TD
    CLI["python -m toolsynth — CLI"]
    CORE["core — AutoPipeline registry · BasePipeline/BaseStage · MethodConfig · RunContext"]
    METHODS["methods/ — one package per paper: self_instruct · agent_instruct · acebench · toolace · k2_agentic · k3_kg"]
    SHARED["llm · schemas · generation · verification · evaluation · environment"]

    CLI --> CORE
    CORE -->|"create(name, overrides)"| METHODS
    METHODS -->|reuse| SHARED
```

The kernel (`toolsynth/core`) defines four abstractions:

| Abstraction | Role |
|---|---|
| `core.MethodConfig` | one config subclass per method; unified precedence |
| `core.BasePipeline` / `BaseStage` | the abstract process: `run()` executes the assembled stage sequence; non-linear flows override `run()` |
| `toolsynth.AutoPipeline` | the method registry: `AutoPipeline.create("toolace", overrides={...})` |
| `core.RunContext` | per-run context: stage trace (`debug/stages.jsonl`), metrics, artifact registry, event streams (`ctx.append` / `ctx.metric`) |

```
toolsynth/
├── core/           # config (MethodConfig/LLMSettings), registry (AutoPipeline),
│                   #   RunContext, io, BasePipeline/BaseStage
├── llm/            # the single OpenAI-compatible client (retry/backoff +
│                   #   n-sampling fallback + JSON self-repair), embeddings
│                   #   (OpenAICompatEmbedder, separate-endpoint capable),
│                   #   FakeLLMClient, local NLL scoring (Eq. 1 reference)
├── schemas/        # canonical pydantic contracts (ToolSpec/State/Obs/Rubric/Trajectory/...)
│                   #   + ApiDef format adapters (ToolACE bidirectional / ACEBench / AgentInstruct)
├── generation/     # unified tool-call loop, user-simulator finish-token protocol,
│                   #   context tree, diversity operators
├── verification/   # DLV rule layer R1–R4, short-circuiting CompositeVerifier,
│                   #   n-judge voting, ROUGE-L filtering
├── evaluation/     # ACEBench 4-format parsing spine, EA/PA (LCS + monotonic
│                   #   matching strategies), graders, sqrt-weighted overall
├── environment/    # WorldModelSimulator (k2 6-step), ACEBench sandbox (4 scenarios),
│                   #   RealSandbox (K8s), static-response environments
└── methods/        # one package per paper: config.py + pipeline.py + algorithm
                    #   modules + docs/
```

## Logging

Two layers, one knob:

- **Human console logs** go through stdlib `logging`. `run` provides `--log-level {DEBUG,INFO,WARNING,ERROR}` (default: `$TOOLSYNTH_LOG_LEVEL` or INFO) — ToolACE pipeline progress, ACEBench stage lines (`[construct]/[agent]/...`, failures as WARNING with DEBUG tracebacks) and AgentInstruct per-seed progress (DEBUG unless `AGENTINSTRUCT_VERBOSE` / `--verbose`) all answer to this single knob. Programmatic callers use `toolsynth.cli.configure_logging("INFO")`.
- **Machine-readable run logs** are always on, independent of verbosity: every run writes per-stage timing and `Alg-X` provenance tags to `runs/<method>/<id>/debug/stages.jsonl`, plus event streams (`ctx.append`, e.g. `rollouts.jsonl`) and metrics (`ctx.metric`).

## Testing

- **Golden tests** — `tests/golden/` drives every method with a scripted `FakeLLMClient` and compares outputs against committed fixture JSON (`tests/golden/*.json`); cross-process nondeterministic fields (e.g. hash ids) are masked explicitly, and k2-agentic rollouts compare with zero masking. `k3-kg` has its own FakeOps golden (`tests/k3_kg/fixtures/tasks.jsonl`, byte-exact).
- **Full suite** — `python -m pytest tests/ -q` = core-primitive unit tests + per-method unit tests + golden tests.

Known semantic divergences between methods are parameterized explicitly, never silently merged:

- Process Accuracy: LCS (ACEBench) vs monotone ordered-subset (k2 rejection sampling) → `MatchingStrategy`;
- Diversity-operator choice: uniform non-empty subset (ToolACE) vs per-item 50% (k2) → `strategy`;
- Eq. 1 undefined (zero-token response): `None` + skip (ToolACE convention) vs `0.0` (k2); the k2 path takes `None` (documented).

## Method lineage

The Kimi K2 pipeline builds on the four methods above — every mechanism is traceable
(details in `toolsynth/methods/k2_agentic/docs/`):

- Stage 1 tool synthesis ← ToolACE TSS + Self-Instruct dedup
- Stage 2 agents & tasks ← AgentInstruct personas + ToolACE H_M
- Stage 3 trajectory generation ← ACEBench state model / user-sim + ToolACE execution
- Stage 4 quality filtering ← ToolACE DLV + Self-Instruct + ACEBench EA/PA

Kimi K3 (§4.2.2) is a separate lineage: a self-evolving hierarchical concept
DAG guides retrieval-grounded task synthesis (Knowledge QA / Coding / Vision),
borrowing WebSailor / WebShaper mechanisms — reconstruction with provenance
tags in `toolsynth/methods/k3_kg/docs/`.

## Scope & fidelity notes

- **Method-only reproduction** — no training, no benchmark numbers; "runs" means the mechanisms and wiring are correct, not paper-scale data or quality metrics.
- **Real-endpoint validated** — self-instruct, toolace and k2-agentic ran end-to-end against a real DeepSeek endpoint (`deepseek-v4-flash`, small budget, Aug 2026); ACEBench is covered by fake-client unit tests; k3-kg by its FakeOps golden (its standalone predecessor ran against real DeepSeek + local-Ollama embedding + SerpApi search endpoints).
- Agent prompts in ToolACE / k2 / ACEBench are largely rebuilt from prose (`[INFERRED]`), not verbatim restorations; paper-silent hyperparameters are `[UNRESOLVED]` and required — no invented defaults.
- `requirements.txt` is a frozen snapshot of the shared venv; `pyproject.toml` is authoritative (optional groups: `nll` / `rouge` / `embed` / `finetune` / `sandbox` / `test`).

## Roadmap

- [x] **Kimi K3 integration** — `methods/k3_kg/` (registered `k3-kg`): Phase A concept-DAG build + Phase B–F loop migrated verbatim from the standalone reproduction, with a new shared `llm/embedder.py` primitive (separate-endpoint capable) and an additive trace hook; pinned by a FakeOps golden test.
- [ ] **Unified data format** — one canonical export for all methods' artifacts (OpenAI-messages wire shape as the baseline: `tool_calls` with ids, `tool` turns paired by `tool_call_id`), plus tool-call serialization for the k2 corpus via an additive sidecar stream (historical record shapes stay pinned by golden tests). Current format families and gaps: [docs/data-formats.md](docs/data-formats.md).

## References

| Paper | Link |
|---|---|
| Self-Instruct: Aligning Language Models with Self-Generated Instructions | [arXiv 2212.10560](https://arxiv.org/abs/2212.10560) |
| AgentInstruct: Toward Generative Data Augmentation with Different Levels of Complexity | [arXiv 2407.03502](https://arxiv.org/abs/2407.03502) |
| ACEBench: Who Wins the Match Point in Tool Usage? | [arXiv 2501.12851](https://arxiv.org/abs/2501.12851) |
| ToolACE: Winning the Points of LLM Function Calling | [arXiv 2409.00920](https://arxiv.org/abs/2409.00920) |
| Kimi K2: Open Agentic Intelligence | [arXiv 2507.20534](https://arxiv.org/abs/2507.20534) |
| Kimi K3 §4.2.2: KG-guided task synthesis | reconstruction notes in [`toolsynth/methods/k3_kg/docs/`](toolsynth/methods/k3_kg/docs/) |
