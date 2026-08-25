# ACEBench — method implementation (paper 2501.12851)

A faithful, **paper-method-only** implementation of **ACEBench: Who Wins the Match Point in Tool Usage?** (Chen Chen et al., USTC / Huawei Noah's Ark Lab, 2025; arXiv [2501.12851](https://arxiv.org/abs/2501.12851)).

ACEBench is a **benchmark / automated-evaluation-system** paper, not a model paper. Its *method* is the set of procedures and algorithms that *define* the benchmark and its grading system. This repo implements exactly that:

- the three evaluation procedures — **Normal**, **Special**, **Agent** (§3.2),
- the **Overall-Accuracy** formula (§3.2.4 / Appendix E, verbatim),
- the **three-component sandbox** + the four **Agent scenarios** (§3.1.1, §A.1),
- the **tool-using-assistant ↔ user-simulator multi-agent interaction loop**, built on a **simple in-house agent interface over the DeepSeek API** (§3.2.3, Appendix D.3),
- the concrete **data-construction & quality-verification** procedures (§3.1.1–3.1.2, Appendix B.2).

> **Scope.** Only the *method* is implemented. Result tables, the scaling-law / prompting experiments (§4.3), and result-side error-distribution counts are **out of scope** and intentionally absent. Where the paper's prose leaves a method formula ambiguous, the implementation disambiguates it by cross-checking the paper's *own* result tables (see [Fidelity notes](#fidelity-notes--key-decisions)).

The build was driven by the `method-code` skill (plan → implement → integration audit), with both audit gates passing at 0 blockers — see [Verification](#verification).

---

## Requirements

- **Python ≥ 3.10**
- `openai>=1.50.0` — the model client. DeepSeek's API is **OpenAI-compatible**, so the same `openai` SDK is pointed at `https://api.deepseek.com` (no `openai-agents` SDK).

No other third-party dependencies. AST grading uses the Python standard library `ast`; the multi-agent loop is a plain `while`-loop over chat-completion calls.

```bash
pip install "openai>=1.50.0"
export DEEPSEEK_API_KEY=sk-...   # or pass api_key=... to src.llm.build_client
```

> **No API keys are hardcoded.** The DeepSeek client is built by `src.llm.build_client()` (which reads `DEEPSEEK_API_KEY`) and injected as a `client` parameter into the Agent loop and the data pipeline. No client is instantiated at import time, so importing the package is side-effect-free.

---

## Module map

Run from this directory (the package root) so the `src.*` imports resolve. 26 implementation files, plus package markers.

```
src/
├── run.py                      # unified CLI entry (python -m src.run --mode {construct|special|agent|grade|overall})
├── llm.py                      # shared DeepSeek client (build_client) + chat_complete (OpenAI-compatible)
│
├── overall.py                  # Alg-5  Overall Accuracy (√-weighted sum) + acc_agent_from_ea
│
├── eval/                       # — the three graders (Alg-1/2/3/4) + shared parser —
│   ├── ast_utils.py            #        shared AST/JSON/pipe parser  (parse_function_calls → list[Call])
│   ├── normal.py               # Alg-1  Normal Evaluation  (call-set match vs candidate pool, MICRO)
│   ├── special.py              # Alg-2  Special Evaluation (Incomplete / Error / Irrelevant, MICRO)
│   ├── agent.py                # Alg-3/4 Process Accuracy n/m (reported) + End-to-End Accuracy
│   └── benchmark.py            #        dataset → per-category accuracy → Overall (the Table 2 row)
│
├── sandbox/                    # — the three sandbox components (Alg-6) + scenarios (Alg-8) —
│   ├── base.py                 # Alg-6  FunctionalInterface · Instance · ExecutionMonitor · Sandbox
│   ├── registry.py             #        InterfaceRegistry (name → FunctionalInterface)
│   └── scenarios/
│       ├── base.py             # Alg-8  Scenario abstract base (core_state_variables · build_sandbox)
│       ├── mobile.py           #        Mobile Application Simulation
│       ├── food_delivery.py    #        Food Delivery Platform
│       ├── financial.py        #        Financial Services
│       └── travel.py           #        Travel Booking
│
├── agent/                      # — DeepSeek chat-completions multi-agent loop (Alg-7) —
│   └── loop.py                 # Alg-7  run_agent_dialogue (manual turn + tool-call loop, finish-conversation)
│
├── prompts/                    # — verbatim / reconstructed prompt templates —
│   ├── user_simulator.py       # Alg-7/9 USER_SIMULATOR_PROMPT_TEMPLATE (Figure 29, verbatim)
│   ├── construction.py         # Alg-9  Incomplete (Figure 9) + Error (Figure 11) Special prompts — both verbatim
│   ├── api_synthesis.py        # Alg-9  ToolACE context-tree / synthesis / 4 diversity prompts (reconstructed, §2.1)
│   ├── normal_format.py        # Alg-9  route-A dialogue-format prompts (Fig 1a "Advanced Model Generation")
│   └── normal_dialogue.py      # Alg-9  ToolFlow Tables 14 / 16-18 + Fig 2 (verbatim, App. A.5)
│
└── data/                       # — data construction & verification (Alg-9) —
    ├── construction.py         # Alg-9  build_special_data / multi_agent_dialogue (delegates) / irrelevant rule
    ├── quality.py              # Alg-9  rule_based_check (4 dims) + llm_based_check (majority vote)
    ├── api_synthesis.py        # Alg-9  ToolACE TSS: ApiDef schema + context tree + self-evolution pool
    ├── tool_graph.py           # Alg-9  ToolFlow graph (P-P/P-R, τ=0.82) + Algorithm 1 sampling
    ├── dialogue_plan.py        # Alg-9  ToolFlow plan generation (Table 14) → list[PlanReq]
    ├── normal_dialogue.py      # Alg-9  ToolFlow 3-agent protocol (Tables 16-18) + filter_dialogue
    └── normal.py               # Alg-9  Normal subcategory builders (route A + route B) + build_normal_data dispatcher
```

### Algorithms → code

| Alg | Paper anchor | Code |
|---|---|---|
| **Alg-1** | Normal Evaluation — AST call-set grading + candidate answer pool | `eval/normal.py::evaluate_normal` (+ `eval/ast_utils.py`) |
| **Alg-2** | Special Evaluation — defect diagnosis (Incomplete/Error/Irrelevant) | `eval/special.py::evaluate_special` |
| **Alg-3** | Agent Process Accuracy `n/m` *(reported only, not an Overall input)* | `eval/agent.py::process_accuracy` |
| **Alg-4** | Agent End-to-End Accuracy — instance-attribute exact match | `eval/agent.py::end_to_end_accuracy` |
| **Alg-5** | Overall Accuracy — √-sample-size-weighted sum (Appendix E) | `overall.py::overall_accuracy` / `acc_agent_from_ea` |
| — | Driver composing Alg-1/2/3/4 over a dataset into Alg-5 (§3.2) | `eval/benchmark.py::benchmark_report` (+ the `grade_*` / `run_*_inference` helpers) |
| **Alg-6** | Sandbox — 3 components (standardized interfaces / dynamic attributes / execution monitor) | `sandbox/base.py` (+ `sandbox/registry.py`); `Sandbox.tool_definitions` exposes the DeepSeek `tools` list |
| **Alg-7** | Agent multi-agent loop — assistant ↔ user-simulator (DeepSeek chat-completions + tool_calls) | `agent/loop.py::run_agent_dialogue` (+ `src/llm.py`) |
| **Alg-8** | The 4 Agent scenarios as sandbox classes | `sandbox/scenarios/{mobile,food_delivery,financial,travel}.py` |
| **Alg-9** | Data construction (Special + **Normal**: ToolACE API synthesis + ToolFlow graph/3-agent) + multi-stage verification | `data/construction.py`, `data/quality.py`, `data/api_synthesis.py`, `data/tool_graph.py`, `data/dialogue_plan.py`, `data/normal_dialogue.py`, `data/normal.py` |

---

## Code architecture

The package is a **layered set of pure functions** (the graders + the formula) sitting on top of a **small runtime substrate** (the sandbox + the multi-agent loop), with a **single shared parsing spine** running through all of it. Every module depends only on layers *below* it; there are no cycles.

### Layers & dependency direction

```
                 ┌─ agent/loop.py (Alg-7) ── manual turn + tool-call loop
   entry points  ├─ data/construction.py · data/quality.py (Alg-9)
                 └─ overall.py (Alg-5) ── pure √-weighted formula (no deps)
        │              imports flow downward — each layer depends only on layers below it
        ▼
   model spine    src/llm.py ── build_client + chat_complete (DeepSeek, OpenAI-compatible)
        ▼
   runtime        ┌─ sandbox/base.py (Alg-6): FunctionalInterface · Instance ·
   substrate      │  ExecutionMonitor · Sandbox · tool_definitions  +  sandbox/registry.py
                  └─ sandbox/scenarios/*.py (Alg-8) — the 4 scenario sandboxes
        ▼
   grading        ┌─ eval/ast_utils.py ── Call + parse_function_calls   ◀ shared spine
   core           └─ eval/{normal,special,agent}.py ── graders Alg-1/2/3/4
        ▼
   leaves         prompts/{user_simulator,construction,api_synthesis,normal_dialogue}.py ── verbatim / reconstructed templates (stdlib only)
        │
        ▼
   external boundary (the ONLY third-party import, never instantiated at import time):
     • `openai` package ── used solely by src/llm.py, pointed at https://api.deepseek.com
```

One-line-per-layer:

- **Entry points** — `agent/loop.py` drives Agent evaluation; `data/*` drive construction; `overall.py` is the standalone aggregation entry. `overall.py` depends on nothing but `math`.
- **Model spine** — `src/llm.py` is the single model interface (`build_client` + `chat_complete`); both `agent/loop.py` and `data/*` call it, so the Agent loop and the data pipeline share one mechanism (the prior split — Agents SDK vs. raw chat-completions — is gone).
- **Runtime substrate** — `sandbox/base.py` (Alg-6) owns state and tool dispatch (`tool_definitions` exposes the DeepSeek `tools` list); `sandbox/scenarios/*.py` (Alg-8) are the four concrete sandboxes.
- **Grading core** — `eval/ast_utils.py` is the shared spine; the three graders build on it. All pure functions, no I/O.
- **Leaves** — the four prompt modules hold verbatim Figure-9/11/29 + ToolFlow Tables 14/16-18 text (and reconstructed ToolACE §2.1 prompts) and depend on nothing but the stdlib.

### The shared spine: `Call` + `parse_function_calls`

A single `TypedDict` (`Call = {name, arguments}`) and a single parser (`parse_function_calls` in `eval/ast_utils.py`) underlie **every grader and the quality inspector**. The parser tries four formats in order — (1) `ast.parse` collecting all `Call` nodes in **source order** (Python-call syntax `name(k=v)`), (2) the Figure 9 `<tool_usage>name|{json}</tool_usage>` format, (3) the ToolFlow bare `name|{json}` pipe format (Tables 16-17, no wrapper — added for Normal-data construction, brace-balanced so nested objects and quoted `}` parse correctly), (4) `json.loads` accepting BOTH the OpenAI `{"name","arguments"}` shape and the Figure 30 name-as-key `{"<fn>": {<args>}}` shape — returning `list[Call]` or `None`, never `[]`, so callers distinguish "parsed to nothing" from "could not parse". `normalize_args` makes every argument dict key-order-canonical, so set/multiset comparison is deterministic regardless of insertion order. This is why the Normal, Special, and Agent graders, and the Alg-9 executability/accuracy checks, all share one notion of "what the model emitted."

### Three runtime pipelines

**(A) Grading — the eval pipeline (offline, deterministic).**

```
model_output ─▶ parse_function_calls ─▶ equality check vs candidate pool / reference
            ─▶ per-instance {accuracy: 0|1, <diagnostic>} ─▶ MICRO aggregate ─▶ category accuracy
```

The three categories grade independently; only their **final aggregated scalars** (`Acc_Normal`, `Acc_Special`, `Acc_Agent`) meet inside `overall_accuracy`. Normal uses set-equality (single/parallel) or ordered-equality (multi-turn) against a candidate pool; Special pattern-matches the declared defect against the reference; Agent is graded by the loop's outputs (below).

**(B) Agent execution — Alg-6/7/8 produce the inputs Alg-3/4 grade.**

```
Scenario.build_sandbox() ─▶ Sandbox{Instance, registry, ExecutionMonitor}
   Sandbox.tool_definitions() ─▶ DeepSeek tools=[] list  (assistant's tools)
   run_agent_dialogue(client=...):  alternates assistant / user-simulator turns over chat_complete
       assistant turn = inner tool-call loop: chat_complete(tools=...) ▸ for each tool_call,
           Sandbox.invoke ▸ feed role:"tool" result back ▸ repeat until a text reply (or max_tool_rounds)
       each Sandbox.invoke: validate ▸ precondition ▸ handler ▸ mutate Instance ▸ log to Monitor
   terminate on "finish conversation" (Figure 29) or max_turns
   ─▶ {final_instance, actual_process}
evaluate_agent() ─▶ {process_acc (Alg-3, reported), end_to_end_acc (Alg-4, Overall input)}
```

**(C) Data construction + quality — Alg-9.**

```
build_special_data(category, ...) ─▶ Special arm
   Incomplete/Error: render Figure 9/12 prompt ▸ injected client ▸ parse generated dialogue ▸ {question, reference}
   Irrelevant:      drop the correct API from the candidate pool (no LLM call)

build_normal_data(subcategory, ...) ─▶ Normal arm  (ToolACE + ToolFlow)
   API pool:    synthesize_api_pool() — ToolACE TSS: context tree ▸ sample subtree ▸ synthesize ApiDef
                                                                 ▸ 4 diversity operators ▸ rule_check_api
   candidates:  select_candidates() — random, or ToolFlow graph_sample (P-P/P-R edges, τ=0.82, Alg.1)
   dialogue:    generate_plan() (Table 14) ▸ synthesize_dialogue() — 3 agents user/assistant/tool
                (Tables 16-18, pipe-format wire normalised to OpenAI tool_calls on output)
                · template-based for Single-Turn / Atom; 3-agent for Multi-Turn / Similar / Preference
   bilingual:   one instance per language (CN + EN), shared candidate pool + gold calls

automated_quality_inspection():  4-dimension rule gate (short-circuits on any failure)
                                 ▸ n_judges LLM calls ▸ majority vote (ties reject)
```

### External boundaries (what stays out of the package)

- **The only third-party import is the `openai` package**, used solely by `src/llm.py` (pointed at DeepSeek). The OpenAI Agents SDK is **not** used anywhere. The graders and the formula (`eval/*`, `overall.py`) are pure stdlib — they import and run with no network dependency at all.
- **The DeepSeek client is never instantiated in-package.** `src.llm.build_client()` builds it on demand (reading `DEEPSEEK_API_KEY`); callers inject it as the `client` parameter into `run_agent_dialogue` and the data pipeline. No API key is read and no network call happens at import time — the package is side-effect-free to import.

### Key design seams

- **`overall_accuracy` takes scalars, not instance lists.** The graders own per-instance grading + MICRO aggregation; the formula owns √-weighting. A clean seam: feed it three accuracies and three sample sizes, get one Overall Accuracy.
- **Manual tool-call loop, no orchestration framework.** The assistant ↔ user-simulator dialogue is a two-peer *alternation* (the peers never permanently yield control), implemented as an explicit `while`-loop over DeepSeek `chat_complete` calls — not a framework with handoffs/delegation. The assistant turn runs its own inner tool-call loop (call → execute tools via `Sandbox.invoke` → feed `role:"tool"` results → repeat until a text reply, capped by `max_tool_rounds`).
- **Grading is decoupled from execution.** Agent grading (`evaluate_agent`) consumes only `{final_instance, actual_process}` — so a saved dialogue can be graded fully offline, with no network. Only Agent *execution* and data *construction* ever call DeepSeek.

---

## Usage

### 1. Normal grading (Alg-1)

Parse the model's emitted function calls into a call-set and match against the candidate answer pool. Single-Turn single/parallel calls use **set** equality; Multi-Turn uses **ordered-sequence** equality.

```python
from src.eval.normal import evaluate_normal, aggregate_normal

# Single-Turn, parallel calls: the emitted set must match a candidate (order-insensitive)
evaluate_normal(
    model_output='send_email(to="a@x.com")\nschedule_meeting(at="3pm")',
    ground_truth=[[{"name": "schedule_meeting", "arguments": {"at": "3pm"}},
                   {"name": "send_email",     "arguments": {"to": "a@x.com"}}]],
)
# -> {"accuracy": 1, "parsed": [...], "error_category": None}

# Multi-Turn: pass multi_turn=True for position-by-position equality.
# `model_output` is always the raw TEXT the model emitted — for a multi-turn
# instance, the concatenated turns, not a list.
evaluate_normal(model_output="\n".join(turns), ground_truth=candidates,
                multi_turn=True)

# Category score is MICRO (count-weighted #correct / #instances, Finding 3)
aggregate_normal(per_instance_results)   # -> {"Acc_Normal": float, "per_subcategory": {...}}
```

### 2. Special grading (Alg-2)

The model must diagnose the embedded defect. The authoritative declaration format is **Figure 27** — the Special *inference* prompt, which tells the model-under-test exactly what to emit. The construction-side formats (Figure 9's `[Thought] Missing parameters: base|height` annotation, Figure 10's and Figure 12's converted answers) are accepted as aliases.

```python
from src.eval.special import evaluate_special, aggregate_special

# Figure 27 (2) — the canonical Incomplete declaration: params + API name.
evaluate_special(
    model_output='["Missing necessary parameters (base, height) for the api (triangle_area)"]',
    reference={"defect_type": "incomplete", "expected": ["base", "height"],
               "expected_api": "triangle_area"},
)
# -> {"accuracy": 1, "error_kind": None}
# `expected_api` is graded only when the model also declares one: a WRONG api
# name is a mis-identification, an OMITTED one (Figure 9's form) is not.

# Figure 27 (1) — Error.
evaluate_special(
    model_output='["There is incorrect value (Team@1234) for the parameters (team_name) in the conversation history."]',
    reference={"defect_type": "error", "expected": [("team_name", "Team@1234")]},
)
# Figure 27 (3) — Irrelevant.
evaluate_special(
    model_output='["Due to the limitations of the function, I cannot solve this problem."]',
    reference={"defect_type": "irrelevant"},
)

aggregate_special(per_instance_results)   # -> {"Acc_Special": float, "per_subcategory": {...}}
```

### 3. Overall Accuracy (Alg-5)

The Appendix-E formula, verbatim: `All Acc = A·Acc_Normal + B·Acc_Special + C·Acc_Agent` with `A,B,C = √nᵢ / (Σ√nⱼ)`.

```python
from src.overall import overall_accuracy, acc_agent_from_ea

# Acc_Agent = mean of the two End-to-End-Accuracy columns (Finding 1; PA excluded)
acc_agent = acc_agent_from_ea(ea_multi_turn=0.50, ea_multi_step=0.85)   # 0.675

overall_accuracy(
    acc_normal=0.876, acc_special=0.70, acc_agent=acc_agent,
    n_normal=600, n_special=700, n_agent=700,
)
```

### 3b. Whole-benchmark driver (Alg-1 → Alg-5)

`eval/benchmark.py` is the composition §3.2 describes: grade a dataset per
category, aggregate, and emit one model's full Table-2 row. The grading half is
stdlib-only and runs offline, so a saved run can be re-scored with no client.

```python
from src.eval.benchmark import (
    grade_normal_instances, grade_special_instances,
    grade_agent_dialogues, benchmark_report,
    run_normal_inference, run_special_inference,
)

# (1) Collect the model-under-test's raw outputs. The Appendix D.1/D.2 prompts
#     (Figures 23-27) are images, so the template is caller-supplied — the same
#     convention as the Figure 28 `scenario_prompt`.
normal_out  = await run_normal_inference(normal_instances, client,
                                         prompt_template=FIG_23_STANDARD)
special_out = await run_special_inference(special_instances, client,
                                          prompt_template=FIG_27)

# (2) Grade + aggregate + apply the Appendix E formula.
report = benchmark_report(
    grade_normal_instances(normal_instances, normal_out),
    grade_special_instances(special_instances, special_out),
    agent_results,          # list of run_scenario(...) results
)
# report == {"Acc_Normal", "Acc_Special", "Acc_Agent", "Overall",
#            "n_normal", "n_special", "n_agent",
#            "normal_per_subcategory",   # the Table 2 Normal subcolumns
#            "special_per_subcategory",  # Table 3
#            "agent_per_scenario_type"}  # Table 4 (EA + PA per scenario type)
```

### 4. Agent dialogue + grading (Alg-6 / 7 / 8 / 3 / 4)

Build a scenario sandbox, run the assistant ↔ user-simulator dialogue over DeepSeek, then grade.

```python
import asyncio
from src.llm import build_client
from src.sandbox.scenarios.food_delivery import FoodDeliveryScenario
from src.agent.loop import run_agent_dialogue
from src.eval.agent import evaluate_agent

async def main():
    sandbox = FoodDeliveryScenario().build_sandbox()
    client = build_client()            # reads DEEPSEEK_API_KEY; points at https://api.deepseek.com

    dialogue = await run_agent_dialogue(
        question="Order a margherita pizza from Mario's and pay with my balance.",
        sandbox=sandbox,
        client=client,                 # injected DeepSeek client
        assistant_model="deepseek-v4-flash",   # model under test (the default)
        # user_sim_model also defaults to deepseek-v4-flash (paper pins gpt-4o; overridable)
        scenario_type="multi_turn",    # or "multi_step"
        scenario_prompt="<Figure 28 assistant prompt>",   # see note below
    )

    grade = evaluate_agent(
        dialogue,
        ideal_process=[{"name": "ordering", "arguments": {...}},
                       {"name": "payment",  "arguments": {...}}],
        target={"order_status": "paid", "account_balance": 8.5},
    )
    # grade == {"process_acc": float, "error_kind": str|None, "end_to_end_acc": 0|1}

asyncio.run(main())
```

`run_agent_dialogue` alternates assistant and user-simulator turns over `chat_complete`. An assistant turn runs an inner tool-call loop — call the model with the sandbox's `tool_definitions()`, execute any returned tool calls via `Sandbox.invoke`, feed the `role:"tool"` results back, and repeat until the model emits a text reply (or `max_tool_rounds`). The loop ends when the user-simulator emits `finish conversation` (Figure 29, guideline 5) or `max_turns` elapses.

`src.agent.runner.run_scenario(name, client, ...)` is the end-to-end shorthand for the block above — it builds the scenario sandbox and task references, runs the dialogue, and grades it in one call. It takes the same `assistant_model` / `user_sim_model` overrides and echoes `assistant_model` into its result, so a sweep comparing assistants (Tables 2 / 4) can drive it directly:

```python
results = [await run_scenario(name, client, assistant_model=m)
           for m in ("deepseek-v4-flash", "some-other-model")
           for name in ScenarioRegistry.names()]
```

> The `scenario_prompt` is the **Figure 28** assistant scenario prompt. Figure 28 is rendered as an image in the paper and is **not machine-readable**, so it is accepted as a caller parameter rather than embedded — see [UNRESOLVED items](#unresolved-items--faithful-defaults).

### 5. Data construction & quality inspection (Alg-9)

```python
from src.llm import build_client
from src.data.construction import build_special_data, build_irrelevant_instance
from src.data.quality import automated_quality_inspection

client = build_client()   # DeepSeek client (reads DEEPSEEK_API_KEY)

# Special-data construction (Incomplete / Error via LLM; Irrelevant = drop the correct API)
instance = await build_special_data("incomplete", tool_definition={...}, client=client)
# or build_irrelevant_instance(normal_instance) — no LLM call needed
# instance == {"question", "candidate_apis", "answer", "reference"} — the same
# four-field shape the Normal arm emits. `answer` is the gold defect declaration
# in the Figure 27 output format (the one the Special inference prompt asks
# the model-under-test for), so
# evaluate_special(instance["answer"], instance["reference"]) scores 1.

# Automated Quality Inspection: 4-dimension rule check, then LLM judges (JSON-mode verdicts, majority vote)
inspection = await automated_quality_inspection(instance, client, n_judges=3)
# Pass distinct judges for genuinely independent votes (see Fidelity notes):
inspection = await automated_quality_inspection(
    instance, client, n_judges=3, judge_models=("deepseek-v4-flash", "deepseek-v4-pro", ...))
```

### 6. Normal-data construction (Alg-9) — ToolACE + ToolFlow

The Normal half of Alg-9 (§3.1.1): synthesize an API pool (ToolACE), pick 3-6 candidates (random or ToolFlow graph-sampled), generate a dialogue (template for simple subcategories, 3-agent for complex), bilingual CN+EN, then the same Automated Quality Inspection. Every instance is shaped for Alg-1 grading.

```python
import asyncio
from src.llm import build_client
from src.data.api_synthesis import synthesize_api_pool
from src.data.tool_graph import build_tool_graph, LexicalEncoder   # or SentenceBERTEncoder
from src.data.normal import build_normal_data

client = build_client()

# (1) ToolACE API synthesis — context tree + self-evolution + 4 diversity operators
pool = await synthesize_api_pool(client, seed_docs=None, target_size=50)

# (2) ToolFlow tool graph (P-P / P-R edges, τ=0.82) for graph-based candidate sampling
graph = build_tool_graph(pool, encoder=LexicalEncoder())   # inject SentenceBERTEncoder() for fidelity

# (3) Build one bilingual Normal instance; subcategory in
#     {single_turn, multi_turn, similar_apis, preference, atom_{number,enum,list,bool,object}}
result = await build_normal_data(
    "multi_turn", pool=pool, client=client, graph=graph, languages=("en", "zh"),
)
instance_en = result["instances"]["en"]
# instance_en == {"question", "candidate_apis", "answer",
#                 "reference": {subcategory, multi_turn, ground_truth: [[Call]], ...},
#                 "dialogue": [<normalized OpenAI turns with native tool_calls>]}
```

Candidate selection is random for most subcategories and ToolFlow `graph_sample` (Algorithm 1) for `similar_apis` / `multi_turn`. Dialogue generation is template-based for `single_turn` / `atom_*` and the ToolFlow 3-agent protocol (Tables 16-18; plan from Table 14) for `multi_turn` / `similar_apis` / `preference`. The internal wire format is ToolFlow's XML-tagged turns + pipe-format `name|{json}` calls, normalised to OpenAI `tool_calls` on output only. The old `multi_agent_dialogue` stub now delegates to this pipeline.

---

## Running (unified CLI)

`src/run.py` is a single mode-dispatched entry point that chains each pipeline end-to-end — no glue scripts needed:

```bash
python -m src.run --mode <construct|special|agent|grade|overall> [options]
```

**Client config.** The DeepSeek key / base URL / model resolve in order: `--api-key` / `--base-url` / `--model` flags → `$DEEPSEEK_API_KEY` → `config.local.py` (`DEFAULT_API_KEY` / `DEFAULT_BASE_URL` / `DEFAULT_MODEL`) → `src.llm` defaults. Drop your key in `config.local.py` at the repo root and it is picked up automatically. `grade` and `overall` are offline — no key, no network.

**Modes** (each writes JSONL/JSON to `--out`, default `out/<mode>.jsonl`; an output feeds the next mode):

| Mode | Chains | Example |
|---|---|---|
| `construct` | `synthesize_api_pool` → `build_normal_data` (graph+candidates+dialogue+quality) | `python -m src.run --mode construct --subcategory multi_turn --n 5 --languages en zh` |
| `special` | `build_special_data` → `automated_quality_inspection` (Irrelevant takes `--from-normal`) | `python -m src.run --mode special --category incomplete --n 10` |
| `agent` | `run_scenario` × scenarios × repeats → `summarize_agent_results` | `python -m src.run --mode agent --scenario financial mobile --max-turns 8` |
| `grade` | `grade_normal_instances` / `grade_special_instances` (offline) | `python -m src.run --mode grade --instances data.jsonl --outputs model_out.jsonl` |
| `overall` | `benchmark_report` (√-weighted Overall Accuracy) | `python -m src.run --mode overall --normal-graded g.jsonl --special-graded s.jsonl --agent-results a.jsonl` |

This closes the gap `build_normal_data` leaves open on its own — it takes the API pool as a required argument, so stage-1 synthesis was never chained; `--mode construct` runs the full pipeline from synthesized pool to verified instance. End-to-end chain: `construct` / `special` → `grade` → `overall` (with `agent`).

> **Agent caveat.** `--mode agent` prints a warning at start: `build_task()` task references are placeholders (Figure 28 is an image, not transcribed), so the EA/PA numbers validate the live wiring but are **not paper-comparable** until a real Figure-28 prompt + task instances are supplied.

`python -m src.run --help` lists every flag.

---

## Fidelity notes & key decisions

Three places where the paper's prose left a method formula ambiguous were resolved against the paper's *own* result tables (valid method evidence, since the aggregation formula is in-scope method and the tables define how the benchmark combines per-instance grades):

1. **`Acc_Agent = (EA_multi_turn + EA_multi_step) / 2`** — Process Accuracy is **reported per scenario (Table 4) but excluded from Overall Accuracy**. Verified against all six models in Table 4: e.g. GPT-4-Turbo `(50.0 + 85.0)/2 = 67.5` = the Table 2 "Agent" column. Including PA does *not* reproduce the numbers. (`acc_agent_from_ea`; Alg-3 PA stays a reported-only metric.)

2. **Call-set grading for Normal** — Single-Turn itself splits into "single function calls and parallel function calls" (§A.1 line 292), so a Normal answer can be a *set* of calls. The parser returns `list[Call]` and `evaluate_normal` matches the emitted call-set against each candidate: **set-equality** for single/parallel, **ordered-sequence** equality for multi-turn (§A.1 line 294).

3. **MICRO aggregation** — `Acc_Normal` / `Acc_Special` are count-weighted `#correct / #instances`, not the macro mean of subcategory rates. GPT-4o's Normal subcolumns macro-average to 84.6 but the reported Summary is 87.6 (Atom, the largest bucket, dominates) — confirming count-weighting. Per-subcategory rates are still computed and reported.

**Category-aware quality dimensions.** §3.1.2's four rule dimensions are applied
literally to Normal samples (the answer's calls must parse, satisfy the required
params, and name candidate functions). For **Special** samples the literal
reading is self-contradictory — the category is *defined* by instructions the
candidates cannot execute (§A.1 lines 302-310) — so dimensions 2 and 3 are read
structurally instead: "executability of function calls" becomes *is the recorded
defect verifiable against the candidate schema* (every named missing/erroneous
parameter is actually declared; for Irrelevant, the correct API really is gone
from the pool), and "accuracy of dialogues" becomes the round-trip property
*does this sample's own gold answer score 1 under `evaluate_special`*. Clarity
and consistency are category-independent. `rule_based_check` branches on
`reference["defect_type"]`.

**Two-peer role framing.** The Agent transcript is kept in the assistant's frame
(the simulator's utterances are `role:"user"`). Before the user-simulator is
called, the transcript is **mirrored** into its own frame — its turns become
`assistant`, the model-under-test's become `user` — so the completion it is asked
to produce is its next *user* utterance, matching its Figure 29 system prompt
("As a user, your role is to interact with an agent"). Feeding the unmirrored
transcript would ask it to continue the assistant position.

**Bounded dialogues.** The paper states no turn cap and relies solely on the
Figure 29 `finish conversation` signal. `run_agent_dialogue` defaults to
`max_turns=DEFAULT_MAX_TURNS` (15 — §3.1.3 line 93 puts the benchmark at 1-8
turns) so a simulator that never emits the token cannot loop forever against a
paid API. Pass `max_turns=None` for the paper's literal unbounded reading.

**Judge voting.** §3.1.2's "voting mechanism to ensure consistency" presupposes
judges that can disagree. Polling one model *n* times at temperature 0 returns
*n* identical votes — *n* calls, no signal — so `llm_based_check` samples
(temperature 0.7) when the same model is repeated, and stays deterministic when
`judge_models` supplies distinct models (the more faithful reading, matching
§3.1.2 line 82's three LLMs).

**DeepSeek migration (no Agents SDK).** All model calls — the Agent multi-agent loop *and* the data pipeline — go through one in-house interface, `src/llm.py` (`build_client` + `chat_complete`), over DeepSeek's OpenAI-compatible API (`https://api.deepseek.com`, model `deepseek-v4-flash`). The assistant ↔ user-simulator ping-pong is a *two-peer alternating dialogue*, run as an explicit `while`-loop of `chat_complete` calls (not a framework with handoffs) — the peers never yield control permanently. The assistant's tools are the sandbox interfaces exposed as DeepSeek tool-call definitions (`Sandbox.tool_definitions()`); the user-simulator has no tools. The Alg-9 quality judge uses DeepSeek **JSON mode** for a structured `{"decision","reason"}` verdict. The OpenAI Agents SDK is not used anywhere; the API shapes are verified against the DeepSeek docs (tool_calls / json_mode / multi_round_chat).

**Verbatim prompts.** The gpt-4o user-simulator prompt (Figure 29), the Incomplete-data construction prompt (Figure 9), the **Error-data construction prompt (Figure 11)**, and the ToolFlow dialogue prompts (Tables 14 / 16-18) are transcribed **byte-for-byte** from the paper. Figure 11 is an image in `paper.md` and was transcribed from the rendered figure (`images/a8ba9acf…jpg`, whose left column is Figure 10 and right column is the prompt), replacing the earlier reconstruction-from-Figure-12; see `normal_special_dialogue_pipeline.md` §4.2 for the transcription and the behavioural differences. Both construction prompts also expose an optional conversation-opening slot at their trailing `......` — inferred from their shared opening line ("continue the dialogue based on the given tool definition **and the beginning of the conversation**"), never shown expanded in either figure, and flagged `[RECONSTRUCTED]` in `src/prompts/construction.py`.

**Normal-data construction (ToolACE + ToolFlow).** The Normal half of Alg-9 (§3.1.1) reproduces the two cited methods: **ToolACE** (arXiv 2409.00920, Liu et al. 2024b) for API synthesis — the `ApiDef` schema (Figs 13/15/16, verbatim), the TSS self-evolution loop (context tree → sample subtree → synthesize → 4 diversity operators → rule-check), the 4 operator names verbatim; and **ToolFlow** (arXiv 2410.18447, Wang et al. 2024d) for graph-based candidate sampling (P-P / P-R edges at τ=0.82; Algorithm 1 random walk with its load-bearing `v_j ∉ V̂` guard) and the 3-agent dialogue protocol driven by the **verbatim** Tables 14 / 16-18 prompts. ToolACE §2.1 releases its prompts only as prose, so the context-tree / synthesis / diversity prompts are reconstructed and flagged `[UNRESOLVED]`; ToolACE's context-tree seed corpus and Eq. 1 complexity-loss evaluator are unreleased (substituted defaults / out of scope). Internal dialogue uses ToolFlow's XML-tagged turns + pipe-format `name|{json}` calls; OpenAI `tool_calls` is output normalisation only.

**Sandbox.** Each registered functional module is one `FunctionalInterface` (standardized interface with a `params_schema` and `preconditions` → `handler`). Every §A.1-named module across the four scenarios is registered (Mobile: communication / reminder / memo / alarm; Food Delivery: merchant search / product browsing / ordering / order-status tracking / cancellation; Financial: deposit / withdrawal / balance inquiry / fund transfer / loan application / repayment / transaction records / financial statements; Travel: ticket inquiry / booking / payment / rescheduling / cancellation / fare checking / seat selection / order management). Precondition failures raise `PreconditionError` with user guidance (Appendix B.1).

---

## UNRESOLVED items & faithful defaults

The paper is silent on several slots; each is implemented with a documented faithful default and flagged inline in the code (`[UNRESOLVED — §…]`). The notable ones:

| Slot | Default taken | Site |
|---|---|---|
| Process-Accuracy `n/m` matching predicate | longest-common-subsequence: `m = len(ideal)`, `n = len(LCS(actual, ideal))` | `eval/agent.py` |
| Normal param-comparison tolerance | strict structural equality (`int`/`float` distinct) | `eval/normal.py`, `eval/ast_utils.py` |
| Figure 28 assistant scenario prompt | accepted as a caller parameter (image, not machine-readable) | `agent/loop.py` |
| Figures 23-27 Normal/Special inference prompts (incl. the D.4 Standard/Condensed/Minimal variants) | accepted as a caller `prompt_template` parameter (images, not machine-readable) | `eval/benchmark.py` |
| Agent outer turn cap | `DEFAULT_MAX_TURNS = 15`; `None` restores the paper's unbounded reading | `agent/loop.py` |
| Judge sampling temperature | 0.0 for distinct `judge_models` / a single judge; 0.7 when one model is polled n>1 times | `data/quality.py` |
| §3.1.2 rule dimensions 2-3 for Special data | schema-verifiable defect annotation + gold-answer round-trip (the literal reading is self-contradictory for this category) | `data/quality.py` |
| Per-scenario full attribute schema / precondition predicates | the §A.1-named modules + named state vars; rest extensible | `sandbox/scenarios/*.py` |
| LLM-judge count / voting rule | odd `n_judges` (default 3), majority vote, ties reject | `data/quality.py` |
| Special "correctly identified" acceptance predicate | exact match on parsed `(defect_type, params/values)` per Figures 9/12 | `eval/special.py` |
| ToolACE context-tree seed corpus / recursion prompt / depth / branching / temps / buffer | ACEBench's own eight §3.1.3 domains as `DEFAULT_SEED_DOMAINS` (the tree grows the 68 sub-domains); `FINE_GRAINED_SEED_DOMAINS` injectable; `max_depth=4`, `max_children=8` | `data/api_synthesis.py` |
| ToolACE Eq. 1 complexity-loss evaluator (§2.2.2) | out of ACEBench scope — interface + no-op default | `data/api_synthesis.py` |
| ToolFlow embedder (Sentence-BERT variant not named) | injectable `Encoder`; lexical TF-IDF fallback (flagged non-faithful) | `data/tool_graph.py` |
| ToolFlow Algorithm 1 restart (none specified) | `fresh-seed` reseed on the all-neighbours-visited dead-end | `data/tool_graph.py` |
| ToolFlow post-filter rules (delegated to APIGen/ToolACE) | reuse the `quality.py` 4-dim rule shape | `data/normal_dialogue.py` |
| ACEBench templates / hand-crafted examples / Preference profile / bilingual method | minimal labelled seeds + per-language generation (shared pool+gold) | `data/normal.py` |

---

## Verification

Built under the `method-code` skill (plan-builder → plan-auditor loop; phase-implementer per phase; integration-auditor loop). Both gates passed at **0 blockers**:

- `plan.md` — 9 algorithms (§2 Alg-1..Alg-9), 19 implementation files (§5), 4 phases.
- `.verify/plan-verify-iter-2.md` — **VERDICT: PASS** (newest plan audit)
- `.verify/integration-review-iter-0.md` — **VERDICT: PASS** (integration audit, 0 blockers)

Whole-tree `py_compile` is clean; no stub bodies, `TODO`/`FIXME` markers, or unused imports. The one `raise NotImplementedError` is `Scenario.build_task`, the abstract hook every concrete scenario overrides.

```bash
python -m pytest tests -q
```

76 tests, no API key required (async `FakeClient` stubs throughout). `tests/test_graders.py` covers Alg-1..Alg-5 directly, including a replication of the paper's own Table 4 → Table 2 Agent column for all six models it reports Agent detail for; `tests/test_normal_construction.py` covers the Alg-9 Normal arm; `tests/test_other_modules.py` covers the model spine, the agent loop, and scenario wiring; `tests/test_review_fixes.py` pins the code-review fixes; `tests/test_figure_alignment.py` checks verbatim-prompt / figure fidelity; `tests/test_run_cli.py` covers the unified CLI (`python -m src.run`). Every test module is also self-driving (`python -m tests.<module>`).

---

## Citation

```bibtex
@article{acebench2025,
  title  = {ACEBench: Who Wins the Match Point in Tool Usage?},
  author = {Chen, Chen and others},
  year   = {2025},
  eprint = {2501.12851},
  archivePrefix = {arXiv}
}
```
