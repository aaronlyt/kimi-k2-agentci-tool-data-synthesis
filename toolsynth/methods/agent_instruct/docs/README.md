# AgentInstruct — Method Implementation

A faithful implementation of the **method** of:

> **AgentInstruct: Toward Generative Teaching with Agentic Flows**
> ArXiv:2407.03502 — Parseen Farooq, Aditya Sharma, Ahmed Awadallah, Sebastian Bubeck, Vivek Suri, Victor Rühle, Saurabh Tiwary (Microsoft, 2024).

AgentInstruct is an agentic framework that turns **raw seeds** (unstructured documents / source code) into a large, diverse set of synthetic instruction–response pairs for **generative teaching**. Each seed is driven through three agentic flows — **Content Transformation → Seed Instruction → Refinement** — and the surviving pairs are accumulated into a synthetic dataset.

This repository implements the paper's **method** (the agent architecture, the three flows, the taxonomies, the Suggester‑Editor refinement, and the end‑to‑end orchestration loop). It does **not** reproduce experiments, benchmarks, or evaluation results. The agent layer runs on the plain **[`openai`](https://github.com/openai/openai-python) Python client's Chat Completions API** — there is **no** OpenAI Agents SDK dependency. Multi‑turn tool use is driven explicitly (`messages` + `tools` + `tool_calls` + `role:"tool"` results), as documented for any OpenAI‑compatible provider (e.g. [DeepSeek's tool_calls guide](https://api-docs.deepseek.com/guides/tool_calls/)). The usage below was checked against the current `openai` docs via `context7` (`/openai/openai-python`).

---

## Table of contents

1. [Scope & fidelity](#scope--fidelity)
2. [Architecture at a glance](#architecture-at-a-glance)
3. [The three case‑study skills](#the-three-case-study-skills)
4. [Repository layout](#repository-layout)
5. [Install](#install)
6. [Run from the CLI (`run.py`)](#run-from-the-cli-runpy)
7. [Quickstart](#quickstart)
8. [Provider & tool configuration](#provider--tool-configuration)
9. [Extending: register one of the 14 underspecified skills](#extending-register-one-of-the-14-underspecified-skills)
10. [Paper‑silent slots (`[UNRESOLVED]`)](#paper-silent-slots-unresolved)
11. [Algorithm → file map](#algorithm--file-map)
12. [Verification status](#verification-status)

---

## Scope & fidelity

* **In scope:** every algorithmic / architectural component of the paper's method — the generic Agent abstraction (§2), the three flows (§2, §2.1–§2.3), the verbatim taxonomies (App. A.1, App. A.2, §2.3), the Suggester‑Editor refinement (§2), the Figure‑2 orchestration loop (§2), and the 17‑skill framework (§2, Table 1).
* **Out of scope:** evaluation metrics, baselines, ablation results, and dataset statistics. This is a method implementation, not an experiment reproduction.
* **Verbatim content:** the three RC refinement goals (§2.1 line 147), the Tool‑Use refinement goal (§2.3 line 320), the API‑use system message (§2.3 lines 326–350, **including the paper's `makdown` typo**), and all taxonomy labels (App. A.1, App. A.2, §2.3) are transcribed verbatim — never paraphrased. One documented exception: the API‑use system message is transcribed verbatim as `TOOL_USE_SYSTEM_MESSAGE_TEMPLATE` but is **not** the message the runtime sends, because its markdown call format and inlined API list contradict the native `tool_calls` substrate — see [The API-use system message](#the-api-use-system-message).
* **No paid key is hard‑wired.** The model id (default `"gpt-4"`, §1 line 27) and provider (`api_key` / `base_url`) are injectable at construction; by default the `openai` client reads `OPENAI_API_KEY` from the environment. This is a fidelity requirement (the paper names no specific deployment), not a configuration choice.

The whole tree compiles cleanly (`py_compile`) and contains **zero stubs**: every paper‑silent slot is a real, documented, pluggable default (see [below](#paper-silent-slots-unresolved)), and every optional tool (search / code interpreter / calculator) raises a descriptive `RuntimeError` *at call time* — never at import.

---

## Architecture at a glance

Two views: **how a skill is assembled** (build‑time, the module composition `taxonomies → flows → skills → orchestrator`) and **how it runs** (runtime, the Figure‑2 loop).

**Build‑time — module composition.** `taxonomies/*` build the `Agent`s; `flows/*` drive them; `skills/*` bundle the flows into one `SkillFlows` per skill; `orchestrator.py` registers those bundles and runs them.

```
   orchestrator.py
   ├─ SkillRegistry class(Alg-14) ........ 17 Table-1 names; build_default_registry wires the 3 case studies
   └─ AgentInstructOrchestrator class(Alg-5)  ── runs ONE SkillFlows per call (registry.get(skill))
            │
            ▼
        SkillFlows  class(src/types.py)  ── one bundle per skill, assembled by skills/*
        ┌──────────────────────────────────────────────────────────────────────┐
        │ content_transformation │ seed_instruction │ refinement              │
        └─────────┬───────────────────────┬───────────────────┬───────────────┘
                  ▼                       ▼                   ▼
            flows/content_          flows/seed_         flows/refinement
            transformation.py       instruction.py      (RefinementFlow +
            (ContentTrans-          (SeedInstruction-    SuggesterEditorPair)
            formationFlow)          Flow)
                  │                       │                   │
                  └───────────────────────┼───────────────────┘
                                          │ each flow holds / consumes
                                          ▼
                        Agent (src/agent.py, Alg-1)  ── role + system msg (+ temperature)
                                          ▲              raw openai Chat Completions backing
                                          │ built by build_*_agents from VERBATIM data
                        ┌─────────────────┴──────────────────────────────────────┐
                        │  taxonomies/*                                          │
                        │   reading_comprehension.py ─ 9 transform + 15 question │
                        │   text_modification.py     ─ 18 task types             │
                        │   tool_use.py              ─ 7 leaf cats + API sys msg │
                        └────────────────────────────────────────────────────────┘

   skills/* (build_rc_skill / build_textmod_skill / build_tooluse_skill) do the wiring:
     each selects the right taxonomies + flows + refinement pairs → a SkillFlows bundle.
```

**Runtime — the Figure‑2 loop (Alg‑5).** For each seed the orchestrator calls the bundle's three flows in sequence and accumulates the survivors:

```
                          ┌──────────────── AgentInstructOrchestrator (§2 / Alg-5) ────────────────┐
                          │   for seed in seeds:                                                    │
                          │       transformed  = content_transformation.run(seed)   # §2 line 57    │
                          │       instructions = seed_instruction.run(transformed)  # §2 line 59    │
                          │       refined     = refinement.run(instructions)        # §2 line 61    │
                          │       dataset.extend(filter(refined))                   # §1 lines 31-32│
                          └─────────────────────────────────────────────────────────────────────────┘
                                                    │ drives one SkillFlows bundle per run
                                                    ▼
   ┌─────────────── SkillFlows (§2, Table 1) ──────────────┐
   │ content_transformation │ seed_instruction │ refinement │   ← each flow is a generic,
   └────────────────────────┴─────────────────┴────────────┘     substrate-agnostic driver over
                              ▲                                   `Agent.run(user_message) -> str`
                              │
                        ┌─────────┐  role + system message (+ optional temperature)
                        │  Agent  │  (§2 / Alg-1, line 76) — one openai chat.completions.create call per .run()
                        └─────────┘
```

* **Agent (§2 / Alg-1).** An LLM with a *role* and a *system message* ("specific role and set of instructions"), optionally with a decoding temperature. `Agent.run(user_message) -> str` issues one `client.chat.completions.create` call (`system` = the agent's instructions, `user` = `user_message`) and returns the assistant content — that single‑shot contract is the only thing the RC / Text‑Mod flows depend on. The Tool‑Use skill's multi‑turn tool‑calling conversations are driven separately through `run_tool_conversation` (same shared `Backend`), not through `Agent.run`.
* **Backend (`src.llm_client.Backend`).** One `openai.OpenAI` client + a model id, built once by `src.pipeline.configure_backend` and threaded through every builder so the whole framework reuses a single client (`resolve_backend` returns an already‑built `Backend` unchanged).
* **Taxonomies (`taxonomies/*`).** The verbatim per‑skill data that the agents are built from — RC's 9 transformation agents + 15 question types (App. A.1), Text‑Mod's 18 task types (App. A.2), and Tool‑Use's 7 leaf categories + API‑use system message (§2.3). `build_*_agents` turn these constants into the `Agent` lists the flows consume.
* **Content Transformation Flow (§2 / Alg-2).** Converts a raw seed into an intermediate representation by randomly picking one of the skill's transformation agents.
* **Seed Instruction Flow (§2 / Alg-3).** Engages (a subset of) the skill's taxonomy agents over the transformed seed to produce a diverse set of instructions.
* **Refinement Flow (§2 / Alg-4).** Iterates *Suggester‑Editor* pairs over the instructions: each Suggester proposes intricacy‑increasing approaches, each Editor rewrites the instruction accordingly.
* **Skill wiring (`skills/*`).** `build_rc_skill` / `build_textmod_skill` / `build_tooluse_skill` assemble each skill's `SkillFlows` — they select the skill's transformation/taxonomy agents and refinement pairs and hand them to the three flows (one bundle per skill).
* **Orchestration (§2 / Alg-5).** The Figure‑2 loop driving the three flows per seed and accumulating survivors (after an optional verification filter).
* **Registry (`orchestrator.SkillRegistry`, Alg‑14).** Maps each of the 17 Table‑1 skill names to its `SkillFlows` bundle; `build_default_registry` wires the 3 case studies and the other 14 are user‑registered (see [Extending](#extending-register-one-of-the-14-underspecified-skills)). The orchestrator's `run` fetches one bundle via `registry.get(skill)` and drives it.

---

## The three case‑study skills

The paper fully specifies three skills (§2 lines 80–85). They are wired by `build_default_registry` and registered under their Table‑1 names:

| Skill | Transformation agents | Seed‑instruction taxonomy | Refinement pairs | SI engagement policy |
|---|---|---|---|---|
| **Reading Comprehension** (§2.1) | 9 (App. A.1) | 15 question types (of 43; App. A.1) | **multiple** (default 3, paper‑silent) | `"random_one"` (paper-silent; §2.1 line 131 = CT-determined subset, unwired) |
| **Text Modification** (§2.2) | identity no‑op (§2.2 line 155) | 18 task types (App. A.2) | **exactly one** (§2.2 line 185) | `"random_one"` (§2.2 line 183) |
| **Tool Use** (§2.3) | API synthesis / library reconstruction (§2.3 line 193) | 7 leaf task categories (§2.3 lines 302–318) | **one** (§2.3 line 320) | runs all 7 category agents |

The other **14** of the 17 skills (Table 1) are underspecified by the paper and left for the user to register (see [Extending](#extending-register-one-of-the-14-underspecified-skills)).

---

## Repository layout

```
papers/2407.03502_AgentInstruct/
├── paper.md, paper.pdf          # source paper
├── plan.md                      # implementation plan (14 §2 algorithm entries, 13 §5 files)
├── notes.md                     # reading notes
├── README.md                    # this file
├── run.py                       # end-to-end CLI runner (argparse) — see "Run from the CLI"
├── config.local.py              # LOCAL teacher-LLM config (model/key/base_url); not distributed
├── .verify/                     # skill audit logs (plan-verify PASS, integration-review PASS)
└── src/
    ├── types.py                 # Seed, TransformedSeed, Instruction, Suggestion, SkillFlows
    ├── llm_client.py            # Backend + resolve_backend + ToolDef factories (search/interpreter/calc) + ApiSpec schema
    ├── agent.py                 # Agent abstraction (Alg-1) — one chat.completions.create call per .run()
    ├── orchestrator.py          # AgentInstructOrchestrator (Alg-5) + SkillRegistry (Alg-14)
    ├── pipeline.py              # run pipeline: config.local.py -> Backend -> registry -> run_skill
    ├── flows/
    │   ├── content_transformation.py   # ContentTransformationFlow (Alg-2)
    │   ├── seed_instruction.py         # SeedInstructionFlow (Alg-3) + parse_instructions
    │   └── refinement.py               # RefinementFlow (Alg-4) + SuggesterEditorPair + parse_suggestions
    ├── taxonomies/
    │   ├── reading_comprehension.py    # RC_TRANSFORMATION_AGENTS (9), RC_QUESTION_TYPES (15), build_rc_agents
    │   ├── text_modification.py        # TEXT_MODIFICATION_TYPES (18), build_textmod_agents
    │   └── tool_use.py                 # TOOL_USE_TASK_CATEGORIES (7), TOOL_USE_SYSTEM_MESSAGE_TEMPLATE (verbatim record) + _NATIVE (runtime), build_tooluse_agents
    └── skills/
        ├── reading_comprehension.py    # build_rc_skill (Alg-6/7/8)
        ├── text_modification.py        # build_textmod_skill (Alg-9/10)
        └── tool_use.py                 # build_tooluse_skill + ApiRetrievalAgent + run_tool_conversation + ApiOutputSimulator (Alg-11/12/13)
```

---

## Install

```bash
pip install "openai>=1.50" "pydantic>=2.5,<3.0"
```

These are the **only** runtime dependencies. `openai` is the Chat Completions client the whole framework calls (`client.chat.completions.create`); `pydantic` v2 backs the Tool‑Use `ApiSpec` schema (`model_validate` / `model_dump`). There is **no** OpenAI Agents SDK dependency.

**Teacher LLM, two ways:**

* **Default provider** — export your key and the `openai` client reads it from the environment:

  ```bash
  export OPENAI_API_KEY="sk-..."
  ```

* **Custom OpenAI‑compatible provider** (e.g. DeepSeek) — put it in `config.local.py` at the project root and the CLI picks it up automatically (see [Run from the CLI](#run-from-the-cli-runpy)):

  ```python
  # config.local.py  (LOCAL — keep out of version control; carries a secret key)
  DEFAULT_BASE_URL = "https://api.deepseek.com"
  DEFAULT_API_KEY = "sk-..."
  DEFAULT_MODEL = "deepseek-v4-flash"
  ```

The modules import `src.*` (e.g. `from src.orchestrator import ...`), so run from the directory **containing** `src/` (i.e. `papers/2407.03502_AgentInstruct/`), or add it to `PYTHONPATH`.

---

## Run from the CLI (`run.py`)

The fastest way to run any skill end‑to‑end. `run.py` is a thin argparse wrapper over [`src/pipeline.py`](src/pipeline.py), which does three things: reads the teacher‑LLM config, builds **one shared Chat Completions backend** (an `openai.OpenAI` client + model id), and drives one skill's Figure‑2 loop over your seeds — emitting a JSON dataset.

```bash
# Which of the 17 skills exist, and which are runnable out of the box?
python run.py --list-skills

# Reading Comprehension over a text file (split into documents on blank lines)
python run.py --skill "Reading Comprehension" --seed-file seeds.txt

# Text Modification over inline text
python run.py --skill "Text Modification" --seed "The quick brown fox jumps over the lazy dog."

# Tool Use over a code-snippet seed; hypothesize extra APIs in the library
python run.py --skill "Tool Use" --kind code --seed-file snippet.py --strategy hypothesize

# All 3 wired skills over the same seeds, written to a JSON file
python run.py --skill all --seed-file seeds.txt --output dataset.json
```

**Flags:**

| Flag | Meaning |
|---|---|
| `--skill NAME` | A Table‑1 skill name, or `all` to run the 3 wired skills. Required (or `--list-skills`). |
| `--list-skills` | Print the 17 skills with `wired (runnable)` / `[UNRESOLVED]` status and exit. |
| `--seed TEXT` / `--seed-file PATH` | Seed source(s). `--seed-file -` reads stdin. Text: split on blank lines (one doc per block); code: whole file = one seed. |
| `--kind {text,code}` | Seed kind (§1 line 25). Default `text`. Tool‑Use wants `code` (or an API‑description JSON text seed). |
| `--strategy {retrieval,hypothesize}` | Tool‑Use API expansion (§2.3 line 193). Default `retrieval` (auto‑falls‑back to `hypothesize` with no search backend — the CLI does not wire one). |
| `--limit N` | Cap instructions serialized per skill (`0` = all). |
| `--output PATH` | Write JSON to a file (default: stdout). A short summary goes to stderr. |
| `--indent N` | JSON indent (default 2; pass 0 for compact). |
| `--model` / `--api-key` / `--base-url` | Override `config.local.py` (or the `AGENTINSTRUCT_MODEL` / `AGENTINSTRUCT_API_KEY` / `AGENTINSTRUCT_BASE_URL` env vars). |

**Output shape** (single skill):

```json
{
  "skill": "Reading Comprehension",
  "strategy": "retrieval",
  "num_seeds": 3,
  "num_instructions": 210,
  "instructions": [
    {"skill": "Reading Comprehension", "category": "<question type>",
     "payload": {"context": "...", "instruction": "..."}}
  ]
}
```

`--skill all` returns `{"runs": [<single-skill dict>, ...]}`. Because the three skills expect different seed kinds (RC / Text‑Mod consume documents; Tool‑Use consumes code or API‑description JSON), `all` is **best‑effort per skill**: a skill that rejects the seed kind yields `{"skill": "...", "error": "..."}` instead of aborting the batch. A single‑skill run is strict and surfaces errors.

**LLM config + backend wiring (`src/pipeline.py`).** `load_llm_config()` resolves model / key / base_url with precedence kwargs > `AGENTINSTRUCT_*` env > `config.local.py` > `gpt-4`. `configure_backend()` then builds ONE shared backend for the run:

1. **One client** — a single `Backend` = `openai.OpenAI(api_key, base_url)` + model id, built via `resolve_backend` and reused by every agent (`resolve_backend` returns an already‑built `Backend` unchanged, so no client is rebuilt per agent).
2. **Custom provider** (`api_key`/`base_url` set — the DeepSeek default in `config.local.py`) — the client targets that `base_url`/key.
3. **Default provider** (neither set) — the client reads `OPENAI_API_KEY` from the environment; no key/url is hard‑wired.

> `configure_backend` simply builds and returns the shared `Backend` (one `openai.OpenAI` client + model id) — there is no SDK involved. Programmatic equivalents — `load_llm_config`, `configure_backend`, `build_registry`, `run_skill`, `read_seeds` — are all importable from `src.pipeline`.

---

## Quickstart

### 1. Run a full skill end‑to‑end

```python
from src.orchestrator import build_default_registry, AgentInstructOrchestrator
from src.types import Seed

# Build a registry with the 3 case-study skills wired; default model is "gpt-4".
registry = build_default_registry(model="gpt-4")

# Drive one skill's flows over a collection of seeds.
orchestrator = AgentInstructOrchestrator(registry.get("Reading Comprehension"))
seeds = [Seed(text="<raw document text>", kind="text")]
dataset = orchestrator.run(seeds)          # -> list[Instruction]

for instruction in dataset:
    print(instruction.skill, instruction.category, instruction.payload)
```

`AgentInstructOrchestrator.run` transcribes the Figure‑2 loop verbatim (§2 lines 51–63). Pass `verification_filter=some_predicate` to drop low‑quality refined instructions (§1 lines 31–32; the predicate spec is paper‑silent, hence a pluggable hook with a no‑op default of "keep all").

### 2. Run the Text Modification skill (identity content transformation)

```python
from src.skills.text_modification import build_textmod_skill
from src.orchestrator import AgentInstructOrchestrator
from src.types import Seed

flows = build_textmod_skill(model="gpt-4")     # content_transformation is an identity no-op (§2.2 line 155)
dataset = AgentInstructOrchestrator(flows).run([Seed(text="...", kind="text")])
```

### 3. Run the Tool Use skill (API synthesis + multi‑turn conversations)

```python
from src.llm_client import make_search_tool
from src.skills.tool_use import build_tooluse_skill
from src.orchestrator import AgentInstructOrchestrator
from src.types import Seed

# Optional: pass a real search implementation; strategy "retrieval" (§2.3 line 193)
# requires it, otherwise the flow auto-falls-back to "hypothesize".
search = make_search_tool(impl=lambda query: my_search_backend(query))

flows = build_tooluse_skill(model="gpt-4", search_api_tool=search, strategy="retrieval")
# A code snippet seed (seed.kind == "code") is first synthesized into one ApiSpec (§2.3 line 193)
# and the library is reconstructed; retrieval falls back to hypothesize without a search tool.
api_instructions = AgentInstructOrchestrator(flows).run([Seed(text="<code snippet>", kind="code")])
```

Each Tool‑Use instruction's `payload` is `{"system_message": <native-substrate API-use system message>, "user_turn": <task>, "conversation": <multi-turn tool-call transcript>, "api_list_json": <rendered API list>}`. The multi‑turn conversation is generated **inside the Seed Instruction Flow** (one per task, §2.3 lines 324–407) so Refinement can operate on "the task and the conversation" (§2.3 line 320); the API results in those conversations are LLM‑simulated by `ApiOutputSimulator` (§2.3 lines 376–399 — the paper's `"USER:"` returns have no real runtime). The available APIs are declared **once**, through the `tools` array built from `api_list_json` — they are not also inlined into `system_message` (see [The API-use system message](#the-api-use-system-message)). You can also generate a conversation directly:

```python
from src.llm_client import ApiSpec, resolve_backend
from src.skills.tool_use import generate_tooluse_conversation

backend = resolve_backend("gpt-4")                    # any src.llm_client.Backend
api_list = [ApiSpec(                                   # the reconstructed library
    name="Search Items", description="Find items by query.",
    parameters={"type": "object", "properties": {"query": {"type": "string"}}},
    required=["query"],
)]

conversation = generate_tooluse_conversation(
    backend=backend,
    system_message=api_instructions[0].payload["system_message"],
    user_turn=api_instructions[0].payload["user_turn"],
    api_list=api_list,
)
```

#### The API-use system message

`src.taxonomies.tool_use` exposes two:

| Constant | Role |
| --- | --- |
| `TOOL_USE_SYSTEM_MESSAGE_TEMPLATE` | **Transcription of record.** Verbatim §2.3 lines 326–350, `makdown` typo and trailing `{api_list}` placeholder included. Reference only — not sent. |
| `TOOL_USE_SYSTEM_MESSAGE_NATIVE` | **What the runtime sends.** |

The paper's message assumes a text protocol: it tells the model to print each call as `ACTION_TYPE : API_CALL` / `ACTION: name(param=value, ...)` markdown, and it inlines the API list into the message body. This implementation runs on the native `tools` / `tool_calls` substrate, which supersedes both — sending them together would give the model two mutually exclusive protocols for making a call, and two copies of the API list (message body + `tools`) that can drift.

`TOOL_USE_SYSTEM_MESSAGE_NATIVE` keeps every semantic element the paper specifies — the role preamble, the two Choices, the three stop reasons (a) answer obtained / (b) appropriate APIs not available / (c) user did not supply a required parameter, and the `FINAL_ANSWER` / `FAILED` distinction, carried over as the shape of the assistant's final text message. That distinction is the training signal for taxonomy categories 3, 6 and 7 (missing parameters / unavailable APIs), so it is preserved rather than dropped. The APIs themselves are declared exactly once, through `tools`.

To reproduce the paper's text protocol instead, drop `tools=` from `run_tool_conversation`, format `TOOL_USE_SYSTEM_MESSAGE_TEMPLATE` with the rendered API list, and parse `ACTION:` lines out of the assistant's text — note that `ApiRetrievalAgent` shares `run_tool_conversation` and does need the native path for its search tool.

### 4. Drive a single Agent directly

```python
from src.agent import Agent

agent = Agent(
    role="My Agent",
    instructions="You are a helpful assistant that ...",   # required, non-empty (§2 line 76)
    model="gpt-4",                                         # or model="deepseek-v4-flash", base_url=..., api_key=...
    temperature=0.2,                                       # optional; paper is silent on decoding temperature
)
print(agent.run("Summarize the following: ..."))
```

`Agent.run` is deliberately single‑shot (one `chat.completions.create`, no tools). The paper's optional tool capability ("search APIs, code interpreter or a calculator", §2 line 76) is realised through the `ToolDef` factories in `src.llm_client` and the explicit tool‑call loop `run_tool_conversation` (the same loop the Tool‑Use skill uses):

```python
from src.llm_client import make_calculator_tool
from src.pipeline import configure_backend, load_llm_config
from src.skills.tool_use import run_tool_conversation

backend = configure_backend(load_llm_config(model="gpt-4"))
calc = make_calculator_tool(impl=lambda expr: str(eval(expr)))   # injectable; raises at call time if omitted

transcript = run_tool_conversation(
    backend=backend,
    instructions="You can use the calculator tool to evaluate arithmetic.",
    user_turn="What is (12 + 3) * 4?",
    tools=[calc.schema],
    executors={calc.name: calc.execute},
)
```

`run_tool_conversation` is the documented Chat Completions tool‑calling loop: it sends `messages` + `tools`; when the assistant returns `tool_calls` it executes each locally and appends a `{"role":"tool","tool_call_id":...,"content":...}` result, then calls again, until the assistant returns no further `tool_calls` or `max_turns` (default 10) is reached.

---

## Provider & tool configuration

### Model / provider routing (`src.llm_client.resolve_backend`)

* **Default provider** (neither `base_url` nor `api_key` given): `resolve_backend` builds `openai.OpenAI()` with no arguments, so the client reads `OPENAI_API_KEY` from the environment; the model id defaults to `"gpt-4"` (§1 line 27).
* **Custom OpenAI‑compatible provider** (`base_url` and/or `api_key` given): `resolve_backend` builds `openai.OpenAI(api_key=..., base_url=...)` targeting that provider (e.g. DeepSeek).
* **Already‑built backend** (the batch/CLI path): pass a `Backend` as `model=` and `resolve_backend` returns it unchanged — the single shared client is reused, not rebuilt per agent.

Thread `api_key=` / `base_url=` through any `build_*_skill` builder (or `build_default_registry`) to route every agent in that skill to your provider.

> **Batch / CLI runs use `src.pipeline.configure_backend` instead** (what `run.py` and `run_skill` use). Rather than rebuilding a client per agent, it builds ONE `Backend` via `resolve_backend` and threads it as `model=` into every builder; `resolve_backend` then returns that `Backend` unchanged for each agent. Because the substrate is the plain `openai` client, there is no tracing to disable and no Responses‑vs‑Chat‑Completions routing to set — calls always go to `/v1/chat/completions`, the endpoint every OpenAI‑compatible provider implements. See [Run from the CLI](#run-from-the-cli-runpy).

### Optional tools (`src.llm_client.make_*_tool`)

The paper names optional tools generically ("search APIs, code interpreter or a calculator", §2 line 76) but specifies **no concrete provider** for any of them. Each factory returns a `ToolDef` — a Chat Completions function‑tool **schema** (`{"type":"function","function":{name, description, parameters}}`) paired with an injectable **executor** `(arguments: dict) -> str`:

| Factory | Paper anchor | Behavior when no `impl` is supplied |
|---|---|---|
| `make_search_tool(impl=...)` | §2 line 76; §1 lines 27–31 | raises `RuntimeError` **at call time** |
| `make_code_interpreter_tool(impl=...)` | §2 line 76; §1 lines 27–31 | raises `RuntimeError` **at call time** |
| `make_calculator_tool(impl=...)` | §2 line 76; §1 lines 27–31 | raises `RuntimeError` **at call time** |

Attaching a no‑`impl` `ToolDef` to a `run_tool_conversation` call is always valid; the error surfaces only if the model actually invokes the tool. Pass a real `impl(query)->list` / `impl(code)->str` / `impl(expr)->str` to make it functional.

---

## Extending: register one of the 14 underspecified skills

Table 1 (§2 line 87) lists 17 skills; the paper fully details only the 3 above. The remaining 14 are accessible via `SkillRegistry.SKILL_NAMES` and are registered by the user:

```python
from src.agent import Agent
from src.orchestrator import build_default_registry, SkillRegistry
from src.flows.content_transformation import ContentTransformationFlow
from src.flows.seed_instruction import SeedInstructionFlow
from src.flows.refinement import RefinementFlow, SuggesterEditorPair
from src.types import SkillFlows

registry = build_default_registry(model="gpt-4")      # 3 case-study skills wired

# Build your own SkillFlows for an underspecified skill (example shape only).
flows = SkillFlows(
    content_transformation=ContentTransformationFlow(my_transformation_agents),
    seed_instruction=SeedInstructionFlow(my_taxonomy_agents, skill="Brain Teaser"),
    refinement=RefinementFlow([
        SuggesterEditorPair(
            suggester=Agent(role="Brain Teaser Suggester", instructions="...", model="gpt-4"),
            editor=Agent(role="Brain Teaser Editor", instructions="...", model="gpt-4"),
        ),
    ]),
)
registry.register("Brain Teaser", flows)              # Alg-14 extension point
```

`SkillRegistry.SKILL_NAMES` is the verbatim 17‑tuple from Table 1, in row order.

---

## Paper‑silent slots (`[UNRESOLVED]`)

Every place the paper does not pin a concrete value is implemented as a **real, documented, pluggable default** (never invented, never a stub). Nothing here is a blocker; each is overridable at construction.

| Slot | Default | Where | Paper anchor |
|---|---|---|---|
| Decoding temperature | omit (`None`) | `Agent(temperature=...)` | paper silent on all agents |
| RC Suggester‑Editor pair count | `3` (`num_pairs`) | `build_rc_refinement_pairs` | §2.1 line 147 ("multiple") |
| Text‑Mod refinement goal list | derived from by‑example behavior | `build_textmod_refinement_pair` | §2.2 lines 185–187 |
| Tool‑Use retrieval loop cap | `5` (`max_iterations`) | `ToolUseContentTransformationFlow` | §2.3 line 193 ("iteratively") |
| Tool‑Use Suggester‑Editor pair count | `1` | `build_tooluse_refinement_flow` | §2.3 line 320 (singular) |
| Tool‑Use conversation turn cap | `10` (`max_turns`) | `run_tool_conversation` | §2.3 shows the dialog by example only |
| Tool‑Use API‑call result values | LLM‑simulated by `ApiOutputSimulator` | `generate_tooluse_conversation` | §2.3 lines 376–399 |
| Search provider | injectable; raises at call time | `make_search_tool` | §1 lines 27–31 |
| Verification / data‑filtering predicate | no‑op ("keep all") | `AgentInstructOrchestrator` | §1 lines 31–32 |
| Agent free‑text output parsing format | list‑marker / blank‑line split | `parse_instructions` / `parse_suggestions` | paper demonstrates by example only |
| Instruction payload field names | `{"context", "instruction"}` (+ `refined_from`) | `SeedInstructionFlow` / `RefinementFlow` | paper describes pairs by example only |
| RNG for random picks | `random.Random()` (injectable) | `ContentTransformationFlow` / `SeedInstructionFlow` | paper says "randomly pick", names no RNG |
| Refinement breadth caps | `None` = refine all instructions / use all suggestions (`max_instructions` / `max_suggestions`) | `RefinementFlow` | §2 line 74 ("various approaches"); §2.1 line 147 ("go through each of the pairs") |
| Tool‑Use cut‑off final turn | on (`force_final_turn=True`): force a concluding assistant turn when `max_turns` cuts off mid‑tool‑use | `run_tool_conversation` | §2.3 lines 344–348 (dialogs end on FINAL_ANSWER / FAILED) |
| Tool‑Use negative‑category outcome check | on (`verify_outcomes=True`, `outcome_retries=2`): best‑effort regenerate a conversation where a negative category (3/6/7) wrongly succeeded | `ToolUseSeedInstructionFlow` (`default_outcome_verifier`) | §2.3 lines 308/314/316/318 + 344–348 |

---

## Algorithm → file map

| Plan entry | Paper anchor | Primary code site |
|---|---|---|
| Alg-1 — Agent abstraction | §2 line 76 | `src/agent.py`, `src/llm_client.py` |
| Alg-2 — Content Transformation Flow | §2 lines 57, 65–67 | `src/flows/content_transformation.py` |
| Alg-3 — Seed Instruction Flow | §2 lines 59, 72; §2.1 line 131 | `src/flows/seed_instruction.py` |
| Alg-4 — Refinement Flow (Suggester‑Editor) | §2 line 74 | `src/flows/refinement.py` |
| Alg-5 — End‑to‑end orchestration loop | §2 lines 51–63 (Fig. 2) | `src/orchestrator.py` |
| Alg-6/7 — RC transformation (9) + taxonomy (15) agents | §2.1; App. A.1 | `src/taxonomies/reading_comprehension.py` |
| Alg-8 — RC refinement (multiple pairs) | §2.1 line 147 | `src/skills/reading_comprehension.py` |
| Alg-9 — Text‑Mod taxonomy (18 agents) | §2.2; App. A.2 | `src/taxonomies/text_modification.py` |
| Alg-10 — Text‑Mod refinement (one pair) | §2.2 line 185 | `src/skills/text_modification.py` |
| Alg-11 — Tool‑Use API synthesis / reconstruction | §2.3 line 193 | `src/skills/tool_use.py` (`ToolUseContentTransformationFlow`, `ApiRetrievalAgent`) |
| Alg-12 — Tool‑Use 7 leaf categories → tasks + conversations | §2.3 lines 300–318, 324–407 | `src/taxonomies/tool_use.py`, `src/skills/tool_use.py` (`ToolUseSeedInstructionFlow`, `generate_tooluse_conversation`) |
| Alg-13 — Tool‑Use refinement (one pair, regenerates conversation) | §2.3 line 320 | `src/skills/tool_use.py` (`build_tooluse_refinement_flow`) |
| Alg-14 — 17‑skill framework | §2 line 87 (Table 1) | `src/orchestrator.py` (`SkillRegistry`, `build_default_registry`) |

---

## Verification status

Produced by the `method-code` skill's two‑stage audit (ground‑truth‑first: paper read before code).

* **Plan audit:** `.verify/plan-verify-iter-1.md` — `VERDICT: PASS` (plan covers every paper‑stated algorithm with paper‑faithful detail; 10 advisories, all `[UNRESOLVED]` paper‑silent slots above).
* **Integration audit:** `.verify/integration-review-iter-0.md` — `VERDICT: PASS` (0 blockers; 18 anchors = 14 algorithms + 4 shared utilities; 152 code‑vs‑paper match checks).
* **Runner integration (SDK‑free substrate):** `run.py` + `src/pipeline.py` re‑exercised end‑to‑end with `openai.OpenAI.chat.completions.create` stubbed so **no live teacher‑LLM call** was made — RC, Text‑Modification, and Tool‑Use (incl. multi‑turn tool‑call conversations and refinement‑driven conversation regeneration) all produced JSON instructions; `--skill all` best‑effort, `--list-skills`, and error paths checked; `py_compile` clean on all 19 modules. Across 283 captured teacher‑LLM `system` messages, **zero** contained a paper‑citation token (`§` / `Alg-N`) — the prompt‑contamination requirement holds on the rewritten substrate.

Whole tree `py_compile` clean; zero stubs.

**Post-audit fixes (dialogue workflow).** Three issues found in a follow-up review of the Tool-Use dialogue workflow and applied as documented, injectable, paper-silent slots (no verbatim content changed):

1. `RefinementFlow` silently hard-capped refinement to `instructions[:3]` and `suggestions[:1]`, contradicting its own docstring and §2 line 74 / §2.1 line 147. Now explicit `max_instructions` / `max_suggestions` (default `None` = refine all).
2. `run_tool_conversation` could end a transcript on a `tool` message when cut off by `max_turns`. Now `force_final_turn` (default on) appends one concluding assistant turn (FINAL_ANSWER / FAILED).
3. Negative categories 3/6/7 did not always emit FAILED. Now `verify_outcomes` (default on, `outcome_retries=2`) regenerates a conversation whose outcome doesn't match its category. Verified against the prior sample: `default_outcome_verifier` flags exactly the category-7 ("lacking essential APIs") conversation that had wrongly succeeded.

All three checked with stubbed backends / fake agents (no live teacher-LLM call): caps produce 18 refined variants uncapped / 3 capped; the forced final turn ends on an assistant FINAL_ANSWER when cut off and on a `tool` message when disabled; the verifier flags the one real mismatch and passes the rest.

---

## References

* **Paper:** Farooq et al., *AgentInstruct: Toward Generative Teaching with Agentic Flows*, arXiv:2407.03502 — [`paper.md`](paper.md), [`paper.pdf`](paper.pdf).
* **Chat Completions client:** `openai` — [docs](https://github.com/openai/openai-python) (resolved via `context7` `/openai/openai-python`); tool‑calling convention per [DeepSeek's `tool_calls` guide](https://api-docs.deepseek.com/guides/tool_calls/).
* **Implementation plan:** [`plan.md`](plan.md).
