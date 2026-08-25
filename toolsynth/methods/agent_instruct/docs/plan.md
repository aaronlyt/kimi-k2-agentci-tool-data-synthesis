# Plan — AgentInstruct: Toward Generative Teaching with Agentic Flows (arXiv 2407.03502)

> **Scope note.** This is an *agentic-framework* paper, not a numeric-algorithm paper. The METHOD this plan implements is the **flow logic** that turns raw seeds into synthetic (prompt, response) instruction pairs. The compute backbone (GPT-4 + optional tools: search API, code interpreter, calculator) is treated as a §1 pluggable dependency; the flows, the agent abstraction, the taxonomies, the Suggester-Editor refinement, the per-skill case-study wirings (Reading Comprehension, Text Modification, Tool Use), and the end-to-end orchestration loop ARE the method (§2). Experiment-loop knobs (25.8M dataset size, batch size 10, lr 8e-6, etc., §3.2) are **out of scope** and do not appear in §2 hyperparameters.
>
> **Agent substrate.** The agent layer is built on the **OpenAI Agents SDK** (`openai-agents`). Every AgentInstruct agent is an SDK `Agent`; `Runner.run_sync` drives each agent call. The paper's agent abstraction (§2 line 76: "an agent is powered by an LLM and can optionally have the ability to use tools … Each agent has a specific role and set of instructions specified as part of the underlying LLM system message.") maps directly onto the SDK's `Agent(name=role, instructions=<system message>, model=<teacher LLM>, tools=[...])`. The `openai` package (`AsyncOpenAI`) is a transitive dependency used only for client construction, not the primary agent surface.
>
> **Paper silence.** There is no `addendum.md` — the paper is the sole ground truth. Paper-silent slots are marked `[UNRESOLVED — search target: …]`; no defaults are invented.

> **Citation convention.** Every entry cites the paper section **and** the line-number range as they appear in `2407.03502_AgentInstruct/paper.md` (the parsed markdown). Line numbers are 1-indexed from the top of that file.

---

## §1 — Packages

### `openai-agents` — `openai-agents>=0.7.0,<1.0`

- **Version pin** — `openai-agents>=0.7.0,<1.0` (context7 library ID `/openai/openai-agents-python`, latest released version **v0.7.0**; the `0.x` line is the supported Agents SDK surface). Import root: `agents`. The SDK depends on `openai` (uses `AsyncOpenAI`) — `openai` is listed below as a transitive dependency used for client construction, not the primary agent surface.
- **Usage in paper** — provides the **agent substrate** for the framework. The paper states an agent "is powered by an LLM and can optionally have the ability to use tools such as search APIs, code interpreter or a calculator. Each agent has a specific role and set of instructions specified as part of the underlying LLM system message." (§2, lines 76). This maps directly onto the SDK `Agent`, where `instructions` IS the system-message body (the agent's role + instruction set) and `model` is the teacher LLM — the paper explicitly names **GPT-4** as the powerful model used to generate high-quality data (§1, lines 27; §1, lines 21). `Runner.run_sync` drives every agent call in the orchestrator's sequential per-seed loop (Figure 2, §2 lines 51–63). Concrete model identifiers ("gpt-4") and the API key/client are pluggable config, cited to the paper where the paper names them; the SDK call is the implementation vehicle.
- **API usage summary** — the method uses the Agents SDK as the sole agent runtime. The interfaces this code will call (signatures verified against context7 `/openai/openai-agents-python` v0.7.0, docs `agents.md` / `index.md` / `models/index.md` / `config.md`):
  - `Agent(name: str, instructions: str | callable, model: str | Model = <default>, tools: list = [], ...)` — construct an agent. `name` is the role/label; `instructions` IS the system-message body (the agent's role + instruction set, §2 line 76); `model` is a string model id (pluggable — `"gpt-4"` per §1 line 27) OR a `Model` instance such as `OpenAIChatCompletionsModel(model=..., openai_client=AsyncOpenAI(api_key=...))`; `tools` is a list of `@function_tool`-decorated callables (empty = the no-tool agent, the majority case for RC / Text-Mod).
  - `Runner.run_sync(agent: Agent, input: str) -> RunResult` — the primary run path (synchronous; the orchestrator loop is sequential per-seed). Read `result.final_output` (a `str` when `output_type` is not set). Async variant: `await Runner.run(agent, input)` → `result.final_output`.
  - `@function_tool` — decorator on a typed Python function, turning it into an SDK tool the agent can call; passed via `Agent(..., tools=[fn])`. Backs the paper's optional search API / code interpreter / calculator (§2 line 76 — full list; §1 line 23 — full list incl. calculator; §1 line 27 — search + code interpreter); the tool bodies remain injectable/pluggable (the paper does not name a concrete search/code/calc provider).
  - `OpenAIChatCompletionsModel(model: str, openai_client: AsyncOpenAI)` — per-agent pluggable model + provider (e.g. custom `base_url` / `api_key`). Constructed from `AsyncOpenAI(api_key=..., base_url=...)` (imported from `openai`).
  - `set_default_openai_client(client: AsyncOpenAI)` — globally configure a custom OpenAI-compatible client (e.g. non-OpenAI provider) for all agents. By default the SDK reads `OPENAI_API_KEY` from the environment; no paid key is hard-wired.
  - The codebase defines a thin wrapper `Agent(role, instructions, *, model=None, tools=None, ...) -> Agent` with `.run(user_message: str) -> str` (see §5 / `src/agent.py`) that builds an SDK `agents.Agent` internally and returns `Runner.run_sync(...).final_output`. This `.run(user_message) -> str` contract is the only surface the flows/skills/orchestrator touch; the SDK substrate is encapsulated inside `src/agent.py` + `src/llm_client.py`.
- **Paper / addendum citation** — §2, lines 76 (agent definition: LLM + optional tools; system message holds role + instructions; full tool list "search APIs, code interpreter or a calculator"); §1, line 27 (GPT-4 named as the teacher; "search and code interpreters"); §1, line 23 (full tool list incl. calculator: "search apis, calculator, code interpreters"); §1, line 21 (powerful model for high-quality data); §2, lines 51–63 (Figure 2 sequential per-seed loop that `Runner.run_sync` drives).
- **Source** — context7 library ID `/openai/openai-agents-python` (v0.7.0), docs `agents.md` (`Agent(name, instructions, model, tools)`, `@function_tool`), `index.md` (`Runner.run_sync(agent, input)` → `result.final_output`), `models/index.md` (`OpenAIChatCompletionsModel(model, openai_client=AsyncOpenAI(...))`), `config.md` (`set_default_openai_client(AsyncOpenAI(base_url=..., api_key=...))`).

### `openai` — `openai>=1.68.0,<2.0` (transitive dependency of `openai-agents`, used for client construction)

- **Version pin** — `openai>=1.68.0,<2.0` (transitive dep of `openai-agents`; the v1.x line provides `AsyncOpenAI`, the client class the Agents SDK consumes).
- **Usage in paper** — NOT the primary agent surface. Used only to construct the `AsyncOpenAI` client that the SDK's `OpenAIChatCompletionsModel` / `set_default_openai_client` consume when the model id / API key / base URL are pluggable (the paper names GPT-4, §1 line 27, but does not name a provider URL; the default SDK path reads `OPENAI_API_KEY` from env without this module being touched directly).
- **API usage summary** — `AsyncOpenAI(api_key: str | None = None, base_url: str | None = None)` — the only class consumed, passed to `OpenAIChatCompletionsModel(openai_client=...)` or `set_default_openai_client(...)`.
- **Paper / addendum citation** — §1, lines 27 (GPT-4 named; provider pluggable).
- **Source** — context7 library ID `/openai/openai-agents-python` v0.7.0, docs `models/index.md` + `config.md` (show `AsyncOpenAI` consumed by the Agents SDK); the `openai` package itself is documented at context7 `/openai/openai-python`.

### `pydantic` — `pydantic>=2.5,<3.0`

- **Version pin** — `pydantic>=2.5,<3.0` (v2 line; the standard structured-data validation library for Python; the Agents SDK uses `pydantic` internally, so this version is compatible with `openai-agents` v0.7.0).
- **Usage in paper** — provides structured data models for the **Tool Use** flow's API-description representation. The paper's Tool-Use Content Transformation Flow synthesizes "a list of APIs" (§2.3, lines 193) where each API is a JSON object with `name`, `description`, and `parameters` (`type`, `properties`, `required`) — verbatim in the paper's "Reconstructed Remaining APIs" example (§2.3, lines 217–298). Pydantic models these objects so the LLM-emitted JSON can be parsed/validated before downstream agents consume it.
- **API usage summary** — `pydantic.BaseModel` subclasses for `ApiParameter` (`name`, `type`, `description`), `ApiSpec` (`name`, `description`, `parameters: dict`, `required: list[str]`); `ApiSpec.model_validate_json(text)` to parse an LLM-emitted API description. Used only inside the Tool-Use wiring (§5 / `src/skills/tool_use.py` and `src/llm_client.py`).
- **Paper / addendum citation** — §2.3, lines 193 & 217–298 (API list structure with `name`/`description`/`parameters`/`required`).
- **Source** — pydantic v2 docs (https://docs.pydantic.dev/latest/), `BaseModel` + `model_validate_json`; standard public API, no context7 lookup needed beyond confirming the v2 surface.

### (Generic tool interfaces — NOT a third-party package, but part of the §1 dependency surface)

The paper names three optional agent tools: **search APIs**, **code interpreter**, and a **calculator** (§2, line 76 — full list; §1, line 23 — "search apis, calculator, code interpreters"; §1, line 27 names search + code interpreters only). These are declared as **`@function_tool`-backed injectable callables** in §5 / `src/llm_client.py` — each is a typed Python function decorated with the Agents SDK `@function_tool` and passed to `Agent(..., tools=[fn])` when a tool-using agent is constructed (the paper does not name a concrete search/code/calc provider, so the tool bodies are injectable/pluggable). The no-tool agent (empty `tools` list) is the majority case (RC, Text-Mod). This is a method-level interface declaration, cited to §2 line 76, not a package dependency.

---

## §2 — Algorithms

### §2 / Alg-1 — Generic Agent abstraction

- **File / function** — `→ §5 / src/agent.py::Agent`.
- **Implemented in** — `src/agent.py` (the `Agent` class — wraps an SDK `agents.Agent`); `src/llm_client.py` (the model/provider configuration — model id, api key, optional custom `AsyncOpenAI` client via `set_default_openai_client` — and the `@function_tool`-backed tool factories + `ApiSpec`/`ApiParameter` models).
- **Paper citation** — §2, lines 76 (full definition: "an agent is powered by an LLM and can optionally have the ability to use tools such as search APIs, code interpreter or a calculator. Each agent has a specific role and set of instructions specified as part of the underlying LLM system message."); §1, line 27 (GPT-4 named; search + code interpreter); §1, line 23 (full tool list incl. calculator); §2, lines 65–74 (each flow "consists of a number of agents").
- **Method hyperparameters**
  - `model` = `"gpt-4"` (pluggable config) — §1, line 27 (GPT-4 named as the teacher); §1, line 21. The value is injectable at construction; the paper names GPT-4, so the default config cites it. The SDK accepts a string model id or an `OpenAIChatCompletionsModel` instance (context7 `/openai/openai-agents-python` v0.7.0, `models/index.md`).
  - `temperature` = `[UNRESOLVED — search target: paper does not state a decoding temperature for any agent; §2/§2.1/§2.2/§2.3 are silent. The SDK configures generation params via model settings; pluggable per-agent; left to config.]`
- **Implementation-ready pseudocode**
  - Inputs: `role: str` (human-readable label — maps to the SDK `Agent.name`), `instructions: str` (the system-message body — the "specific role and set of instructions", §2 line 76 — maps to the SDK `Agent.instructions`), `model: str | Model | None = None` (resolved against the default `"gpt-4"` config per §1 line 27; a string id or an `OpenAIChatCompletionsModel`), `tools: list = []` (optional list of `@function_tool`-decorated callables; empty = no tools, the common case), plus optional `api_key` / `base_url` for pluggable provider config.
  - Output: an `Agent` object whose `run(user_message: str) -> str` method returns the LLM's textual response.
  - Steps:
    1. On construction, resolve the model/provider config via `src/llm_client.py` (default model id `"gpt-4"` per §1 line 27; if a custom `base_url`/`api_key` is supplied, build an `AsyncOpenAI` client and either call `set_default_openai_client(...)` globally or wrap it in an `OpenAIChatCompletionsModel(model=..., openai_client=...)` for this agent — context7 `/openai/openai-agents-python` v0.7.0, `models/index.md` / `config.md`). By default the SDK reads `OPENAI_API_KEY` from env; no paid key is hard-wired.
    2. Build the SDK agent: `sdk_agent = agents.Agent(name=role, instructions=instructions, model=<resolved model>, tools=<resolved @function_tool list>)` (context7 `agents.md` / `index.md`). The system message IS `instructions` — per §2 line 76 the system message holds the agent's role + instruction set; no additional templating is specified by the paper. `tools` defaults to `[]` (the no-tool agent — the majority case for RC / Text-Mod).
    3. `run(user_message)`:
       a. Return `Runner.run_sync(self.sdk_agent, user_message).final_output` (context7 `index.md`: `Runner.run_sync(agent, input) -> RunResult`, `.final_output` is a `str` when `output_type` is not set). One synchronous call per agent invocation.
       b. [NOTE: the paper gives no per-tool invocation details; the SDK handles the tool-call loop internally when `tools` is non-empty. Tool-using agents (Tool-Use flow) are wired in Alg-11/Alg-12 with `@function_tool`-backed injectable callables from `src/llm_client.py`.]
  - Boundary conditions: empty `tools` list = the default, no-tool agent (the majority case). An agent with no `instructions` is invalid (the system message is the defining attribute per §2 line 76) — raise on construction. The public `Agent.run(user_message) -> str` contract is preserved so downstream flows/skills/orchestrator are unaffected by the SDK substrate.
- **Inference / prediction procedure (end-to-end runtime flow for one agent call)** —
  1. The orchestrator (Alg-5) or a flow constructs an `Agent(role, instructions, model=..., tools=...)` with the skill-specific system message (cited per skill below); the constructor builds an internal SDK `agents.Agent`.
  2. The caller invokes `agent.run(user_message)` where `user_message` is the seed / transformed seed / instruction text (the handoff payload between flows, §2 lines 57–61).
  3. `run` issues one `Runner.run_sync(sdk_agent, user_message)` call to the teacher LLM (GPT-4 per §1 line 27), following the Agents SDK signature (context7 `/openai/openai-agents-python` v0.7.0, `index.md`) → `result.final_output`.
  4. The returned text is the agent's contribution to the next flow stage.
- **Appendix cross-check** — no appendix detail on the agent abstraction; §2 line 76 is the sole definition. No conflict.

---

### §2 / Alg-2 — Content Transformation Flow (generic)

- **File / function** — `→ §5 / src/flows/content_transformation.py::ContentTransformationFlow`.
- **Implemented in** — `src/flows/content_transformation.py`.
- **Paper citation** — §2, lines 65–67 ("Content Transformation Flow converts the raw seed into an intermediate representation that simplifies the creation of instructions tailored to specific objectives. It comprises of multiple agents and is often instrumental in the generation of high-quality data and serve as an additional means to introduce diversity."); §2, lines 57 (step 3 of Figure 2: "Transform the seed with the aid of one or more content transformation Agents"); Figure 3 caption, lines 70 (thematic overview).
- **Method hyperparameters**
  - `num_transformation_agents` = per-skill count, cited at each skill (9 for RC — Appendix A.1, lines 664–680; 1 implicit for Text-Mod — §2.2 line 155; variable for Tool-Use — §2.3 lines 193). The generic flow holds a **registry** of transformation agents and picks one at random.
  - `selection_policy` = `"random"` — §2.1, line 99 ("Given a seed article, the flow will randomly pick one of the Content Transformation Agents"). This is the paper's **only** description of random selection *within a content-transformation flow* (RC). NOTE: §2.2 line 183 ("randomly picks one of the 18 agents") describes the Text-Mod **Seed Instruction** flow — NOT a content-transformation flow — and is therefore cited under Alg-3/Alg-9, not here. Text-Mod defines no content-transformation flow at all (§2.2 line 155: such agents merely "can be introduced"), so no random-pick content-transformation policy is stated for Text-Mod.
- **Implementation-ready pseudocode**
  - Inputs: `seed: Seed` (raw text document or code file, §1 lines 25/33), `agents: list[Agent]` (the skill's content-transformation agents), `rng: Random`.
  - Output: `TransformedSeed` (the intermediate representation — a transformed passage for RC, a (text, instruction) seed for Text-Mod, an API list for Tool-Use).
  - Steps:
    1. Receive the raw `seed` and the non-empty `agents` registry for the current skill.
    2. `agent = rng.choice(agents)` — randomly pick one content-transformation agent (§2.1 line 99; §2.2 line 183).
    3. `transformed = agent.run(user_message=seed.text)` — the agent assesses the seed and emits the transformed representation (§2.1 line 99: "assess the seed article and attempt to generate the text passages").
    4. Return `TransformedSeed(raw=seed, content=transformed, source_agent=agent.role)`.
  - Boundary conditions: if `agents` is empty, the flow has no agent to invoke and behaves as a no-op / identity pass (it returns the seed unchanged as the `TransformedSeed`). This empty-registry no-op is **not** the paper's RC "Identity Agent" — the Identity Agent (Appendix A.1 line 680) is a *populated* echo agent that "replicates the input text verbatim" and is a concrete member of the RC registry (wired in Alg-6); the two must not be conflated. If a registered agent emits empty output, surface it for the downstream verification/filtering step (§1 lines 31–32).
- **Inference / prediction procedure** —
  1. The orchestrator hands the raw seed to this flow (Figure 2 step 3, §2 line 57).
  2. The flow randomly selects one transformation agent from the skill's registry and invokes it (§2.1 line 99).
  3. The agent's textual output becomes the `TransformedSeed` handed to the Seed Instruction Generation Flow (§2 line 59).
- **Appendix cross-check** — Appendix A.1 lists the 9 RC transformation agents (lines 664–680); these populate the RC registry (Alg-6). No conflict with the main-body description.

---

### §2 / Alg-3 — Seed Instruction Generation Flow (generic)

- **File / function** — `→ §5 / src/flows/seed_instruction.py::SeedInstructionFlow`.
- **Implemented in** — `src/flows/seed_instruction.py`.
- **Paper citation** — §2, lines 72 ("Seed Instruction Generation Flow comprising of multiple agents takes as input the transformed seed from the Content Transformation Flow and generates a set of diverse instructions. The only goal of the Seed Instruction Flow is to introduce diversity for which it often relies on a pre-defined, but extensible, taxonomy."); §2, line 59 (Figure 2 step 4: "Route it through a series of instruction creation Agents to create a diverse set of instructions"); §1, lines 29 (taxonomy "of over 100 subcategories").
- **Method hyperparameters**
  - `taxonomy` = a per-skill **extensible registry** of categories (RC: 43 question types, 15 enumerated — Appendix A.1 lines 684–712; Text-Mod: 18 types — Appendix A.2 lines 718–752; Tool-Use: 7 leaf task categories — §2.3 lines 302–318). "Extensible" is a required property (§2 line 72: "pre-defined, but extensible, taxonomy") — the registry is a list a user can append to.
  - `engagement_policy` = `"subset"` — §2.1, lines 131 ("The orchestration process will engage a subset of these agents, determined by the content transformation agent in the preceding step"). The generic flow engages a subset of the taxonomy agents, keyed off the upstream transformation agent.
- **Implementation-ready pseudocode**
  - Inputs: `transformed_seed: TransformedSeed`, `taxonomy_agents: list[Agent]` (one agent per taxonomy category), `engaged_subset: list[str] | None` (category labels to engage; if `None`, engage all).
  - Output: `list[Instruction]` — a collection of (passage/payload, instruction) pairs (e.g. (passage, question) pairs for RC — §2.1 line 131; (text, modification-instruction) pairs for Text-Mod — §2.2 line 159).
  - Steps:
    1. Receive `transformed_seed` and the `taxonomy_agents` registry (one agent per taxonomy category, §2.1 line 129: "We have defined multiple Agents targeting these categories").
    2. Determine the engaged subset: `active = [a for a in taxonomy_agents if a.category in engaged_subset]` if `engaged_subset` is provided, else `active = taxonomy_agents` (§2.1 line 131: "engage a subset").
    3. For each `agent` in `active` (independently, order irrelevant): `instructions = agent.run(user_message=transformed_seed.content)`; each agent "receives as input a piece of text and generates a list of questions based on a predefined question type" (§2.1 lines 131) / "creates several text modification tasks of the associated type" (§2.2 line 159). Parse the agent's textual output into one or more `Instruction` records.
    4. Aggregate all emitted `Instruction` records into a single list.
    5. Return the list (this is the "(passage, question) pairs" input to Refinement — §2.1 line 131).
  - Boundary conditions: an agent that emits zero parseable instructions contributes nothing (the collection is the union). Empty `active` → empty list → Refinement receives nothing.
- **Inference / prediction procedure** —
  1. The Content Transformation Flow's `TransformedSeed` is the input (§2 line 59).
  2. The flow engages the (subset of) taxonomy agents selected by orchestration (§2.1 line 131).
  3. Each engaged agent runs once over the transformed seed and emits its category-specific instructions.
  4. The aggregated instruction collection is handed to the Refinement Flow (§2 line 61).
- **Appendix cross-check** — Appendix A.1 (RC taxonomy) and A.2 (Text-Mod taxonomy) are the enumerated content; §2.3 main body enumerates the 7 Tool-Use leaf task categories (per Alg-12). No conflict.

---

### §2 / Alg-4 — Instruction Refinement Flow (Suggester-Editor agents)

- **File / function** — `→ §5 / src/flows/refinement.py::RefinementFlow`, `::SuggesterEditorPair`.
- **Implemented in** — `src/flows/refinement.py`.
- **Paper citation** — §2, lines 74 ("Instruction Refinement Flow takes as input the instructions from the Seed Instruction Flow and iteratively enhances their complexity and quality. Towards this we use the concept of Suggester-Editor Agents[19]. Suggester agents initially propose various approaches to increase the intricacy of the initial instructions (making them more complex, unsolvable, or tricky), after which the Editor agents modify the instructions in accordance with these suggestions."); §2, line 61 (Figure 2 step 5); §2.1, lines 147–151 (RC goals + example); §2.2, lines 185–187 (Text-Mod single pair + example); §2.3, line 320 (Tool-Use refinement goal).
- **Method hyperparameters**
  - `num_suggester_editor_pairs` = skill-specific: **multiple** for Reading Comprehension (§2.1, line 147: "multiple suggester-editor agents"); **1** for Text Modification (§2.2, line 185: "only one Suggester-Editor pair"); `[UNRESOLVED — search target: §2.3 line 320 does not state the pair count for Tool-Use; inferred single pair from "the Refinement flow" singular, but paper is silent]` for Tool-Use.
  - `refinement_goals` (RC) = the three explicit goals transcribed verbatim from §2.1, line 147: (1) "Modify the passage to make the question unanswerable", (2) "Modify the passage to alter the answer, if possible, in opposite direction", (3) "Modify the questions or answer choices (if applicable) to make them complex".
  - `refinement_goals` (Text-Mod) = `[UNRESOLVED — search target: §2.2 lines 185–187 gives only by-example suggestions (narrative/poetic/social-media style); no enumerated goal list. The Suggester's behavior is demonstrated, not formalized.]`
  - `refinement_goals` (Tool-Use) = single stated goal, §2.3, line 320: "increase the complexity, for e.g., looking at the task and the conversation and to suggest refinements to increase the number of steps required to solve the task."
  - `response_generation` (RC & Text-Mod) = `[UNRESOLVED — search target: the paper's headline claim is "create both the prompts and responses" (Abstract; §1 line 11/25) and this plan's scope includes (prompt, response) pairs, but the paper only formalizes response generation for Tool-Use (the multi-turn conversation, §2.3 lines 324–407). For RC (answering the generated question) and Text-Mod (executing the modification instruction on the text) the response-producing step is never described — the examples show only the prompt side (RC multiple-choice stem, §2.1 lines 135–145; Text-Mod instruction "Rewrite … in a more casual tone", §2.2 line 181). Implement response generation as a pluggable post-refinement agent call (teacher LLM answers/executes the final instruction), citing §1 line 11; do NOT invent a response format the paper does not specify.]`
- **Implementation-ready pseudocode**
  - Inputs: `instructions: list[Instruction]` (from Alg-3), `pairs: list[SuggesterEditorPair]` (the skill's S-E pairs; RC = multiple, Text-Mod = 1), `max_iterations: int` (default 1 pass; the paper shows one suggest→edit round per pair in its examples — §2.1 lines 149–151, §2.2 lines 185–187).
  - Output: `list[Instruction]` — the refined instruction set (superset of input; original + refined variants).
  - Steps:
    1. For each `instruction` in `instructions` (§2.1 line 147: "go through each of the (passage, question) pairs"):
       a. For each `pair` in `pairs`:
          i. **Suggester**: `suggestions = pair.suggester.run(user_message=render(instruction))`. The suggester "propose[s] various approaches to increase the intricacy" (§2 line 74) — for RC, the approaches target the three goals (§2.1 line 147); the paper example (§2.1 lines 149–151) emits a numbered list of suggestions (e.g. "Introduce a hypothetical study…", "Add a layer of complexity…", "Include a distractor option…").
          ii. Parse `suggestions` into a list of discrete suggestion strings.
          iii. **Editor**: for each suggestion, `edited = pair.editor.run(user_message=render(instruction, suggestion))`. The editor "modify the instructions in accordance with these suggestions" (§2 line 74) — the paper example (§2.1 lines 149–151, §2.2 lines 185–187) shows the editor producing a "Modification N" / "Instruction N" for each suggestion.
          iv. Collect each `edited` as a new `Instruction` (refined variant).
    2. Return the union of original instructions and all refined variants.
  - Boundary conditions: if `pairs` is empty, return inputs unchanged (no refinement). If the suggester emits zero suggestions, the editor is not invoked for that instruction. The paper's examples show exactly 3 suggestions per pair (§2.1 lines 149–151; §2.2 lines 185–187) but does not fix 3 as a constant — the count is whatever the suggester LLM emits; `[UNRESOLVED — search target: paper does not pin suggestions-per-call; left to the suggester's LLM output]`.
- **Inference / prediction procedure** —
  1. The Seed Instruction Flow's instruction collection is the input (§2 line 61).
  2. For each instruction, each Suggester-Editor pair runs: the suggester proposes intricacy-increasing approaches (§2 line 74), then the editor rewrites the instruction per each suggestion (§2 line 74).
  3. The union of originals and refined variants is the flow's output. For **Tool-Use** these are already (prompt, response) pairs because the response is the multi-turn conversation generated inside the flow (§2.3 lines 324–407). For **RC** and **Text-Mod** the refined instructions are the *prompt* side only; the *response* (the answer / the modified text) is produced by a separate, paper-silent response-generation step — see the `response_generation` `[UNRESOLVED]` hyperparameter above (§1 line 11).
- **Appendix cross-check** — no appendix detail on refinement beyond the main-body examples; §2.1 lines 147–151 and §2.2 lines 185–187 are the sole specifications. No conflict.

---

### §2 / Alg-5 — End-to-end Orchestration Loop

- **File / function** — `→ §5 / src/orchestrator.py::AgentInstructOrchestrator`.
- **Implemented in** — `src/orchestrator.py`.
- **Paper citation** — §2, lines 51–63 (Figure 2 "Concise Summary of the AgentInstruct Methodology" — the verbatim 6-line loop); §2, lines 65 ("We use agentic flows to automate the generation process"); §1, lines 31–32 ("AgentInstruct can run autonomously and can apply flows for verification and data filtering").
- **Method hyperparameters**
  - `seed_collection` = the input corpus (raw text documents + code files) — §2, line 53 ("Assemble a collection of raw seeds (e.g., textbook chapters, web articles, code snippets)"). Value is the user-supplied corpus; not a numeric knob.
  - `verification_filter` = `[UNRESOLVED — search target: §1 lines 31–32 mention "verification and data filtering" but give no filter specification (thresholds, predicates, model-judge prompt). The paper does not formalize this step. Implement as a pluggable predicate hook with a no-op default, citing §1 lines 31–32. (§2 line 65 is NOT cited for this phrase — it addresses only "automate the generation process", not verification/filtering.)]`
- **Implementation-ready pseudocode** — transcribe Figure 2 (§2 lines 51–63) verbatim as the loop body:
  - Inputs: `seeds: Iterable[Seed]`, `skill_flows: SkillFlows` (a bundle of the skill's three flows: content-transformation, seed-instruction, refinement), `verification_filter: Callable[[Instruction], bool] | None`.
  - Output: `list[Instruction]` — the full synthetic dataset (prompts + responses).
  - Steps (numbered to match Figure 2):
    1. **Assemble a collection of raw seeds** (§2 line 53). The orchestrator receives `seeds`.
    2. **for each seed in the collection do** (§2 line 55):
       a. **Transform the seed** via `ContentTransformationFlow` (§2 line 57 → Alg-2) → `transformed`.
       b. **Route through instruction-creation agents** via `SeedInstructionFlow` (§2 line 59 → Alg-3) → `instructions`.
       c. **Refine via Refinement agents** via `RefinementFlow` (§2 line 61 → Alg-4) → `refined`.
       d. Apply `verification_filter` to `refined` if provided (§1 lines 31–32) → keep passing pairs.
       e. Accumulate survivors into the dataset.
    3. **end for** (§2 line 63).
    4. Return the accumulated dataset.
  - Boundary conditions: a seed whose transformation yields nothing is skipped (the inner flows already handle empty outputs). The loop is "autonomous" (§1 line 31) — no per-seed human gate.
- **Inference / prediction procedure (the runtime = the method)** — this algorithm IS the end-to-end runtime:
  1. Load the seed collection (§2 line 53).
  2. For each seed, execute the three flows in sequence (§2 lines 57–61), each as specified in Alg-2/3/4.
  3. Filter the refined outputs (§1 lines 31–32).
  4. Emit the accumulated (prompt, response) pairs — these are the synthetic instruction-tuning data (§1 line 11: "create both the prompts and responses"). NOTE: the *response* side is produced inside the flow only for Tool-Use (the generated conversation); for RC / Text-Mod the response-generation step is paper-silent and pluggable — see Alg-4 `response_generation` `[UNRESOLVED]`.
- **Appendix cross-check** — Figure 2 (main body) is the sole loop specification; no appendix restatement. No conflict.

---

### §2 / Alg-6 — Reading Comprehension: Content Transformation agents (9)

- **File / function** — `→ §5 / src/taxonomies/reading_comprehension.py::RC_TRANSFORMATION_AGENTS` (registry); constructed via `src/agent.py::Agent`.
- **Implemented in** — `src/taxonomies/reading_comprehension.py` (the 9-entry registry data); `src/skills/reading_comprehension.py` (`build_rc_agents` instantiates the registry tuples into running `Agent` objects).
- **Paper citation** — §2.1, lines 99 ("Our current flow for Reading Comprehension encompasses a suite of nine content transformation agents for generating argument passages, debates and conversations, long passages, meeting transcripts, poems, satarical content, etc. Detailed description is provided in Appendix A."); Appendix A.1, lines 664–680 (the verbatim 9-item list).
- **Method hyperparameters**
  - `rc_num_transformation_agents` = `9` — Appendix A.1, lines 664–680 (exactly 9 enumerated).
  - The 9 agent roles (transcribed verbatim from Appendix A.1, lines 664–680):
    1. **Argument Passage Generator** — "creating passages that articulate arguments, which may occasionally contain logical inconsistencies" (A.1 line 664).
    2. **Debate Passage Generator** — "crafting passages that mimic the structure and content of debate transcripts" (A.1 line 666).
    3. **Conversation Passage Generator** — "generates passages that depict dialogues" (A.1 line 668).
    4. **Meeting Transcript Generator** — "produce meeting transcripts" (A.1 line 670).
    5. **Poem Generator** — "generates poems" (A.1 line 672).
    6. **Satirical Passage Generator** — "creates texts infused with satirical wit" (A.1 line 674).
    7. **Instructional Passage Generator** — "generates passages resembling instructional manuals" (A.1 line 676).
    8. **Long Text Generator** — "extends the original text by incorporating additional information, thereby increasing its length" (A.1 line 678).
    9. **Identity Agent** — "replicates the input text verbatim" (A.1 line 680).
- **Implementation-ready pseudocode**
  - The registry is a list of 9 `(role, instructions)` tuples, one per agent above. Each `instructions` text is the agent's description (transcribed from A.1) wrapped into a system-message directive ("You are a {role}. {description}. Given a seed article, generate the corresponding passage.").
  - Inputs to each agent at runtime: the raw seed text (§2.1 line 99: "assess the seed article and attempt to generate the text passages").
  - Output: the transformed passage (e.g. the "Transformed Seed (Argument Passage Generator)" example, §2.1 lines 123–125).
  - Steps: build the registry once at import; the Content Transformation Flow (Alg-2) randomly picks one (§2.1 line 99) and runs it.
  - Boundary conditions: the Identity Agent (item 9) is the explicit identity/echo case — its output equals its input (A.1 line 680).
- **Inference / prediction procedure** — see Alg-2 (the generic Content Transformation Flow drives this); for RC, the registry is the 9 agents above and one is selected at random per seed (§2.1 line 99).
- **Appendix cross-check** — Appendix A.1 lines 664–680 IS the specification; main body §2.1 line 99 names the count and gives examples. They agree (9 agents). No conflict.

---

### §2 / Alg-7 — Reading Comprehension: Seed Instruction taxonomy (43 types, 15 enumerated)

- **File / function** — `→ §5 / src/taxonomies/reading_comprehension.py::RC_QUESTION_TYPES` (registry); one `Agent` per type via `src/agent.py::Agent`.
- **Implemented in** — `src/taxonomies/reading_comprehension.py` (the 15-entry registry data); `src/skills/reading_comprehension.py` (`build_rc_agents` instantiates the registry tuples into running `Agent` objects).
- **Paper citation** — §2.1, lines 127–129 ("We have currently compiled a collection of 43 reading comprehension questions types. The list includes literal comprehension questions, critical comprehension questions, evaluative comprehension questions, reasoning, identifying assumptions, identifying information that strengthens/weakens an argument, ordering events, etc. … A list some of these types is in Appendix A."); Appendix A.1, lines 684–712 (the verbatim 15-item enumerated list); §2.1, lines 131 ("We have defined multiple Agents targeting these categories. Each of these agent receives as input a piece of text and generates a list of questions based on a predefined question type.").
- **Method hyperparameters**
  - `rc_num_question_types_total` = `43` — §2.1, line 127.
  - `rc_num_question_types_enumerated` = `15` — Appendix A.1, lines 684–712 (exactly 15 enumerated).
  - The 15 enumerated types (transcribed verbatim from Appendix A.1, lines 684–712):
    1. **Literal Comprehension Question (Short Answer (or list))** — A.1 line 684.
    2. **Numerical Discrete Reasoning (Reasoning)** — A.1 line 686.
    3. **Critical Comprehension Question (True/False)** — A.1 line 688.
    4. **Evaluative Comprehension Question (Essay)** — A.1 line 690.
    5. **Vocabulary and Language Use (Fill-in-the-Blank)** — A.1 line 692.
    6. **Relationship Comprehension Question (Matching)** — A.1 line 694.
    7. **Sequencing Events (Ordering)** — A.1 line 696.
    8. **Strengthen** — A.1 line 698.
    9. **Weaken** — A.1 line 700.
    10. **Assumption (Necessary Assumption)** — A.1 line 702.
    11. **Flaw** — A.1 line 704.
    12. **Inference (Must Be True)** — A.1 line 706.
    13. **Principle (Identify the Principle)** — A.1 line 708.
    14. **Method of Reasoning (Describe the Argument)** — A.1 line 710.
    15. **Resolve the Paradox** — A.1 line 712.
  - The remaining `43 − 15 = 28` types: `[UNRESOLVED — search target: §2.1 line 127 states 43 total but Appendix A.1 enumerates only 15; the other 28 are not listed in the paper. The registry is extensible (§2 line 72) — implement the 15 enumerated and expose an append hook for the remaining 28, citing §2.1 line 127.]`
- **Implementation-ready pseudocode**
  - The registry is a list of `(category_label, instructions)` tuples — one per enumerated type. Each `instructions` text directs the agent: "You generate {category_label} questions. {description from A.1}. Given a passage, emit a list of such questions." (§2.1 line 131: "generates a list of questions based on a predefined question type").
  - Extensibility: the registry is a plain list; downstream code can `RC_QUESTION_TYPES.append((label, instructions))` (§2 line 72: "extensible").
  - Inputs: the transformed passage (from Alg-6 via Alg-2).
  - Output: a list of (passage, question) pairs (§2.1 line 131: "a collection of (passage, question) pairs").
  - Steps: the Seed Instruction Flow (Alg-3) engages a subset of these agents (§2.1 line 131: "engage a subset of these agents, determined by the content transformation agent in the preceding step") and each emits its questions.
  - Boundary conditions: the engaged-subset mapping (which transformation agent enables which question types) is `[UNRESOLVED — search target: §2.1 line 131 says the subset is "determined by the content transformation agent in the preceding step" but gives no mapping table. Implement as a pluggable selector function with a default of "all taxonomy agents", citing §2.1 line 131.]`
- **Inference / prediction procedure** — see Alg-3; for RC the taxonomy registry is the 15 enumerated types (extensible to 43), and orchestration engages a subset per the upstream transformation agent (§2.1 line 131).
- **Appendix cross-check** — Appendix A.1 lines 684–712 enumerates 15; §2.1 line 127 states 43 total. The discrepancy is acknowledged in the paper ("A list some of these types is in Appendix A", §2.1 line 129). No conflict — the 15 are a subset of the 43; the other 28 are paper-silent.

---

### §2 / Alg-8 — Reading Comprehension: Refinement (3 goals, multiple Suggester-Editor pairs)

- **File / function** — `→ §5 / src/skills/reading_comprehension.py::build_rc_refinement_pairs`.
- **Implemented in** — `src/skills/reading_comprehension.py`; uses `src/flows/refinement.py::SuggesterEditorPair`.
- **Paper citation** — §2.1, lines 147–151 ("The refinement flow contains multiple suggester-editor agents that will go through each of the (passage, question) pairs and create more such pairs with the following goals: (1) Modify the passage to make the question unanswerable, (2) Modify the passage to alter the answer, if possible, in opposite direction, or (3) Modify the questions or answer choices (if applicable) to make them complex." + the Suggester/Editor example).
- **Method hyperparameters**
  - `rc_num_suggester_editor_pairs` = `multiple` (exact count not pinned) — §2.1, line 147 ("multiple suggester-editor agents"). `[UNRESOLVED — search target: §2.1 line 147 says "multiple" but gives no exact integer; paper is silent on the precise pair count.]`
  - `rc_refinement_goals` = 3, transcribed verbatim from §2.1 line 147 (see Alg-4 `refinement_goals (RC)`).
- **Implementation-ready pseudocode**
  - Construct `multiple` `SuggesterEditorPair` objects. Each pair's suggester system message embeds the three goals (§2.1 line 147) and directs the LLM to "propose various approaches to increase the intricacy" (§2 line 74), mirroring the paper's Suggester example (§2.1 lines 149–151: numbered suggestions like "Introduce a hypothetical study…", "Add a layer of complexity…", "Include a distractor option…"). Each pair's editor system message directs the LLM to "modify the instructions in accordance with these suggestions" (§2 line 74), mirroring the paper's Editor example (§2.1 lines 149–151: "Modification 3 …" producing a revised multiple-choice question).
  - Inputs: the (passage, question) pairs from Alg-7 via Alg-3.
  - Output: the original pairs plus refined variants (new (passage, question) pairs satisfying each of the 3 goals).
  - Steps: the generic Refinement Flow (Alg-4) iterates each pair over each S-E pair; for RC the goals are the 3 above.
  - Boundary conditions: goal (2) is conditional ("if possible", §2.1 line 147) — the suggester may skip it for a given pair.
- **Inference / prediction procedure** — see Alg-4; for RC, `num_suggester_editor_pairs = multiple` and the refinement goals are the 3 verbatim goals (§2.1 line 147).
- **Appendix cross-check** — no appendix detail; §2.1 lines 147–151 is the sole specification. No conflict.

---

### §2 / Alg-9 — Text Modification: Seed Instruction taxonomy (18 types)

- **File / function** — `→ §5 / src/taxonomies/text_modification.py::TEXT_MODIFICATION_TYPES` (registry); one `Agent` per type via `src/agent.py::Agent`.
- **Implemented in** — `src/taxonomies/text_modification.py` (the 18-entry registry data); `src/skills/text_modification.py` (`build_textmod_agents` instantiates the registry tuples into running `Agent` objects).
- **Paper citation** — §2.2, lines 157–159 ("We have currently compiled a collection of 18 types of text modification tasks including paraphrasing, expansion, simplification, redacting or removing content, styling, code switching, etc. The full list is in Appendix A." + "We define an Agent for each of the task type. Each agent takes as input a piece of text and creates several text modification tasks of the associated type."); Appendix A.2, lines 718–752 (the verbatim 18-item list).
- **Method hyperparameters**
  - `textmod_num_types` = `18` — §2.2, line 157; Appendix A.2, lines 718–752 (exactly 18 enumerated).
  - The 18 types (transcribed verbatim from Appendix A.2, lines 718–752):
    1. **Paraphrasing** — A.2 line 718.
    2. **Text Simplification** — A.2 line 720.
    3. **Text Expansion** — A.2 line 722.
    4. **Text Translation** — A.2 line 724.
    5. **Text Formatting** — A.2 line 726.
    6. **Sentiment Modification** — A.2 line 728.
    7. **Text Annotation** — A.2 line 730.
    8. **Keyword Replacement** — A.2 line 732.
    9. **Text Removing** — A.2 line 734.
    10. **Text Capitalization** — A.2 line 736.
    11. **Text Styling** — A.2 line 738.
    12. **Content Rewriting** — A.2 line 740.
    13. **Data Normalization** — A.2 line 742.
    14. **Plagiarism Rewording** — A.2 line 744.
    15. **Code Switching** — A.2 line 746.
    16. **Text Obfuscation** — A.2 line 748.
    17. **Textual Entailment** — A.2 line 750.
    18. **Rewriting with vocabulary limitations** — A.2 line 752.
- **Implementation-ready pseudocode**
  - The registry is a list of 18 `(category_label, instructions)` tuples, one per type. Each `instructions` directs the agent: "You create {category_label} tasks. {description from A.2}. Given a piece of text, create several such text modification tasks." (§2.2 line 159: "creates several text modification tasks of the associated type").
  - Extensibility: plain list, appendable (§2 line 72).
  - Inputs: the transformed seed (for Text-Mod, the seed itself is the text; §2.2 line 155 notes content-transformation agents are optional here, so the flow often operates on the raw seed).
  - Output: a (text, text-modification-instruction) pair — §2.2 line 183: "obtain a seed (text, text modification instruction) pair"; example §2.2 line 181 ("Rewrite the event details (date, location, abstract deadline) in a more casual tone.").
  - Steps: the Seed Instruction Flow (Alg-3) "randomly picks one of the 18 agents" (§2.2 line 183) and runs it.
  - Boundary conditions: unlike RC (subset engagement), Text-Mod picks exactly one agent per seed (§2.2 line 183). The engagement policy differs by skill — the generic flow (Alg-3) supports both, but the generic `SeedInstructionFlow` does NOT itself perform the random draw: the Text-Mod skill wiring (`src/skills/text_modification.py`) selects one category label at random and passes it as a **1-element `engaged_subset`** to `SeedInstructionFlow.run(...)`. (RC instead passes the orchestration-selected subset; if `engaged_subset=None`, all agents engage.)
- **Inference / prediction procedure** — see Alg-3; for Text-Mod the taxonomy is the 18 types and exactly one is selected at random per seed (§2.2 line 183).
- **Appendix cross-check** — Appendix A.2 lines 718–752 enumerates all 18; §2.2 line 157 states 18 total. They agree. No conflict.

---

### §2 / Alg-10 — Text Modification: Refinement (single Suggester-Editor pair)

- **File / function** — `→ §5 / src/skills/text_modification.py::build_textmod_refinement_pair`.
- **Implemented in** — `src/skills/text_modification.py`; uses `src/flows/refinement.py::SuggesterEditorPair`.
- **Paper citation** — §2.2, lines 185–187 ("The refinement flow consists of only one Suggester-Editor pair. The Suggester-Editor duo increase the complexity of the generated instructions while taking as input the text and the task modification instruction as input." + the Suggestions/Modified Instructions example).
- **Method hyperparameters**
  - `textmod_num_suggester_editor_pairs` = `1` — §2.2, line 185 ("only one Suggester-Editor pair").
  - `textmod_refinement_goals` = `[UNRESOLVED — search target: §2.2 lines 185–187 demonstrates by example only (narrative / poetic / social-media style suggestions → modified instructions). No enumerated goal list. The suggester's system message is constructed from the by-example behavior; the paper does not formalize a goal set.]`
- **Implementation-ready pseudocode**
  - Construct exactly **one** `SuggesterEditorPair`. The suggester system message directs the LLM to "increase the complexity of the generated instructions" (§2.2 line 185), taking as input "the text and the task modification instruction" (§2.2 line 185) — mirroring the paper's example suggestions (§2.2 lines 185–187: "Incorporate a fictional narrative…", "Translate the event details into a poetic format…", "Frame the event details as a social media post…"). The editor system message directs the LLM to produce the corresponding "Modified Instruction" (§2.2 lines 185–187).
  - Inputs: the (text, modification-instruction) pair from Alg-9 via Alg-3.
  - Output: the original instruction plus the refined variants (one per suggestion).
  - Steps: the generic Refinement Flow (Alg-4) with `pairs = [the_single_pair]`.
- **Inference / prediction procedure** — see Alg-4; for Text-Mod, `num_suggester_editor_pairs = 1` (§2.2 line 185).
- **Appendix cross-check** — no appendix detail; §2.2 lines 185–187 is the sole specification. No conflict.

---

### §2 / Alg-11 — Tool Use: Content Transformation Flow (API synthesis / library reconstruction)

- **File / function** — `→ §5 / src/skills/tool_use.py::ToolUseContentTransformationFlow`; `→ §5 / src/skills/tool_use.py::ApiRetrievalAgent` (strategy 1).
- **Implemented in** — `src/skills/tool_use.py` (the `ToolUseContentTransformationFlow` + `ApiRetrievalAgent` + hypothesize agent); `src/llm_client.py` (the `ApiSpec`/`ApiParameter` pydantic models the flow synthesizes and parses).
- **Paper citation** — §2.3, lines 189–298 ("We use source code snippets or an API description[26] as the random seed. If source code snippets has been used as the seed, a content transformation agent is used to synthesize an API description from the code snippet. The goal of the Content Transformation Flow is to synthesize list of APIs from the random seed. API lists are created by either: (1) using an API retrieval agent that iteratively searches for similar code to expand the API list or (2) the agent uses the LLM to hypothesize other APIs present in the library." + the Library Reconstruction example).
- **Method hyperparameters**
  - `tooluse_seed_types` = 2 — §2.3, line 193: "source code snippets or an API description" (the seed is one of these two forms).
  - `tooluse_api_expansion_strategies` = 2 — §2.3, line 193: strategy (1) "API retrieval agent that iteratively searches for similar code to expand the API list"; strategy (2) "the agent uses the LLM to hypothesize other APIs present in the library".
  - `tooluse_api_retrieval_iterations` = `[UNRESOLVED — search target: §2.3 line 193 says the retrieval agent "iteratively searches" but does not pin an iteration count or termination criterion. Implement as iterate-until-no-new-APIs with a max-iterations cap, citing §2.3 line 193.]`
  - `api_spec_schema` = each API is `{name, description, parameters: {type, properties}, required}` — §2.3, lines 203–298 (verbatim JSON structure in the example).
- **Implementation-ready pseudocode**
  - Inputs: `seed: Seed` (either a source-code snippet or a single API description, §2.3 line 193), `strategy: "retrieval" | "hypothesize"`, `search_api: SearchAPI | None` (required for strategy 1).
  - Output: `list[ApiSpec]` — the synthesized API list (seed API + expanded APIs), §2.3 lines 217–298.
  - Steps:
    1. **Normalize the seed to an API description.** If the seed is a source-code snippet, run a content-transformation agent that "synthesize[s] an API description from the code snippet" (§2.3 line 193) → `seed_api: ApiSpec`. If the seed is already an API description (§2.3 lines 201–214, the "View All Food Items" example), parse it directly via `ApiSpec.model_validate_json` → `seed_api`.
    2. Initialize `api_list = [seed_api]`.
    3. **Expand the API list** per the chosen strategy:
       - **Strategy 1 — API retrieval agent (iterative search):** §2.3 line 193. Loop:
         a. The API retrieval agent uses `search_api` to "search for similar code" (§2.3 line 193).
         b. From retrieved code, extract/synthesize additional `ApiSpec` objects.
         c. Append novel APIs (deduplicate by `name`) to `api_list`.
         d. Terminate when no new APIs are found or `max_iterations` is reached (`[UNRESOLVED]` per above).
       - **Strategy 2 — LLM hypothesize:** §2.3 line 193. A single agent call: "uses the LLM to hypothesize other APIs present in the library" (§2.3 line 193) given `api_list` as context → emit a JSON list of hypothesized `ApiSpec` objects → append to `api_list`.
    4. Return `api_list` (this is the "Reconstructed Remaining APIs from the Library", §2.3 lines 217–298).
  - Boundary conditions: strategy 1 requires a `SearchAPI` tool (§1 line 27 — "search and code interpreters"; §2 line 76); if absent, fall back to strategy 2. Empty expansion → `api_list = [seed_api]` only.
- **Inference / prediction procedure** —
  1. Receive a code snippet or single API description as seed (§2.3 line 193).
  2. Normalize to an `ApiSpec` (synthesize-from-code if needed, §2.3 line 193).
  3. Expand via strategy 1 (iterative retrieval search) or strategy 2 (LLM hypothesize) — §2.3 line 193.
  4. Emit the full `list[ApiSpec]` to the Tool-Use Seed Instruction Flow (Alg-12).
- **Appendix cross-check** — no appendix detail on Tool-Use; §2.3 main body (lines 189–298) is the sole specification. No conflict.

---

### §2 / Alg-12 — Tool Use: Seed Instruction taxonomy (7 leaf task categories)

- **File / function** — `→ §5 / src/taxonomies/tool_use.py::TOOL_USE_TASK_CATEGORIES` (registry); one `Agent` per category via `src/agent.py::Agent`.
- **Implemented in** — `src/taxonomies/tool_use.py` (the 7-entry registry data + the `TOOL_USE_SYSTEM_MESSAGE_TEMPLATE`); `src/skills/tool_use.py` (`build_tooluse_agents` instantiates the registry tuples into running `Agent` objects).
- **Paper citation** — §2.3, lines 300–319 ("The seed instruction creation flow, consume the list of APIs and employs variety of agents to create several tasks of the following types:" + the verbatim enumerated list). The paper lists **4 top-level numbered items** (§2.3 lines 302, 310, 316, 318) that expand to **7 leaf task categories** (1(a,b,c), 2(a,b), 3, 4 — §2.3 lines 302–318). The registry implements the **7 leaf categories**, the actionable per-agent unit; it is extensible per §2 line 72.
- **Method hyperparameters**
  - `tooluse_num_task_categories` = `7` — §2.3, lines 302–318 (7 leaf categories, organized under 4 top-level numbered items: items 1 and 2 each carry sub-items (a)/(b)/(c), items 3 and 4 are single-leaf).
  - The 7 leaf task categories (transcribed verbatim from §2.3, lines 302–318):
    1. **Single-API task — all necessary parameters supplied** — §2.3 lines 302–304 (item 1(a): "Tasks that require the use of a single API: (a) Tasks where the input supplies all necessary parameters.").
    2. **Single-API task — superfluous parameters** — §2.3 lines 302, 306 (item 1(b): "(b) Tasks where the input includes superfluous parameters.").
    3. **Single-API task — missing some required parameters** — §2.3 lines 302, 308 (item 1(c): "(c) Tasks where the input is missing some required parameters.").
    4. **Multi-API task — all necessary parameters supplied** — §2.3 lines 310–312 (item 2(a): "Tasks that necessitate the use of multiple APIs: (a) Tasks where the input provides all necessary parameters.").
    5. **Multi-API task — missing some required parameters** — §2.3 lines 310, 314 (item 2(b): "(b) Tasks where the input is missing some required parameters.").
    6. **Single-API task — the required API is NOT listed among the available APIs** — §2.3 line 316 (item 3: "Tasks that require a single API which is not listed among the available APIs.").
    7. **Multi-API task — lacking some of the essential APIs in the provided list** — §2.3 line 318 (item 4: "Tasks that require multiple APIs but lack some of the essential APIs in the provided list.").
  - `tooluse_system_message_template` = the **API-use system message** transcribed verbatim from §2.3, lines 326–350 (the "ACTION_TYPE : API_CALL" / "ACTION_TYPE : STOP" protocol with `FINAL_ANSWER` and `FAILED` actions). This system message is the runtime contract for the generated multi-turn conversations (§2.3 lines 324–407).
- **Implementation-ready pseudocode**
  - The registry is a list of 7 `(category_label, instructions)` tuples, one per leaf task category above. Each `instructions` directs the agent to consume a `list[ApiSpec]` and "create several tasks of the [category] type" (§2.3 line 300), producing a user-turn that, combined with the `tooluse_system_message_template` (§2.3 lines 326–350), seeds a multi-turn API-use conversation.
  - Inputs: `api_list: list[ApiSpec]` (from Alg-11).
  - Output: a set of task specifications, each expandable into a (system_message, user_turn) pair (§2.3 lines 326–356 example).
  - Steps: the Seed Instruction Flow (Alg-3) engages the Tool-Use taxonomy agents over the `api_list`; each emits tasks of its category.
  - Boundary conditions: the categories whose task definition includes a missing/absent-API condition — namely categories **3** (single-API, missing some required parameters), **5** (multi-API, missing some required parameters), **6** (single-API not in the available list), and **7** (multi-API, lacking some essential APIs) — require the generated conversation to reach a `FAILED` or clarification turn per the system-message protocol (§2.3 lines 340–344: "b) you have determined that the appropriate APIs are not available. c) you discovered that user did not provide values for some required parameter").
- **Inference / prediction procedure** —
  1. Consume the `list[ApiSpec]` from Alg-11 (§2.3 line 300).
  2. Each taxonomy agent generates tasks of its category (§2.3 lines 302–318).
  3. Each task is realized as a multi-turn conversation following the API-use system message (§2.3 lines 326–350), with the teacher LLM producing the assistant turns and a stub producing the `"USER:"` API-result turns (the JSON returns in §2.3 lines 358–407). `[UNRESOLVED — search target: the paper shows the conversation only by example (§2.3 lines 358–407) and never formalizes how the simulated API-execution results (the `"USER:"` JSON returns) are produced — whether the teacher LLM fabricates them or a real API is called. Implement as a pluggable API-result generator (LLM-simulated by default), citing §2.3 lines 358–407; do NOT invent a concrete execution backend.]`
- **Appendix cross-check** — no appendix detail; §2.3 main body is the sole specification. No conflict.

---

### §2 / Alg-13 — Tool Use: Refinement Flow

- **File / function** — `→ §5 / src/skills/tool_use.py::build_tooluse_refinement_pair`.
- **Implemented in** — `src/skills/tool_use.py`; uses `src/flows/refinement.py::SuggesterEditorPair`.
- **Paper citation** — §2.3, line 320 ("The goal of the Refinement flow is to increase the complexity, for e.g., looking at the task and the conversation and to suggest refinements to increase the number of steps required to solve the task.").
- **Method hyperparameters**
  - `tooluse_refinement_goal` = single goal, verbatim: "increase the number of steps required to solve the task" — §2.3, line 320.
  - `tooluse_num_suggester_editor_pairs` = `[UNRESOLVED — search target: §2.3 line 320 does not state the pair count; the singular "the Refinement flow" suggests one pair but the paper is silent. Default to 1 pair, citing §2.3 line 320.]`
- **Implementation-ready pseudocode**
  - Construct a `SuggesterEditorPair`. The suggester system message directs the LLM to "look at the task and the conversation and suggest refinements to increase the number of steps required to solve the task" (§2.3 line 320). The editor applies each suggestion to produce a more multi-step version of the conversation.
  - Inputs: the (task, conversation) pairs from Alg-12 via Alg-3.
  - Output: the original conversations plus refined (more-step) variants.
  - Steps: the generic Refinement Flow (Alg-4) with the Tool-Use goal.
- **Inference / prediction procedure** — see Alg-4; for Tool-Use the refinement goal is "increase the number of steps required to solve the task" (§2.3 line 320).
- **Appendix cross-check** — no appendix detail; §2.3 line 320 is the sole specification. No conflict.

---

### §2 / Alg-14 — 17-Skill Framework (generic + extensible to the 14 under-specified skills)

- **File / function** — `→ §5 / src/orchestrator.py::SkillRegistry`.
- **Implemented in** — `src/orchestrator.py`; populated by `src/skills/reading_comprehension.py`, `src/skills/text_modification.py`, `src/skills/tool_use.py`.
- **Paper citation** — §2, lines 78–80 ("We implemented these flows for 17 different skills, each having multiple subcategories. The skills include reading comprehension, question answering, coding, retrieval augmented generation, creative writing, tool/API use and Web control. The full list is provided in Table 1"); Table 1, lines 87–89 (the verbatim 17-skill list); §2, lines 80–85 (the 3 case studies: RC, Text Modification, Tool Use).
- **Method hyperparameters**
  - `framework_num_skills_implemented` = `17` — §2, line 78; Table 1, lines 87–89.
  - `framework_num_skills_fully_specified` = `3` — §2, lines 80–85 (RC, Text Modification, Tool Use are the detailed case studies).
  - The 17 skills (transcribed from Table 1, lines 87): Reading Comprehension; Open Domain Question Answering; Text Modification; Web Agent; Brain Teaser; Analytical Reasoning; Multiple Choice Questions; Data To Text; Fermi; Coding; Text Extraction; Text Classification; Retrieval Augmented Generation; Tool Use; Creative Content Generation; Few Shot Reasoning; Conversation.
- **Implementation-ready pseudocode**
  - The framework defines a `Skill` bundle = `(content_transformation_agents, seed_instruction_taxonomy, refinement_pairs)` for each skill, plus a `SkillRegistry` mapping `skill_name -> Skill`.
  - The 3 fully-specified skills (RC, Text Modification, Tool Use) are wired concretely via Alg-6..Alg-13.
  - The remaining 14 skills (Open Domain QA, Web Agent, Brain Teaser, Analytical Reasoning, Multiple Choice Questions, Data To Text, Fermi, Coding, Text Extraction, Text Classification, RAG, Creative Content Generation, Few Shot Reasoning, Conversation): `[UNRESOLVED — search target: Table 1 (§2 lines 87) gives only one-line descriptions for each; the skill-specific flows (transformation agents, taxonomy, refinement pairs) are NOT detailed in the paper. Rely on the generic framework (Alg-2/3/4) — a user can register a skill by supplying its three flow inputs. Do NOT invent per-skill detail.]`
  - The orchestrator (Alg-5) runs the end-to-end loop over a skill's bundle.
- **Inference / prediction procedure** — the framework runtime is Alg-5; the skill registry supplies the per-skill flow inputs. For the 3 case-study skills, the inputs are concrete (Alg-6..13); for the other 14, the user supplies them.
- **Appendix cross-check** — Table 1 (main body) is the sole 17-skill list; no appendix restatement. No conflict.

---

## §5 — Implementation order

> Files are grouped into 4 phases. Within a phase, files are ordered by dependency (earlier = no upstream dependency within the phase). Every `§2 / Alg-X` named in a file's `Plan references` appears in that algorithm's `Implemented in` list (symmetry).

#### Phase 1 — Core abstractions & interfaces

`src/types.py`
- **Purpose** — define the shared data records that flow between stages: `Seed` (raw text/code + metadata), `TransformedSeed` (raw + transformed content + source-agent role), `Instruction` (the (prompt-side) instruction payload, e.g. (passage, question) or (text, modification-instruction) or (system_message, user_turn)), `Suggestion` (suggester output), and the refinement i/o carriers.
- **Public interface** — `@dataclass Seed(text: str, kind: Literal["text","code"])`; `@dataclass TransformedSeed(raw: Seed, content: str, source_agent: str)`; `@dataclass Instruction(payload: dict, skill: str, category: str)`; `@dataclass Suggestion(text: str)`.
- **Depends on** — none.
- **Consumed by** — `src/agent.py`, `src/llm_client.py`, `src/flows/content_transformation.py`, `src/flows/seed_instruction.py`, `src/flows/refinement.py`, `src/skills/*`, `src/orchestrator.py`.
- **Plan references** — — (shared data records only; defines no algorithm. The carriers `Seed`/`TransformedSeed`/`Instruction` are operated on by Alg-1..Alg-5 but this file implements none of them.)

`src/llm_client.py`
- **Purpose** — model/provider configuration + `@function_tool`-backed injectable tool factories + `ApiSpec`/`ApiParameter` pydantic models. REPURPOSED from the old `LLMClient.chat` wrapper to a configuration/factory module backing the SDK substrate. Houses: (a) a model-resolution helper that returns a model string or an `OpenAIChatCompletionsModel` given a pluggable model id + optional api key / base url (calling `set_default_openai_client(AsyncOpenAI(...))` for a global custom provider, or constructing a per-agent `OpenAIChatCompletionsModel(model=..., openai_client=AsyncOpenAI(...))`, per context7 `/openai/openai-agents-python` v0.7.0 `models/index.md` / `config.md`); (b) the `@function_tool`-decorated injectable tool factories for `SearchAPI` / `CodeInterpreter` / `Calculator` (§2 line 76 — full list; §1 line 23 — full list incl. calculator) — each a typed Python callable decorated with the Agents SDK `@function_tool`, passed to `Agent(..., tools=[fn])` when a tool-using agent is built (bodies are injectable; the paper does not name a concrete provider); (c) the `ApiParameter`/`ApiSpec` pydantic models for the Tool-Use JSON structure (§2.3 lines 203–298). The old `LLMClient.chat` method is dropped — the SDK's `Runner.run_sync` is now the only run path.
- **Public interface** — `def resolve_model(model: str | None = None, *, api_key: str | None = None, base_url: str | None = None) -> str | Model` (default `model="gpt-4"` per §1 line 27; if `base_url`/`api_key` given, builds an `AsyncOpenAI` client and returns an `OpenAIChatCompletionsModel`, or sets it globally via `set_default_openai_client`; otherwise returns the model string id and the SDK reads `OPENAI_API_KEY` from env); `def make_search_tool(impl: Callable[[str], list[str]] | None = None)` / `def make_code_interpreter_tool(impl: Callable[[str], str] | None = None)` / `def make_calculator_tool(impl: Callable[[str], str] | None = None)` — each returns a `@function_tool`-decorated callable (the Agents SDK tool), wrapping the injected body or a pluggable default; `class ApiParameter(BaseModel)` / `class ApiSpec(BaseModel)` with fields `name, description, parameters, required`.
- **Depends on** — `src/types.py`; `openai-agents` (§1 — `function_tool`, `OpenAIChatCompletionsModel`, `set_default_openai_client`, `Model`); `openai` (§1 — `AsyncOpenAI`); `pydantic` (§1).
- **Consumed by** — `src/agent.py`, `src/skills/tool_use.py`, `src/flows/content_transformation.py`.
- **Plan references** — §1 / openai-agents; §1 / openai; §1 / pydantic; §2 / Alg-1; §2 / Alg-11.

`src/agent.py`
- **Purpose** — implement the generic `Agent` abstraction (§2 line 76) on top of the OpenAI Agents SDK. Builds an SDK `agents.Agent` internally and exposes the unchanged `Agent.run(user_message) -> str` contract so downstream flows/skills/orchestrator are unaffected by the SDK substrate. The system message IS the SDK `Agent.instructions` (the role + instruction set, §2 line 76); the teacher LLM is the SDK `Agent.model` (GPT-4 per §1 line 27); optional tools are `@function_tool`-decorated callables from `src/llm_client.py`.
- **Public interface** — `class Agent: def __init__(self, role: str, instructions: str, *, model: str | None = None, tools: list | None = None, api_key: str | None = None, base_url: str | None = None, temperature: float | None = None) -> None; def run(self, user_message: str) -> str`. (The signature is the preserved public contract; internally the constructor resolves the model via `src/llm_client.resolve_model`, then builds `self._sdk_agent = agents.Agent(name=role, instructions=instructions, model=<resolved>, tools=<resolved @function_tool list>)`, and `run` returns `Runner.run_sync(self._sdk_agent, user_message).final_output` — context7 `/openai/openai-agents-python` v0.7.0, `agents.md` / `index.md`.)
- **Depends on** — `openai-agents` (§1 — `Agent`, `Runner`); `src/llm_client.py` (model resolution + tool factories); `src/types.py`.
- **Consumed by** — `src/flows/content_transformation.py`, `src/flows/seed_instruction.py`, `src/flows/refinement.py`, `src/taxonomies/*`, `src/skills/*`.
- **Plan references** — §1 / openai-agents; §2 / Alg-1.

#### Phase 2 — Taxonomy data (extensible registries)

`src/taxonomies/reading_comprehension.py`
- **Purpose** — hold the RC content-transformation registry (9 agents, Appendix A.1 lines 664–680) and the RC seed-instruction taxonomy registry (15 enumerated of 43 question types, Appendix A.1 lines 684–712). Each entry is a `(label, instructions)` tuple consumable by `Agent`. Both registries are plain lists (extensible per §2 line 72). The registry DATA (the `(label, instructions)` tuples) is UNCHANGED; only the builder helper signature now takes model/provider config instead of an `LLMClient`.
- **Public interface** — `RC_TRANSFORMATION_AGENTS: list[tuple[str, str]]` (9 entries); `RC_QUESTION_TYPES: list[tuple[str, str]]` (15 entries); helper `build_rc_agents(model, *, api_key: str | None = None, base_url: str | None = None) -> tuple[list[Agent], list[Agent]]` returning (transformation_agents, taxonomy_agents) — each `Agent` constructed with `Agent(role, instructions, model=model, api_key=api_key, base_url=base_url)`.
- **Depends on** — `src/agent.py`; `src/llm_client.py`.
- **Consumed by** — `src/skills/reading_comprehension.py`.
- **Plan references** — §2 / Alg-6; §2 / Alg-7.

`src/taxonomies/text_modification.py`
- **Purpose** — hold the Text-Modification seed-instruction taxonomy registry (18 types, Appendix A.2 lines 718–752) as an extensible list of `(label, instructions)` tuples. The registry DATA is UNCHANGED; only the builder helper signature now takes model/provider config instead of an `LLMClient`.
- **Public interface** — `TEXT_MODIFICATION_TYPES: list[tuple[str, str]]` (18 entries); helper `build_textmod_agents(model, *, api_key: str | None = None, base_url: str | None = None) -> list[Agent]`.
- **Depends on** — `src/agent.py`; `src/llm_client.py`.
- **Consumed by** — `src/skills/text_modification.py`.
- **Plan references** — §2 / Alg-9.

`src/taxonomies/tool_use.py`
- **Purpose** — hold the Tool-Use seed-instruction taxonomy registry (7 leaf task categories, §2.3 lines 302–318) and the API-use system-message template (§2.3 lines 326–350, transcribed verbatim). The registry DATA is UNCHANGED; only the builder helper signature now takes model/provider config instead of an `LLMClient`.
- **Public interface** — `TOOL_USE_TASK_CATEGORIES: list[tuple[str, str]]` (7 entries); `TOOL_USE_SYSTEM_MESSAGE_TEMPLATE: str`; helper `build_tooluse_agents(model, *, api_key: str | None = None, base_url: str | None = None) -> list[Agent]`.
- **Depends on** — `src/agent.py`; `src/llm_client.py`.
- **Consumed by** — `src/skills/tool_use.py`.
- **Plan references** — §2 / Alg-12.

#### Phase 3 — Generic flows

`src/flows/content_transformation.py`
- **Purpose** — implement the generic Content Transformation Flow (§2 lines 65–67): randomly pick one transformation agent (§2.1 line 99; §2.2 line 183) and run it over the seed to produce a `TransformedSeed`. Consumes the `Agent.run(user_message)->str` contract; substrate-agnostic.
- **Public interface** — `class ContentTransformationFlow: def __init__(self, agents: list[Agent], rng: random.Random = None) -> None; def run(self, seed: Seed) -> TransformedSeed`.
- **Depends on** — `src/agent.py`; `src/types.py`.
- **Consumed by** — `src/skills/reading_comprehension.py`, `src/skills/text_modification.py`, `src/skills/tool_use.py` (Tool-Use subclasses/overrides this for API synthesis), `src/orchestrator.py`.
- **Plan references** — §2 / Alg-2.

`src/flows/seed_instruction.py`
- **Purpose** — implement the generic Seed Instruction Generation Flow (§2 line 72): engage a (skill-defined) subset of taxonomy agents over the transformed seed and aggregate their emitted instructions. Consumes the `Agent.run(user_message)->str` contract; substrate-agnostic.
- **Public interface** — `class SeedInstructionFlow: def __init__(self, taxonomy_agents: list[Agent], engagement_policy: str = "subset", skill: str = "", rng: random.Random | None = None) -> None; def run(self, transformed: TransformedSeed, engaged_subset: list[str] | None = None) -> list[Instruction]`. (The added `skill: str = ""` param stamps the skill name onto every emitted `Instruction.skill`; the generic flow is skill-agnostic so the skill name is injected by the per-skill wiring. Paper-silent: the paper names the 17 skills in Table 1, §2 line 78, but does not specify how the skill name reaches the generic flow.) Two engagement policies are supported: `"subset"` (default — §2.1 line 131: engage the `engaged_subset` if provided else all agents; this is the RC policy) and `"random_one"` (§2.2 line 183: "randomly picks one of the 18 agents" — pick exactly one taxonomy agent via `rng.choice` per `run` and ignore `engaged_subset`; this is the Text-Modification policy, PAPER-STATED per §2.2 line 183). The `rng` param (paper-silent RNG; default `random.Random()`) is used only by `"random_one"`. Also adds a paper-silent module-level `parse_instructions(text: str) -> list[str]` helper that recovers discrete instruction items from an agent's free-text output (the paper states agents "generates a list of questions" §2.1 line 131 / "creates several text modification tasks" §2.2 line 159 but never specifies the output format — demonstrated by example only).
- **Depends on** — `src/agent.py`; `src/types.py`.
- **Consumed by** — `src/skills/reading_comprehension.py`, `src/skills/text_modification.py`, `src/skills/tool_use.py`, `src/orchestrator.py`.
- **Plan references** — §2 / Alg-3.

`src/flows/refinement.py`
- **Purpose** — implement the generic Instruction Refinement Flow with Suggester-Editor agents (§2 lines 74). Defines `SuggesterEditorPair` (a suggester `Agent` + an editor `Agent`) and `RefinementFlow` that iterates each instruction over each pair (suggest → parse → edit per suggestion). Consumes the `Agent.run(user_message)->str` contract; substrate-agnostic.
- **Public interface** — `@dataclass SuggesterEditorPair(suggester: Agent, editor: Agent)`; `class RefinementFlow: def __init__(self, pairs: list[SuggesterEditorPair]) -> None; def run(self, instructions: list[Instruction]) -> list[Instruction]`.
- **Depends on** — `src/agent.py`; `src/types.py`.
- **Consumed by** — `src/skills/reading_comprehension.py`, `src/skills/text_modification.py`, `src/skills/tool_use.py`, `src/orchestrator.py`.
- **Plan references** — §2 / Alg-4.

#### Phase 4 — Skill-specific flow wirings + orchestration

`src/skills/reading_comprehension.py`
- **Purpose** — wire the RC skill: build the 9 transformation agents + 15 taxonomy agents (via `src/taxonomies/reading_comprehension.py`), build the multiple RC Suggester-Editor pairs with the 3 verbatim refinement goals (§2.1 line 147), and bundle them into the three generic flows.
- **Public interface** — `def build_rc_skill(model, *, api_key: str | None = None, base_url: str | None = None) -> SkillFlows` (returns the content-transformation / seed-instruction / refinement flow instances wired for RC); `def build_rc_refinement_pairs(model, *, api_key: str | None = None, base_url: str | None = None) -> list[SuggesterEditorPair]`. (Both take model/provider config instead of an `LLMClient`, threading it into the taxonomy builders and the `Agent` constructor.)
- **Depends on** — `src/taxonomies/reading_comprehension.py`; `src/flows/content_transformation.py`; `src/flows/seed_instruction.py`; `src/flows/refinement.py`; `src/agent.py`; `src/llm_client.py`; `src/types.py`.
- **Consumed by** — `src/orchestrator.py`.
- **Plan references** — §2 / Alg-6; §2 / Alg-7; §2 / Alg-8.

`src/skills/text_modification.py`
- **Purpose** — wire the Text-Modification skill: build the 18 taxonomy agents (via `src/taxonomies/text_modification.py`), build the single Suggester-Editor pair (§2.2 line 185), and bundle into the three flows. Note Text-Mod's content-transformation is often identity on the raw seed (§2.2 line 155).
- **Public interface** — `def build_textmod_skill(model, *, api_key: str | None = None, base_url: str | None = None) -> SkillFlows`; `def build_textmod_refinement_pair(model, *, api_key: str | None = None, base_url: str | None = None) -> SuggesterEditorPair`. (Take model/provider config instead of an `LLMClient`.)
- **Depends on** — `src/taxonomies/text_modification.py`; `src/flows/content_transformation.py`; `src/flows/seed_instruction.py`; `src/flows/refinement.py`; `src/agent.py`; `src/llm_client.py`; `src/types.py`.
- **Consumed by** — `src/orchestrator.py`.
- **Plan references** — §2 / Alg-9; §2 / Alg-10.

`src/skills/tool_use.py`
- **Purpose** — wire the Tool-Use skill: implement the Tool-Use-specific Content Transformation Flow (API synthesis / library reconstruction with the 2 expansion strategies, §2.3 line 193 — overriding the generic random-pick since Tool-Use transformation is a deterministic two-strategy procedure, not a random-pick-from-N), the `ApiRetrievalAgent` (strategy 1, uses the `search_api_tool` `@function_tool`), the hypothesize agent (strategy 2, inline `Agent`), the Tool-Use-specific Seed Instruction Flow (7 leaf-task-category taxonomy agents → `Instruction`s carrying the verbatim API-use system message + a user turn, §2.3 lines 300, 326-356), the multi-turn-conversation response generator (§2.3 lines 324-407, paper-silent executor), and the single refinement pair with the "increase the number of steps" goal (§2.3 line 320).
- **Public interface** — `class ToolUseContentTransformationFlow: def __init__(self, model, *, api_key: str | None = None, base_url: str | None = None, search_api_tool: Callable | None = None, strategy: str = "retrieval", max_iterations: int = 5) -> None; def run(self, seed: Seed) -> list[ApiSpec]`; `class ApiRetrievalAgent(model, *, api_key=None, base_url=None, search_api_tool=None)` with `.discover(api_list: list[ApiSpec]) -> list[ApiSpec]`; `class ToolUseSeedInstructionFlow: def __init__(self, taxonomy_agents: list[Agent], skill: str = "Tool Use") -> None; def run(self, api_list: list[ApiSpec]) -> list[Instruction]`; `def generate_tooluse_response(system_message: str, user_turn: str, *, model, api_key: str | None = None, base_url: str | None = None, api_executor=None) -> str`; `def build_tooluse_skill(model, *, api_key: str | None = None, base_url: str | None = None, search_api_tool: Callable | None = None, strategy: str = "retrieval") -> SkillFlows`; `def build_tooluse_refinement_pair(model, *, api_key: str | None = None, base_url: str | None = None) -> SuggesterEditorPair`. (Take model/provider config instead of an `LLMClient`; `search_api_tool` is a `@function_tool`-backed callable from `src/llm_client.make_search_tool`, injected by the caller — strategy 1 falls back to strategy 2 when it is `None`, §2.3 line 193 boundary.)
- **Tool-Use SkillFlows internal type-consistency** — unlike RC / Text-Mod, the Tool-Use Content Transformation Flow returns `list[ApiSpec]` (§2.3 lines 217-298), NOT a `TransformedSeed`. The Tool-Use Seed Instruction Flow consumes exactly `list[ApiSpec]` (§2.3 line 300: "consume the list of APIs"). The bundle is therefore *internally* type-consistent at the Seed-Instruction hand-off (`ct.run(seed) -> list[ApiSpec]` → `si.run(api_list: list[ApiSpec]) -> list[Instruction]`); the orchestrator (Alg-5) drives the three flows generically (`ct.run → si.run → rf.run`) and each skill bundle only needs to be internally consistent at those hand-off points.
- **Paper-silent injectable defaults (documented in-file)** — (1) `max_iterations=5` for the strategy-1 retrieval loop (§2.3 line 193 says "iteratively searches" but pins no count; `[UNRESOLVED]` per Alg-11 — loop also stops on a no-new-APIs pass); (2) `generate_tooluse_response`'s `api_executor` (§2.3 lines 376-399 show the `"USER:"` API-result turns by example only and name no runtime — injectable `@function_tool`, raises a descriptive `RuntimeError` *at call time* if none supplied); (3) the Tool-Use refinement pair count (§2.3 line 320 refers to "the Refinement flow" in the singular but states no count — default 1 pair; `[UNRESOLVED]` per Alg-13); (4) the search provider backing `ApiRetrievalAgent` (§1 lines 27-31 name "search" only generically — injected as `search_api_tool`).
- **Depends on** — `src/taxonomies/tool_use.py`; `src/flows/refinement.py`; `src/agent.py`; `src/llm_client.py`; `src/types.py`; `openai-agents` (§1 — `function_tool`, used by `generate_tooluse_response`'s local `api_executor`). NOTE: this file does NOT depend on `src/flows/seed_instruction` — Tool-Use uses its own `ToolUseSeedInstructionFlow` (consuming `list[ApiSpec]`, not a `TransformedSeed`) rather than the generic `SeedInstructionFlow`.
- **Consumed by** — `src/orchestrator.py`.
- **Plan references** — §2 / Alg-11; §2 / Alg-12; §2 / Alg-13.

`src/orchestrator.py`
- **Purpose** — implement the end-to-end AgentInstruct orchestration loop (Figure 2, §2 lines 51–63) and the 17-skill `SkillRegistry` (§2 line 78, Table 1). The loop assembles seeds, iterates each through the three flows, applies the (pluggable) verification filter (§1 lines 31–32), and accumulates the synthetic (prompt, response) dataset. Consumes the `Agent.run(user_message)->str` contract; substrate-agnostic.
- **Public interface** — `SkillFlows` is **defined in `src/types.py`, not here** (avoids a circular import since the `src/skills/*` modules construct/return `SkillFlows` and the orchestrator imports those skill modules); the orchestrator imports `SkillFlows` from `src.types` (no re-export). `class SkillRegistry` exposes the 17 Table-1 names as `SKILL_NAMES` (verbatim, §2 line 87); `def register(self, name: str, flows: SkillFlows) -> None`; `def get(self, name: str) -> SkillFlows` (raises `KeyError` with a clear message if absent). `class AgentInstructOrchestrator: def __init__(self, skill_flows: SkillFlows, verification_filter: Callable[[Instruction], bool] | None = None) -> None; def run(self, seeds: Iterable[Seed]) -> list[Instruction]`. `def build_default_registry(model, *, api_key: str | None = None, base_url: str | None = None, search_api_tool=None, strategy: str = "retrieval") -> SkillRegistry` — factory realizing the Alg-14 "3 wired + 14 extensible" structure: builds the 3 case-study skills via their `build_*_skill` builders and `register()`s them under their Table-1 names ("Reading Comprehension", "Text Modification", "Tool Use"); the other 14 skills are `[UNRESOLVED]` per Alg-14 and left for user registration. The orchestrator is **flow-agnostic**: it imports no flow class (`ContentTransformationFlow` / `SeedInstructionFlow` / `RefinementFlow` / the Tool-Use variants) and drives the three bundled flows of a `SkillFlows` via their duck-typed `.run()` methods — each bundle is internally type-consistent at the two hand-off points (RC / Text-Mod: `TransformedSeed`→`SeedInstructionFlow`; Tool-Use: `list[ApiSpec]`→`ToolUseSeedInstructionFlow`).
- **Depends on** — `src/types.py`; `src/skills/reading_comprehension.py`; `src/skills/text_modification.py`; `src/skills/tool_use.py`. (Does NOT import the `src/flows/*` modules — the orchestrator drives the bundled flows via duck-typed `.run()` calls and is deliberately flow-class-agnostic.)
- **Consumed by** — none (top-level entry point).
- **Plan references** — §2 / Alg-5; §2 / Alg-14.
