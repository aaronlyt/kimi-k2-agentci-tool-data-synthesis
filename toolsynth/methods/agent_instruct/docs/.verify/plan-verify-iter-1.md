# Plan Verify Log — 2407.03502 AgentInstruct — iteration 1

Fresh full re-audit. Ground truth: `paper.md` only (no `addendum.md`). Plan under audit: `plan.md`. Scope = METHOD only (agentic flows, Agent abstraction, taxonomies, Suggester-Editor refinement, orchestration loop, three case-study wirings, App. A.1 / A.2 taxonomy lists). Evaluation metrics, baselines, Orca-Bench scoring, benchmark numbers, training hyperparameters (dataset sizes, batch size, lr, epochs) are OUT OF SCOPE.

The OpenAI Agents SDK substrate signatures cited in plan §1 were independently verified against context7 `/openai/openai-agents-python` v0.7.0 (`agents.md`, `index.md`, `results.md`, `models/index.md`, `config.md`) during this audit — see the Alg-1 mini-section.

## Plan-verify audit — algorithm & method-component fidelity

**Expected algorithm count** (re-enumerated from the full paper, method scope): 14
**§2 algorithm count in plan**: 14 (Alg-1 through Alg-14)

**Walk list (14 paper anchors + §5 aggregate = 15 mini-sections)**: Paper anchor — Alg-1 Generic Agent abstraction · Paper anchor — Alg-2 Content Transformation Flow (generic) · Paper anchor — Alg-3 Seed Instruction Generation Flow (generic) · Paper anchor — Alg-4 Instruction Refinement Flow (Suggester-Editor) · Paper anchor — Alg-5 End-to-end Orchestration Loop (Figure 2) · Paper anchor — Alg-6 RC Content Transformation agents (9) · Paper anchor — Alg-7 RC Seed Instruction taxonomy (43 total / 15 enumerated) · Paper anchor — Alg-8 RC Refinement (3 goals, multiple pairs) · Paper anchor — Alg-9 Text Modification Seed Instruction taxonomy (18) · Paper anchor — Alg-10 Text Modification Refinement (single pair) · Paper anchor — Alg-11 Tool Use Content Transformation (library reconstruction) · Paper anchor — Alg-12 Tool Use Seed Instruction taxonomy (7 leaf categories) · Paper anchor — Alg-13 Tool Use Refinement · Paper anchor — Alg-14 17-Skill Framework · §5 — Algorithm-implementing files

---

### Walkthrough — one mini-section per paper algorithm anchor, then the §5 aggregate

#### Paper anchor — Algorithm 1 — Generic Agent abstraction

##### Paper evidence

§2, line 76 (verbatim): "Each flow consists of a number of agents. We use a generic definition of an agent, where an agent is powered by an LLM and can optionally have the ability to use tools such as search APIs, code interpreter or a calculator. Each agent has a specific role and set of instructions specified as part of the underlying LLM system message."

§1, lines 27 (GPT-4 named): "High-quality data: using powerful models like GPT-4, coupled with tools like search and code interpreters." §1, lines 21 (powerful model for high-quality data). §1, lines 29–31 (tools list, taxonomy, autonomy). §2, lines 65–74 (each of the three flows "consists of a number of agents"; Suggester-Editor cited).

The paper does NOT name a Python framework, a decoding temperature, a max-token count, or a concrete tool provider. The teacher LLM is named as GPT-4; the tool list is {search APIs, code interpreter, calculator}; "optional" tools means the no-tool agent is valid. Role + instructions live in the system message.

##### Plan entry

`plan.md §2 / Alg-1` (lines 53–76) + `§1 / openai-agents` (lines 15–27). Plan builds the agent on the OpenAI Agents SDK: `agents.Agent(name=role, instructions=<system message>, model=<teacher LLM>, tools=[...])`, driven by `Runner.run_sync(agent, input).final_output`. Method hyperparameters: `model = "gpt-4"` (§1 line 27), `temperature = [UNRESOLVED — paper silent]`.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Agent powered by an LLM (§2 line 76); teacher named GPT-4 (§1 line 27) | Plan Alg-1 `model = "gpt-4"` (§1 line 27) threaded into `agents.Agent(model=...)` (plan lines 59, 62, 65–66); substrate-agnostic `Agent.run(user_message)->str` contract preserved (plan lines 63, 67–68, 70) | Plan names GPT-4 per §1 line 27 and maps the LLM onto `Agent.model`; the substrate choice (OpenAI Agents SDK) is an implementation vehicle that preserves the paper's "powered by an LLM" semantics → match |
| Optional tools: search APIs, code interpreter, calculator (§2 line 76; §1 lines 27–31) | Plan Alg-1 `tools: list = []` (plan line 62); empty = no-tool agent is the majority case for RC/Text-Mod (plan lines 66, 70); tool-using agents (Tool-Use) wired via `@function_tool` (plan lines 22, 47, 65–69); tool bodies injectable/pluggable because the paper names no provider (plan lines 22, 47) | Plan preserves "optional" (empty `tools` list valid) and names exactly the paper's three tool types as injectable `@function_tool` callables; does not invent a provider → match |
| Role + instructions specified as part of the underlying LLM system message (§2 line 76) | Plan maps role→`Agent.name`, instructions→`Agent.instructions` (plan lines 20, 25, 62, 66: "The system message IS `instructions` — per §2 line 76 the system message holds the agent's role + instruction set") | Plan's mapping (system message = SDK `instructions`) is the canonical SDK semantics, verified against context7 `agents.md` (`Agent(name, instructions, ...)` where instructions is the system-prompt body); preserves the paper's "instructions specified as part of the system message" → match |
| Substrate signatures (`Agent`, `Runner.run_sync`, `@function_tool`, `OpenAIChatCompletionsModel`, `set_default_openai_client`) — paper-silent; substrate is plan's choice | Plan §1 (lines 15–27) and Alg-1 cite context7 `/openai/openai-agents-python` v0.7.0 and list each signature with its doc file | Each SDK signature the plan claims was independently confirmed against context7 v0.7.0 during this audit: `Agent(name, instructions, model, tools)` ✓ (`agents.md`), `Runner.run_sync(agent, input) -> RunResult` / `.final_output` ✓ (`index.md`, `results.md`), `@function_tool` ✓ (`agents.md`), `OpenAIChatCompletionsModel(model, openai_client=AsyncOpenAI(...))` ✓ (`models/index.md`), `set_default_openai_client(AsyncOpenAI(...))` ✓ (`config.md`) → match |
| Pseudocode integrity — verbatim transcription, inputs/outputs declared, control flow explicit | Plan Alg-1 pseudocode (lines 62–70): inputs `role, instructions, model, tools` with types; output `Agent.run->str`; numbered steps (resolve model → build SDK agent → `run` returns `Runner.run_sync(...).final_output`); boundary conditions (empty tools = no-tool; no instructions = raise) | Plan pseudocode is faithful to §2 line 76 (no paper formula is paraphrased away — there is no formula here); the only paper-stated content is the prose definition, which the pseudocode operationalizes without contradicting it → match |
| Inference / prediction procedure — the per-agent runtime call | Plan Alg-1 inference (lines 71–75): orchestrator constructs `Agent` → caller invokes `agent.run(user_message)` → one `Runner.run_sync` to GPT-4 → `final_output` is the contribution to the next stage | Covers every stage the paper names (construct with system message; one LLM call per agent invocation; output feeds the next flow stage); cites §2 line 76, §1 line 27, §2 lines 57–61 → match |
| Method hyperparameters — `model`, `temperature` | `model = "gpt-4"` (§1 line 27, resolved); `temperature = [UNRESOLVED — paper silent]` (plan line 60) | `model` resolves to the paper-cited GPT-4; `temperature` carries a concrete search target and is NOT invented → acknowledged (advisory #1) |
| Cross-refs resolve: `File / function` → `§5 / src/agent.py::Agent`; `Implemented in` lists `src/agent.py`, `src/llm_client.py`; paper citation §2 line 76 present | Plan Alg-1 `File / function` = `→ §5 / src/agent.py::Agent` (line 55); `Implemented in` lists `src/agent.py`, `src/llm_client.py` (line 56); citation §2 line 76 + §1 lines 27–31 present (line 57) | §5 `src/agent.py` exists (plan line 454) and lists `Plan references: §2 / Alg-1` (plan line 459) — symmetry holds; `src/llm_client.py` exists (plan line 447) and lists `§2 / Alg-1` (plan line 452) → match |

**Status**: OK

---

#### Paper anchor — Algorithm 2 — Content Transformation Flow (generic)

##### Paper evidence

§2, lines 65–67 (verbatim): "Content Transformation Flow converts the raw seed into an intermediate representation that simplifies the creation of instructions tailored to specific objectives. It comprises of multiple agents and is often instrumental in the generation of high-quality data and serve as an additional means to introduce diversity." §2, line 57 (Figure 2 step 3): "Transform the seed with the aid of one or more content transformation Agents (Content Transformation Flow)." Figure 3 caption, line 70: "Content Transformation Flow converts the seed into an intermediate representation that makes it easier to create high quality and diverse data." §2.1, line 99: "the flow will randomly pick one of the Content Transformation Agents to assess the seed article and attempt to generate the text passages." §2.2, line 183: "the seed instruction creation flow randomly picks one of the 18 agents." §1, lines 31–32: "apply flows for verification and data filtering."

Selection policy = random (§2.1 line 99; §2.2 line 183). The registry is per-skill (9 for RC, identity-pass implicit for Text-Mod §2.2 line 155, API-synthesis for Tool-Use §2.3 line 193). The Identity Agent (App. A.1 line 680) is a concrete RC registry member that "replicates the input text verbatim" — it is NOT an empty-registry fallback.

##### Plan entry

`plan.md §2 / Alg-2` (lines 80–101).

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Converts raw seed into an intermediate representation (§2 lines 65–67) | Plan Alg-2 output `TransformedSeed` (line 90); step 3 returns `TransformedSeed(raw, content, source_agent)` (line 95) | Plan's `TransformedSeed` is the "intermediate representation"; faithful to §2 line 65 → match |
| Comprises multiple agents (§2 line 65); "one or more" transformation agents (§2 line 57) | Plan Alg-2 inputs `agents: list[Agent]` (line 89); picks one at random (line 93); boundary handles empty registry as no-op (line 96) | Plan models the registry as a list and correctly differentiates the empty-registry no-op from the RC Identity Agent (plan line 96 explicitly warns against conflating them, citing A.1 line 680) → match |
| Random selection (§2.1 line 99; §2.2 line 183) | Plan Alg-2 `selection_policy = "random"` (line 87); step 2 `rng.choice(agents)` (line 93) | Plan transcribes the paper's random-pick verbatim → match |
| Per-skill count cited at each skill (9 RC, 1 implicit Text-Mod, variable Tool-Use) | Plan Alg-2 `num_transformation_agents` = "per-skill count, cited at each skill (9 for RC — A.1 lines 664–680; 1 implicit for Text-Mod — §2.2 line 155; variable for Tool-Use — §2.3 line 193)" (line 86) | Plan correctly defers the count to each skill section with correct line cites → match |
| Verification / data filtering (§1 lines 31–32, NOT §2 line 65) | Plan Alg-2 surfaces empty agent output "for the downstream verification/filtering step (§1 lines 31–32)" (line 96) | Plan cites §1 lines 31–32 for verification/filtering (correct — §2 line 65 only addresses automation); citation fidelity preserved → match |
| Pseudocode integrity | Plan Alg-2 (lines 88–96): inputs `seed, agents, rng`; numbered steps; boundary conditions (empty registry no-op; Identity Agent disambiguation) | Pseudocode is faithful; boundary-condition annotation correctly distinguishes empty-registry no-op from Identity Agent → match |
| Inference / prediction procedure | Plan Alg-2 inference (lines 97–100): orchestrator hands seed → flow randomly selects one agent → output becomes `TransformedSeed` → handed to Seed Instruction Flow | Covers handoff stages; cites §2 line 57, §2.1 line 99, §2 line 59 → match |
| Method hyperparameters — `num_transformation_agents`, `selection_policy` | `num_transformation_agents` resolved per-skill (line 86); `selection_policy = "random"` (line 87) | Both resolve to paper-cited values → match |
| Cross-refs resolve | `File / function` = `→ §5 / src/flows/content_transformation.py::ContentTransformationFlow` (line 82); `Implemented in` lists `src/flows/content_transformation.py` (line 83); §5 file exists (plan line 486) with `Plan references: §2 / Alg-2` (plan line 491) | Symmetry holds → match |

**Status**: OK

---

#### Paper anchor — Algorithm 3 — Seed Instruction Generation Flow (generic)

##### Paper evidence

§2, line 72 (verbatim): "Seed Instruction Generation Flow comprising of multiple agents takes as input the transformed seed from the Content Transformation Flow and generates a set of diverse instructions. The only goal of the Seed Instruction Flow is to introduce diversity for which it often relies on a pre-defined, but extensible, taxonomy." §2, line 59 (Figure 2 step 4): "Route it through a series of instruction creation Agents to create a diverse set of instructions (Seed Instruction Creation Flow)." §1, line 29: "a taxonomy (of over 100 subcategories)". §2.1, line 131: "We have defined multiple Agents targeting these categories. Each of these agent receives as input a piece of text and generates a list of questions based on a predefined question type. The orchestration process will engage a subset of these agents, determined by the content transformation agent in the preceding step. Upon completion of this phase, we will obtain a collection of (passage, question) pairs". §2.2, line 159: "Each agent takes as input a piece of text and creates several text modification tasks of the associated type."

"Extensible" is a required property (§2 line 72). Engagement policy = subset for RC (§2.1 line 131), single random for Text-Mod (§2.2 line 183).

##### Plan entry

`plan.md §2 / Alg-3` (lines 105–128).

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Takes transformed seed; generates diverse instructions (§2 line 72) | Plan Alg-3 inputs `transformed_seed` (line 114); output `list[Instruction]` (line 115) | Faithful to §2 line 72 → match |
| Only goal = introduce diversity via a pre-defined, extensible taxonomy (§2 line 72) | Plan Alg-3 `taxonomy` = "a per-skill extensible registry" (line 111); "Extensible is a required property (§2 line 72) — the registry is a list a user can append to" (line 111); registry data is a plain appendable list (lines 248, 305) | Plan preserves both "pre-defined" and "extensible" as required by §2 line 72 → match |
| Multiple agents, one per taxonomy category (§2.1 line 131; §2.2 line 159) | Plan Alg-3 inputs `taxonomy_agents: list[Agent]` "one agent per taxonomy category" (line 114); step 1 cites §2.1 line 129 (line 117) | Faithful → match |
| RC: engage a subset determined by the preceding transformation agent (§2.1 line 131) | Plan Alg-3 `engagement_policy = "subset"` (line 112); step 2 engages subset keyed off upstream transformation agent (line 118) | Plan transcribes the subset-engagement rule verbatim → match |
| Output is a collection of (passage, question) pairs (§2.1 line 131) / (text, modification-instruction) pairs (§2.2 line 183) | Plan Alg-3 output `list[Instruction]` "e.g. (passage, question) pairs for RC — §2.1 line 131; (text, modification-instruction) pairs for Text-Mod — §2.2 line 159" (line 115) | Faithful to both case studies → match |
| Per-skill taxonomy counts: RC 43/15 (App A.1), Text-Mod 18 (App A.2), Tool-Use 7 leaf (§2.3 lines 302–318) | Plan Alg-3 `taxonomy` cites "RC: 43 question types, 15 enumerated — Appendix A.1 lines 684–712; Text-Mod: 18 types — Appendix A.2 lines 718–752; Tool-Use: 7 leaf task categories — §2.3 lines 302–318" (line 111) | All three counts cited to the correct paper locations → match |
| Pseudocode integrity | Plan Alg-3 (lines 113–122): inputs, output, 5 numbered steps, boundary conditions (empty active → empty list) | Faithful; control flow explicit → match |
| Inference / prediction procedure | Plan Alg-3 inference (lines 123–127): TransformedSeed input → engage subset → each agent runs once → aggregate → hand to Refinement | Covers all stages; cites §2 line 59, §2.1 line 131, §2 line 61 → match |
| Method hyperparameters — `taxonomy`, `engagement_policy` | `taxonomy` = per-skill registry (resolved, line 111); `engagement_policy = "subset"` (resolved, line 112) | Both resolve to paper-cited values → match |
| Cross-refs resolve | `File / function` = `→ §5 / src/flows/seed_instruction.py::SeedInstructionFlow` (line 107); §5 file exists (plan line 493) with `Plan references: §2 / Alg-3` (plan line 498) | Symmetry holds → match |

**Status**: OK

---

#### Paper anchor — Algorithm 4 — Instruction Refinement Flow (Suggester-Editor)

##### Paper evidence

§2, line 74 (verbatim): "Instruction Refinement Flow takes as input the instructions from the Seed Instruction Flow and iteratively enhances their complexity and quality. Towards this we use the concept of Suggester-Editor Agents[19]. Suggester agents initially propose various approaches to increase the intricacy of the initial instructions (making them more complex, unsolvable, or tricky), after which the Editor agents modify the instructions in accordance with these suggestions." §2, line 61 (Figure 2 step 5): "Utilize another group of Refinement Agents to iteratively refine the complexity and quality of the seed instructions (Refinement Flow)."

Per-skill pair count and goals: RC = multiple pairs, 3 explicit goals (§2.1 line 147); Text-Mod = exactly one pair, goals by-example only (§2.2 lines 185–187); Tool-Use = goal "increase the number of steps" (§2.3 line 320). The three intricacy targets are "more complex, unsolvable, or tricky" (§2 line 74). The paper examples show one suggest→edit round per pair with exactly 3 suggestions, but do not fix 3 as a constant.

##### Plan entry

`plan.md §2 / Alg-4` (lines 132–158).

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Uses Suggester-Editor agents (§2 line 74, citing [19]) | Plan Alg-4 title "Instruction Refinement Flow (Suggester-Editor agents)" (line 132); defines `SuggesterEditorPair` (line 134) | Faithful → match |
| Suggester proposes intricacy-increasing approaches (more complex, unsolvable, tricky); Editor modifies per suggestions (§2 line 74) | Plan Alg-4 step 1.a.i suggester "propose various approaches to increase the intricacy" citing §2 line 74 (line 148); step 1.a.iii editor "modify the instructions in accordance with these suggestions" citing §2 line 74 (line 150) | Plan transcribes both roles verbatim from §2 line 74 → match |
| Iteratively enhances complexity and quality (§2 line 74); "iteratively" | Plan Alg-4 `max_iterations: int` default 1 pass; notes paper shows one suggest→edit round per pair (line 143) | Plan's "iteratively" is operationalized as per-pair iteration; the default of 1 pass matches the paper examples; no contradiction → match |
| Per-skill pair count: multiple (RC), 1 (Text-Mod), silent (Tool-Use) | Plan Alg-4 `num_suggester_editor_pairs` = "multiple for RC (§2.1 line 147); 1 for Text-Mod (§2.2 line 185); [UNRESOLVED] for Tool-Use" (line 138) | RC and Text-Mod counts resolve to paper-cited values; Tool-Use carries concrete search target → match + acknowledged (advisory folded into Alg-13) |
| RC refinement goals = 3 explicit goals (§2.1 line 147) | Plan Alg-4 `refinement_goals (RC)` = the three goals "transcribed verbatim from §2.1 line 147" (line 139) | Verbatim transcription of the 3 goals → match |
| Text-Mod goals = by-example only, no enumerated list (§2.2 lines 185–187) | Plan Alg-4 `refinement_goals (Text-Mod) = [UNRESOLVED — search target: §2.2 lines 185–187 gives only by-example suggestions; no enumerated goal list]` (line 140) | Plan correctly identifies the paper as by-example only and does NOT invent a goal list → acknowledged (advisory #2) |
| Tool-Use goal = "increase the number of steps" (§2.3 line 320) | Plan Alg-4 `refinement_goals (Tool-Use)` = single goal verbatim §2.3 line 320 (line 141) | Verbatim → match |
| Suggestions count not pinned (examples show 3) | Plan Alg-4 boundary (line 153): "the paper's examples show exactly 3 suggestions per pair but does not fix 3 as a constant … [UNRESOLVED — left to the suggester's LLM output]" | Plan does NOT hard-code 3; correctly marks unpinned → acknowledged (advisory #3) |
| Pseudocode integrity | Plan Alg-4 (lines 142–153): inputs, output, nested numbered steps (instruction → pair → suggester → parse → editor → collect), boundary conditions | Faithful to §2 line 74 + the §2.1/§2.2 examples; control flow explicit → match |
| Inference / prediction procedure | Plan Alg-4 inference (lines 154–157): instruction collection input → per-instruction per-pair suggest→edit → union of originals + variants → final (prompt, response) pairs | Covers all stages; cites §2 line 61, §2 line 74, §2.3 lines 324–407 → match |
| Method hyperparameters — `num_suggester_editor_pairs`, `refinement_goals`, `max_iterations` | `num_suggester_editor_pairs` per-skill resolved/UNRESOLVED (line 138); `refinement_goals` per-skill resolved/UNRESOLVED (lines 139–141); `max_iterations` default 1 with paper justification (line 143) | All resolve to paper-cited values or carry concrete search targets; no invented defaults → match |
| Cross-refs resolve | `File / function` = `→ §5 / src/flows/refinement.py::RefinementFlow, ::SuggesterEditorPair` (line 134); §5 file exists (plan line 500) with `Plan references: §2 / Alg-4` (plan line 505) | Symmetry holds → match |

**Status**: OK

---

#### Paper anchor — Algorithm 5 — End-to-end Orchestration Loop (Figure 2)

##### Paper evidence

Figure 2, §2, lines 51–63 (verbatim 6-line loop):
1. "Assemble a collection of raw seeds (e.g., textbook chapters, web articles, code snippets)."
2. "for each seed in the collection do"
3. "Transform the seed with the aid of one or more content transformation Agents (Content Transformation Flow)."
4. "Route it through a series of instruction creation Agents to create a diverse set of instructions (Seed Instruction Creation Flow)."
5. "Utilize another group of Refinement Agents to iteratively refine the complexity and quality of the seed instructions (Refinement Flow)."
6. "end for"

§2, line 65: "We use agentic flows to automate the generation process and leverage raw articles as seeds to foster diversity." §1, lines 31–32: "AgentInstruct can run autonomously and can apply flows for verification and data filtering. It does not require seed prompts and uses raw documents for seeding." §1, line 11: AgentInstruct "can create both the prompts and responses."

"verification and data filtering" appears ONLY at §1 lines 31–32, NOT §2 line 65 (which addresses only automation).

##### Plan entry

`plan.md §2 / Alg-5` (lines 162–189).

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Figure 2 verbatim 6-line loop (§2 lines 51–63) | Plan Alg-5 pseudocode (lines 173–182) transcribes Figure 2 verbatim as the loop body, numbered to match (line 170: "transcribe Figure 2 (§2 lines 51–63) verbatim") | Plan transcribes the loop verbatim → match |
| Step 3 → Content Transformation Flow (§2 line 57) | Plan Alg-5 step 2.a maps to Alg-2 (line 176) | Faithful → match |
| Step 4 → Seed Instruction Flow (§2 line 59) | Plan Alg-5 step 2.b maps to Alg-3 (line 177) | Faithful → match |
| Step 5 → Refinement Flow (§2 line 61) | Plan Alg-5 step 2.c maps to Alg-4 (line 178) | Faithful → match |
| Autonomous; verification and data filtering (§1 lines 31–32, NOT §2 line 65) | Plan Alg-5 `verification_filter` = "[UNRESOLVED — search target: §1 lines 31–32 mention verification and data filtering but give no filter specification … (§2 line 65 is NOT cited for this phrase — it addresses only 'automate the generation process', not verification/filtering.)]" (line 169); step 2.d applies filter citing §1 lines 31–32 (line 179); "autonomous (§1 line 31) — no per-seed human gate" (line 183) | Plan cites §1 lines 31–32 for verification/filtering (correct), explicitly notes §2 line 65 does NOT cover it (correct citation-fidelity discipline), and does not invent a filter spec → match |
| Output = synthetic (prompt, response) dataset (§1 line 11) | Plan Alg-5 output `list[Instruction]` "the full synthetic dataset (prompts + responses)" (line 172); inference step 4 cites §1 line 11 (line 188) | Faithful → match |
| Pseudocode integrity | Plan Alg-5 (lines 171–183): inputs, output, numbered steps matching Figure 2, boundary conditions | Faithful verbatim transcription of the paper's only numbered-method-step block → match |
| Inference / prediction procedure — "the runtime = the method" | Plan Alg-5 inference (lines 184–188): load seeds → for each seed run three flows in sequence → filter → emit pairs | Covers all stages; cites §2 lines 53–63, §1 lines 31–32, §1 line 11 → match |
| Method hyperparameters — `seed_collection`, `verification_filter` | `seed_collection` = user-supplied corpus, not a numeric knob (line 168); `verification_filter = [UNRESOLVED — concrete search target]` (line 169) | Both resolve to paper-cited descriptions or carry concrete search targets → match |
| Cross-refs resolve | `File / function` = `→ §5 / src/orchestrator.py::AgentInstructOrchestrator` (line 164); §5 file exists (plan line 530) with `Plan references: §2 / Alg-5; §2 / Alg-14` (plan line 535) | Symmetry holds → match |

**Status**: OK

---

#### Paper anchor — Algorithm 6 — Reading Comprehension: Content Transformation agents (9)

##### Paper evidence

§2.1, line 99 (verbatim): "Our current flow for Reading Comprehension encompasses a suite of nine content transformation agents for generating argument passages, debates and conversations, long passages, meeting transcripts, poems, satarical content, etc. Detailed description is provided in Appendix A."

Appendix A.1, lines 664–680 (verbatim 9-item list):
1. Argument Passage Generator — "creating passages that articulate arguments, which may occasionally contain logical inconsistencies" (line 664).
2. Debate Passage Generator — "crafting passages that mimic the structure and content of debate transcripts" (line 666).
3. Conversation Passage Generator — "generates passages that depict dialogues" (line 668).
4. Meeting Transcript Generator — "produce meeting transcripts" (line 670).
5. Poem Generator — "generates poems" (line 672).
6. Satirical Passage Generator — "creates texts infused with satirical wit" (line 674).
7. Instructional Passage Generator — "generates passages resembling instructional manuals" (line 676).
8. Long Text Generator — "extends the original text by incorporating additional information, thereby increasing its length" (line 678).
9. Identity Agent — "replicates the input text verbatim" (line 680).

Count = 9 (no "etc." ambiguity in App. A.1; main body "etc." at line 99 is closed by the enumerated 9).

##### Plan entry

`plan.md §2 / Alg-6` (lines 193–217).

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| 9 content transformation agents (§2.1 line 99; App A.1 lines 664–680) | Plan Alg-6 `rc_num_transformation_agents = 9` (line 199); lists 9 agents (lines 201–209) | Count matches → match |
| Agent 1 Argument Passage Generator (A.1 line 664) | Plan Alg-6 item 1 "Argument Passage Generator — 'creating passages that articulate arguments, which may occasionally contain logical inconsistencies' (A.1 line 664)" (line 201) | Verbatim name + description → match |
| Agent 2 Debate Passage Generator (A.1 line 666) | Plan item 2 verbatim (line 202) | match |
| Agent 3 Conversation Passage Generator (A.1 line 668) | Plan item 3 verbatim (line 203) | match |
| Agent 4 Meeting Transcript Generator (A.1 line 670) | Plan item 4 verbatim (line 204) | match |
| Agent 5 Poem Generator (A.1 line 672) | Plan item 5 verbatim (line 205) | match |
| Agent 6 Satirical Passage Generator (A.1 line 674) | Plan item 6 verbatim (line 206) | match |
| Agent 7 Instructional Passage Generator (A.1 line 676) | Plan item 7 verbatim (line 207) | match |
| Agent 8 Long Text Generator (A.1 line 678) | Plan item 8 verbatim (line 208) | match |
| Agent 9 Identity Agent — replicates input verbatim (A.1 line 680) | Plan item 9 verbatim (line 209); boundary condition notes Identity Agent output = input (line 215) | Verbatim; identity semantics preserved → match |
| Pseudocode integrity | Plan Alg-6 (lines 210–215): registry as list of 9 `(role, instructions)` tuples, system-message wrapping, runtime input = raw seed, output = transformed passage | Faithful → match |
| Inference / prediction procedure | Plan Alg-6 inference (line 216): refers to Alg-2; one agent selected at random per seed (§2.1 line 99) | Faithful → match |
| Method hyperparameters — `rc_num_transformation_agents` | = 9, A.1 lines 664–680 (line 199) | Resolved → match |
| Cross-refs resolve | `File / function` = `→ §5 / src/taxonomies/reading_comprehension.py::RC_TRANSFORMATION_AGENTS` (line 195); `Implemented in` lists `src/taxonomies/reading_comprehension.py`, `src/skills/reading_comprehension.py` (line 196); §5 taxonomy file exists (plan line 463) with `Plan references: §2 / Alg-6; §2 / Alg-7` (plan line 468); §5 RC skill file exists (plan line 509) with `Plan references: §2 / Alg-6; Alg-7; Alg-8` (plan line 514) | Symmetry holds on both sides → match |

**Status**: OK

---

#### Paper anchor — Algorithm 7 — Reading Comprehension: Seed Instruction taxonomy (43 total / 15 enumerated)

##### Paper evidence

§2.1, lines 127–129 (verbatim): "We have currently compiled a collection of 43 reading comprehension questions types. The list includes literal comprehension questions, critical comprehension questions, evaluative comprehension questions, reasoning, identifying assumptions, identifying information that strengthens/weakens an argument, ordering events, etc. … A list some of these types is in Appendix A." §2.1, line 131: "We have defined multiple Agents targeting these categories. Each of these agent receives as input a piece of text and generates a list of questions based on a predefined question type. … engage a subset of these agents, determined by the content transformation agent in the preceding step. … a collection of (passage, question) pairs."

Appendix A.1, lines 684–712 — the verbatim 15-item enumerated list:
1. Literal Comprehension Question (Short Answer (or list)) — line 684.
2. Numerical Discrete Reasoning (Reasoning) — line 686.
3. Critical Comprehension Question (True/False) — line 688.
4. Evaluative Comprehension Question (Essay) — line 690.
5. Vocabulary and Language Use (Fill-in-the-Blank) — line 692.
6. Relationship Comprehension Question (Matching) — line 694.
7. Sequencing Events (Ordering) — line 696.
8. Strengthen — line 698.
9. Weaken — line 700.
10. Assumption (Necessary Assumption) — line 702.
11. Flaw — line 704.
12. Inference (Must Be True) — line 706.
13. Principle (Identify the Principle) — line 708.
14. Method of Reasoning (Describe the Argument) — line 710.
15. Resolve the Paradox — line 712.

The paper states 43 total but enumerates 15; the remaining 28 are NOT listed (§2.1 line 129: "A list some of these types is in Appendix A"). The subset-to-transformation-agent mapping is unspecified (§2.1 line 131).

##### Plan entry

`plan.md §2 / Alg-7` (lines 221–254).

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| 43 total question types (§2.1 line 127) | Plan Alg-7 `rc_num_question_types_total = 43` (line 227) | Verbatim count → match |
| 15 enumerated (App A.1 lines 684–712) | Plan Alg-7 `rc_num_question_types_enumerated = 15` (line 228); lists 15 types (lines 230–244) | Count matches; the 15 are fully transcribed (see below) → match |
| Type 1 Literal Comprehension Question (Short Answer (or list)) (A.1 line 684) | Plan item 1 verbatim (line 230) | match |
| Type 2 Numerical Discrete Reasoning (Reasoning) (A.1 line 686) | Plan item 2 verbatim (line 231) | match |
| Type 3 Critical Comprehension Question (True/False) (A.1 line 688) | Plan item 3 verbatim (line 232) | match |
| Type 4 Evaluative Comprehension Question (Essay) (A.1 line 690) | Plan item 4 verbatim (line 233) | match |
| Type 5 Vocabulary and Language Use (Fill-in-the-Blank) (A.1 line 692) | Plan item 5 verbatim (line 234) | match |
| Type 6 Relationship Comprehension Question (Matching) (A.1 line 694) | Plan item 6 verbatim (line 235) | match |
| Type 7 Sequencing Events (Ordering) (A.1 line 696) | Plan item 7 verbatim (line 236) | match |
| Type 8 Strengthen (A.1 line 698) | Plan item 8 verbatim (line 237) | match |
| Type 9 Weaken (A.1 line 700) | Plan item 9 verbatim (line 238) | match |
| Type 10 Assumption (Necessary Assumption) (A.1 line 702) | Plan item 10 verbatim (line 239) | match |
| Type 11 Flaw (A.1 line 704) | Plan item 11 verbatim (line 240) | match |
| Type 12 Inference (Must Be True) (A.1 line 706) | Plan item 12 verbatim (line 241) | match |
| Type 13 Principle (Identify the Principle) (A.1 line 708) | Plan item 13 verbatim (line 242) | match |
| Type 14 Method of Reasoning (Describe the Argument) (A.1 line 710) | Plan item 14 verbatim (line 243) | match |
| Type 15 Resolve the Paradox (A.1 line 712) | Plan item 15 verbatim (line 244) | match |
| Remaining 28 types not listed (§2.1 line 129: "A list some of these types is in Appendix A") | Plan Alg-7 (line 245): "The remaining 43 − 15 = 28 types: [UNRESOLVED — search target: §2.1 line 127 states 43 total but Appendix A.1 enumerates only 15; the other 28 are not listed in the paper. The registry is extensible (§2 line 72) — implement the 15 enumerated and expose an append hook for the remaining 28, citing §2.1 line 127.]" | Plan correctly identifies the 28 as paper-silent, does NOT invent them, and exposes an extensible hook → acknowledged (advisory #4) |
| Subset engaged per upstream transformation agent (§2.1 line 131); mapping unspecified | Plan Alg-7 boundary (line 252): "[UNRESOLVED — search target: §2.1 line 131 says the subset is 'determined by the content transformation agent in the preceding step' but gives no mapping table. Implement as a pluggable selector function with a default of 'all taxonomy agents', citing §2.1 line 131.]" | Plan does NOT invent a mapping; correctly marks unspecified → acknowledged (advisory #5) |
| Pseudocode integrity | Plan Alg-7 (lines 246–252): registry as `(label, instructions)` tuples, appendable list, inputs/outputs | Faithful → match |
| Inference / prediction procedure | Plan Alg-7 inference (line 253): refers to Alg-3; 15 enumerated (extensible to 43), subset engaged per §2.1 line 131 | Faithful → match |
| Method hyperparameters — `rc_num_question_types_total`, `rc_num_question_types_enumerated` | Both resolved (lines 227–228) | Resolved → match |
| Cross-refs resolve | `File / function` = `→ §5 / src/taxonomies/reading_comprehension.py::RC_QUESTION_TYPES` (line 223); §5 file exists (plan line 463) with `Plan references: §2 / Alg-6; §2 / Alg-7` (plan line 468) | Symmetry holds → match |

**Status**: OK

---

#### Paper anchor — Algorithm 8 — Reading Comprehension: Refinement (3 goals, multiple pairs)

##### Paper evidence

§2.1, lines 147–151 (verbatim): "The refinement flow contains multiple suggester-editor agents that will go through each of the (passage, question) pairs and create more such pairs with the following goals: (1) Modify the passage to make the question unanswerable, (2) Modify the passage to alter the answer, if possible, in opposite direction, or (3) Modify the questions or answer choices (if applicable) to make them complex." Then the Suggester/Editor example (lines 149–151): Suggester emits numbered suggestions ("Introduce a hypothetical study…", "Add a layer of complexity…", "Include a distractor option…"); Editor produces "Modification 3 …" revising the MCQ.

Three explicit goals (verbatim). "multiple" suggester-editor agents (exact count not pinned). Goal (2) conditional ("if possible"). Each goal targets making questions more complex/unsolvable/tricky (the §2 line 74 intricacy targets).

##### Plan entry

`plan.md §2 / Alg-8` (lines 258–273).

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Multiple suggester-editor agents (§2.1 line 147); exact count not pinned | Plan Alg-8 `rc_num_suggester_editor_pairs = multiple (exact count not pinned)` + "[UNRESOLVED — §2.1 line 147 says 'multiple' but gives no exact integer]" (line 264) | Plan preserves "multiple" and does NOT invent a count → acknowledged (advisory #6) |
| 3 explicit goals verbatim (§2.1 line 147) | Plan Alg-8 `rc_refinement_goals = 3, transcribed verbatim from §2.1 line 147 (see Alg-4 refinement_goals (RC))` (line 265); Alg-4 line 139 lists the three goals verbatim | All 3 goals transcribed verbatim → match |
| Goal (2) conditional "if possible" (§2.1 line 147) | Plan Alg-8 boundary (line 271): "goal (2) is conditional ('if possible', §2.1 line 147) — the suggester may skip it for a given pair" | Conditional preserved → match |
| Goes through each (passage, question) pair (§2.1 line 147) | Plan Alg-8 pseudocode constructs `multiple` `SuggesterEditorPair` objects; refers to Alg-4 iteration (line 270) | Faithful → match |
| Suggester example produces numbered intricacy suggestions; Editor produces Modification N (§2.1 lines 149–151) | Plan Alg-8 (line 267): suggester embeds 3 goals + mirrors Suggester example ("Introduce a hypothetical study…", "Add a layer of complexity…", "Include a distractor option…"); editor mirrors Editor example ("Modification 3 …") | Example wiring faithful → match |
| Pseudocode integrity | Plan Alg-8 (lines 266–271): pair construction, inputs, outputs, boundary | Faithful → match |
| Inference / prediction procedure | Plan Alg-8 inference (line 272): refers to Alg-4; `num_suggester_editor_pairs = multiple`, goals = 3 verbatim | Faithful → match |
| Method hyperparameters — `rc_num_suggester_editor_pairs`, `rc_refinement_goals` | `rc_num_suggester_editor_pairs = multiple` (UNRESOLVED, line 264); `rc_refinement_goals = 3` verbatim (line 265) | Pair count carries concrete search target; goals resolved → match |
| Cross-refs resolve | `File / function` = `→ §5 / src/skills/reading_comprehension.py::build_rc_refinement_pairs` (line 260); `Implemented in` lists `src/skills/reading_comprehension.py` + uses `src/flows/refinement.py::SuggesterEditorPair` (line 261); §5 RC skill exists (plan line 509) with `Plan references: Alg-6; Alg-7; Alg-8` (plan line 514) | Symmetry holds → match |

**Status**: OK

---

#### Paper anchor — Algorithm 9 — Text Modification: Seed Instruction taxonomy (18)

##### Paper evidence

§2.2, lines 157–159 (verbatim): "We have currently compiled a collection of 18 types of text modification tasks including paraphrasing, expansion, simplification, redacting or removing content, styling, code switching, etc. The full list is in Appendix A. … We define an Agent for each of the task type. Each agent takes as input a piece of text and creates several text modification tasks of the associated type." §2.2, line 183: "the seed instruction creation flow randomly picks one of the 18 agents and uses that to obtain a seed (text, text modification instruction) pair." §2.2, line 181 example: "Rewrite the event details (date, location, abstract deadline) in a more casual tone." §2.2, line 155: content-transformation agents can be introduced intentionally but Text-Mod focus is on instruction creation/refinement (so Text-Mod often operates on the raw seed).

Appendix A.2, lines 718–752 — the verbatim 18-item list:
1. Paraphrasing — 718.
2. Text Simplification — 720.
3. Text Expansion — 722.
4. Text Translation — 724.
5. Text Formatting — 726.
6. Sentiment Modification — 728.
7. Text Annotation — 730.
8. Keyword Replacement — 732.
9. Text Removing — 734.
10. Text Capitalization — 736.
11. Text Styling — 738.
12. Content Rewriting — 740.
13. Data Normalization — 742.
14. Plagiarism Rewording — 744.
15. Code Switching — 746.
16. Text Obfuscation — 748.
17. Textual Entailment — 750.
18. Rewriting with vocabulary limitations — 752.

Engagement = exactly one agent picked at random per seed (§2.2 line 183), NOT subset.

##### Plan entry

`plan.md §2 / Alg-9` (lines 277–311).

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| 18 types (§2.2 line 157; App A.2 lines 718–752) | Plan Alg-9 `textmod_num_types = 18` (line 283); lists 18 types (lines 285–302) | Count matches; all 18 transcribed (see below) → match |
| Type 1 Paraphrasing (A.2 line 718) | Plan item 1 verbatim (line 285) | match |
| Type 2 Text Simplification (A.2 line 720) | Plan item 2 verbatim (line 286) | match |
| Type 3 Text Expansion (A.2 line 722) | Plan item 3 verbatim (line 287) | match |
| Type 4 Text Translation (A.2 line 724) | Plan item 4 verbatim (line 288) | match |
| Type 5 Text Formatting (A.2 line 726) | Plan item 5 verbatim (line 289) | match |
| Type 6 Sentiment Modification (A.2 line 728) | Plan item 6 verbatim (line 290) | match |
| Type 7 Text Annotation (A.2 line 730) | Plan item 7 verbatim (line 291) | match |
| Type 8 Keyword Replacement (A.2 line 732) | Plan item 8 verbatim (line 292) | match |
| Type 9 Text Removing (A.2 line 734) | Plan item 9 verbatim (line 293) | match |
| Type 10 Text Capitalization (A.2 line 736) | Plan item 10 verbatim (line 294) | match |
| Type 11 Text Styling (A.2 line 738) | Plan item 11 verbatim (line 295) | match |
| Type 12 Content Rewriting (A.2 line 740) | Plan item 12 verbatim (line 296) | match |
| Type 13 Data Normalization (A.2 line 742) | Plan item 13 verbatim (line 297) | match |
| Type 14 Plagiarism Rewording (A.2 line 744) | Plan item 14 verbatim (line 298) | match |
| Type 15 Code Switching (A.2 line 746) | Plan item 15 verbatim (line 299) | match |
| Type 16 Text Obfuscation (A.2 line 748) | Plan item 16 verbatim (line 300) | match |
| Type 17 Textual Entailment (A.2 line 750) | Plan item 17 verbatim (line 301) | match |
| Type 18 Rewriting with vocabulary limitations (A.2 line 752) | Plan item 18 verbatim (line 302) | match |
| One agent per type (§2.2 line 159); exactly one picked at random per seed (§2.2 line 183) | Plan Alg-9 pseudocode (line 308): "the Seed Instruction Flow (Alg-3) 'randomly picks one of the 18 agents' (§2.2 line 183) and runs it"; boundary (line 309): "unlike RC (subset engagement), Text-Mod picks exactly one agent per seed (§2.2 line 183). The engagement policy differs by skill — the generic flow (Alg-3) supports both." | Plan correctly distinguishes Text-Mod single-random from RC subset → match |
| Output = (text, modification-instruction) pair (§2.2 line 183); example §2.2 line 181 | Plan Alg-9 output (line 307): "a (text, text-modification-instruction) pair — §2.2 line 183; example §2.2 line 181" | Faithful → match |
| Content transformation often identity on raw seed for Text-Mod (§2.2 line 155) | Plan Alg-9 (line 306): "for Text-Mod, the seed itself is the text; §2.2 line 155 notes content-transformation agents are optional here, so the flow often operates on the raw seed" | Faithful to §2.2 line 155 → match |
| Pseudocode integrity | Plan Alg-9 (lines 303–309): registry as 18 `(label, instructions)` tuples, appendable, inputs/outputs, boundary | Faithful → match |
| Inference / prediction procedure | Plan Alg-9 inference (line 310): refers to Alg-3; 18 types, exactly one selected at random per seed | Faithful → match |
| Method hyperparameters — `textmod_num_types` | = 18, resolved (line 283) | Resolved → match |
| Cross-refs resolve | `File / function` = `→ §5 / src/taxonomies/text_modification.py::TEXT_MODIFICATION_TYPES` (line 279); §5 file exists (plan line 470) with `Plan references: §2 / Alg-9` (plan line 475) | Symmetry holds → match |

**Status**: OK

---

#### Paper anchor — Algorithm 10 — Text Modification: Refinement (single pair)

##### Paper evidence

§2.2, lines 185–187 (verbatim): "The refinement flow consists of only one Suggester-Editor pair. The Suggester-Editor duo increase the complexity of the generated instructions while taking as input the text and the task modification instruction as input." Then the example table (lines 185–187): Suggestions = ("Incorporate a fictional narrative…", "Translate the event details into a poetic format…", "Frame the event details as a social media post…"); Modified Instructions = the corresponding rewritten instructions.

Exactly one Suggester-Editor pair (§2.2 line 185). Goal = increase complexity; by-example only (no enumerated goal list). Input = text + modification instruction.

##### Plan entry

`plan.md §2 / Alg-10` (lines 315–329).

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Exactly one Suggester-Editor pair (§2.2 line 185) | Plan Alg-10 `textmod_num_suggester_editor_pairs = 1` (line 321); pseudocode constructs "exactly one `SuggesterEditorPair`" (line 324) | Verbatim count → match |
| Goal = increase complexity (§2.2 line 185); by-example only | Plan Alg-10 `textmod_refinement_goals = [UNRESOLVED — search target: §2.2 lines 185–187 demonstrates by example only … No enumerated goal list. The suggester's system message is constructed from the by-example behavior; the paper does not formalize a goal set.]` (line 322) | Plan correctly identifies the paper as by-example only and does NOT invent a goal list → acknowledged (advisory #7) |
| Input = text + task modification instruction (§2.2 line 185) | Plan Alg-10 (line 324): suggester "taking as input 'the text and the task modification instruction' (§2.2 line 185)"; inputs (line 325): "the (text, modification-instruction) pair from Alg-9 via Alg-3" | Faithful → match |
| Example suggestions (narrative/poetic/social-media) → modified instructions (§2.2 lines 185–187) | Plan Alg-10 (line 324): mirrors the example suggestions ("Incorporate a fictional narrative…", "Translate the event details into a poetic format…", "Frame the event details as a social media post…"); editor produces "Modified Instruction" | Example wiring faithful → match |
| Pseudocode integrity | Plan Alg-10 (lines 323–327): single pair construction, inputs/outputs, refers to Alg-4 | Faithful → match |
| Inference / prediction procedure | Plan Alg-10 inference (line 328): refers to Alg-4; `num_suggester_editor_pairs = 1` | Faithful → match |
| Method hyperparameters — `textmod_num_suggester_editor_pairs`, `textmod_refinement_goals` | `= 1` resolved (line 321); goals `[UNRESOLVED]` with concrete search target (line 322) | Pair count resolved; goals carry search target → match + acknowledged |
| Cross-refs resolve | `File / function` = `→ §5 / src/skills/text_modification.py::build_textmod_refinement_pair` (line 317); §5 file exists (plan line 516) with `Plan references: §2 / Alg-9; §2 / Alg-10` (plan line 521) | Symmetry holds → match |

**Status**: OK

---

#### Paper anchor — Algorithm 11 — Tool Use: Content Transformation (API synthesis / library reconstruction)

##### Paper evidence

§2.3, lines 189–298 (verbatim key sentences): "We use source code snippets or an API description[26] as the random seed. If source code snippets has been used as the seed, a content transformation agent is used to synthesize an API description from the code snippet. The goal of the Content Transformation Flow is to synthesize list of APIs from the random seed. API lists are created by either: (1) using an API retrieval agent that iteratively searches for similar code to expand the API list or (2) the agent uses the LLM to hypothesize other APIs present in the library." Then the Library Reconstruction example (lines 197–298): seed = "View All Food Items" API; reconstructed = list of APIs (Search Food Items, Get Food Item Details, Create Meal Plan, etc.). Each API has `{name, description, parameters: {type, properties, required}}`.

Two seed types (code snippet OR API description). Two expansion strategies (iterative retrieval search; LLM hypothesize). API JSON schema = name/description/parameters/type/properties/required. Iteration count for strategy 1 is NOT pinned ("iteratively").

##### Plan entry

`plan.md §2 / Alg-11` (lines 333–363).

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Seed = source code OR API description (§2.3 line 193) | Plan Alg-11 `tooluse_seed_types = 2` — §2.3 line 193 (line 339); inputs `seed: Seed` either form (line 344) | Verbatim → match |
| If code, synthesize API description via content-transformation agent (§2.3 line 193) | Plan Alg-11 step 1 (line 347): "If the seed is a source-code snippet, run a content-transformation agent that 'synthesize[s] an API description from the code snippet' (§2.3 line 193)"; if already API desc, parse via `ApiSpec.model_validate_json` | Verbatim procedure → match |
| Goal = synthesize list of APIs (§2.3 line 193) | Plan Alg-11 output `list[ApiSpec]` (line 345) | Faithful → match |
| Strategy 1 = API retrieval agent iteratively searches similar code (§2.3 line 193) | Plan Alg-11 `tooluse_api_expansion_strategies = 2` (line 340); Strategy 1 (lines 350–354): loop using `search_api` to "search for similar code", extract APIs, dedupe by name, terminate on no-new-APIs or max_iterations | Verbatim strategy 1; dedupe/max-iterations are reasonable operationalization → match |
| Strategy 2 = LLM hypothesize other APIs in library (§2.3 line 193) | Plan Alg-11 Strategy 2 (line 355): single agent call "uses the LLM to hypothesize other APIs present in the library (§2.3 line 193)" | Verbatim strategy 2 → match |
| API JSON schema = {name, description, parameters: {type, properties, required}} (§2.3 lines 203–298) | Plan Alg-11 `api_spec_schema = each API is {name, description, parameters: {type, properties}, required}` (line 342); §1 pydantic defines `ApiSpec(name, description, parameters: dict, required: list[str])`, `ApiParameter(name, type, description)` (plan line 41) | Schema faithful to the §2.3 example JSON; pydantic models capture name/description/parameters/required → match |
| Iteration count for strategy 1 NOT pinned ("iteratively") | Plan Alg-11 `tooluse_api_retrieval_iterations = [UNRESOLVED — search target: §2.3 line 193 says 'iteratively searches' but does not pin an iteration count or termination criterion. Implement as iterate-until-no-new-APIs with a max-iterations cap]` (line 341) | Plan does NOT invent a count; concrete search target; iterate-until-no-new-APIs is a faithful reading of "iteratively" → acknowledged (advisory #8) |
| Pseudocode integrity | Plan Alg-11 (lines 343–357): inputs, output, 4 numbered steps, two strategies, boundary (strategy 1 needs SearchAPI tool, else fall back to strategy 2; empty expansion → seed only) | Faithful → match |
| Inference / prediction procedure | Plan Alg-11 inference (lines 358–362): receive code/API seed → normalize to ApiSpec → expand via strategy 1 or 2 → emit list[ApiSpec] to Alg-12 | Covers all stages; cites §2.3 line 193 → match |
| Method hyperparameters — `tooluse_seed_types`, `tooluse_api_expansion_strategies`, `tooluse_api_retrieval_iterations`, `api_spec_schema` | First two resolved (lines 339–340); retrieval-iterations `[UNRESOLVED]` (line 341); schema resolved (line 342) | Resolved or concrete search targets → match + acknowledged |
| Cross-refs resolve | `File / function` = `→ §5 / src/skills/tool_use.py::ToolUseContentTransformationFlow; ::ApiRetrievalAgent` (line 335); `Implemented in` lists `src/skills/tool_use.py`, `src/llm_client.py` (line 336); §5 tool_use file exists (plan line 523) with `Plan references: §2 / Alg-11; Alg-12; Alg-13` (plan line 528); §5 llm_client exists (plan line 447) with `Plan references: §2 / Alg-1; §2 / Alg-11` (plan line 452) | Symmetry holds on both sides → match |

**Status**: OK

---

#### Paper anchor — Algorithm 12 — Tool Use: Seed Instruction taxonomy (7 leaf categories)

##### Paper evidence

§2.3, lines 300–318 (verbatim): "The seed instruction creation flow, consume the list of APIs and employs variety of agents to create several tasks of the following types:
1. Tasks that require the use of a single API:
   (a) Tasks where the input supplies all necessary parameters.
   (b) Tasks where the input includes superfluous parameters.
   (c) Tasks where the input is missing some required parameters.
2. Tasks that necessitate the use of multiple APIs:
   (a) Tasks where the input provides all necessary parameters.
   (b) Tasks where the input is missing some required parameters.
3. Tasks that require a single API which is not listed among the available APIs.
4. Tasks that require multiple APIs but lack some of the essential APIs in the provided list."

That is 4 top-level numbered items expanding to 7 leaf categories: 1(a), 1(b), 1(c), 2(a), 2(b), 3, 4. §2.3, lines 326–350 also gives the API-use system message (ACTION_TYPE: API_CALL / STOP; FINAL_ANSWER; FAILED) that is the runtime contract for the generated conversations (§2.3 lines 324–407). Categories 3/1(c)/2(b)/4 involve missing/absent-API conditions → the system-message protocol's FAILED/clarification paths (§2.3 lines 340–344).

##### Plan entry

`plan.md §2 / Alg-12` (lines 367–393).

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| 4 top-level numbered items expanding to 7 leaf categories (§2.3 lines 302–318) | Plan Alg-12 `tooluse_num_task_categories = 7` organized under 4 top-level items (line 373); lists 7 leaf categories (lines 375–381) | Count = 7 leaf categories, correctly organized → match |
| Leaf 1(a) Single-API, all params supplied (§2.3 lines 302–304) | Plan item 1 verbatim (line 375) | match |
| Leaf 1(b) Single-API, superfluous params (§2.3 lines 302, 306) | Plan item 2 verbatim (line 376) | match |
| Leaf 1(c) Single-API, missing some required params (§2.3 lines 302, 308) | Plan item 3 verbatim (line 377) | match |
| Leaf 2(a) Multi-API, all params supplied (§2.3 lines 310–312) | Plan item 4 verbatim (line 378) | match |
| Leaf 2(b) Multi-API, missing some required params (§2.3 lines 310, 314) | Plan item 5 verbatim (line 379) | match |
| Leaf 3 Single-API not in available list (§2.3 line 316) | Plan item 6 verbatim (line 380) | match |
| Leaf 4 Multi-API lacking some essential APIs (§2.3 line 318) | Plan item 7 verbatim (line 381) | match |
| API-use system message = ACTION_TYPE API_CALL/STOP, FINAL_ANSWER, FAILED (§2.3 lines 326–350) | Plan Alg-12 `tooluse_system_message_template` = "the API-use system message transcribed verbatim from §2.3, lines 326–350 (the 'ACTION_TYPE : API_CALL' / 'ACTION_TYPE : STOP' protocol with FINAL_ANSWER and FAILED actions)" (line 382) | Verbatim transcription of the system-message protocol → match |
| Categories with missing/absent-API conditions reach FAILED/clarification (§2.3 lines 340–344) | Plan Alg-12 boundary (line 388): "the categories whose task definition includes a missing/absent-API condition — namely categories 3, 5, 6, 7 — require the generated conversation to reach a FAILED or clarification turn per the system-message protocol (§2.3 lines 340–344)" | Faithful mapping of failure conditions to the system-message protocol → match |
| Consume list of APIs; employ variety of agents (§2.3 line 300) | Plan Alg-12 inputs `api_list: list[ApiSpec]` (line 385); registry one agent per category (line 384) | Faithful → match |
| Pseudocode integrity | Plan Alg-12 (lines 383–388): registry as 7 tuples, system-message template, inputs/outputs, boundary | Faithful → match |
| Inference / prediction procedure | Plan Alg-12 inference (lines 389–392): consume api_list → each category agent generates tasks → each task realized as multi-turn conversation per system message with teacher LLM + API stub | Covers all stages; cites §2.3 lines 300–318, 326–350, 358–407 → match |
| Method hyperparameters — `tooluse_num_task_categories`, `tooluse_system_message_template` | = 7 (resolved, line 373); template verbatim (line 382) | Resolved → match |
| Cross-refs resolve | `File / function` = `→ §5 / src/taxonomies/tool_use.py::TOOL_USE_TASK_CATEGORIES` (line 369); §5 file exists (plan line 477) with `Plan references: §2 / Alg-12` (plan line 482) | Symmetry holds → match |

**Status**: OK

---

#### Paper anchor — Algorithm 13 — Tool Use: Refinement

##### Paper evidence

§2.3, line 320 (verbatim): "The goal of the Refinement flow is to increase the complexity, for e.g., looking at the task and the conversation and to suggest refinements to increase the number of steps required to solve the task."

Single stated goal = increase the number of steps. Pair count not stated (singular "the Refinement flow" suggests one pair but paper is silent). Input = task + conversation.

##### Plan entry

`plan.md §2 / Alg-13` (lines 397–411).

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Goal = increase complexity, specifically increase number of steps (§2.3 line 320) | Plan Alg-13 `tooluse_refinement_goal` = single goal verbatim "increase the number of steps required to solve the task" — §2.3 line 320 (line 403); pseudocode (line 406): suggester "look at the task and the conversation and suggest refinements to increase the number of steps required to solve the task" | Verbatim goal → match |
| Input = task + conversation (§2.3 line 320) | Plan Alg-13 inputs (line 407): "the (task, conversation) pairs from Alg-12 via Alg-3" | Faithful → match |
| Pair count not stated (§2.3 line 320) | Plan Alg-13 `tooluse_num_suggester_editor_pairs = [UNRESOLVED — search target: §2.3 line 320 does not state the pair count; the singular 'the Refinement flow' suggests one pair but the paper is silent. Default to 1 pair, citing §2.3 line 320.]` (line 404) | Plan does NOT invent a count as fact; defaults to 1 with explicit paper-justification and concrete search target → acknowledged (advisory #9) |
| Pseudocode integrity | Plan Alg-13 (lines 405–409): pair construction, inputs/outputs, refers to Alg-4 | Faithful → match |
| Inference / prediction procedure | Plan Alg-13 inference (line 410): refers to Alg-4; goal = "increase the number of steps" | Faithful → match |
| Method hyperparameters — `tooluse_refinement_goal`, `tooluse_num_suggester_editor_pairs` | Goal verbatim resolved (line 403); pair count `[UNRESOLVED]` with concrete search target (line 404) | Resolved or concrete search target → match + acknowledged |
| Cross-refs resolve | `File / function` = `→ §5 / src/skills/tool_use.py::build_tooluse_refinement_pair` (line 399); §5 tool_use exists (plan line 523) with `Plan references: Alg-11; Alg-12; Alg-13` (plan line 528) | Symmetry holds → match |

**Status**: OK

---

#### Paper anchor — Algorithm 14 — 17-Skill Framework

##### Paper evidence

§2, lines 78–80 (verbatim): "We implemented these flows for 17 different skills, each having multiple subcategories. The skills include reading comprehension, question answering, coding, retrieval augmented generation, creative writing, tool/API use and Web control. The full list is provided in Table 1." §2, lines 80–85: the 3 case studies (Reading Comprehension, Text Modification, Tool Use). Table 1, lines 87–89: the verbatim 17-skill list — Reading Comprehension; Open Domain Question Answering; Text Modification; Web Agent; Brain Teaser; Analytical Reasoning; Multiple Choice Questions; Data To Text; Fermi; Coding; Text Extraction; Text Classification; Retrieval Augmented Generation; Tool Use; Creative Content Generation; Few Shot Reasoning; Conversation.

17 skills total; only 3 fully specified (RC, Text-Mod, Tool-Use); the other 14 have only one-line descriptions in Table 1.

##### Plan entry

`plan.md §2 / Alg-14` (lines 415–430).

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| 17 skills implemented (§2 line 78; Table 1 lines 87–89) | Plan Alg-14 `framework_num_skills_implemented = 17` (line 421); lists all 17 (line 423) | Verbatim count → match |
| 3 fully-specified case studies (RC, Text Modification, Tool Use) (§2 lines 80–85) | Plan Alg-14 `framework_num_skills_fully_specified = 3` (line 422); wired via Alg-6..Alg-13 (line 426) | Verbatim → match |
| Table 1 verbatim 17-skill list (lines 87–89) | Plan Alg-14 (line 423) lists: "Reading Comprehension; Open Domain Question Answering; Text Modification; Web Agent; Brain Teaser; Analytical Reasoning; Multiple Choice Questions; Data To Text; Fermi; Coding; Text Extraction; Text Classification; Retrieval Augmented Generation; Tool Use; Creative Content Generation; Few Shot Reasoning; Conversation." | All 17 transcribed verbatim in the paper's order → match |
| Other 14 skills only one-line-described (Table 1) | Plan Alg-14 (line 427): "The remaining 14 skills … [UNRESOLVED — search target: Table 1 (§2 lines 87) gives only one-line descriptions for each; the skill-specific flows (transformation agents, taxonomy, refinement pairs) are NOT detailed in the paper. Rely on the generic framework (Alg-2/3/4) — a user can register a skill by supplying its three flow inputs. Do NOT invent per-skill detail.]" | Plan correctly defers the 14 to the generic framework and explicitly does NOT invent per-skill detail → acknowledged (advisory #10) |
| Framework = per-skill bundle of three flows (implied by §2 lines 65–74 + 78) | Plan Alg-14 pseudocode (line 425): "The framework defines a `Skill` bundle = (content_transformation_agents, seed_instruction_taxonomy, refinement_pairs) for each skill, plus a `SkillRegistry`" | Faithful operationalization → match |
| Pseudocode integrity | Plan Alg-14 (lines 424–428): Skill bundle, registry, 3 case-study wiring, 14-skill UNRESOLVED, orchestrator runs loop | Faithful → match |
| Inference / prediction procedure | Plan Alg-14 inference (line 429): framework runtime is Alg-5; skill registry supplies per-skill inputs | Faithful → match |
| Method hyperparameters — `framework_num_skills_implemented`, `framework_num_skills_fully_specified` | = 17 and 3, both resolved (lines 421–422) | Resolved → match |
| Cross-refs resolve | `File / function` = `→ §5 / src/orchestrator.py::SkillRegistry` (line 417); §5 orchestrator exists (plan line 530) with `Plan references: §2 / Alg-5; §2 / Alg-14` (plan line 535) | Symmetry holds → match |

**Status**: OK

---

#### §5 — Algorithm-implementing files

##### Paper evidence

The paper does not name files directly; what it names is the set of algorithms (re-enumerated Alg-1..Alg-14 above) that need an implementing site. The reference set here is the union of `File / function` declarations recorded in the §2 algorithm entries. No additional paper material beyond the per-algorithm Paper evidence is needed.

##### Plan entry

Every §5 file subsection that implements a §2 algorithm: `src/types.py`, `src/llm_client.py`, `src/agent.py`, `src/taxonomies/reading_comprehension.py`, `src/taxonomies/text_modification.py`, `src/taxonomies/tool_use.py`, `src/flows/content_transformation.py`, `src/flows/seed_instruction.py`, `src/flows/refinement.py`, `src/skills/reading_comprehension.py`, `src/skills/text_modification.py`, `src/skills/tool_use.py`, `src/orchestrator.py` (plan lines 440–535).

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Alg-1 `File / function` = `src/agent.py::Agent` | §5 `src/agent.py` exists (plan line 454), lists `Plan references: §2 / Alg-1` (plan line 459) | match |
| Alg-1 `Implemented in` also names `src/llm_client.py` | §5 `src/llm_client.py` exists (plan line 447), lists `Plan references: §2 / Alg-1` (plan line 452) | match |
| Alg-2 `File / function` = `src/flows/content_transformation.py::ContentTransformationFlow` | §5 file exists (plan line 486), `Plan references: §2 / Alg-2` (plan line 491) | match |
| Alg-3 `File / function` = `src/flows/seed_instruction.py::SeedInstructionFlow` | §5 file exists (plan line 493), `Plan references: §2 / Alg-3` (plan line 498) | match |
| Alg-4 `File / function` = `src/flows/refinement.py::RefinementFlow, ::SuggesterEditorPair` | §5 file exists (plan line 500), `Plan references: §2 / Alg-4` (plan line 505) | match |
| Alg-5 `File / function` = `src/orchestrator.py::AgentInstructOrchestrator` | §5 file exists (plan line 530), `Plan references: §2 / Alg-5; §2 / Alg-14` (plan line 535) | match |
| Alg-6 `File / function` = `src/taxonomies/reading_comprehension.py::RC_TRANSFORMATION_AGENTS`; `Implemented in` also names `src/skills/reading_comprehension.py` | §5 taxonomy file exists (plan line 463), `Plan references: §2 / Alg-6; §2 / Alg-7` (plan line 468); §5 RC skill exists (plan line 509), `Plan references: §2 / Alg-6; Alg-7; Alg-8` (plan line 514) | match |
| Alg-7 `File / function` = `src/taxonomies/reading_comprehension.py::RC_QUESTION_TYPES` | Same §5 taxonomy file (plan line 463) covers Alg-6 + Alg-7 | match |
| Alg-8 `File / function` = `src/skills/reading_comprehension.py::build_rc_refinement_pairs` | §5 RC skill exists (plan line 509), lists Alg-8 (plan line 514) | match |
| Alg-9 `File / function` = `src/taxonomies/text_modification.py::TEXT_MODIFICATION_TYPES`; `Implemented in` also names `src/skills/text_modification.py` | §5 taxonomy file exists (plan line 470), `Plan references: §2 / Alg-9` (plan line 475); §5 Text-Mod skill exists (plan line 516), `Plan references: §2 / Alg-9; §2 / Alg-10` (plan line 521) | match |
| Alg-10 `File / function` = `src/skills/text_modification.py::build_textmod_refinement_pair` | §5 Text-Mod skill exists (plan line 516), lists Alg-10 (plan line 521) | match |
| Alg-11 `File / function` = `src/skills/tool_use.py::ToolUseContentTransformationFlow, ::ApiRetrievalAgent`; `Implemented in` also names `src/llm_client.py` | §5 tool_use file exists (plan line 523), `Plan references: §2 / Alg-11; Alg-12; Alg-13` (plan line 528); §5 llm_client lists Alg-11 (plan line 452) | match |
| Alg-12 `File / function` = `src/taxonomies/tool_use.py::TOOL_USE_TASK_CATEGORIES` | §5 taxonomy file exists (plan line 477), `Plan references: §2 / Alg-12` (plan line 482) | match |
| Alg-13 `File / function` = `src/skills/tool_use.py::build_tooluse_refinement_pair` | §5 tool_use file exists (plan line 523), lists Alg-13 (plan line 528) | match |
| Alg-14 `File / function` = `src/orchestrator.py::SkillRegistry` | §5 orchestrator exists (plan line 530), lists Alg-14 (plan line 535) | match |
| Per-file integrity: required §5 fields filled (`Purpose`, `Public interface`, `Depends on`, `Consumed by`, `Plan references`) | Every §5 file subsection (plan lines 440–535) carries all five fields | All §5 files have the required fields → match |
| DAG: `Depends on` entries appear earlier in §5 | Phase 1 (types, llm_client, agent) → Phase 2 (taxonomies, depend on agent) → Phase 3 (flows, depend on agent) → Phase 4 (skills depend on taxonomies+flows; orchestrator depends on skills+flows); plan line 436 states "Within a phase, files are ordered by dependency" | DAG holds; no file depends on a later-phase file → match |
| Symmetry: every §2 algorithm named inside another algorithm's pseudocode exists in §2; every §5 `Plan references` `§2 / Alg-X` resolves to an existing §2 algorithm | Alg-2/3/4 pseudocode reference Alg-2/3/4 (the generic flows) and Alg-5 orchestrator references Alg-2/3/4 — all exist; Alg-6..13 reference Alg-2/3/4 — exist; every §5 `Plan references` pointer (Alg-1 through Alg-14) resolves to an existing §2 entry | Full §2↔§5 symmetry holds → match |

**Status**: OK

---

### Blocker summary

One row per non-`match` Comparison verdict above. All non-`match` verdicts are `acknowledged` (advisories) — no `mismatch`, `missing-in-plan`, or `unverifiable` blockers were recorded.

| # | Plan location | Paper § + lines | Gap type | Description |
|---|---|---|---|---|
| 1 | §2 / Alg-1 / `temperature` | §2 line 76 (paper-silent) | acknowledged | `[UNRESOLVED — paper does not state a decoding temperature for any agent]` — concrete search target, no invented default |
| 2 | §2 / Alg-4 / `refinement_goals (Text-Mod)` | §2.2 lines 185–187 | acknowledged | `[UNRESOLVED — §2.2 gives only by-example suggestions; no enumerated goal list]` — paper by-example only, no invented goal set |
| 3 | §2 / Alg-4 / suggestions-per-call count | §2.1 lines 149–151; §2.2 lines 185–187 | acknowledged | `[UNRESOLVED — paper does not pin suggestions-per-call; left to the suggester's LLM output]` — examples show 3 but plan does not hard-code 3 |
| 4 | §2 / Alg-7 / remaining 28 RC question types | §2.1 line 127; App A.1 lines 684–712 | acknowledged | `[UNRESOLVED — paper states 43 total but enumerates only 15; the other 28 are not listed]` — extensible append hook, no invented types |
| 5 | §2 / Alg-7 / transformation-agent→subset mapping | §2.1 line 131 | acknowledged | `[UNRESOLVED — paper says subset is 'determined by the content transformation agent' but gives no mapping table]` — pluggable selector, default all, no invented mapping |
| 6 | §2 / Alg-8 / `rc_num_suggester_editor_pairs` | §2.1 line 147 | acknowledged | `[UNRESOLVED — paper says 'multiple' but gives no exact integer]` — count left as 'multiple', no invented integer |
| 7 | §2 / Alg-10 / `textmod_refinement_goals` | §2.2 lines 185–187 | acknowledged | `[UNRESOLVED — by-example only; no enumerated goal list]` — same as advisory #2, restated in the Text-Mod refinement section |
| 8 | §2 / Alg-11 / `tooluse_api_retrieval_iterations` | §2.3 line 193 | acknowledged | `[UNRESOLVED — paper says 'iteratively searches' but does not pin an iteration count or termination criterion]` — iterate-until-no-new-APIs with max-iterations cap, no invented count |
| 9 | §2 / Alg-13 / `tooluse_num_suggester_editor_pairs` | §2.3 line 320 | acknowledged | `[UNRESOLVED — paper does not state pair count; singular 'the Refinement flow' suggests one pair]` — defaults to 1 with explicit paper justification |
| 10 | §2 / Alg-14 / 14 under-specified skills | Table 1, §2 lines 87–89 | acknowledged | `[UNRESOLVED — Table 1 gives only one-line descriptions; per-skill flows NOT detailed in paper]` — deferred to generic framework, explicit "Do NOT invent per-skill detail" |

Gap types: `missing` · `incorrect` · `unverifiable` (all **blockers**) · `acknowledged` (**advisory**, does NOT trigger FAIL).

**Blockers**: 0 · **Advisories**: 10

---

VERDICT: PASS — plan covers every paper-stated algorithm / method component with paper-faithful detail
