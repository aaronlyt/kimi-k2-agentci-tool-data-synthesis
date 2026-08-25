# Integration audit — algorithm & formula fidelity

**Paper**: AgentInstruct: Toward Generative Teaching with Agentic Flows (arXiv 2407.03502)
**Iteration**: 0 (fresh full re-audit; no prior `integration-review-iter-*.md` files existed)
**Scope**: METHOD only — agentic flows, the Agent abstraction, taxonomies, Suggester-Editor refinement, orchestration loop, Tool-Use API synthesis, and verbatim data (9 RC transformers, 15 RC question types, 18 text-mod types, 7 tool-use categories, API-use system message §2.3 lines 326–350). Evaluation metrics, baselines, Orca-Bench scoring, benchmark numbers, and training hyperparameters (§3.2, §4) are OUT OF SCOPE per the mission brief.

**Expected algorithm count**: 14 (Alg-1 Generic Agent abstraction; Alg-2 Content Transformation Flow; Alg-3 Seed Instruction Generation Flow; Alg-4 Instruction Refinement Flow / Suggester-Editor; Alg-5 End-to-end Orchestration Loop; Alg-6 RC Content Transformation agents (9); Alg-7 RC Seed Instruction taxonomy (15 of 43); Alg-8 RC Refinement (3 goals, multiple pairs); Alg-9 Text-Mod taxonomy (18); Alg-10 Text-Mod Refinement (single pair); Alg-11 Tool-Use Content Transformation / library reconstruction (2 strategies); Alg-12 Tool-Use Seed Instruction taxonomy (7 leaf categories + API-use system message); Alg-13 Tool-Use Refinement; Alg-14 17-Skill Framework).
**Expected shared-utility count**: 4 (the Agent abstraction SDK substrate `Agent`/`resolve_model`/`@function_tool`; the `ApiSpec`/`ApiParameter` schema; the injectable tool factories `make_search_tool`/`make_code_interpreter_tool`/`make_calculator_tool`; the parser/renderer helpers `parse_instructions`/`parse_suggestions`/`_render_*`/`_parse_api_list`/`_parse_user_turns`).

**Walk list (18 items)**: Alg-1 → Alg-2 → Alg-3 → Alg-4 → Alg-5 → Alg-6 → Alg-7 → Alg-8 → Alg-9 → Alg-10 → Alg-11 → Alg-12 → Alg-13 → Alg-14 → Shared utility `Agent` SDK substrate → Shared utility `ApiSpec`/`ApiParameter` schema → Shared utility injectable tool factories → Shared utility parser/renderer helpers.

### Enumeration completeness — common-miss list (MANDATORY scan)

**Algorithm anchors — scan results:**
- Algorithm/Procedure boxes: the Figure-2 6-line loop (§2 lines 51–63) — enumerated as Alg-5.
- Numbered method steps in §Method: the four flow definitions (§2 lines 65–74 — Content Transformation / Seed Instruction / Instruction Refinement; plus the generic Agent abstraction §2 line 76) — enumerated as Alg-1..Alg-4.
- Pseudocode inside §Method case studies: RC §2.1 (lines 99, 131, 147–151), Text-Mod §2.2 (lines 155, 183, 185–187), Tool-Use §2.3 (lines 189–298, 300–318, 320, 326–350) — enumerated as Alg-6..Alg-13.
- Sampling/decoding procedures that are part of the method: the random-pick content-transformation selection (§2.1 line 99; §2.2 line 183) — covered inside Alg-2/Alg-6/Alg-9.
- Adaptation/initialization recipes: the Suggester-Editor refinement recipe (§2 line 74) — enumerated as Alg-4 (and per-skill Alg-8/10/13).
- Appendix algorithm boxes / lists: Appendix A.1 RC transformation agents (9, lines 664–680) and RC question taxonomy (15, lines 684–712); Appendix A.2 Text-Mod taxonomy (18, lines 718–752) — enumerated as Alg-6/Alg-7/Alg-9.
- Algorithms borrowed from cited prior work: the Suggester-Editor concept is attributed to Orca-Math [19] (§2 line 74) but the paper restates the operative definition inline ("Suggester agents initially propose various approaches … after which the Editor agents modify the instructions"); the code is verified against the paper's restatement, not a paraphrase. No separate context7 fetch needed.
- Footnotes defining operations/constants: the paper's "makdown" typo (§2.3 line 332) and "satarical" typo (§2.1 line 99) — verbatim-fidelity anchors, checked in Alg-12 and Alg-6 respectively.

**Formula anchors — scan results:** This is an agentic-framework paper, not a numeric-formula paper. No display equations, loss decompositions, or learning-rate schedules are part of the METHOD (training hyperparameters in §3.2 are out of scope). The only "formula-like" anchors are the structured JSON schema for `ApiSpec` (§2.3 lines 203–298) and the ACTION_TYPE protocol grammar (§2.3 lines 326–350) — both enumerated under Alg-11/Alg-12.

**Cross-walk the plan:**
1. Every `plan.md §2 / Alg-X` entry (Alg-1 through Alg-14) has a corresponding walk-list item. ✓
2. No plan-cited formula lacks a walk-list item (the only "formulas" are the ApiSpec schema and ACTION_TYPE grammar, both under Alg-11/Alg-12). ✓
3. The plan invents no anchor the paper does not state — no `plan-extra` Orphan. ✓

---

### Walkthrough — one mini-section per paper anchor

#### Paper anchor — Algorithm 1 — Generic Agent abstraction

##### Paper evidence

§2 line 76 (verbatim): "We use a generic definition of an agent, where an agent is powered by an LLM and can optionally have the ability to use tools such as search APIs, code interpreter or a calculator. Each agent has a specific role and set of instructions specified as part of the underlying LLM system message." §1 line 27 names GPT-4 as the teacher ("using powerful models like GPT-4, coupled with tools like search and code interpreters"). §2 lines 65–74: "Each flow consists of a number of agents." The agent is the unit invoked once per contribution; its output is textual and feeds the next flow stage (§2 lines 57–61). The paper names three optional tools (search APIs, code interpreter, calculator — §2 line 76; §1 line 23) but names no concrete provider. No per-agent decoding temperature is stated anywhere (§2/§2.1/§2.2/§2.3 silent).

##### Plan navigation aid

`plan.md §2 / Alg-1, lines 53–77` — "Generic Agent abstraction"; implemented in `src/agent.py` + `src/llm_client.py`.

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/agent.py:37–127` | the `Agent` class — constructor + `run()` |
| `src/llm_client.py:41–81` | `resolve_model` — model/provider resolution (default `"gpt-4"`) |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| Agent is powered by an LLM (§2 line 76) | `src/agent.py:87` | `resolved_model = resolve_model(model, api_key=api_key, base_url=base_url)` then passed as `agents.Agent(model=resolved_model)` | `resolve_model` defaults to `"gpt-4"` (`src/llm_client.py:38,76`), and the SDK `Agent(model=...)` is the LLM — matches the paper's "powered by an LLM" with GPT-4 as the default teacher (§1 line 27) → match |
| Agent can optionally use tools — search APIs, code interpreter, calculator (§2 line 76) | `src/agent.py:88,93–106` | `resolved_tools = tools if tools is not None else []`, passed as `agents.Agent(tools=resolved_tools)` | empty `tools` list is the no-tool agent (majority case for RC/Text-Mod); non-empty carries `@function_tool` callables from `src/llm_client.py` — matches "can optionally have the ability to use tools" → match |
| Each agent has a specific role and set of instructions specified as part of the underlying LLM system message (§2 line 76) | `src/agent.py:84–85,94–95,101–103` | `self.role = role; self.instructions = instructions`; SDK `Agent(name=role, instructions=instructions)` where `instructions` IS the system-message body | the SDK `Agent.instructions` field is the system-message body per the context7-verified SDK mapping; the constructor raises `ValueError` on empty instructions (`agent.py:79–83`), enforcing that the system message is the defining attribute — matches the paper → match |
| Silent framework defaults — temperature | `src/agent.py:77,91–99` | `temperature: Optional[float] = None`; when `None` no `ModelSettings` is passed (no invented default); when supplied, `agents.ModelSettings(temperature=temperature)` | the paper is silent on decoding temperature; the code omits it by default rather than inventing a value → match |
| Agent invocation returns textual output feeding the next flow stage (§2 lines 57–61) | `src/agent.py:108–126` | `run` returns `agents.Runner.run_sync(self._sdk_agent, user_message).final_output` (a `str`) | one synchronous call per invocation, returns `.final_output` — matches the paper's single-agent-invocation-per-stage model → match |
| Method-hyperparameter resolution — model resolves to a concrete value sourced from §1 line 27 | `src/llm_client.py:38,76` | `DEFAULT_MODEL = "gpt-4"`; `model_id = model if model is not None else DEFAULT_MODEL` | default cites §1 line 27 (GPT-4 named); injectable — matches → match |

**Status**: OK

---

#### Paper anchor — Algorithm 2 — Content Transformation Flow (generic)

##### Paper evidence

§2 lines 65–67 (verbatim): "Content Transformation Flow converts the raw seed into an intermediate representation that simplifies the creation of instructions tailored to specific objectives. It comprises of multiple agents and is often instrumental in the generation of high-quality data and serve as an additional means to introduce diversity." Figure 2 step 3 (§2 line 57): "Transform the seed with the aid of one or more content transformation Agents (Content Transformation Flow)." §2.1 line 99 (the sole selection rule stated within a content-transformation flow): "Given a seed article, the flow will randomly pick one of the Content Transformation Agents to assess the seed article and attempt to generate the text passages." Figure 3 caption (§2 line 70): "Content Transformation Flow converts the seed into an intermediate representation." The output is the `TransformedSeed` handed to the Seed Instruction Generation Flow (§2 line 59).

##### Plan navigation aid

`plan.md §2 / Alg-2, lines 80–101` — "Content Transformation Flow (generic)"; `selection_policy = "random"` (§2.1 line 99).

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/flows/content_transformation.py:38–96` | `ContentTransformationFlow.__init__` + `run` |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| Flow comprises multiple agents (§2 line 65) | `content_transformation.py:55–62` | `__init__(self, agents: list[Agent], rng=None)`; `self._agents = list(agents)` | holds the skill's agent registry — matches "comprises of multiple agents" → match |
| Randomly pick one content-transformation agent (§2.1 line 99) | `content_transformation.py:90–91` | `agent = self._rng.choice(self._agents); transformed = agent.run(user_message=seed.text)` | `rng.choice` over the registry is the paper's "randomly pick one" selection rule; the agent then "assess[es] the seed article and attempt[s] to generate the text passages" via `agent.run(seed.text)` — matches → match |
| Output is an intermediate representation (TransformedSeed) feeding Seed Instruction Flow (§2 lines 65, 59) | `content_transformation.py:92–96` | returns `TransformedSeed(raw=seed, content=transformed, source_agent=agent.role)` | the transformed text becomes `content`; `source_agent` records which agent produced it (used by orchestration to route the downstream taxonomy subset, §2.1 line 131) — matches → match |
| Pseudocode integrity — random pick of one agent, single run, wrap as TransformedSeed | `content_transformation.py:81–96` | empty-registry no-op returns identity `TransformedSeed`; non-empty picks one and runs it | the empty-registry no-op is the plan's documented boundary (not the RC Identity Agent, which is a populated echo agent wired in Alg-6) — matches → match |
| Silent framework defaults — RNG | `content_transformation.py:51–53,61–62` | `rng: random.Random \| None = None`; default `random.Random()` | paper names no concrete RNG/seed; a plain `random.Random()` with no seeding API invoked is a documented paper-silent default — matches (paper-silent, documented) → match |

**Status**: OK

---

#### Paper anchor — Algorithm 3 — Seed Instruction Generation Flow (generic)

##### Paper evidence

§2 line 72 (verbatim): "Seed Instruction Generation Flow comprising of multiple agents takes as input the transformed seed from the Content Transformation Flow and generates a set of diverse instructions. The only goal of the Seed Instruction Flow is to introduce diversity for which it often relies on a pre-defined, but extensible, taxonomy." §2.1 lines 129–131: "We have defined multiple Agents targeting these categories. Each of these agent receives as input a piece of text and generates a list of questions based on a predefined question type. The orchestration process will engage a subset of these agents, determined by the content transformation agent in the preceding step. Upon completion of this phase, we will obtain a collection of (passage, question) pairs." §2.2 line 183: "Given a random seed, the seed instruction creation flow randomly picks one of the 18 agents and uses that to obtain a seed (text, text modification instruction) pair." §1 line 29: taxonomy "of over 100 subcategories."

##### Plan navigation aid

`plan.md §2 / Alg-3, lines 105–128` — `engagement_policy = "subset"` (§2.1 line 131); the `"random_one"` policy (§2.2 line 183) is the Text-Mod variant.

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/flows/seed_instruction.py:124–257` | `SeedInstructionFlow.__init__` + `run` |
| `src/flows/seed_instruction.py:74–121` | `parse_instructions` helper |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| Engage a subset of taxonomy agents (§2.1 line 131) | `seed_instruction.py:235–241` | when `engaged_subset is not None`: `active = [a for a in self._taxonomy_agents if a.role in engaged_subset]`; else `active = list(self._taxonomy_agents)` | the subset filter keys on `agent.role` (the category label); when no subset is given all agents engage — matches "engage a subset of these agents" → match |
| Randomly picks one of the 18 agents (Text-Mod, §2.2 line 183) | `seed_instruction.py:228–234` | `if self._engagement_policy == "random_one": active = [self._rng.choice(self._taxonomy_agents)]` | picks exactly one taxonomy agent per `run` and ignores `engaged_subset` — matches §2.2 line 183 verbatim → match |
| Each agent generates a list of questions/tasks based on a predefined type (§2.1 line 131; §2.2 line 159) | `seed_instruction.py:244–256` | for each engaged agent: `text_output = agent.run(user_message=transformed.content)`; each parsed item via `parse_instructions(text_output)` becomes an `Instruction` | runs the agent once over the transformed content and parses its free-text output into discrete items — matches → match |
| Output is a collection of (passage, question) / (text, modification-instruction) pairs (§2.1 line 131; §2.2 line 183) | `seed_instruction.py:247–256` | each `Instruction(payload={"context": transformed.content, "instruction": item}, skill=..., category=agent.role)` | the uniform `{"context", "instruction"}` payload captures the (context, instruction) pair shape; `skill`/`category` are stamped — matches → match |
| Taxonomy is pre-defined but extensible (§2 line 72) | `seed_instruction.py:184` | `self._taxonomy_agents = list(taxonomy_agents)` (a plain list, appendable at the registry source) | the registries in `src/taxonomies/*` are plain `list[tuple[str,str]]` that users can `.append` to — matches "extensible" → match |
| Pseudocode integrity — subset engagement, per-agent single run, aggregate, return list | `seed_instruction.py:228–257` | the three branches (random_one / subset / all) then a single loop aggregating `Instruction`s; empty active → empty list | matches the plan pseudocode and §2.1 line 131 → match |
| Paper-silent slot — output parsing format | `seed_instruction.py:74–121` | `parse_instructions` splits on list markers (`1.`, `1)`, `(1)`, `-`, `*`, `•`, labeled) then falls back to blank-line split | the paper states agents "generates a list of questions" but never specifies the textual format (demonstrates by example only); the parser is documented as paper-silent and invents no paper content → match (paper-silent, documented) |

**Status**: OK

---

#### Paper anchor — Algorithm 4 — Instruction Refinement Flow (Suggester-Editor)

##### Paper evidence

§2 line 74 (verbatim): "Instruction Refinement Flow takes as input the instructions from the Seed Instruction Flow and iteratively enhances their complexity and quality. Towards this we use the concept of Suggester-Editor Agents[19]. Suggester agents initially propose various approaches to increase the intricacy of the initial instructions (making them more complex, unsolvable, or tricky), after which the Editor agents modify the instructions in accordance with these suggestions." Figure 2 step 5 (§2 line 61). §2.1 line 147: "The refinement flow contains multiple suggester-editor agents that will go through each of the (passage, question) pairs and create more such pairs." §2.1 lines 149–151 and §2.2 lines 185–187 show by example: Suggester emits "Suggestion 1 / 2 / 3"; Editor emits "Modification 3" / "Instruction 1/2/3" per suggestion. The output is the union of originals and refined variants ("create more such pairs", "iteratively enhances").

##### Plan navigation aid

`plan.md §2 / Alg-4, lines 132–159` — `SuggesterEditorPair` + `RefinementFlow`; suggest→parse→edit per suggestion; union of originals and refined variants.

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/flows/refinement.py:175–191` | `SuggesterEditorPair` dataclass |
| `src/flows/refinement.py:194–274` | `RefinementFlow.__init__` + `run` |
| `src/flows/refinement.py:80–119` | `parse_suggestions` helper |
| `src/flows/refinement.py:122–172` | `_render_instruction` / `_render_instruction_with_suggestion` |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| Suggester proposes approaches to increase intricacy; Editor modifies per suggestions (§2 line 74) | `refinement.py:249–260` | `suggestions_text = pair.suggester.run(_render_instruction(instruction))`; parse; for each suggestion `edited = pair.editor.run(_render_instruction_with_suggestion(instruction, suggestion))` | the suggest→parse→edit-per-suggestion sequence realizes §2 line 74 — matches → match |
| Go through each (passage, question) pair (§2.1 line 147) | `refinement.py:247–248` | `for instruction in instructions: for pair in self._pairs:` | iterates every instruction over every pair — matches → match |
| Output is union of originals and refined variants ("create more such pairs", §2.1 line 147) | `refinement.py:261–274` | each edited text becomes a new `Instruction(payload={...,"refined_from": instruction})`; returns `list(instructions) + refined` | originals are preserved and refined variants appended — matches → match |
| Empty pairs → no refinement (boundary) | `refinement.py:243–244` | `if not self._pairs: return list(instructions)` | matches the plan boundary condition → match |
| Zero suggestions parsed → Editor skipped for that instruction (boundary) | `refinement.py:253–254` | `if not suggestions: continue` | matches → match |
| Paper-silent slot — suggestion parsing format | `refinement.py:80–119` | `parse_suggestions` reuses the list-marker/blank-line strategy | the paper shows the Suggester output by example only ("Suggestion 1 …"); the parser is documented paper-silent → match (paper-silent, documented) |
| Paper-silent slot — prompt rendering format | `refinement.py:122–172` | `_render_instruction` / `_render_instruction_with_suggestion` format context+instruction (+suggestion) into a clear prompt | the paper shows Suggester/Editor receiving the pair and a suggestion by example only; the renderer invents no paper content → match (paper-silent, documented) |
| Paper-silent slot — refined-instruction payload provenance key | `refinement.py:268` | `"refined_from": instruction` | the `refined_from` key is a paper-silent provenance link (the paper says "more such pairs" without naming a provenance field) — documented → match (paper-silent, documented) |

**Status**: OK

---

#### Paper anchor — Algorithm 5 — End-to-end Orchestration Loop

##### Paper evidence

Figure 2 (§2 lines 51–63), verbatim:
```
1. Assemble a collection of raw seeds (e.g., textbook chapters, web articles, code snippets).
2. for each seed in the collection do
3. Transform the seed with the aid of one or more content transformation Agents (Content Transformation Flow).
4. Route it through a series of instruction creation Agents to create a diverse set of instructions (Seed Instruction Creation Flow).
5. Utilize another group of Refinement Agents to iteratively refine the complexity and quality of the seed instructions (Refinement Flow).
6. end for
```
§2 line 65: "We use agentic flows to automate the generation process." §1 lines 31–32: "AgentInstruct can run autonomously and can apply flows for verification and data filtering." The loop produces a list of (prompt, response) instruction pairs.

##### Plan navigation aid

`plan.md §2 / Alg-5, lines 163–190` — `AgentInstructOrchestrator`; Figure-2 verbatim loop body; `verification_filter` pluggable predicate with no-op default.

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/orchestrator.py:116–193` | `AgentInstructOrchestrator.__init__` + `run` |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| Figure 2 step 1 — assemble a collection of raw seeds (§2 line 53) | `orchestrator.py:148,170–172` | `def run(self, seeds: Iterable[Seed])`; `for seed in seeds:` | the seed collection is received as the `seeds` argument — matches → match |
| Figure 2 step 3 — transform the seed via Content Transformation Flow (§2 line 57) | `orchestrator.py:177` | `transformed = self.skill_flows.content_transformation.run(seed)` | duck-typed `.run(seed)` returns `TransformedSeed` (RC/Text-Mod) or `list[ApiSpec]` (Tool-Use); each bundle is internally type-consistent at the hand-off → match |
| Figure 2 step 4 — route through Seed Instruction Flow (§2 line 59) | `orchestrator.py:180` | `instructions = self.skill_flows.seed_instruction.run(transformed)` | consumes whatever Content Transformation emitted — matches → match |
| Figure 2 step 5 — refine via Refinement Flow (§2 line 61) | `orchestrator.py:182` | `refined = self.skill_flows.refinement.run(instructions)` | matches → match |
| Figure 2 step 6 — end for, accumulate dataset (§2 line 63) | `orchestrator.py:186–193` | `dataset.extend(refined)` (or filtered); `return dataset` | accumulates survivors and returns the dataset — matches → match |
| Verification and data filtering (§1 lines 31–32) | `orchestrator.py:140–147,186–191` | `verification_filter: Callable[[Instruction], bool] \| None = None`; when `None` keep all, else `dataset.extend(item for item in refined if self.verification_filter(item))` | the paper mentions "verification and data filtering" but gives no filter spec; a pluggable predicate hook with a no-op default is the documented paper-silent choice → match (paper-silent, documented) |
| Loop order matches Figure 2 (transform → route → refine → filter → accumulate) | `orchestrator.py:177–191` | the four steps execute in the paper's order inside `for seed in seeds:` | matches the Figure-2 loop order → match |

**Status**: OK

---

#### Paper anchor — Algorithm 6 — Reading Comprehension: Content Transformation agents (9)

##### Paper evidence

§2.1 line 99 (verbatim): "Our current flow for Reading Comprehension encompasses a suite of nine content transformation agents for generating argument passages, debates and conversations, long passages, meeting transcripts, poems, satarical content, etc. Detailed description is provided in Appendix A." Appendix A.1 lines 664–680 enumerates exactly 9 agents (note: §2.1 line 99 contains the paper's own typo "satarical"; Appendix A.1 line 674 spells it correctly "Satirical"). The 9 agents, verbatim from A.1: (1) Argument Passage Generator, (2) Debate Passage Generator, (3) Conversation Passage Generator, (4) Meeting Transcript Generator, (5) Poem Generator, (6) Satirical Passage Generator, (7) Instructional Passage Generator, (8) Long Text Generator, (9) Identity Agent.

##### Plan navigation aid

`plan.md §2 / Alg-6, lines 194–218` — `RC_TRANSFORMATION_AGENTS` (9 entries); `rc_num_transformation_agents = 9`.

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/taxonomies/reading_comprehension.py:36–94` | `RC_TRANSFORMATION_AGENTS` registry (9 entries) |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| 9 content-transformation agents (A.1 lines 664–680) | `reading_comprehension.py:36–94` | registry has exactly 9 `(role, instructions)` tuples | count matches (9) → match |
| Agent 1 Argument Passage Generator — "creating passages that articulate arguments, which may occasionally contain logical inconsistencies" (A.1 line 664) | `reading_comprehension.py:37–43` | role "Argument Passage Generator"; instructions embed "creating passages that articulate arguments, which may occasionally contain logical inconsistencies" | verbatim description embedded in the system-message directive → match |
| Agent 2 Debate Passage Generator — "crafting passages that mimic the structure and content of debate transcripts" (A.1 line 666) | `reading_comprehension.py:44–50` | role "Debate Passage Generator"; "crafting passages that mimic the structure and content of debate transcripts" | verbatim → match |
| Agent 3 Conversation Passage Generator — "generates passages that depict dialogues" (A.1 line 668) | `reading_comprehension.py:51–57` | role "Conversation Passage Generator"; "generates passages that depict dialogues" | verbatim → match |
| Agent 4 Meeting Transcript Generator — "produce meeting transcripts" (A.1 line 670) | `reading_comprehension.py:58–63` | role "Meeting Transcript Generator"; "produce meeting transcripts" | verbatim → match |
| Agent 5 Poem Generator — "generates poems" (A.1 line 672) | `reading_comprehension.py:64–68` | role "Poem Generator"; "generates poems" | verbatim → match |
| Agent 6 Satirical Passage Generator — "creates texts infused with satirical wit" (A.1 line 674) | `reading_comprehension.py:69–74` | role "Satirical Passage Generator"; "creates texts infused with satirical wit" | verbatim; uses the A.1 correct spelling "Satirical" (the paper's §2.1 line 99 "satarical" typo is in the main body, not the A.1 enumerated list that this registry transcribes) → match |
| Agent 7 Instructional Passage Generator — "generates passages resembling instructional manuals" (A.1 line 676) | `reading_comprehension.py:75–80` | role "Instructional Passage Generator"; "generates passages resembling instructional manuals" | verbatim → match |
| Agent 8 Long Text Generator — "extends the original text by incorporating additional information, thereby increasing its length" (A.1 line 678) | `reading_comprehension.py:81–87` | role "Long Text Generator"; "extends the original text by incorporating additional information, thereby increasing its length" | verbatim → match |
| Agent 9 Identity Agent — "replicates the input text verbatim" (A.1 line 680) | `reading_comprehension.py:88–93` | role "Identity Agent"; "replicates the input text verbatim" | verbatim; this is the explicit identity/echo case (output equals input) → match |
| Verbatim data fidelity — 9/9 agents present and correctly transcribed | `reading_comprehension.py:36–94` | all 9 roles and descriptions match A.1 lines 664–680 | no missing or mistranscribed item → match |

**Status**: OK

---

#### Paper anchor — Algorithm 7 — Reading Comprehension: Seed Instruction taxonomy (15 enumerated of 43)

##### Paper evidence

§2.1 line 127 (verbatim): "We have currently compiled a collection of 43 reading comprehension questions types. The list includes literal comprehension questions, critical comprehension questions, evaluative comprehension questions, reasoning, identifying assumptions, identifying information that strengthens/weakens an argument, ordering events, etc." §2.1 line 129: "A list some of these types is in Appendix A." Appendix A.1 lines 684–712 enumerates exactly 15 of the 43. §2.1 line 131: "We have defined multiple Agents targeting these categories. Each of these agent receives as input a piece of text and generates a list of questions based on a predefined question type." The 15 enumerated types, verbatim from A.1: (1) Literal Comprehension Question (Short Answer (or list)); (2) Numerical Discrete Reasoning (Reasoning); (3) Critical Comprehension Question (True/False); (4) Evaluative Comprehension Question (Essay); (5) Vocabulary and Language Use (Fill-in-the-Blank); (6) Relationship Comprehension Question (Matching); (7) Sequencing Events (Ordering); (8) Strengthen; (9) Weaken; (10) Assumption (Necessary Assumption); (11) Flaw; (12) Inference (Must Be True); (13) Principle (Identify the Principle); (14) Method of Reasoning (Describe the Argument); (15) Resolve the Paradox.

##### Plan navigation aid

`plan.md §2 / Alg-7, lines 222–255` — `RC_QUESTION_TYPES` (15 entries); `rc_num_question_types_total = 43`; `rc_num_question_types_enumerated = 15`; the remaining 28 are `[UNRESOLVED]` (paper-silent), registry extensible.

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/taxonomies/reading_comprehension.py:102–205` | `RC_QUESTION_TYPES` registry (15 entries) |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| 15 enumerated question types (A.1 lines 684–712) | `reading_comprehension.py:102–205` | registry has exactly 15 `(label, instructions)` tuples | count matches (15) → match |
| Type 1 Literal Comprehension Question (Short Answer (or list)) — "a question that asks for a specific detail(s) or fact(s) clearly stated in the text" (A.1 line 684) | `reading_comprehension.py:103–109` | label "Literal Comprehension Question (Short Answer (or list))"; description verbatim | verbatim → match |
| Type 2 Numerical Discrete Reasoning (Reasoning) — "questions that require the reader to use numerical reasoning over many facts from the text" (A.1 line 686) | `reading_comprehension.py:110–116` | label + description verbatim | verbatim → match |
| Type 3 Critical Comprehension Question (True/False) — "construct two statements about the purpose or point of view that the reader must assess as true or false, with one being true and the other false" (A.1 line 688) | `reading_comprehension.py:117–124` | label + description verbatim | verbatim → match |
| Type 4 Evaluative Comprehension Question (Essay) — "an open-ended question that prompts an in-depth analysis of the text's theme or the effectiveness of an argument" (A.1 line 690) | `reading_comprehension.py:125–131` | label + description verbatim | verbatim → match |
| Type 5 Vocabulary and Language Use (Fill-in-the-Blank) — "a fill-in-the-blank question that tests understanding of a particular word or phrase used in the text" (A.1 line 692) | `reading_comprehension.py:132–138` | label + description verbatim | verbatim → match |
| Type 6 Relationship Comprehension Question (Matching) — "a matching question where respondents pair items based on a specific criterion" (A.1 line 694) | `reading_comprehension.py:139–145` | label + description verbatim | verbatim → match |
| Type 7 Sequencing Events (Ordering) — "a series of events from the text arranged in the correct chronological order" (A.1 line 696) | `reading_comprehension.py:146–152` | label + description verbatim | verbatim → match |
| Type 8 Strengthen — "identify information that would make the argument's conclusion more likely to be true" (A.1 line 698) | `reading_comprehension.py:153–159` | label + description verbatim | verbatim → match |
| Type 9 Weaken — "find evidence or an argument that would make the conclusion less likely to be true" (A.1 line 700) | `reading_comprehension.py:160–165` | label + description verbatim | verbatim → match |
| Type 10 Assumption (Necessary Assumption) — "determine what must be true for the argument to hold" (A.1 line 702) | `reading_comprehension.py:166–171` | label + description verbatim | verbatim → match |
| Type 11 Flaw — "point out a mistake in the argument's reasoning" (A.1 line 704) | `reading_comprehension.py:172–177` | label + description verbatim | verbatim → match |
| Type 12 Inference (Must Be True) — "Choose an option that logically follows from the information provided" (A.1 line 706) | `reading_comprehension.py:178–184` | label + description verbatim | verbatim → match |
| Type 13 Principle (Identify the Principle) — "Recognize the general rule or principle that underlies the argument" (A.1 line 708) | `reading_comprehension.py:185–191` | label + description verbatim | verbatim → match |
| Type 14 Method of Reasoning (Describe the Argument) — "Describe how the argument is constructed logically" (A.1 line 710) | `reading_comprehension.py:192–197` | label + description verbatim | verbatim → match |
| Type 15 Resolve the Paradox — "Offer an explanation that reconciles seemingly contradictory information" (A.1 line 712) | `reading_comprehension.py:198–204` | label + description verbatim | verbatim → match |
| Paper-silent slot — the remaining 28 of 43 types (§2.1 line 127) | `reading_comprehension.py:98–100` | registry holds the 15 enumerated; the module docstring documents the remaining 28 as paper-silent and the list is appendable (§2 line 72) | the paper explicitly acknowledges only 15 are enumerated ("A list some of these types is in Appendix A", §2.1 line 129); the code does not invent the missing 28 → match (paper-silent, documented) |
| Verbatim data fidelity — 15/15 types present and correctly transcribed | `reading_comprehension.py:102–205` | all 15 labels and descriptions match A.1 lines 684–712 | no missing or mistranscribed item → match |

**Status**: OK

---

#### Paper anchor — Algorithm 8 — Reading Comprehension: Refinement (3 goals, multiple Suggester-Editor pairs)

##### Paper evidence

§2.1 line 147 (verbatim): "Instruction Refinement Flow The refinement flow contains multiple suggester-editor agents that will go through each of the (passage, question) pairs and create more such pairs with the following goals: (1) Modify the passage to make the question unanswerable, (2) Modify the passage to alter the answer, if possible, in opposite direction, or (3) Modify the questions or answer choices (if applicable) to make them complex." §2.1 lines 149–151 give the Suggester/Editor example (Suggestion 1/2/3 → Modification 3, a revised multiple-choice question per suggestion). Goal (2) is explicitly conditional ("if possible").

##### Plan navigation aid

`plan.md §2 / Alg-8, lines 259–274` — `rc_num_suggester_editor_pairs = multiple` (count paper-silent); `rc_refinement_goals = 3` verbatim.

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/skills/reading_comprehension.py:45–84` | the 3 verbatim RC refinement goals + Suggester/Editor system messages |
| `src/skills/reading_comprehension.py:87–143` | `build_rc_refinement_pairs` (multiple pairs) |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| Multiple suggester-editor agents (§2.1 line 147) | `reading_comprehension.py:92,126–143` | `num_pairs: int = 3` (paper-silent default ≥2); constructs `num_pairs` `SuggesterEditorPair`s; raises `ValueError` if `num_pairs < 1` | the paper says "multiple" but pins no integer; the code uses a documented paper-silent default of 3 and is caller-overridable → match (paper-silent, documented) |
| Goal (1) "Modify the passage to make the question unanswerable" (§2.1 line 147) | `reading_comprehension.py:46` | `"1. Modify the passage to make the question unanswerable."` | the substantive goal text matches the paper verbatim (list-format `(1)` → `1.` and period added) → match |
| Goal (2) "Modify the passage to alter the answer, if possible, in opposite direction" (§2.1 line 147) | `reading_comprehension.py:47` | `"2. Modify the passage to alter the answer, if possible, in opposite direction."` | verbatim; the conditional "if possible" is preserved → match |
| Goal (3) "Modify the questions or answer choices (if applicable) to make them complex" (§2.1 line 147) | `reading_comprehension.py:48` | `"3. Modify the questions or answer choices (if applicable) to make them complex."` | verbatim → match |
| Goals embedded in Suggester system message (§2.1 lines 149–151) | `reading_comprehension.py:56–70` | `_RC_SUGGESTER_INSTRUCTIONS` joins the 3 goals and directs the Suggester to "propose various approaches to increase the intricacy" (§2 line 74), mirroring "Introduce a hypothetical study…", "Add a layer of complexity…", "Include a distractor option…" | the three goals are stated verbatim inside the Suggester's directive; goal 2's conditionality is flagged → match |
| Editor modifies per suggestions (§2 line 74; §2.1 lines 149–151) | `reading_comprehension.py:76–84` | `_RC_EDITOR_INSTRUCTIONS` directs the Editor to "Modify the instructions in accordance with these suggestions" (§2 line 74) | matches → match |
| Paper-silent slot — exact pair count ("multiple", §2.1 line 147) | `reading_comprehension.py:24–32,105–108` | `num_pairs: int = 3` documented as paper-silent, caller-overridable | the code invents no paper-contradicting value (≥2 satisfies "multiple") → match (paper-silent, documented) |

**Status**: OK

---

#### Paper anchor — Algorithm 9 — Text Modification: Seed Instruction taxonomy (18 types)

##### Paper evidence

§2.2 lines 157–159 (verbatim): "We have currently compiled a collection of 18 types of text modification tasks including paraphrasing, expansion, simplification, redacting or removing content, styling, code switching, etc. The full list is in Appendix A. We define an Agent for each of the task type. Each agent takes as input a piece of text and creates several text modification tasks of the associated type." Appendix A.2 lines 718–752 enumerates exactly 18 types. §2.2 line 183: "Given a random seed, the seed instruction creation flow randomly picks one of the 18 agents." The 18 types, verbatim from A.2: (1) Paraphrasing; (2) Text Simplification; (3) Text Expansion; (4) Text Translation; (5) Text Formatting; (6) Sentiment Modification; (7) Text Annotation; (8) Keyword Replacement; (9) Text Removing; (10) Text Capitalization; (11) Text Styling; (12) Content Rewriting; (13) Data Normalization; (14) Plagiarism Rewording; (15) Code Switching; (16) Text Obfuscation; (17) Textual Entailment; (18) Rewriting with vocabulary limitations.

##### Plan navigation aid

`plan.md §2 / Alg-9, lines 278–312` — `TEXT_MODIFICATION_TYPES` (18 entries); `textmod_num_types = 18`.

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/taxonomies/text_modification.py:26–151` | `TEXT_MODIFICATION_TYPES` registry (18 entries) |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| 18 text-modification types (A.2 lines 718–752) | `text_modification.py:26–151` | registry has exactly 18 `(label, instructions)` tuples | count matches (18) → match |
| Type 1 Paraphrasing — "Rewriting text using different words and sentence structures while maintaining the original meaning" (A.2 line 718) | `text_modification.py:27–33` | label "Paraphrasing"; description verbatim | verbatim → match |
| Type 2 Text Simplification — "Making text easier to read and understand by using simpler words and sentence structures, often for children or language learners" (A.2 line 720) | `text_modification.py:34–40` | label + description verbatim | verbatim → match |
| Type 3 Text Expansion — "Adding more information or detail to make text more comprehensive or to meet a certain word count" (A.2 line 722) | `text_modification.py:41–46` | label + description verbatim | verbatim → match |
| Type 4 Text Translation — "Converting text from one language to another while attempting to preserve the original meaning as closely as possible" (A.2 line 724) | `text_modification.py:47–53` | label + description verbatim | verbatim → match |
| Type 5 Text Formatting — "Altering the appearance of text to improve readability or for stylistic purposes" (A.2 line 726) | `text_modification.py:54–59` | label + description verbatim | verbatim → match |
| Type 6 Sentiment Modification — "Changing the tone of the text to alter its emotional impact, such as making a sentence sound more positive or negative" (A.2 line 728) | `text_modification.py:60–66` | label + description verbatim | verbatim → match |
| Type 7 Text Annotation — "Adding notes, comments, or explanations to a text, often for the purpose of analysis or to provide additional context" (A.2 line 730) | `text_modification.py:67–73` | label + description verbatim | verbatim → match |
| Type 8 Keyword Replacement — "Substituting specific words or phrases with synonyms or related terms" (A.2 line 732) | `text_modification.py:74–79` | label + description verbatim | verbatim → match |
| Type 9 Text Removing — "Redacting or removing content from text" (A.2 line 734) | `text_modification.py:80–85` | label + description verbatim | verbatim → match |
| Type 10 Text Capitalization — "Adjusting the case of letters in text, such as converting to uppercase, lowercase, title case, or sentence case, starting every sentence with a particular letter, word" (A.2 line 736) | `text_modification.py:86–93` | label + description verbatim | verbatim → match |
| Type 11 Text Styling — "Applying styles like bold, italics, underline, etc., to emphasize certain parts of the text or for aesthetic purposes" (A.2 line 738) | `text_modification.py:94–100` | label + description verbatim | verbatim → match |
| Type 12 Content Rewriting — "Extensively modifying a text to produce a new version, which could involve changing the perspective, style, or target audience" (A.2 line 740) | `text_modification.py:101–107` | label + description verbatim | verbatim → match |
| Type 13 Data Normalization — "Standardizing text to ensure consistency, such as converting dates and times to a standard format or unifying the spelling of words" (A.2 line 742) | `text_modification.py:108–114` | label + description verbatim | verbatim → match |
| Type 14 Plagiarism Rewording — "Altering text to avoid plagiarism, ensuring that the content is original" (A.2 line 744) | `text_modification.py:115–120` | label + description verbatim | verbatim → match |
| Type 15 Code Switching — "Alternating between languages or dialects within a text, often to reflect bilingual speakers' patterns or for creative writing" (A.2 line 746) | `text_modification.py:121–127` | label + description verbatim | verbatim → match |
| Type 16 Text Obfuscation — "Intentionally making text vague or harder to understand, sometimes for security purposes (like masking personal data)" (A.2 line 748) | `text_modification.py:128–134` | label + description verbatim | verbatim → match |
| Type 17 Textual Entailment — "Modifying a sentence or phrase to either entail or contradict another sentence, often used in natural language processing tasks" (A.2 line 750) | `text_modification.py:135–141` | label + description verbatim | verbatim → match |
| Type 18 Rewriting with vocabulary limitations — "Rewriting the entire text or a piece of it while using a limited vocabulary. For example, all words should start with letter 'a', all n-th word should start with letter 'b', each sentence should start with a 'vowel', etc." (A.2 line 752) | `text_modification.py:142–150` | label + description verbatim | verbatim → match |
| Verbatim data fidelity — 18/18 types present and correctly transcribed | `text_modification.py:26–151` | all 18 labels and descriptions match A.2 lines 718–752 | no missing or mistranscribed item → match |

**Status**: OK

---

#### Paper anchor — Algorithm 10 — Text Modification: Refinement (single Suggester-Editor pair)

##### Paper evidence

§2.2 line 185 (verbatim): "Instruction Refinement Flow The refinement flow consists of only one Suggester-Editor pair. The Suggester-Editor duo increase the complexity of the generated instructions while taking as input the text and the task modification instruction as input." §2.2 lines 185–187 demonstrate by example (Suggestion 1/2/3 narrative/poetic/social-media style → Modified Instruction 1/2/3). The paper gives no enumerated goal list — behavior is demonstrated by example only.

##### Plan navigation aid

`plan.md §2 / Alg-10, lines 316–330` — `textmod_num_suggester_editor_pairs = 1`; `textmod_refinement_goals = [UNRESOLVED]` (by-example only).

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/skills/text_modification.py:49–73` | Text-Mod Suggester/Editor system messages |
| `src/skills/text_modification.py:76–116` | `build_textmod_refinement_pair` (single pair) |
| `src/skills/text_modification.py:173–175` | wired as a 1-element list into `RefinementFlow` |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| Only one Suggester-Editor pair (§2.2 line 185) | `text_modification.py:173–175` | `RefinementFlow([build_textmod_refinement_pair(...)])` — a 1-element list | exactly one pair → match |
| Suggester-Editor duo increases the complexity of the generated instructions taking the text and the task modification instruction as input (§2.2 line 185) | `text_modification.py:49–61` | `_TEXTMOD_SUGGESTER_INSTRUCTIONS` directs the Suggester to "increase the complexity of the generated instructions while taking as input the text and the task modification instruction" (§2.2 line 185 verbatim) | the single stated directive is transcribed verbatim into the Suggester system message → match |
| Editor produces the corresponding "Modified Instruction" (§2.2 lines 185–187) | `text_modification.py:65–73` | `_TEXTMOD_EDITOR_INSTRUCTIONS` directs the Editor to "Produce the corresponding 'Modified Instruction' (§2.2 lines 185–187)" | matches → match |
| Paper-silent slot — enumerated refinement goals | `text_modification.py:22–33` | the module docstring documents that §2.2 lines 185–187 give only by-example suggestions (narrative/poetic/social-media style), no formal goal set; the system messages are built from the by-example behavior + the single stated directive | the code invents no paper-contradicting goal list → match (paper-silent, documented) |

**Status**: OK

---

#### Paper anchor — Algorithm 11 — Tool Use: Content Transformation Flow (API synthesis / library reconstruction)

##### Paper evidence

§2.3 lines 189–298 (verbatim core, line 193): "We use source code snippets or an API description[26] as the random seed. If source code snippets has been used as the seed, a content transformation agent is used to synthesize an API description from the code snippet. The goal of the Content Transformation Flow is to synthesize list of APIs from the random seed. API lists are created by either: (1) using an API retrieval agent that iteratively searches for similar code to expand the API list or (2) the agent uses the LLM to hypothesize other APIs present in the library." §2.3 lines 201–298 show the JSON structure for each API: `{"name": ..., "description": ..., "parameters": {"type": "object", "properties": {...}}, "required": [...]}` (the "View All Food Items" seed example and the "Reconstructed Remaining APIs" expansion example).

##### Plan navigation aid

`plan.md §2 / Alg-11, lines 334–364` — `ToolUseContentTransformationFlow` + `ApiRetrievalAgent`; `tooluse_api_expansion_strategies = 2`; `tooluse_api_retrieval_iterations = [UNRESOLVED]`; `api_spec_schema`.

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/skills/tool_use.py:164–225` | `ApiRetrievalAgent` (strategy 1) |
| `src/skills/tool_use.py:246–439` | `ToolUseContentTransformationFlow.__init__` + `_synthesize_from_code` + `_hypothesize` + `run` |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| Seed is a source-code snippet OR an API description (§2.3 line 193) | `tool_use.py:394–404` | `if seed.kind == "code": seed_api = self._synthesize_from_code(seed.text)` else parse `ApiSpec.model_validate_json(seed.text)` | two seed forms handled — matches → match |
| Code-snippet seed → synthesize an API description from the code snippet (§2.3 line 193) | `tool_use.py:310–341` | `_synthesize_from_code`: builds an "API Synthesizer" `Agent`, runs it on the code, parses via `ApiSpec.model_validate_json` | matches the synthesize-from-code path → match |
| API-description seed → parse directly (§2.3 lines 201–214 example) | `tool_use.py:396–404` | `ApiSpec.model_validate_json(seed.text)` with a clear `ValueError` on failure | matches → match |
| Strategy 1 — API retrieval agent iteratively searches for similar code to expand the API list (§2.3 line 193) | `tool_use.py:417–430` | strategy `"retrieval"`: loops `ApiRetrievalAgent.discover(api_list)` up to `max_iterations`, dedupes by `name`, breaks on a no-novel-APIs pass | `ApiRetrievalAgent` (lines 164–225) is constructed with `tools=[search_api_tool]` and its `discover` method asks the LLM to search and emit new APIs — matches strategy 1 → match |
| Strategy 2 — LLM hypothesizes other APIs present in the library (§2.3 line 193) | `tool_use.py:431–436` (and `_hypothesize` 343–373) | strategy `"hypothesize"`: a single "API Hypothesizer" `Agent.run` call, parsed APIs appended (deduped by name) | a single agent call that hypothesizes — matches strategy 2 → match |
| Retrieval requires a search API; fall back when absent (§2.3 line 193 boundary; §1 line 27) | `tool_use.py:412–415` | `if strategy == "retrieval" and self._search_api_tool is None: strategy = "hypothesize"` | falls back to strategy 2 when no search tool is wired — matches the boundary → match |
| Output is the reconstructed API list (§2.3 lines 217–298) | `tool_use.py:438–439` | `return api_list` (seed_api + expanded novel APIs) | matches the "Reconstructed Remaining APIs from the Library" → match |
| Paper-silent slot — retrieval iteration count ("iteratively searches", §2.3 line 193) | `tool_use.py:90,284–286,424` | `_DEFAULT_MAX_ITERATIONS = 5`; loop also terminates on a no-new-APIs pass; documented as paper-silent | the code invents no paper-contradicting value and the loop also has the semantic stop condition → match (paper-silent, documented) |
| Pseudocode integrity — normalize seed → init list → expand per strategy → return | `tool_use.py:393–439` | the four steps execute in the paper's order | matches → match |

**Status**: OK

---

#### Paper anchor — Algorithm 12 — Tool Use: Seed Instruction taxonomy (7 leaf categories) + API-use system message

##### Paper evidence

§2.3 lines 300–318 (verbatim): "The seed instruction creation flow, consume the list of APIs and employs variety of agents to create several tasks of the following types: 1. Tasks that require the use of a single API: (a) Tasks where the input supplies all necessary parameters. (b) Tasks where the input includes superfluous parameters. (c) Tasks where the input is missing some required parameters. 2. Tasks that necessitate the use of multiple APIs: (a) Tasks where the input provides all necessary parameters. (b) Tasks where the input is missing some required parameters. 3. Tasks that require a single API which is not listed among the available APIs. 4. Tasks that require multiple APIs but lack some of the essential APIs in the provided list." This yields 7 leaf categories (1a,1b,1c,2a,2b,3,4).

§2.3 lines 326–350 — the API-use system message (verbatim):
"As an AI assistant, your role is to assist users in achieving their desired outcomes. You have the capability to utilize a variety of APIs, and at each step of the process, you are required to produce a markdown output. At any given moment, you have two choices to proceed: Choice 1: Initiate an API Call If you choose to call an API, you must generate a makdown including the "name" of the API and the necessary "parameters" for the call. … ACTION_TYPE : API_CALL / ACTION: name(parameter_name=value, another_parameter_name=value, ....) Choice 2: Conclude the Process … use FINAL_ANSWER as the action name … use FAILED as the action … ACTION_TYPE : STOP / ACTION: [ACTION_NAME] ([VALUE]) Below is a list of APIs that you have access to:" — NOTE the paper's typo "makdown" at line 332.

§2.3 lines 324–407 show the multi-turn conversation example (system message, USER, ASSISTANT turns with ACTION_TYPE protocol).

##### Plan navigation aid

`plan.md §2 / Alg-12, lines 368–394` — `TOOL_USE_TASK_CATEGORIES` (7 entries); `TOOL_USE_SYSTEM_MESSAGE_TEMPLATE`; `tooluse_num_task_categories = 7`.

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/taxonomies/tool_use.py:84–134` | `TOOL_USE_TASK_CATEGORIES` registry (7 entries) |
| `src/taxonomies/tool_use.py:37–77` | `TOOL_USE_SYSTEM_MESSAGE_TEMPLATE` (verbatim system message) |
| `src/skills/tool_use.py:447–509` | `ToolUseSeedInstructionFlow` (consumes `list[ApiSpec]`, emits Instructions) |
| `src/skills/tool_use.py:604–661` | `generate_tooluse_response` (multi-turn conversation response) |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| 7 leaf task categories (§2.3 lines 302–318) | `tool_use.py:84–134` | registry has exactly 7 entries | count matches (7) → match |
| Category 1a Single-API, all params supplied (§2.3 lines 302–304) | `tool_use.py:85–91` | label "Single-API task — all necessary parameters supplied"; description restates "Tasks that require the use of a single API where the input supplies all necessary parameters" | verbatim category definition → match |
| Category 1b Single-API, superfluous params (§2.3 lines 302, 306) | `tool_use.py:92–98` | label "Single-API task — superfluous parameters"; "the input includes superfluous parameters" | verbatim → match |
| Category 1c Single-API, missing some required params (§2.3 lines 302, 308) | `tool_use.py:99–105` | label "Single-API task — missing some required parameters"; "the input is missing some required parameters" | verbatim → match |
| Category 2a Multi-API, all params supplied (§2.3 lines 310–312) | `tool_use.py:106–112` | label "Multi-API task — all necessary parameters supplied"; "Tasks that necessitate the use of multiple APIs where the input provides all necessary parameters" | verbatim → match |
| Category 2b Multi-API, missing some required params (§2.3 lines 310, 314) | `tool_use.py:113–119` | label "Multi-API task — missing some required parameters"; "the input is missing some required parameters" | verbatim → match |
| Category 3 Single-API not in the available list (§2.3 line 316) | `tool_use.py:120–126` | label "Single-API task — the required API is NOT listed among the available APIs"; "Tasks that require a single API which is not listed among the available APIs" | verbatim → match |
| Category 4 Multi-API lacking some essential APIs (§2.3 line 318) | `tool_use.py:127–133` | label "Multi-API task — lacking some of the essential APIs in the provided list"; "Tasks that require multiple APIs but lack some of the essential APIs in the provided list" | verbatim → match |
| API-use system message §2.3 lines 326–350 — including "makdown" typo (line 332) | `tool_use.py:37–77` | `TOOL_USE_SYSTEM_MESSAGE_TEMPLATE` transcribes the system message; line 46 contains `"generate a makdown including"` — the paper's typo preserved verbatim | the code preserves the paper's "makdown" typo (fidelity over correction, documented line 14) → match |
| System message ACTION_TYPE : API_CALL / ACTION grammar (§2.3 lines 332–336) | `tool_use.py:52–54` | `"ACTION_TYPE : API_CALL\n\nACTION: name(parameter_name=value, another_parameter_name=value, ....)\n"` | verbatim → match |
| System message ACTION_TYPE : STOP / FINAL_ANSWER / FAILED grammar (§2.3 lines 344–348) | `tool_use.py:64–73` | `"use FINAL_ANSWER as the action name … use FAILED as the action … ACTION_TYPE : STOP\n\nACTION: [ACTION_NAME] ([VALUE])\n"` | verbatim → match |
| System message ends with "Below is a list of APIs that you have access to:" (§2.3 line 350) | `tool_use.py:75–76` | `"Below is a list of APIs that you have access to:\n{api_list}"` | verbatim, with a `{api_list}` placeholder at the runtime injection point (§2.3 lines 350–352) → match |
| Seed Instruction Flow consumes the list of APIs (§2.3 line 300) | `tool_use.py:473–509` | `ToolUseSeedInstructionFlow.run(api_list: list[ApiSpec])`: renders the list, injects into the system message, runs each of the 7 category agents, wraps each task in `Instruction(payload={"system_message": ..., "user_turn": task})` | consumes `list[ApiSpec]` (the Tool-Use-specific hand-off, not a `TransformedSeed`) — matches → match |
| Multi-turn conversation response generation (§2.3 lines 324–407) | `tool_use.py:604–661` | `generate_tooluse_response(system_message, user_turn, ..., api_executor=None)`: builds an `Agent` with `instructions=system_message` (the verbatim API-use system message) and `tools=[api_executor]`, runs it on the user turn | realizes the response-generation step the paper shows by example; the assistant turns follow the ACTION_TYPE protocol via the system message → match |
| Paper-silent slot — the api_executor runtime (§2.3 lines 376–399 show USER JSON returns by example only, no runtime named) | `tool_use.py:566–601,652` | `_make_default_api_executor` returns a `@function_tool` that raises a descriptive `RuntimeError` *at call time* if invoked; injectable via `api_executor=...` | this is a real behavior (a clear "no runtime configured" failure when the agent actually calls the tool), not a definition-time `pass`/`...`/`NotImplementedError` stub → match (paper-silent, documented) |
| Verbatim data fidelity — 7/7 categories and the system message (incl. "makdown" typo) | `tool_use.py:84–134`, `taxonomies/tool_use.py:37–77` | all 7 category labels/definitions and the full system message match §2.3 lines 300–350 | no missing or mistranscribed item → match |

**Status**: OK

---

#### Paper anchor — Algorithm 13 — Tool Use: Refinement

##### Paper evidence

§2.3 line 320 (verbatim): "Refinement Flow The goal of the Refinement flow is to increase the complexity, for e.g., looking at the task and the conversation and to suggest refinements to increase the number of steps required to solve the task." The paper refers to "the Refinement flow" in the singular but states no pair count.

##### Plan navigation aid

`plan.md §2 / Alg-13, lines 398–412` — `tooluse_refinement_goal` verbatim; `tooluse_num_suggester_editor_pairs = [UNRESOLVED]` (default 1).

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/skills/tool_use.py:81–85` | `_TOOLUSE_REFINEMENT_GOAL` (verbatim) |
| `src/skills/tool_use.py:669–726` | `build_tooluse_refinement_pair` (single pair) |
| `src/skills/tool_use.py:795–797` | wired as a 1-element list into `RefinementFlow` |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| Goal: increase the complexity / number of steps required to solve the task (§2.3 line 320) | `tool_use.py:81–85` | `_TOOLUSE_REFINEMENT_GOAL = "increase the complexity, for e.g., looking at the task and the conversation and to suggest refinements to increase the number of steps required to solve the task"` | verbatim transcription of §2.3 line 320's goal → match |
| Suggester looks at task + conversation and proposes refinements toward the goal (§2.3 line 320) | `tool_use.py:696–710` | the Suggester's system message embeds `_TOOLUSE_REFINEMENT_GOAL` verbatim and directs "propose various refinements that increase the number of steps required to solve the task" | matches → match |
| Editor applies each suggestion to produce a more multi-step version (§2.3 line 320) | `tool_use.py:711–725` | the Editor's system message directs "Apply the suggestion to produce a more multi-step version … that increases the number of steps required to solve the task" | matches → match |
| Single pair (singular "the Refinement flow", §2.3 line 320) | `tool_use.py:795–797` | `RefinementFlow([build_tooluse_refinement_pair(...)])` — a 1-element list | the singular phrasing supports a default of 1 pair → match |
| Paper-silent slot — exact pair count (§2.3 line 320 states no count) | `tool_use.py:53–56,678–684` | default 1 pair, documented as paper-silent (plan Alg-13 `[UNRESOLVED]`) | the code invents no paper-contradicting value → match (paper-silent, documented) |

**Status**: OK

---

#### Paper anchor — Algorithm 14 — 17-Skill Framework

##### Paper evidence

§2 lines 78–80 (verbatim): "We implemented these flows for 17 different skills, each having multiple subcategories. The skills include reading comprehension, question answering, coding, retrieval augmented generation, creative writing, tool/API use and Web control. The full list is provided in Table 1." Table 1 (§2 lines 87–89) enumerates the 17 skills: Reading Comprehension; Open Domain Question Answering; Text Modification; Web Agent; Brain Teaser; Analytical Reasoning; Multiple Choice Questions; Data To Text; Fermi; Coding; Text Extraction; Text Classification; Retrieval Augmented Generation; Tool Use; Creative Content Generation; Few Shot Reasoning; Conversation. §2 lines 80–85 name the 3 case-study skills (RC, Text Modification, Tool Use).

##### Plan navigation aid

`plan.md §2 / Alg-14, lines 416–431` — `SkillRegistry`; `framework_num_skills_implemented = 17`; `framework_num_skills_fully_specified = 3`; the other 14 are `[UNRESOLVED]`.

##### Code sites

| Code site (file:line range) | Notes |
|---|---|
| `src/orchestrator.py:51–113` | `SkillRegistry` (17 names + register/get) |
| `src/orchestrator.py:196–245` | `build_default_registry` (3 wired + 14 extensible) |

##### Match check

| Paper says | Code site | Code does | Check (with reason) |
|---|---|---|---|
| 17 skills (Table 1, §2 line 87) | `orchestrator.py:67–85` | `SKILL_NAMES` tuple lists exactly 17 names in Table-1 row order | count matches (17) → match |
| Skill names transcribed verbatim from Table 1 | `orchestrator.py:67–85` | "Reading Comprehension", "Open Domain Question Answering", "Text Modification", "Web Agent", "Brain Teaser", "Analytical Reasoning", "Multiple Choice Questions", "Data To Text", "Fermi", "Coding", "Text Extraction", "Text Classification", "Retrieval Augmented Generation", "Tool Use", "Creative Content Generation", "Few Shot Reasoning", "Conversation" | all 17 names match Table 1 verbatim → match |
| 3 case-study skills (RC, Text Modification, Tool Use — §2 lines 80–85) wired concretely | `orchestrator.py:233–244` | `build_default_registry` registers exactly those 3 under their Table-1 names via `build_rc_skill`/`build_textmod_skill`/`build_tooluse_skill` | matches → match |
| Framework is extensible (the 14 under-specified skills await user registration) | `orchestrator.py:90–97,99–113,207–212` | `SkillRegistry.register` lets the user add any of the 14; `get` raises a clear `KeyError` listing the known Table-1 names for unregistered skills; the 14 are documented as `[UNRESOLVED]` (Table 1 gives only one-line descriptions) | the code invents no per-skill detail for the 14 under-specified skills → match (paper-silent, documented) |
| Orchestrator drives a skill's bundle via the Figure-2 loop (Alg-5) | `orchestrator.py:116–193` | `AgentInstructOrchestrator.run` drives the three bundled flows generically | matches → match |

**Status**: OK

---

#### Paper anchor — Shared utility — Agent abstraction SDK substrate (`Agent` / `resolve_model` / `@function_tool`)

##### Paper evidence

The Agent abstraction (§2 line 76) is the shared substrate consumed by every flow, taxonomy, and skill (§2 lines 65–74: "Each flow consists of a number of agents"). §1 line 27 names GPT-4. §2 line 76 names the three optional tools (search APIs, code interpreter, calculator). The SDK mapping (context7 `/openai/openai-agents-python` v0.7.0): `Agent(name, instructions, model, tools)`, `Runner.run_sync(...).final_output`, `@function_tool`, `ModelSettings(temperature=...)`, `OpenAIChatCompletionsModel(model, openai_client=AsyncOpenAI(...))`, `set_default_openai_client(...)`.

##### Plan navigation aid

`plan.md §1 / openai-agents, lines 15–27`; `plan.md §2 / Alg-1, lines 53–77`; `plan.md §5 / src/agent.py` + `src/llm_client.py`.

##### Code sites

- **Definition site**: `src/agent.py:37–127` (`Agent`); `src/llm_client.py:41–81` (`resolve_model`).
- **Call sites** — one row per consuming context:

| Call site (file:line) | Calling algorithm / context |
|---|---|
| `src/flows/content_transformation.py:91` | Alg-2 (Content Transformation — invokes a transformation agent) |
| `src/flows/seed_instruction.py:245` | Alg-3 (Seed Instruction — invokes taxonomy agents) |
| `src/flows/refinement.py:249,256` | Alg-4 (Refinement — invokes Suggester + Editor) |
| `src/taxonomies/reading_comprehension.py:232–250` | Alg-6/Alg-7 (constructs the 9 + 15 RC agents) |
| `src/taxonomies/text_modification.py:177–186` | Alg-9 (constructs the 18 Text-Mod agents) |
| `src/taxonomies/tool_use.py:164–173` | Alg-12 (constructs the 7 Tool-Use agents) |
| `src/skills/reading_comprehension.py:128–141` | Alg-8 (constructs RC Suggester/Editor pairs) |
| `src/skills/text_modification.py:102–115` | Alg-10 (constructs the Text-Mod pair) |
| `src/skills/tool_use.py:209–225,319–332,351–365,653–660,696–725` | Alg-11/Alg-12/Alg-13 (constructs the Tool-Use retrieval/synthesizer/hypothesizer/assistant/refinement agents) |

##### Match check

| Paper says | Caller | Call site | Code does | Check (with reason) |
|---|---|---|---|---|
| Every agent is an SDK `Agent(name, instructions, model, tools)` with `instructions` = system message (§2 line 76) | Caller: all | `src/agent.py:93–106,101–106` | `agents.Agent(name=role, instructions=instructions, model=resolved_model, tools=resolved_tools)` | the SDK constructor is called with exactly the paper-stated attributes (role → name, system message → instructions, LLM → model, tools → tools) across every call site → match |
| Every agent invocation is `Runner.run_sync(...).final_output` | Caller: all | `src/agent.py:125–126` | `result = agents.Runner.run_sync(self._sdk_agent, user_message); return result.final_output` | one synchronous call per invocation returning `.final_output` across every call site → match |
| Definition integrity — the substrate realizes the paper's agent semantics (LLM + optional tools + system message) | Definition | `src/agent.py:37–127` | the `Agent` class validates non-empty instructions, resolves the model, builds the SDK agent, and exposes `run(user_message)->str` | the public contract is substrate-encapsulated; downstream code depends only on `Agent(role, instructions, ...).run(...)` → match |
| Suspect silent framework defaults — model id default | Definition | `src/llm_client.py:38,76` | `DEFAULT_MODEL = "gpt-4"` | cites §1 line 27 (GPT-4 named); injectable → match |
| Suspect silent framework defaults — temperature | Definition | `src/agent.py:77,91–99` | `temperature: Optional[float] = None`; when `None` no `ModelSettings` is passed | the paper is silent on temperature; the code omits it rather than inventing a value → match |
| Suspect silent framework defaults — tools default (empty = no-tool agent) | Definition | `src/agent.py:88` | `resolved_tools = tools if tools is not None else []` | the no-tool agent is the majority case (RC/Text-Mod); matches "can optionally have the ability to use tools" → match |

**Status**: OK

---

#### Paper anchor — Shared utility — `ApiSpec` / `ApiParameter` schema

##### Paper evidence

§2.3 lines 203–298 show the JSON structure of each Tool-Use API: `{"name": ..., "description": ..., "parameters": {"type": "object", "properties": {<param_name>: {"type": ..., "description": ...}}}, "required": [...]}`. The schema is consumed by the Tool-Use Content Transformation Flow (Alg-11 — synthesizes/parses API lists) and the Tool-Use Seed Instruction Flow (Alg-12 — renders the API list into the system message and the taxonomy agents' input).

##### Plan navigation aid

`plan.md §1 / pydantic, lines 37–43`; `plan.md §2 / Alg-11, lines 334–364` (`api_spec_schema`).

##### Code sites

- **Definition site**: `src/llm_client.py:193–241` (`ApiParameter`, `ApiSpec`).
- **Call sites**:

| Call site (file:line) | Calling algorithm / context |
|---|---|
| `src/skills/tool_use.py:335,398` | Alg-11 (synthesize-from-code + parse-API-description seed paths) |
| `src/skills/tool_use.py:151,243,373,425,433` | Alg-11 (parse hypothesizer/retrieval output; dedupe by `.name`) |
| `src/skills/tool_use.py:473,492` | Alg-12 (Seed Instruction Flow consumes `list[ApiSpec]`) |
| `src/skills/tool_use.py:101` | Alg-12 (`_render_api_list` renders `spec.model_dump()`) |

##### Match check

| Paper says | Caller | Call site | Code does | Check (with reason) |
|---|---|---|---|---|
| Each API has `name`, `description`, `parameters`, `required` (§2.3 lines 203–298) | Definition | `src/llm_client.py:214–241` | `class ApiSpec(BaseModel): name: str; description: str; parameters: dict; required: list[str]` | the four fields match the paper's JSON structure (`parameters` is a `dict` holding `{"type","properties"}`; `required` is `list[str]`) → match |
| Each leaf parameter has `type` and `description` (§2.3 lines 207–211, 223–231) | Definition | `src/llm_client.py:193–211` | `class ApiParameter(BaseModel): name: str; type: str; description: str` | the `type` and `description` fields match the paper's property-block shape → match |
| LLM-emitted API descriptions are parsed/validated before downstream consumption | Caller: Alg-11 | `src/skills/tool_use.py:335,398,151` | `ApiSpec.model_validate_json(text)` / `ApiSpec.model_validate(item)` with clear `ValueError` on failure | matches → match |
| The API list is rendered to JSON for agent consumption and system-message injection | Caller: Alg-12 | `src/skills/tool_use.py:101,492–493` | `_render_api_list` does `json.dumps([spec.model_dump() for spec in api_list], indent=2)` and the result is substituted into `{api_list}` | matches → match |
| Definition integrity — the schema matches the paper's verbatim JSON | Definition | `src/llm_client.py:214–241` | the field names and types match §2.3 lines 203–298 | no field missing or extra → match |

**Status**: OK

---

#### Paper anchor — Shared utility — Injectable tool factories (`make_search_tool` / `make_code_interpreter_tool` / `make_calculator_tool`)

##### Paper evidence

§2 line 76 names three optional tools: "search APIs, code interpreter or a calculator." §1 line 23: "search apis, calculator, code interpreters." §1 line 27: "search and code interpreters." The paper names no concrete provider for any of these. The Tool-Use flow's strategy-1 retrieval agent requires a search capability (§2.3 line 193: "an API retrieval agent that iteratively searches for similar code").

##### Plan navigation aid

`plan.md §1 / Generic tool interfaces, lines 45–47`; `plan.md §2 / Alg-1` (tools); `plan.md §5 / src/llm_client.py`.

##### Code sites

- **Definition site**: `src/llm_client.py:84–190` (`make_search_tool`, `make_code_interpreter_tool`, `make_calculator_tool`).
- **Call sites**:

| Call site (file:line) | Calling algorithm / context |
|---|---|
| `src/skills/tool_use.py:209–225` | Alg-11 strategy 1 (`ApiRetrievalAgent` constructed with `tools=[search_api_tool]`) |
| (search/code/calc factories are injectable; no eager default is constructed at import — `src/skills/tool_use.py:806–811`) | Alg-11/Alg-12 wiring |

##### Match check

| Paper says | Caller | Call site | Code does | Check (with reason) |
|---|---|---|---|---|
| Three optional tools: search APIs, code interpreter, calculator (§2 line 76) | Definition | `src/llm_client.py:84,121,157` | three factories `make_search_tool` / `make_code_interpreter_tool` / `make_calculator_tool` | all three paper-named tools have a factory → match |
| Each tool is a `@function_tool`-decorated callable attachable via `Agent(tools=[fn])` | Definition | `src/llm_client.py:97–108,110–118` (and analogues) | each factory returns a `@function_tool`-decorated function (`search_api`, `code_interpreter`, `calculator`) | the returned objects are valid SDK tools → match |
| Paper names no concrete provider — tools are injectable | Definition | `src/llm_client.py:84,121,157` | each factory takes `impl: Callable \| None = None`; when `impl` is supplied the tool wraps it | injectable bodies → match |
| No-provider tool is a real behavior, not a stub | Definition | `src/llm_client.py:96–108` | when `impl is None` the tool raises a descriptive `RuntimeError` *at call time* (not at import or construction, not `pass`/`...`/`NotImplementedError`) | per the mission's "injectable tool that raises a descriptive `RuntimeError` at call time is a REAL behavior" rule, this is acceptable → match |
| Strategy-1 retrieval agent uses the search tool (§2.3 line 193) | Caller: Alg-11 | `src/skills/tool_use.py:199–208,224` | `ApiRetrievalAgent.__init__` raises `ValueError` if `search_api_tool is None`; the agent is constructed with `tools=[search_api_tool]` | the retrieval agent requires and wires the search tool → match |
| Search-tool absence falls back to strategy 2 (§2.3 line 193 boundary) | Caller: Alg-11 | `src/skills/tool_use.py:412–415` | `if strategy == "retrieval" and self._search_api_tool is None: strategy = "hypothesize"` | matches → match |

**Status**: OK

---

#### Paper anchor — Shared utility — Parser/renderer helpers (`parse_instructions` / `parse_suggestions` / `_render_*` / `_parse_api_list` / `_parse_user_turns`)

##### Paper evidence

The paper states agents "generates a list of questions" (§2.1 line 131), "creates several text modification tasks" (§2.2 line 159), "create several tasks of the following types" (§2.3 line 300), and the Suggester/Editor exchange suggestions/modifications (§2 line 74; §2.1 lines 149–151; §2.2 lines 185–187) — but never specifies the textual output format of any agent (all demonstrated by example only). The Tool-Use expansion agents emit JSON lists of API descriptions (§2.3 lines 217–298) with no specification of whether the JSON is bare or embedded in prose.

##### Plan navigation aid

`plan.md §5 / src/flows/seed_instruction.py` (paper-silent `parse_instructions`); `plan.md §5 / src/flows/refinement.py` (paper-silent `parse_suggestions`); `plan.md §5 / src/skills/tool_use.py` (paper-silent `_parse_api_list` / `_parse_user_turns`).

##### Code sites

- **Definition sites**:
  - `src/flows/seed_instruction.py:74–121` (`parse_instructions`)
  - `src/flows/refinement.py:80–119` (`parse_suggestions`), `refinement.py:122–172` (`_render_instruction`, `_render_instruction_with_suggestion`)
  - `src/skills/tool_use.py:104–156` (`_parse_api_list`), `tool_use.py:512–558` (`_parse_user_turns`), `tool_use.py:93–101` (`_render_api_list`)
- **Call sites**: Alg-3 (`seed_instruction.py:246`), Alg-4 (`refinement.py:252,257`), Alg-11 (`tool_use.py:243,373,425,433`), Alg-12 (`tool_use.py:498,492–493`).

##### Match check

| Paper says | Caller | Call site | Code does | Check (with reason) |
|---|---|---|---|---|
| Paper-silent slot — agent output format (questions/tasks) | Caller: Alg-3 | `src/flows/seed_instruction.py:246` | `parse_instructions` splits on list markers (`1.`, `1)`, `(1)`, `-`, `*`, `•`, labeled) then falls back to blank-line split | documented as paper-silent (module docstring lines 30–43); invents no paper content → match (paper-silent, documented) |
| Paper-silent slot — Suggester output format (suggestions) | Caller: Alg-4 | `src/flows/refinement.py:252` | `parse_suggestions` reuses the list-marker/blank-line strategy (handles "Suggestion 1:", "Modification N:") | documented as paper-silent (refinement.py lines 36–42) → match (paper-silent, documented) |
| Paper-silent slot — Suggester/Editor prompt rendering | Caller: Alg-4 | `src/flows/refinement.py:122–172` | `_render_instruction` / `_render_instruction_with_suggestion` format context+instruction (+suggestion) into a clear prompt | documented as paper-silent (refinement.py lines 43–49) → match (paper-silent, documented) |
| Paper-silent slot — Tool-Use API-list JSON parsing (bare or embedded) | Caller: Alg-11 | `src/skills/tool_use.py:104–156` | `_parse_api_list` strips markdown fences, tries `json.loads` on full text then on the first `[...]` block, validates each item via `ApiSpec.model_validate`, skips invalid elements | documented as paper-silent (tool_use.py lines 109–117) → match (paper-silent, documented) |
| Paper-silent slot — Tool-Use taxonomy agent task parsing | Caller: Alg-12 | `src/skills/tool_use.py:512–558` | `_parse_user_turns` reuses the list-marker/blank-line strategy (handles "Task N:") | documented as paper-silent (tool_use.py lines 513–525) → match (paper-silent, documented) |
| Real implementations, not stubs | Definition | `src/flows/seed_instruction.py:74–121`, `src/flows/refinement.py:80–172`, `src/skills/tool_use.py:104–156,512–558` | every helper has a concrete, operating implementation (regex-based splitting, JSON parsing, string formatting) — no `pass`/`...`/`NotImplementedError` | these are real parsers/renderers, not stubs → match |
| Paper-silent choice is documented not passed off as paper-stated | Definition | all five helpers' module docstrings | each helper's docstring explicitly states "Paper-silent" and cites the paper line that is silent on the format | matches the mission's paper-silent-slot rule → match (paper-silent, documented) |

**Status**: OK

---

### Blocker summary

Every Match-check row across all 18 walk-list items resolved to `match`. No `mismatch (gap #N)` or `missing-in-code (gap #N)` rows were produced.

| # | Category | Type | Plan position | Code site | Paper cite | Description |
|---|---|---|---|---|---|---|
| — | — | — | — | — | — | (no blockers) |

**Orphan findings** (no code-site row — recorded but do not block):

| Code site | Description |
|---|---|
| (none) | No orphan algorithms found. Every paper-stated algorithm (Alg-1..Alg-14) and every shared utility is implemented and reachable from the orchestrator entry point (`AgentInstructOrchestrator.run`) via the three case-study skill bundles (`build_rc_skill`, `build_textmod_skill`, `build_tooluse_skill`) registered in `build_default_registry`. |

**Blocker count**: 0

---

VERDICT: PASS — no blockers found; the implemented method is faithful to the paper
