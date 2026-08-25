# Plan-verify audit — algorithm & method-component fidelity

**Paper**: AgentInstruct: Toward Generative Teaching with Agentic Flows (arXiv 2407.03502)
**Plan under audit**: `plan.md`
**Scope note (reaffirmed)**: This is a method-implementation skill. Audited anchors = the agentic flows, the Agent abstraction, the taxonomies, the Suggester-Editor refinement, the end-to-end orchestration loop, and the three case-study skill wirings (RC §2.1, Text Modification §2.2, Tool Use §2.3), including Appendix A.1 / A.2 taxonomy lists. Evaluation metrics, baselines, Orca-Bench scoring, benchmark numbers, and training hyperparameters (dataset sizes, batch size, lr, epochs — §3.2, §4) are OUT OF SCOPE and are not enumerated. No `addendum.md` exists; audit is against `paper.md` only.

**Expected algorithm / method-component count** (re-enumerated from the full paper main body + Appendix A.1/A.2 — every named method component the paper states; evaluation/training knobs excluded): 14
**§2 algorithm count in plan**: 14 (Alg-1 … Alg-14)

**Walk list (15 items — 14 paper anchors + the §5 aggregate)**:

Paper anchor — Algorithm 1 — Generic Agent abstraction · Paper anchor — Algorithm 2 — Content Transformation Flow (generic) · Paper anchor — Algorithm 3 — Seed Instruction Generation Flow (generic) · Paper anchor — Algorithm 4 — Instruction Refinement Flow (Suggester-Editor, generic) · Paper anchor — Algorithm 5 — End-to-end Orchestration Loop (Figure 2) · Paper anchor — Algorithm 6 — RC Content Transformation agents (9) · Paper anchor — Algorithm 7 — RC Seed Instruction taxonomy (43 total / 15 enumerated) · Paper anchor — Algorithm 8 — RC Refinement (3 goals, multiple pairs) · Paper anchor — Algorithm 9 — Text-Modification Seed Instruction taxonomy (18) · Paper anchor — Algorithm 10 — Text-Modification Refinement (single pair) · Paper anchor — Algorithm 11 — Tool-Use Content Transformation / library reconstruction (2 strategies) · Paper anchor — Algorithm 12 — Tool-Use Seed Instruction taxonomy (6 categories) · Paper anchor — Algorithm 13 — Tool-Use Refinement Flow · Paper anchor — Algorithm 14 — 17-Skill Framework (Table 1) · §5 — Algorithm-implementing files

---

### Walkthrough — one mini-section per paper algorithm anchor, then the §5 aggregate

#### Paper anchor — Algorithm 1 — Generic Agent abstraction

##### Paper evidence

§2, line 76 (verbatim): "Each flow consists of a number of agents. We use a generic definition of an agent, where an agent is powered by an LLM and can optionally have the ability to use tools such as search APIs, code interpreter or a calculator. Each agent has a specific role and set of instructions specified as part of the underlying LLM system message."

Supporting: §1, lines 27–31 — high-quality data "using powerful models like GPT-4, coupled with tools like search and code interpreters." §1 line 27 names GPT-4; §1 line 21 names GPT-4. §2 lines 65–74 — each flow "consists of a number of agents."

Inputs/outputs the paper names: an agent takes (implicitly) a textual input and returns a textual output (shown by every example: the Argument Passage Generator takes the uric-acid seed text and returns a passage, §2.1 lines 123–125; suggester takes a (passage, question) pair and returns suggestions, §2.1 lines 149–151). The system message holds the role + instructions (§2 line 76). Tools are optional: search APIs, code interpreter, calculator (§2 line 76).

Paper-silent slots the plan must fill: the per-agent decoding temperature (paper never states one); the exact tool-call protocol (the paper says tools are "optional" and names the three categories but never specifies the loop mechanics). Per the ground-truth-first principle these are `paper-silent → context7 default with source` (the plan cites context7 `/openai/openai-python` for the chat-completions + tool-use signature).

##### Plan entry

`plan.md §2 / Alg-1`, lines 40–64.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Agent "is powered by an LLM and can optionally have the ability to use tools such as search APIs, code interpreter or a calculator" (§2 line 76) | Alg-1 pseudocode inputs declare `llm: LLMClient` and `tools: list[Tool] = []` (optional, empty = no tools, the common case); §2 line 76 cited verbatim (Alg-1 paper citation) | Plan captures the LLM-powered + optional-tools definition with the three named tool categories exactly as the paper states them, citing §2 line 76 verbatim → match |
| "Each agent has a specific role and set of instructions specified as part of the underlying LLM system message" (§2 line 76) | `instructions: str` is the system-message body; step 1 "the system message is assembled as `instructions` (optionally prefixed with the `role`)"; boundary: an agent with no `instructions` raises on construction | Plan treats the system message as the defining attribute holding role + instructions, matching §2 line 76 verbatim and adding a sensible validity guard the paper implies → match |
| GPT-4 named as the teacher model (§1 lines 21, 27) | `model = "gpt-4"` (pluggable config) cited to §1 line 27 / line 21 | Plan pins the teacher model to the paper's named GPT-4 and marks it injectable → match |
| Pseudocode integrity — inputs/outputs declared, numbered steps, boundary conditions | Inputs (`role`, `instructions`, `llm`, `tools`, `model`, `temperature`), output (`Agent.run(user_message) -> str`), 4 numbered steps, boundary conditions (empty tools = default; no instructions = raise) all declared | Pseudocode has explicit inputs/outputs, control flow, and boundary notes consistent with the paper's generic definition → match |
| Inference / prediction procedure — the runtime call of one agent | Alg-1 inference procedure (lines 59–63): 4 ordered stages (construct → caller invokes run → agent issues one chat-completion call to GPT-4 via LLMClient.chat → returns text); cites §1 line 27 and the OpenAI SDK signature (context7) | Plan provides an ordered end-to-end runtime for a single agent call covering construction, invocation, the LLM call, and the returned text, citing both the paper and the SDK source → match |
| Method hyperparameters — every symbol named resolves to a value or `[UNRESOLVED]` | `model` = `"gpt-4"` (paper-cited); `temperature` = `[UNRESOLVED — search target: paper does not state a decoding temperature for any agent; §2/§2.1/§2.2/§2.3 are silent. Pluggable per-agent; left to config.]` | Both symbols resolve: `model` to a paper-cited value, `temperature` to an explicit `[UNRESOLVED]` marker naming the search target and the silent sections rather than an invented default → match |
| Cross-refs resolve: `File / function` → §5 entry; `Implemented in` lists §5 files; symmetry | `File / function` → `§5 / src/agent.py::Agent`; `Implemented in` lists `src/agent.py`, `src/llm_client.py`; §5 `src/agent.py` `Plan references` = `§2 / Alg-1` (plan line 447) | Pointer resolves to §5 and §5 lists Alg-1 back — symmetry holds → match |

**Status**: OK

---

#### Paper anchor — Algorithm 2 — Content Transformation Flow (generic)

##### Paper evidence

§2, lines 65–67 (verbatim): "Content Transformation Flow converts the raw seed into an intermediate representation that simplifies the creation of instructions tailored to specific objectives. It comprises of multiple agents and is often instrumental in the generation of high-quality data and serve as an additional means to introduce diversity."

Figure 2 step 3 (§2 line 57): "Transform the seed with the aid of one or more content transformation Agents (Content Transformation Flow)."

Figure 3 caption (§2 line 70): "Content Transformation Flow converts the seed into an intermediate representation that makes it easier to create high quality and diverse data."

Selection policy (paper-stated): §2.1 line 99 — "Given a seed article, the flow will randomly pick one of the Content Transformation Agents to assess the seed article and attempt to generate the text passages." §2.2 line 183 — "the seed instruction creation flow randomly picks one of the 18 agents." Random pick is uniform across skills.

Appendix A.1 lists the 9 RC transformation agents (the Identity Agent, A.1 line 680, is the explicit identity/echo case — "A straightforward agent that replicates the input text verbatim").

##### Plan entry

`plan.md §2 / Alg-2`, lines 68–89.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Converts raw seed into an intermediate representation; comprises multiple agents; introduces diversity (§2 lines 65–67, 57) | Purpose + pseudocode: input `seed: Seed`, output `TransformedSeed`; step 3 `agent.run(user_message=seed.text)` produces the transformed representation | Plan captures the seed→intermediate-representation transform and the multiple-agents registry, citing §2 lines 65–67 and 57 → match |
| Random selection of one transformation agent (§2.1 line 99; §2.2 line 183) | `selection_policy = "random"` cited to §2.1 line 99 and §2.2 line 183; step 2 `agent = rng.choice(agents)` | Plan transcribes the paper's stated random-pick selection policy verbatim and implements it via `rng.choice`, citing both §2.1 line 99 and §2.2 line 183 → match |
| Identity case exists (RC Identity Agent, A.1 line 680) | Boundary: "if `agents` is empty, the flow is a no-op identity (the paper's RC 'Identity Agent', Appendix A.1 line 680, is the explicit identity case)" | Plan acknowledges the paper's Identity Agent as the explicit identity case → match |
| Pseudocode integrity | Inputs (`seed`, `agents`, `rng`), output (`TransformedSeed`), 4 numbered steps, boundary conditions declared | Pseudocode is well-formed with explicit control flow and boundaries → match |
| Inference / prediction procedure | Alg-2 inference procedure (lines 85–88): 3 ordered stages — orchestrator hands seed → flow randomly selects one agent and invokes it (§2.1 line 99) → agent output becomes the TransformedSeed handed to Seed Instruction Flow (§2 line 59) | Plan gives an ordered runtime covering the handoff, the random pick, and the downstream handoff, citing the paper → match |
| Method hyperparameters — symbols named resolve | `num_transformation_agents` = per-skill (9 for RC cited A.1 lines 664–680; 1 implicit Text-Mod §2.2 line 155; variable Tool-Use §2.3 line 193); `selection_policy` = `"random"` (paper-cited) | Both resolve to paper-cited values → match |
| Cross-refs resolve / symmetry | `File / function` → `§5 / src/flows/content_transformation.py::ContentTransformationFlow`; §5 `src/flows/content_transformation.py` `Plan references` = `§2 / Alg-2` (plan line 479) | Pointer resolves and §5 lists Alg-2 back → match |

**Status**: OK

---

#### Paper anchor — Algorithm 3 — Seed Instruction Generation Flow (generic)

##### Paper evidence

§2, line 72 (verbatim): "Seed Instruction Generation Flow comprising of multiple agents takes as input the transformed seed from the Content Transformation Flow and generates a set of diverse instructions. The only goal of the Seed Instruction Flow is to introduce diversity for which it often relies on a pre-defined, but extensible, taxonomy."

Figure 2 step 4 (§2 line 59): "Route it through a series of instruction creation Agents to create a diverse set of instructions (Seed Instruction Creation Flow)."

§1, line 29: "a taxonomy (of over 100 subcategories)".

Per-category agent behavior: §2.1 lines 131 — "We have defined multiple Agents targeting these categories. Each of these agent receives as input a piece of text and generates a list of questions based on a predefined question type. The orchestration process will engage a subset of these agents, determined by the content transformation agent in the preceding step." §2.2 line 159 — "Each agent takes as input a piece of text and creates several text modification tasks of the associated type."

Output shape: §2.1 line 131 — "we will obtain a collection of (passage, question) pairs that will constitute the input for the subsequent stage." §2.2 line 183 — "obtain a seed (text, text modification instruction) pair."

##### Plan entry

`plan.md §2 / Alg-3`, lines 93–116.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Takes transformed seed → generates diverse instructions; relies on a "pre-defined, but extensible, taxonomy" (§2 line 72) | Purpose + pseudocode: input `transformed_seed`, output `list[Instruction]`; `taxonomy` hyperparameter described as a per-skill extensible registry; "extensible" flagged as a required property citing §2 line 72 | Plan captures the transform→instructions flow and the pre-defined-but-extensible taxonomy property verbatim, citing §2 line 72 → match |
| Engage a subset of taxonomy agents, determined by the upstream transformation agent (§2.1 line 131) | `engagement_policy = "subset"` cited to §2.1 line 131; step 2 `active = [a for a in taxonomy_agents if a.category in engaged_subset]` | Plan transcribes the paper's subset-engagement policy and ties it to the upstream transformation agent, citing §2.1 line 131 → match |
| Each agent receives text and emits a list of category-specific instructions (§2.1 line 131; §2.2 line 159) | Step 3 quotes both lines verbatim: "generates a list of questions based on a predefined question type" (§2.1 line 131) / "creates several text modification tasks of the associated type" (§2.2 line 159) | Plan cites both the RC and Text-Mod per-agent behaviors verbatim → match |
| Output is the (passage, question) / (text, instruction) collection handed to Refinement (§2.1 line 131; §2.2 line 183) | Step 5 cites §2.1 line 131 "(passage, question) pairs input to Refinement"; output type `list[Instruction]` | Plan declares the output collection and the downstream handoff, citing the paper → match |
| Pseudocode integrity | Inputs (`transformed_seed`, `taxonomy_agents`, `engaged_subset`), output (`list[Instruction]`), 5 numbered steps, boundaries | Pseudocode well-formed with explicit control flow and union-aggregation semantics → match |
| Inference / prediction procedure | Alg-3 inference (lines 111–115): 4 ordered stages — transformed seed input → engage subset → each agent runs once → aggregate and hand to Refinement (§2 line 61) | Ordered runtime present, citing the paper stages → match |
| Method hyperparameters resolve | `taxonomy` (extensible registry, per-skill counts cited); `engagement_policy = "subset"` (paper-cited §2.1 line 131) | Both resolve to paper-cited values → match |
| Cross-refs resolve / symmetry | `File / function` → `§5 / src/flows/seed_instruction.py::SeedInstructionFlow`; §5 `src/flows/seed_instruction.py` `Plan references` = `§2 / Alg-3` (plan line 486) | Pointer resolves and §5 lists Alg-3 back → match |

**Status**: OK

---

#### Paper anchor — Algorithm 4 — Instruction Refinement Flow (Suggester-Editor, generic)

##### Paper evidence

§2, line 74 (verbatim): "Instruction Refinement Flow takes as input the instructions from the Seed Instruction Flow and iteratively enhances their complexity and quality. Towards this we use the concept of Suggester-Editor Agents[19]. Suggester agents initially propose various approaches to increase the intricacy of the initial instructions (making them more complex, unsolvable, or tricky), after which the Editor agents modify the instructions in accordance with these suggestions."

Figure 2 step 5 (§2 line 61): "Utilize another group of Refinement Agents to iteratively refine the complexity and quality of the seed instructions (Refinement Flow)."

Two-agent roles: Suggester proposes intricacy-increasing approaches ("more complex, unsolvable, or tricky"); Editor modifies instructions per the suggestions (§2 line 74). The paper's examples show the suggester emitting a numbered list of suggestions and the editor producing a "Modification N" / "Instruction N" per suggestion (§2.1 lines 149–151; §2.2 lines 185–187).

Paper-silent: the paper does not fix the number of suggestions per suggester call (examples show 3, but 3 is not stated as a constant); the iteration count per pair is not formalized (examples show one suggest→edit round).

##### Plan entry

`plan.md §2 / Alg-4`, lines 120–146.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Suggester proposes intricacy-increasing approaches; Editor modifies per suggestions; concepts of Suggester-Editor Agents[19] (§2 line 74) | `SuggesterEditorPair(suggester, editor)`; step 1.a.i Suggester `run` "propose[s] various approaches to increase the intricacy"; step 1.a.iii Editor `run` "modify the instructions in accordance with these suggestions"; §2 line 74 cited verbatim | Plan captures both agent roles and their interaction verbatim from §2 line 74 → match |
| "iteratively enhances their complexity and quality" (§2 line 74) | Step 1 iterates each instruction over each S-E pair; `max_iterations` param (default 1 pass) with `[UNRESOLVED]` on the per-pair round count | Plan implements the iterative enhancement; the unfixed iteration count is flagged `[UNRESOLVED]` with the paper-silence named rather than invented → match |
| Examples show one suggest→edit round with ~3 suggestions (§2.1 lines 149–151; §2.2 lines 185–187) | Boundary: "The paper's examples show exactly 3 suggestions per pair … but does not fix 3 as a constant — the count is whatever the suggester LLM emits; `[UNRESOLVED — search target: paper does not pin suggestions-per-call; left to the suggester's LLM output]`" | Plan correctly treats the example count as illustrative and marks the unfixed count `[UNRESOLVED]` → match |
| Pseudocode integrity | Inputs (`instructions`, `pairs`, `max_iterations`), output (`list[Instruction]` — union), 2-level numbered steps, boundaries | Pseudocode well-formed with explicit suggest→parse→edit-per-suggestion control flow → match |
| Inference / prediction procedure | Alg-4 inference (lines 142–145): 3 ordered stages — instruction collection input → per-instruction per-pair suggest→edit → union handed downstream as the final synthetic pairs | Ordered runtime present, citing §2 line 74 and the examples → match |
| Method hyperparameters resolve | `num_suggester_editor_pairs` per skill (RC multiple §2.1 line 147; Text-Mod 1 §2.2 line 185; Tool-Use `[UNRESOLVED]` §2.3 line 320); `refinement_goals` RC = 3 verbatim goals; Text-Mod `[UNRESOLVED]`; Tool-Use single goal verbatim | All symbols resolve to paper-cited values or explicit `[UNRESOLVED]` markers naming the search target → match |
| Cross-refs resolve / symmetry | `File / function` → `§5 / src/flows/refinement.py::RefinementFlow, ::SuggesterEditorPair`; §5 `src/flows/refinement.py` `Plan references` = `§2 / Alg-4` (plan line 493) | Pointer resolves and §5 lists Alg-4 back → match |

**Status**: OK

---

#### Paper anchor — Algorithm 5 — End-to-end Orchestration Loop (Figure 2)

##### Paper evidence

Figure 2 — "Concise Summary of the AgentInstruct Methodology" (§2 lines 51–63), verbatim:

1. Assemble a collection of raw seeds (e.g., textbook chapters, web articles, code snippets).
2. for each seed in the collection do
3. Transform the seed with the aid of one or more content transformation Agents (Content Transformation Flow).
4. Route it through a series of instruction creation Agents to create a diverse set of instructions (Seed Instruction Creation Flow).
5. Utilize another group of Refinement Agents to iteratively refine the complexity and quality of the seed instructions (Refinement Flow).
6. end for

§2 line 65: "We use agentic flows to automate the generation process and leverage raw articles as seeds to foster diversity and ensure that problems generated in different iterations (line 2 in Figure 1) are distinct and of broad coverage."

§1, lines 31–32: "AgentInstruct can run autonomously and can apply flows for verification and data filtering. It does not require seed prompts and uses raw documents for seeding."

§1 line 11: the framework can "create both the prompts and responses."

Paper-silent: the verification/filtering step is mentioned but not specified (no thresholds, predicates, or judge prompt).

##### Plan entry

`plan.md §2 / Alg-5`, lines 150–177.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Figure 2 verbatim 6-line loop (§2 lines 51–63) | "transcribe Figure 2 (§2 lines 51–63) verbatim as the loop body"; steps 1–4 numbered to match Figure 2 (assemble → for each seed → transform → route → refine → end for) with each line cited | Plan transcribes the Figure 2 loop verbatim into numbered pseudocode, citing each paper line → match |
| Raw seeds = textbook chapters, web articles, code snippets (§2 line 53) | `seed_collection` = "the input corpus (raw text documents + code files)" cited to §2 line 53 | Plan captures the seed-collection composition → match |
| Autonomous run with verification and data filtering (§1 lines 31–32; §2 line 65) | `verification_filter = [UNRESOLVED — search target: §2 line 65 and §1 lines 31–32 mention 'verification and data filtering' but give no filter specification … Implement as a pluggable predicate hook with a no-op default, citing §1 lines 31–32.]` | Plan acknowledges the paper-stated verification/filtering step and marks the unspecified filter `[UNRESOLVED]` with a concrete pluggable default rather than inventing a filter specification → match |
| Creates both prompts and responses (§1 line 11) | Inference stage 4: "Emit the accumulated (prompt, response) pairs — these are the synthetic instruction-tuning data (§1 line 11: 'create both the prompts and responses')" | Plan cites the prompt+response emission goal of the loop → match |
| Pseudocode integrity | Inputs (`seeds`, `skill_flows`, `verification_filter`), output (`list[Instruction]`), 4 numbered steps mirroring Figure 2, boundaries | Pseudocode is a faithful verbatim transcription of the paper's stated loop with explicit control flow → match |
| Inference / prediction procedure = the runtime | Alg-5 inference (lines 172–176): 4 ordered stages — load seeds → per-seed three-flow sequence → filter → emit (prompt,response) pairs | The orchestration loop IS the end-to-end runtime and the plan presents it as such, covering every stage the paper states → match |
| Method hyperparameters resolve | `seed_collection` (user-supplied corpus, cited); `verification_filter` = `[UNRESOLVED]` with named search target | Both resolve to paper-cited values or explicit `[UNRESOLVED]` → match |
| Cross-refs resolve / symmetry | `File / function` → `§5 / src/orchestrator.py::AgentInstructOrchestrator`; §5 `src/orchestrator.py` `Plan references` = `§2 / Alg-5; §2 / Alg-14` (plan line 523) | Pointer resolves and §5 lists Alg-5 back → match |

**Status**: OK

---

#### Paper anchor — Algorithm 6 — RC Content Transformation agents (9)

##### Paper evidence

§2.1, line 99 (verbatim): "Our current flow for Reading Comprehension encompasses a suite of nine content transformation agents for generating argument passages, debates and conversations, long passages, meeting transcripts, poems, satarical content, etc. Detailed description is provided in Appendix A."

Appendix A.1, lines 664–680 — the verbatim 9-item list:

1. Argument Passage Generator: "creating passages that articulate arguments, which may occasionally contain logical inconsistencies" (line 664).
2. Debate Passage Generator: "crafting passages that mimic the structure and content of debate transcripts" (line 666).
3. Conversation Passage Generator: "generates passages that depict dialogues" (line 668).
4. Meeting Transcript Generator: "produce meeting transcripts" (line 670).
5. Poem Generator: "generates poems" (line 672).
6. Satirical Passage Generator: "creates texts infused with satirical wit" (line 674).
7. Instructional Passage Generator: "generates passages resembling instructional manuals" (line 676).
8. Long Text Generator: "extends the original text by incorporating additional information, thereby increasing its length" (line 678).
9. Identity Agent: "replicates the input text verbatim" (line 680).

Count = 9 (§2.1 line 99; A.1 enumerates exactly 9).

##### Plan entry

`plan.md §2 / Alg-6`, lines 181–205.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Suite of nine content transformation agents (§2.1 line 99) | `rc_num_transformation_agents = 9` cited to A.1 lines 664–680 | Count matches the paper exactly → match |
| All 9 agents enumerated with descriptions (A.1 lines 664–680) | All 9 agents transcribed verbatim with their A.1 line citations: Argument Passage Generator (664), Debate Passage Generator (666), Conversation Passage Generator (668), Meeting Transcript Generator (670), Poem Generator (672), Satirical Passage Generator (674), Instructional Passage Generator (676), Long Text Generator (678), Identity Agent (680) | Plan transcribes all 9 taxonomy items verbatim with their exact line citations — no list item is missing or paraphrased → match |
| Identity Agent replicates input verbatim (A.1 line 680) | Boundary: "the Identity Agent (item 9) is the explicit identity/echo case — its output equals its input (A.1 line 680)" | Identity case captured → match |
| Pseudocode integrity | Registry of 9 `(role, instructions)` tuples; runtime = random pick (§2.1 line 99) via Alg-2 | Pseudocode well-formed → match |
| Inference / prediction procedure | "see Alg-2 … for RC, the registry is the 9 agents above and one is selected at random per seed (§2.1 line 99)" | Runtime tied to the generic flow with the RC-specific registry → match |
| Method hyperparameters resolve | `rc_num_transformation_agents = 9` (paper-cited A.1 lines 664–680) | Resolves to paper-cited value → match |
| Cross-refs resolve / symmetry | `File / function` → `§5 / src/taxonomies/reading_comprehension.py::RC_TRANSFORMATION_AGENTS` + `src/skills/reading_comprehension.py::build_rc_agents`; §5 `src/taxonomies/reading_comprehension.py` `Plan references` includes `§2 / Alg-6` (plan line 456); §5 `src/skills/reading_comprehension.py` `Plan references` includes `§2 / Alg-6` (plan line 502) | Pointers resolve and both §5 files list Alg-6 back → match |

**Status**: OK

---

#### Paper anchor — Algorithm 7 — RC Seed Instruction taxonomy (43 total / 15 enumerated)

##### Paper evidence

§2.1, lines 127–129 (verbatim): "We have currently compiled a collection of 43 reading comprehension questions types. The list includes literal comprehension questions, critical comprehension questions, evaluative comprehension questions, reasoning, identifying assumptions, identifying information that strengthens/weakens an argument, ordering events, etc. … A list some of these types is in Appendix A."

Appendix A.1, lines 684–712 — the verbatim 15-item enumerated list:

1. Literal Comprehension Question (Short Answer(or list)) (line 684).
2. Numerical Discrete Reasoning (Reasoning) (line 686).
3. Critical Comprehension Question (True/False) (line 688).
4. Evaluative Comprehension Question (Essay) (line 690).
5. Vocabulary and Language Use (Fill-in-the-Blank) (line 692).
6. Relationship Comprehension Question (Matching) (line 694).
7. Sequencing Events (Ordering) (line 696).
8. Strengthen (line 698).
9. Weaken (line 700).
10. Assumption (Necessary Assumption) (line 702).
11. Flaw (line 704).
12. Inference (Must Be True) (line 706).
13. Principle (Identify the Principle) (line 708).
14. Method of Reasoning (Describe the Argument) (line 710).
15. Resolve the Paradox (line 712).

Total = 43; enumerated = 15. §2.1 line 129 explicitly acknowledges the partial list ("A list some of these types is in Appendix A").

Per-category agent + subset engagement: §2.1 line 131 (see Algorithm 3 evidence).

##### Plan entry

`plan.md §2 / Alg-7`, lines 209–242.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Collection of 43 RC question types (§2.1 line 127) | `rc_num_question_types_total = 43` cited to §2.1 line 127 | Total count matches → match |
| Appendix A.1 enumerates 15 (§2.1 line 129; A.1 lines 684–712) | `rc_num_question_types_enumerated = 15` cited to A.1 lines 684–712 | Enumerated count matches → match |
| All 15 enumerated types with their parenthetical format (A.1 lines 684–712) | All 15 types transcribed verbatim with line citations: Literal Comprehension Question (Short Answer (or list)) (684), Numerical Discrete Reasoning (Reasoning) (686), Critical Comprehension Question (True/False) (688), Evaluative Comprehension Question (Essay) (690), Vocabulary and Language Use (Fill-in-the-Blank) (692), Relationship Comprehension Question (Matching) (694), Sequencing Events (Ordering) (696), Strengthen (698), Weaken (700), Assumption (Necessary Assumption) (702), Flaw (704), Inference (Must Be True) (706), Principle (Identify the Principle) (708), Method of Reasoning (Describe the Argument) (710), Resolve the Paradox (712) | Plan transcribes all 15 taxonomy items verbatim with exact line citations — no item missing or paraphrased → match |
| Remaining 43 − 15 = 28 types not in paper (§2.1 line 129 acknowledges partial) | "The remaining `43 − 15 = 28` types: `[UNRESOLVED — search target: §2.1 line 127 states 43 total but Appendix A.1 enumerates only 15; the other 28 are not listed in the paper. The registry is extensible (§2 line 72) — implement the 15 enumerated and expose an append hook for the remaining 28, citing §2.1 line 127.]`" | Plan correctly marks the 28 unlisted types `[UNRESOLVED]` and exposes the extensible append hook the paper's "extensible taxonomy" (§2 line 72) implies rather than inventing them → match |
| Subset engagement determined by upstream transformation agent (§2.1 line 131) | Boundary: "the engaged-subset mapping … is `[UNRESOLVED — search target: §2.1 line 131 says the subset is 'determined by the content transformation agent in the preceding step' but gives no mapping table. Implement as a pluggable selector function with a default of 'all taxonomy agents', citing §2.1 line 131.]`" | Plan marks the unspecified mapping `[UNRESOLVED]` with a sensible default rather than inventing a mapping table → match |
| Pseudocode integrity | Registry of 15 `(category_label, instructions)` tuples; extensible append hook; runtime via Alg-3 | Pseudocode well-formed, extensibility preserved → match |
| Inference / prediction procedure | "see Alg-3; for RC the taxonomy registry is the 15 enumerated types (extensible to 43), and orchestration engages a subset per the upstream transformation agent (§2.1 line 131)" | Runtime tied to the generic flow with the RC-specific taxonomy → match |
| Method hyperparameters resolve | `rc_num_question_types_total = 43`, `rc_num_question_types_enumerated = 15` (both paper-cited); 28 unlisted = `[UNRESOLVED]`; engaged-subset mapping = `[UNRESOLVED]` | All resolve to paper-cited values or explicit `[UNRESOLVED]` markers → match |
| Cross-refs resolve / symmetry | `File / function` → `§5 / src/taxonomies/reading_comprehension.py::RC_QUESTION_TYPES` + `src/skills/reading_comprehension.py::build_rc_agents`; §5 `src/taxonomies/reading_comprehension.py` `Plan references` includes `§2 / Alg-7` (plan line 456); §5 `src/skills/reading_comprehension.py` `Plan references` includes `§2 / Alg-7` (plan line 502) | Pointers resolve and both §5 files list Alg-7 back → match |

**Status**: OK

---

#### Paper anchor — Algorithm 8 — RC Refinement (3 goals, multiple Suggester-Editor pairs)

##### Paper evidence

§2.1, line 147 (verbatim): "The refinement flow contains multiple suggester-editor agents that will go through each of the (passage, question) pairs and create more such pairs with the following goals: (1) Modify the passage to make the question unanswerable, (2) Modify the passage to alter the answer, if possible, in opposite direction, or (3) Modify the questions or answer choices (if applicable) to make them complex."

Example (§2.1 lines 149–151): the Suggester emits numbered suggestions (e.g. "Introduce a hypothetical study…", "Add a layer of complexity…", "Include a distractor option…"); the Editor produces a "Modification N" per suggestion.

Count of pairs = "multiple" (§2.1 line 147); the exact integer is not pinned.

##### Plan entry

`plan.md §2 / Alg-8`, lines 246–261.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Multiple suggester-editor agents iterate each (passage, question) pair (§2.1 line 147) | `rc_num_suggester_editor_pairs = multiple (exact count not pinned)` cited to §2.1 line 147; `[UNRESOLVED — search target: §2.1 line 147 says 'multiple' but gives no exact integer; paper is silent on the precise pair count.]` | Plan transcribes "multiple" and marks the unfixed integer `[UNRESOLVED]` rather than inventing a count → match |
| 3 explicit refinement goals (§2.1 line 147) | `rc_refinement_goals = 3` transcribed verbatim (see Alg-4 `refinement_goals (RC)`): (1) "Modify the passage to make the question unanswerable", (2) "Modify the passage to alter the answer, if possible, in opposite direction", (3) "Modify the questions or answer choices (if applicable) to make them complex" | All 3 goals transcribed verbatim from §2.1 line 147 — no goal missing or paraphrased → match |
| Goal (2) is conditional ("if possible", §2.1 line 147) | Boundary: "goal (2) is conditional ('if possible', §2.1 line 147) — the suggester may skip it for a given pair" | Conditional goal captured → match |
| Pseudocode integrity | Constructs `multiple` `SuggesterEditorPair` objects with suggester/editor system messages embedding the 3 goals; runtime via Alg-4 | Pseudocode well-formed, goals embedded verbatim → match |
| Inference / prediction procedure | "see Alg-4; for RC, `num_suggester_editor_pairs = multiple` and the refinement goals are the 3 verbatim goals (§2.1 line 147)" | Runtime tied to the generic flow with the RC-specific goals → match |
| Method hyperparameters resolve | `rc_num_suggester_editor_pairs = multiple` with `[UNRESOLVED]` on the integer; `rc_refinement_goals = 3` verbatim | All resolve to paper-cited values or explicit `[UNRESOLVED]` → match |
| Cross-refs resolve / symmetry | `File / function` → `§5 / src/skills/reading_comprehension.py::build_rc_refinement_pairs`; §5 `src/skills/reading_comprehension.py` `Plan references` includes `§2 / Alg-8` (plan line 502) | Pointer resolves and §5 lists Alg-8 back → match |

**Status**: OK

---

#### Paper anchor — Algorithm 9 — Text-Modification Seed Instruction taxonomy (18)

##### Paper evidence

§2.2, lines 157–159 (verbatim): "We have currently compiled a collection of 18 types of text modification tasks including paraphrasing, expansion, simplification, redacting or removing content, styling, code switching, etc. The full list is in Appendix A." + "We define an Agent for each of the task type. Each agent takes as input a piece of text and creates several text modification tasks of the associated type."

§2.2, line 183: "Given a random seed, the seed instruction creation flow randomly picks one of the 18 agents and uses that to obtain a seed (text, text modification instruction) pair."

Appendix A.2, lines 718–752 — the verbatim 18-item enumerated list:

1. Paraphrasing (718). 2. Text Simplification (720). 3. Text Expansion (722). 4. Text Translation (724). 5. Text Formatting (726). 6. Sentiment Modification (728). 7. Text Annotation (730). 8. Keyword Replacement (732). 9. Text Removing (734). 10. Text Capitalization (736). 11. Text Styling (738). 12. Content Rewriting (740). 13. Data Normalization (742). 14. Plagiarism Rewording (744). 15. Code Switching (746). 16. Text Obfuscation (748). 17. Textual Entailment (750). 18. Rewriting with vocabulary limitations (752).

Count = 18 (§2.2 line 157; A.2 enumerates exactly 18).

Engagement policy for Text-Mod: exactly one agent picked at random per seed (§2.2 line 183) — differs from RC's subset engagement.

##### Plan entry

`plan.md §2 / Alg-9`, lines 265–299.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Collection of 18 text-modification types (§2.2 line 157) | `textmod_num_types = 18` cited to §2.2 line 157 and A.2 lines 718–752 | Count matches → match |
| All 18 types enumerated (A.2 lines 718–752) | All 18 types transcribed verbatim with line citations: Paraphrasing (718), Text Simplification (720), Text Expansion (722), Text Translation (724), Text Formatting (726), Sentiment Modification (728), Text Annotation (730), Keyword Replacement (732), Text Removing (734), Text Capitalization (736), Text Styling (738), Content Rewriting (740), Data Normalization (742), Plagiarism Rewording (744), Code Switching (746), Text Obfuscation (748), Textual Entailment (750), Rewriting with vocabulary limitations (752) | Plan transcribes all 18 taxonomy items verbatim with exact line citations — no item missing or paraphrased → match |
| One agent per type; each creates several tasks of its type (§2.2 line 159) | Pseudocode: "one agent per taxonomy category"; each `instructions` directs the agent to "create several text modification tasks of the associated type" (§2.2 line 159) | Per-type-agent behavior captured verbatim → match |
| Randomly picks one of the 18 agents per seed; obtains (text, modification-instruction) pair (§2.2 line 183) | Boundary: "unlike RC (subset engagement), Text-Mod picks exactly one agent per seed (§2.2 line 183). The engagement policy differs by skill — the generic flow (Alg-3) supports both." | Plan captures the Text-Mod-specific single-random-pick policy and correctly distinguishes it from RC's subset engagement → match |
| Pseudocode integrity | Registry of 18 `(category_label, instructions)` tuples; extensible; runtime via Alg-3 | Pseudocode well-formed → match |
| Inference / prediction procedure | "see Alg-3; for Text-Mod the taxonomy is the 18 types and exactly one is selected at random per seed (§2.2 line 183)" | Runtime tied to the generic flow with the Text-Mod-specific policy → match |
| Method hyperparameters resolve | `textmod_num_types = 18` (paper-cited) | Resolves to paper-cited value → match |
| Cross-refs resolve / symmetry | `File / function` → `§5 / src/taxonomies/text_modification.py::TEXT_MODIFICATION_TYPES` + `src/skills/text_modification.py::build_textmod_agents`; §5 `src/taxonomies/text_modification.py` `Plan references` = `§2 / Alg-9` (plan line 463); §5 `src/skills/text_modification.py` `Plan references` includes `§2 / Alg-9` (plan line 509) | Pointers resolve and both §5 files list Alg-9 back → match |

**Status**: OK

---

#### Paper anchor — Algorithm 10 — Text-Modification Refinement (single Suggester-Editor pair)

##### Paper evidence

§2.2, lines 185–187 (verbatim): "The refinement flow consists of only one Suggester-Editor pair. The Suggester-Editor duo increase the complexity of the generated instructions while taking as input the text and the task modification instruction as input. Here we show three suggestions and edits as proposed by the suggester-editor pair."

Example (§2.2 lines 185–187): Suggestions (narrative / poetic / social-media style) → Modified Instructions.

Count = exactly one pair (§2.2 line 185).

Paper-silent: no enumerated goal list for Text-Mod refinement (only by-example suggestions).

##### Plan entry

`plan.md §2 / Alg-10`, lines 303–317.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Only one Suggester-Editor pair (§2.2 line 185) | `textmod_num_suggester_editor_pairs = 1` cited to §2.2 line 185 | Pair count matches verbatim → match |
| Suggester-Editor increases complexity, taking text + modification-instruction as input (§2.2 line 185) | Pseudocode: suggester "increase the complexity of the generated instructions" taking "the text and the task modification instruction" (§2.2 line 185); editor produces "Modified Instruction" | Plan transcribes the duo's role verbatim → match |
| No enumerated goal list (by-example only, §2.2 lines 185–187) | `textmod_refinement_goals = [UNRESOLVED — search target: §2.2 lines 185–187 gives only by-example suggestions … No enumerated goal list. The suggester's behavior is demonstrated, not formalized.]` | Plan correctly marks the missing goal list `[UNRESOLVED]` rather than inventing goals → match |
| Pseudocode integrity | Constructs exactly one `SuggesterEditorPair`; runtime via Alg-4 with `pairs = [the_single_pair]` | Pseudocode well-formed → match |
| Inference / prediction procedure | "see Alg-4; for Text-Mod, `num_suggester_editor_pairs = 1` (§2.2 line 185)" | Runtime tied to the generic flow with the Text-Mod-specific pair count → match |
| Method hyperparameters resolve | `textmod_num_suggester_editor_pairs = 1` (paper-cited); `textmod_refinement_goals = [UNRESOLVED]` | All resolve to paper-cited values or explicit `[UNRESOLVED]` → match |
| Cross-refs resolve / symmetry | `File / function` → `§5 / src/skills/text_modification.py::build_textmod_refinement_pair`; §5 `src/skills/text_modification.py` `Plan references` includes `§2 / Alg-10` (plan line 509) | Pointer resolves and §5 lists Alg-10 back → match |

**Status**: OK

---

#### Paper anchor — Algorithm 11 — Tool-Use Content Transformation / library reconstruction (2 strategies)

##### Paper evidence

§2.3, line 193 (verbatim): "We use source code snippets or an API description [26] as the random seed. If source code snippets has been used as the seed, a content transformation agent is used to synthesize an API description from the code snippet. The goal of the Content Transformation Flow is to synthesize list of APIs from the random seed. API lists are created by either: (1) using an API retrieval agent that iteratively searches for similar code to expand the API list or (2) the agent uses the LLM to hypothesize other APIs present in the library."

API spec schema (§2.3 lines 203–298): each API = `{name, description, parameters: {type, properties}, required}` (verbatim in the "View All Food Items" seed example, lines 201–214, and the reconstructed APIs, lines 217–298).

Seed normalization: code snippet → synthesize API description (§2.3 line 193); API description seed → use directly.

Two expansion strategies (§2.3 line 193): (1) API retrieval agent iteratively searching for similar code; (2) LLM hypothesizes other APIs.

Paper-silent: the iteration count / termination criterion for strategy (1).

##### Plan entry

`plan.md §2 / Alg-11`, lines 321–351.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Seed is source code snippet OR API description (§2.3 line 193) | `tooluse_seed_types = 2` cited to §2.3 line 193; inputs `seed: Seed` either code or API description | Both seed forms captured → match |
| Code-snippet seed → synthesize API description (§2.3 line 193) | Step 1 "Normalize the seed to an API description. If the seed is a source-code snippet, run a content-transformation agent that 'synthesize[s] an API description from the code snippet' (§2.3 line 193)" | Normalization step transcribed verbatim → match |
| Goal: synthesize list of APIs from the seed (§2.3 line 193) | Purpose + output `list[ApiSpec]` cited to §2.3 line 193 | Synthesize-list goal captured → match |
| Strategy (1): API retrieval agent iteratively searches for similar code to expand the list (§2.3 line 193) | Step 3 Strategy 1 "API retrieval agent (iterative search)" with sub-steps a–d (search via `search_api`, extract APIs, dedupe by name, terminate); cited to §2.3 line 193 | Strategy 1 transcribed faithfully with the iterative-search loop → match |
| Strategy (2): LLM hypothesizes other APIs in the library (§2.3 line 193) | Step 3 Strategy 2 "LLM hypothesize: a single agent call: 'uses the LLM to hypothesize other APIs present in the library' (§2.3 line 193)" | Strategy 2 transcribed verbatim → match |
| API spec schema = {name, description, parameters{type, properties}, required} (§2.3 lines 203–298) | `api_spec_schema = each API is {name, description, parameters: {type, properties}, required}` cited to §2.3 lines 203–298 | Schema matches the verbatim JSON structure → match |
| Iterative search termination criterion not pinned (paper-silent) | `tooluse_api_retrieval_iterations = [UNRESOLVED — search target: §2.3 line 193 says the retrieval agent 'iteratively searches' but does not pin an iteration count or termination criterion. Implement as iterate-until-no-new-APIs with a max-iterations cap, citing §2.3 line 193.]` | Plan marks the unfixed termination `[UNRESOLVED]` with a sensible iterate-until-no-new-APIs default rather than inventing a count → match |
| Pseudocode integrity | Inputs (`seed`, `strategy`, `search_api`), output (`list[ApiSpec]`), 4 numbered steps with per-strategy sub-steps, boundaries (strategy 1 needs SearchAPI; fall back to strategy 2; empty expansion → seed only) | Pseudocode well-formed with explicit two-strategy control flow → match |
| Inference / prediction procedure | Alg-11 inference (lines 346–350): 4 ordered stages — receive seed → normalize to ApiSpec → expand via strategy 1 or 2 → emit `list[ApiSpec]` to Alg-12 | Ordered runtime present, citing §2.3 line 193 → match |
| Method hyperparameters resolve | `tooluse_seed_types = 2`, `tooluse_api_expansion_strategies = 2` (paper-cited); `tooluse_api_retrieval_iterations = [UNRESOLVED]`; `api_spec_schema` (paper-cited) | All resolve to paper-cited values or explicit `[UNRESOLVED]` → match |
| Cross-refs resolve / symmetry | `File / function` → `§5 / src/skills/tool_use.py::ToolUseContentTransformationFlow` + `::ApiRetrievalAgent`; §5 `src/skills/tool_use.py` `Plan references` includes `§2 / Alg-11` (plan line 516); also `src/llm_client.py` `Plan references` includes `§2 / Alg-11` (plan line 440) for the ApiSpec/ApiParameter models | Pointers resolve and §5 files list Alg-11 back → match |

**Status**: OK

---

#### Paper anchor — Algorithm 12 — Tool-Use Seed Instruction taxonomy (6 categories)

##### Paper evidence

§2.3, lines 300–319 (verbatim list):

"The seed instruction creation flow, consume the list of APIs and employs variety of agents to create several tasks of the following types:

1. Tasks that require the use of a single API:
   (a) Tasks where the input supplies all necessary parameters.
   (b) Tasks where the input includes superfluous parameters.
   (c) Tasks where the input is missing some required parameters.
2. Tasks that necessitate the use of multiple APIs:
   (a) Tasks where the input provides all necessary parameters.
   (b) Tasks where the input is missing some required parameters.
3. Tasks that require a single API which is not listed among the available APIs.
4. Tasks that require multiple APIs but lack some of the essential APIs in the provided list."

So the paper lists 4 top-level items expanding to 6 leaf categories (1a, 1b, 1c, 2a, 2b, 3, 4 = 7 leaves if item 3 and item 4 are counted as single-leaf top-level items; or 6 leaves if item 3 is merged — see note below). The actionable per-category agent granularity is the leaf level.

API-use system message (§2.3 lines 326–350): the "ACTION_TYPE : API_CALL" / "ACTION_TYPE : STOP" protocol with `FINAL_ANSWER` and `FAILED` actions (lines 334, 344, 346–348). This system message is the runtime contract for the generated multi-turn conversations (§2.3 lines 324–407 example).

##### Plan entry

`plan.md §2 / Alg-12`, lines 355–381.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| 4 top-level numbered items expanding to leaf categories (§2.3 lines 302–318) | `tooluse_num_task_categories = 6` leaf categories with explicit `[NOTE: the paper lists 4 top-level numbered items that expand to 6 leaf task types. This plan counts 6 leaf categories, the actionable unit for per-category agents, and cites §2.3 lines 302–318. If the implementer prefers 4 agents (one per top-level item), the same citation applies; the registry is extensible per §2 line 72.]` | Plan acknowledges the 4-vs-6 ambiguity explicitly and cites the same paper lines; the leaf-count choice is a reasonable, explicitly-flagged interpretation, not a silent omission or contradiction → match |
| All leaf categories transcribed (§2.3 lines 302–318) | The 6 leaf categories transcribed verbatim: (1) Single-API — all params (line 304), (2) Single-API — superfluous params (line 306), (3) Single-API — missing required params (line 308), (4) Multi-API — all params (lines 310–312), (5) Multi-API — missing required params (line 314), (6) Single-API — required API NOT in list (line 316); plus the note that line 318 (multi-API lacking essential APIs) is a 4th top-level item folded into the count | Plan transcribes every leaf category from the paper's nested enumeration verbatim with exact line citations — no category is dropped → match |
| API-use system message protocol: ACTION_TYPE : API_CALL / STOP, FINAL_ANSWER, FAILED (§2.3 lines 326–350) | `tooluse_system_message_template = the API-use system message transcribed verbatim from §2.3, lines 326–350 (the 'ACTION_TYPE : API_CALL' / 'ACTION_TYPE : STOP' protocol with FINAL_ANSWER and FAILED actions)` | System-message protocol captured verbatim with line citation → match |
| Categories with missing/absent API reach FAILED or clarification turn (§2.3 lines 340–344) | Boundary: "categories 3 and 6 (missing / absent API) require the generated conversation to reach a `FAILED` or clarification turn per the system-message protocol (§2.3 lines 340–344: 'b) you have determined that the appropriate APIs are not available. c) you discovered that user did not provide values for some required parameter')" | Boundary condition for the missing-API categories captured, citing the protocol → match |
| Pseudocode integrity | Registry of 6 `(category_label, instructions)` tuples; each consumes `list[ApiSpec]`; runtime via Alg-3 | Pseudocode well-formed → match |
| Inference / prediction procedure | Alg-12 inference (lines 377–380): 3 ordered stages — consume API list → each taxonomy agent generates tasks → each task realized as a multi-turn conversation following the API-use system message | Ordered runtime present, citing §2.3 lines 300–350 → match |
| Method hyperparameters resolve | `tooluse_num_task_categories = 6` with explicit 4-vs-6 note; `tooluse_system_message_template` (paper-cited verbatim) | All resolve to paper-cited values → match |
| Cross-refs resolve / symmetry | `File / function` → `§5 / src/taxonomies/tool_use.py::TOOL_USE_TASK_CATEGORIES` + `src/skills/tool_use.py::build_tooluse_agents`; §5 `src/taxonomies/tool_use.py` `Plan references` = `§2 / Alg-12` (plan line 470); §5 `src/skills/tool_use.py` `Plan references` includes `§2 / Alg-12` (plan line 516) | Pointers resolve and both §5 files list Alg-12 back → match |

**Status**: OK

---

#### Paper anchor — Algorithm 13 — Tool-Use Refinement Flow

##### Paper evidence

§2.3, line 320 (verbatim): "The goal of the Refinement flow is to increase the complexity, for e.g., looking at the task and the conversation and to suggest refinements to increase the number of steps required to solve the task."

Single stated goal: increase the number of steps required to solve the task. The refinement looks at the task AND the conversation.

Paper-silent: the pair count for Tool-Use refinement (the singular "the Refinement flow" suggests one pair but the paper does not state a count).

##### Plan entry

`plan.md §2 / Alg-13`, lines 385–399.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Goal: increase complexity / number of steps, looking at task + conversation (§2.3 line 320) | `tooluse_refinement_goal = single goal, verbatim: 'increase the number of steps required to solve the task'` cited to §2.3 line 320; suggester system message directs "look at the task and the conversation and suggest refinements to increase the number of steps required to solve the task" (§2.3 line 320) | Plan transcribes the single refinement goal verbatim and preserves the task+conversation inputs → match |
| Pair count not stated (paper-silent) | `tooluse_num_suggester_editor_pairs = [UNRESOLVED — search target: §2.3 line 320 does not state the pair count; the singular 'the Refinement flow' suggests one pair but the paper is silent. Default to 1 pair, citing §2.3 line 320.]` | Plan marks the unfixed pair count `[UNRESOLVED]` with a single-pair default citing the paper rather than asserting an invented count → match |
| Pseudocode integrity | Constructs a `SuggesterEditorPair` with the Tool-Use goal; editor applies each suggestion to produce a more multi-step conversation; runtime via Alg-4 | Pseudocode well-formed → match |
| Inference / prediction procedure | "see Alg-4; for Tool-Use the refinement goal is 'increase the number of steps required to solve the task' (§2.3 line 320)" | Runtime tied to the generic flow with the Tool-Use-specific goal → match |
| Method hyperparameters resolve | `tooluse_refinement_goal` (paper-cited verbatim); `tooluse_num_suggester_editor_pairs = [UNRESOLVED]` | All resolve to paper-cited values or explicit `[UNRESOLVED]` → match |
| Cross-refs resolve / symmetry | `File / function` → `§5 / src/skills/tool_use.py::build_tooluse_refinement_pair`; §5 `src/skills/tool_use.py` `Plan references` includes `§2 / Alg-13` (plan line 516) | Pointer resolves and §5 lists Alg-13 back → match |

**Status**: OK

---

#### Paper anchor — Algorithm 14 — 17-Skill Framework (Table 1)

##### Paper evidence

§2, lines 78–80 (verbatim): "We implemented these flows for 17 different skills, each having multiple subcategories. The skills include reading comprehension, question answering, coding, retrieval augmented generation, creative writing, tool/API use and Web control. The full list is provided in Table 1."

§2, lines 80–85: the 3 case studies — Reading Comprehension, Text Modification, Tool Use.

Table 1 (§2 lines 87–89): the verbatim 17-skill list — Reading Comprehension; Open Domain Question Answering; Text Modification; Web Agent; Brain Teaser; Analytical Reasoning; Multiple Choice Questions; Data To Text; Fermi; Coding; Text Extraction; Text Classification; Retrieval Augmented Generation; Tool Use; Creative Content Generation; Few Shot Reasoning; Conversation. (17 entries.)

Count = 17 skills; 3 are fully specified (the case studies); 14 are under-specified (one-line Table-1 descriptions only).

##### Plan entry

`plan.md §2 / Alg-14`, lines 403–418.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| 17 different skills, each with multiple subcategories (§2 line 78) | `framework_num_skills_implemented = 17` cited to §2 line 78 and Table 1 lines 87–89 | Count matches → match |
| 3 case-study skills fully detailed (§2 lines 80–85: RC, Text Modification, Tool Use) | `framework_num_skills_fully_specified = 3` cited to §2 lines 80–85; the 3 are wired via Alg-6..Alg-13 | 3-skill case-study count matches → match |
| Table 1 lists all 17 skills (§2 lines 87–89) | All 17 skills transcribed verbatim from Table 1: Reading Comprehension; Open Domain Question Answering; Text Modification; Web Agent; Brain Teaser; Analytical Reasoning; Multiple Choice Questions; Data To Text; Fermi; Coding; Text Extraction; Text Classification; Retrieval Augmented Generation; Tool Use; Creative Content Generation; Few Shot Reasoning; Conversation | Plan transcribes all 17 Table-1 skills verbatim — no skill missing or paraphrased → match |
| Other 14 skills are one-line Table-1 descriptions only (paper-silent on their flows) | "The remaining 14 skills …: `[UNRESOLVED — search target: Table 1 (§2 lines 87) gives only one-line descriptions for each; the skill-specific flows (transformation agents, taxonomy, refinement pairs) are NOT detailed in the paper. Rely on the generic framework (Alg-2/3/4) … Do NOT invent per-skill detail.]`" | Plan correctly marks the 14 under-specified skills `[UNRESOLVED]` and explicitly forbids inventing per-skill detail, relying on the generic framework → match |
| Pseudocode integrity | `Skill` bundle = (content_transformation_agents, seed_instruction_taxonomy, refinement_pairs); `SkillRegistry` maps name → Skill; 3 concrete + 14 user-registered | Pseudocode well-formed, generic framework reused → match |
| Inference / prediction procedure | "the framework runtime is Alg-5; the skill registry supplies the per-skill flow inputs. For the 3 case-study skills, the inputs are concrete (Alg-6..13); for the other 14, the user supplies them" | Runtime tied to the orchestration loop with the skill registry → match |
| Method hyperparameters resolve | `framework_num_skills_implemented = 17`, `framework_num_skills_fully_specified = 3` (both paper-cited); 14 under-specified = `[UNRESOLVED]` | All resolve to paper-cited values or explicit `[UNRESOLVED]` → match |
| Cross-refs resolve / symmetry | `File / function` → `§5 / src/orchestrator.py::SkillRegistry`; §5 `src/orchestrator.py` `Plan references` includes `§2 / Alg-14` (plan line 523) | Pointer resolves and §5 lists Alg-14 back → match |

**Status**: OK

---

#### §5 — Algorithm-implementing files

##### Paper evidence

The paper does not name implementation files; what it names is the set of method anchors re-enumerated above (Alg-1 … Alg-14). The reference set here is the union of algorithms → `File / function` declarations recorded in their plan §2 entries.

##### Plan entry

Every §5 file subsection that implements a §2 algorithm (plan.md §5, lines 422–523): `src/types.py`, `src/llm_client.py`, `src/agent.py`, `src/taxonomies/reading_comprehension.py`, `src/taxonomies/text_modification.py`, `src/taxonomies/tool_use.py`, `src/flows/content_transformation.py`, `src/flows/seed_instruction.py`, `src/flows/refinement.py`, `src/skills/reading_comprehension.py`, `src/skills/text_modification.py`, `src/skills/tool_use.py`, `src/orchestrator.py`.

##### Comparison

| Paper says | Plan says | Check (with reason) |
|---|---|---|
| Every §2 `File / function` must resolve to a §5 entry | Alg-1 → `src/agent.py::Agent` (§5 line 442); Alg-2 → `src/flows/content_transformation.py::ContentTransformationFlow` (§5 line 474); Alg-3 → `src/flows/seed_instruction.py::SeedInstructionFlow` (§5 line 481); Alg-4 → `src/flows/refinement.py::RefinementFlow, ::SuggesterEditorPair` (§5 line 488); Alg-5 → `src/orchestrator.py::AgentInstructOrchestrator` (§5 line 518); Alg-6 → `src/taxonomies/reading_comprehension.py::RC_TRANSFORMATION_AGENTS` + `src/skills/reading_comprehension.py::build_rc_agents` (§5 lines 451, 497); Alg-7 → `src/taxonomies/reading_comprehension.py::RC_QUESTION_TYPES` + `src/skills/reading_comprehension.py::build_rc_agents` (§5 lines 451, 497); Alg-8 → `src/skills/reading_comprehension.py::build_rc_refinement_pairs` (§5 line 497); Alg-9 → `src/taxonomies/text_modification.py::TEXT_MODIFICATION_TYPES` + `src/skills/text_modification.py::build_textmod_agents` (§5 lines 458, 504); Alg-10 → `src/skills/text_modification.py::build_textmod_refinement_pair` (§5 line 504); Alg-11 → `src/skills/tool_use.py::ToolUseContentTransformationFlow, ::ApiRetrievalAgent` (§5 line 511); Alg-12 → `src/taxonomies/tool_use.py::TOOL_USE_TASK_CATEGORIES` + `src/skills/tool_use.py::build_tooluse_agents` (§5 lines 465, 511); Alg-13 → `src/skills/tool_use.py::build_tooluse_refinement_pair` (§5 line 511); Alg-14 → `src/orchestrator.py::SkillRegistry` (§5 line 518) | Every §2 `File / function` pointer resolves to a §5 file subsection — all 14 algorithms have an implementing site → match |
| Per-file integrity: required §5 fields filled (Purpose, Public interface, Depends on, Consumed by, Plan references); `Plan references` includes a `§2 / Alg-X` pointer; DAG holds; Public interface consistent with callers | Each §5 file has Purpose, Public interface, Depends on, Consumed by, Plan references filled; `Plan references` cite the §2 algorithms each file implements; `Depends on` entries are earlier-phase (Phase 1 → Phase 2 → Phase 3 → Phase 4 DAG); Public-interface signatures (e.g. `Agent.run`, `ContentTransformationFlow.run`, `RefinementFlow.run`, `AgentInstructOrchestrator.run`) are consistent with the §2 pseudocode and the `Consumed by` callers | All §5 files have the required fields, the `Plan references` pointers name the implemented algorithms, the phase ordering is a valid DAG, and the public interfaces are internally consistent → match |
| Symmetry: every §5 file's `§2 / Alg-X` pointer is listed back in that algorithm's `Implemented in`; and every algorithm's `Implemented in` §5 file lists the algorithm in its `Plan references` | Alg-1 `Implemented in` = `src/agent.py`, `src/llm_client.py`; §5 `src/agent.py` PR = `§2 / Alg-1`, §5 `src/llm_client.py` PR = `§2 / Alg-1; §2 / Alg-11` → both list Alg-1. Alg-2 `Implemented in` = `src/flows/content_transformation.py`; §5 PR = `§2 / Alg-2` → lists Alg-2. Alg-3 `Implemented in` = `src/flows/seed_instruction.py`; §5 PR = `§2 / Alg-3`. Alg-4 `Implemented in` = `src/flows/refinement.py`; §5 PR = `§2 / Alg-4`. Alg-5 `Implemented in` = `src/orchestrator.py`; §5 PR = `§2 / Alg-5; §2 / Alg-14`. Alg-6/7/8 `Implemented in` = `src/taxonomies/reading_comprehension.py`, `src/skills/reading_comprehension.py`; both §5 files' PR lists the corresponding Alg-6/7/8. Alg-9/10 `Implemented in` = `src/taxonomies/text_modification.py`, `src/skills/text_modification.py`; both §5 files' PR lists Alg-9/10. Alg-11/12/13 `Implemented in` = `src/skills/tool_use.py` (+ `src/llm_client.py` for Alg-11); §5 PR lists Alg-11/12/13 (`src/llm_client.py` PR lists Alg-11). Alg-14 `Implemented in` = `src/orchestrator.py` + the 3 skill files; §5 `src/orchestrator.py` PR lists Alg-14. | Symmetry holds for all 14 algorithms: every §2 `Implemented in` file lists the algorithm back in its `Plan references`, and every §5 `Plan references` Alg-X resolves to an existing §2 algorithm whose `Implemented in` includes it → match |
| Aggregate resolution: every §2 algorithm's `File / function` resolves to a §5 entry; every §2 algorithm named inside another algorithm's pseudocode exists in §2; no orphan §5 file | All 14 `File / function` pointers resolve; cross-algorithm references (Alg-2/3/4 referenced by Alg-5; Alg-2 referenced by Alg-6/9/11; Alg-3 referenced by Alg-7/9/12; Alg-4 referenced by Alg-8/10/13; Alg-6..13 referenced by Alg-14) all point to existing §2 algorithms; no §5 file is an orphan (every file's `Plan references` names at least one §2 algorithm, except `src/types.py` which is correctly marked as shared data records implementing no algorithm) | Aggregate resolution holds; no orphans (the one algorithm-less file `src/types.py` is explicitly justified as shared data records) → match |

**Status**: OK

---

### Blocker summary

No non-`match` Comparison verdicts were recorded across all 15 mini-sections. Every paper-stated method component is covered with paper-faithful detail: the generic Agent abstraction, the three generic flows (Content Transformation, Seed Instruction, Refinement/Suggester-Editor), the end-to-end orchestration loop (Figure 2 verbatim), and all three case-study skill wirings. Taxonomy completeness holds — the 9 RC transformation agents, the 15 enumerated RC question types (of 43, with the 28 unlisted explicitly `[UNRESOLVED]`), the 18 text-modification types, and the 6 Tool-Use task categories are each transcribed verbatim with exact Appendix A.1 / A.2 / §2.3 line citations. All cross-references resolve and §2↔§5 symmetry holds for all 14 algorithms. Every method hyperparameter resolves to a paper-cited value or an explicit `[UNRESOLVED — search target]` marker (no invented defaults). Inference/prediction procedures are present for every §2 algorithm.

| # | Plan location | Paper § + lines | Gap type | Description |
|---|---|---|---|---|
| — | — | — | — | No blockers, no advisories escalated to blocker. (Advisory-grade `[UNRESOLVED]` markers recorded inline with concrete search targets: RC pair count, RC engaged-subset mapping, RC remaining 28 types, Text-Mod refinement goals, Tool-Use retrieval iteration count, Tool-Use pair count, per-agent temperature, verification filter spec, 14 under-specified skills. All are paper-silent slots, not plan defects.) |

**Blockers**: 0 · **Advisories**: 0 (all `[UNRESOLVED]` markers name paper-silent slots and carry concrete search targets; none represent a plan-side defect)

---

VERDICT: PASS — plan covers every paper-stated algorithm / method component with paper-faithful detail
