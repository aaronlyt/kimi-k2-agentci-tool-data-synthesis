# AgentInstruct: Toward Generative Teaching with Agentic Flows

- **Title + first author + year**: "AgentInstruct: Toward Generative Teaching with Agentic Flows"; Arindam Mitra et al. (Microsoft Research), 2024 (arXiv 2407.03502).

## TL;DR

- **One-line intuition**: Replace hand-curated prompt sets with an agentic pipeline that synthesizes both prompts and responses from raw documents across three flows (§2, §1).
- **Conclusion**: A 3-flow multi-agent framework turns raw text/code into a 25.8M-pair SFT set; finetuning Mistral-7B (→ Orca-3) yields large gains over Mistral-7B-Instruct on MMLU (+19%), GSM8K (+54%), BBH (+38%), AGIEval (+40%), AlpacaEval (+45%) (§1, §4.2).

## Problem & motivation

- **Problem**: Creating large-scale, diverse, high-quality synthetic post-training data is hard — naive imitation of teacher models risks model collapse and teaches style rather than capability, and prior recipes need a hand-curated seed prompt set plus heavy human filtering (§1).
- **Why it matters**: Effective synthetic data at scale is the bottleneck for post-training/SLMs; without diversity and complexity control, synthetic data degrades rather than improves models (§1).
- **Motivation**: Agentic (especially multi-agent) workflows with reflection, tools, and iteration can surpass the underlying LLM, simulate scenarios to generate both prompts and responses, and automate curation — so the paper generates data from abundant raw documents instead of curated prompts, which "promotes learning more general capabilities as opposed to benchmark-specific ones" (§1).

## Positioning

- **Prior work & delta** (`[no dedicated related-work section — positioning drawn from §1]`):
  - Prompt-set SFT (GPT-4 responses to fixed/expanded prompts, e.g. Self-Instruct, WizardLM) — limited diversity, depends on an existing prompt set; AgentInstruct generates both prompts and responses from raw docs, no seed prompts needed (§1).
  - Explanation/step-by-step elicitation (Orca-1, Orca-2) and Orca-Math's Suggester-Editor — extended to a general 3-flow agentic pipeline with tools, reflection, taxonomy routing (§1, §2).
  - Synthetic-data-for-pretraining critiques (model collapse, Cosmopedia) — addressed by agentic verification/filtering flows and diversity-from-raw-seeds (§1, §2).
  - Multi-agent frameworks (AutoGen, CAMEL) as data-generation substrate — AgentInstruct operationalizes them into an extensible per-skill flow library (§1, §2).

- **Feature comparison**: `[no feature-comparison table]` (Tables 1 and 2–8 are skill taxonomy and benchmark numbers, not method-property comparisons).

## Contributions

`[no enumerated contributions — inferred from abstract]` — the paper frames the contribution as a framework plus a demonstration (§1, §2):

1. **AgentInstruct**, an extensible agentic framework for Generative Teaching that creates both prompts and responses using only raw documents/code as seeds (§Abstract, §1, §2).
2. A **25.8M-pair post-training dataset** covering 17 capabilities (reading comprehension, text modification, tool/API use, coding, RAG, creative writing, etc.) (§1, §3.1, Table 1).
3. **Orca-3** (Mistral-7B finetuned on the dataset), demonstrating substantial gains over Mistral-7B-Instruct and over Orca-2.5 (§1, §4.2).

## Method

- **Core method**: Per-seed, three agentic flows run in sequence — (1) **Content Transformation Flow** turns a raw seed into a structured intermediate representation; (2) **Seed Instruction Generation Flow** uses taxonomy-routed agents to create diverse (passage, question) pairs or tasks; (3) **Instruction Refinement Flow** applies **Suggester-Editor** agents to raise complexity (make unanswerable, flip the answer, add distractors, add steps). Each agent is an LLM (GPT-4) with a role system message and optional tools (search, code interpreter, calculator) (§2, §2.1–§2.3). Verbatim headline move: AgentInstruct "can create both the prompts and responses, using only raw data sources like text documents and code files as seeds" (Abstract).
- **Design intuition**: Diversity comes from the broad raw-seed corpus and complexity from iterative agentic refinement — per the paper, "by picking a random seed we will be able to cover the entire region of data points" (§2, Figure 3 caption).
- **Terminology**:
  - **Generative Teaching** — using a powerful model (often via agentic flows) to create data that teaches a target skill/behavior to another model (§1).
  - **Seed** — a raw text document or source-code/API-description snippet used as input to the flows (§2).
  - **Flow** — an ordered group of cooperating agents (Content Transformation / Seed Instruction Generation / Refinement) (§2).
  - **Agent** — an LLM with a role/system message, optionally with tools (search, code interpreter, calculator) (§2).
  - **Taxonomy** — a pre-defined, extensible list of task subcategories (100+ across skills) that the Seed Instruction Flow draws on for diversity (§1, §2).
- **Named components**:
  - **Content Transformation Flow** — converts raw seed into a structured intermediate representation suited to the target skill; multiple specialized transformation agents (e.g., Argument Passage Generator, Debate Passage Generator, Poem Generator, API Library Reconstruction agent) (§2, §2.1, §2.3, Appendix A).
  - **Seed Instruction Generation Flow** — taxonomy-routed agents that turn the transformed seed into a set of diverse (passage, question) pairs or task instances; one agent per task type (§2, §2.1, §2.2, §2.3).
  - **Instruction Refinement Flow** — Suggester-Editor agent pairs that iteratively raise complexity/quality of seed instructions (§2, §2.1).
  - **Suggester-Editor Agents** — Suggester proposes ways to make an instruction harder/trickier/unanswerable; Editor rewrites the instruction accordingly (§2; from Orca-Math [19]).
  - **API Retrieval Agent** — in tool-use flow, iteratively searches for similar code to expand the hypothesized API list (§2.3).
  - **Orca-Bench** — held-out test set, 100 samples × 17 skills (ODQA split into ODQA + Complex ODQA), scored relative to GPT-4 on 0–10 (§4.1).
  - **Orca-2.5-dataset / Orca-2.5** — the 3.8M-pair Orca-1/2/Math + public subset used as a comparison baseline alongside the 22M AgentInstruct pairs (§3.1).
  - **Orca-Sum** — new summarization benchmark constructed from 45 HF datasets (458 points) to evaluate hallucination + quality (§4.6).

![Figure 3 — Thematic overview: Content Transformation Flow converts the seed into an intermediate representation; Seed Instruction Generation Flow creates task instances following a taxonomy; Refinement Flow explores the neighborhood of each seed point.](images/1df76ffe4ca7d2077396a97149a881b9e5d1bbad25321eb7c58e9566dfd2ccaf.jpg)

*Why this figure*: it is the only diagram of the three-flow agentic pipeline that is the paper's core mechanism — shows seed → transformed seed → seed instructions → refined instructions, with each flow's role labeled. Anchor §2 / Figure 3 caption.

### Workflow

1. **Seed assembly** — Input: raw documents/code (textbook chapters, web articles, code snippets, API descriptions). Action: assemble a collection of raw seeds; per §3.1 the actual corpus is KnowledgePile [7], AutoMathText [38], a subset of OpenStax, and Apache-2.0 source code from CodeParrot/github-code-clean [4]. Output: a seed store to draw from (§2 algorithm, §3.1).
2. **Content Transformation Flow** — Input: a single raw seed. Action: a randomly chosen **Content Transformation Agent** assesses the seed and produces a structured intermediate representation (e.g., argument passage, debate transcript, reconstructed API library — 9 agents for reading comprehension, library-reconstruction for tool use). Settings: agent is an LLM (GPT-4) with role system message; for tool use, either an **API Retrieval Agent** iteratively searches similar code, or the LLM hypothesizes APIs in-library. Output: transformed seed (passages or API list) suited to the target skill (§2, §2.1, §2.3).
3. **Seed Instruction Generation Flow** — Input: transformed seed. Action: taxonomy-routed agents (one per task type — 43 reading-comprehension question types, 18 text-modification types, 6 tool-use task archetypes) each produce a list of (passage, question) pairs or task instructions; orchestration engages a subset chosen by the preceding content-transformation agent. Output: a set of seed instructions (§2, §2.1, §2.2, §2.3).
4. **Instruction Refinement Flow** — Input: seed instructions. Action: **Suggester-Editor** agent pairs iteratively raise complexity — e.g., (a) modify the passage to make the question unanswerable, (b) flip the answer's direction, (c) add hard distractors, or for tool use suggest refinements that increase the number of solution steps. Output: refined, harder instructions/responses (§2, §2.1, §2.3).
5. **Response generation + verification/filtering** — Input: refined instructions. Action: agentic flows (LLM + tools) generate the responses and run verification/filtering flows autonomously, removing the need for seed prompts and enabling scale (§1 bullets, §2). Output: prompt-response pairs ready for SFT (≈22M AgentInstruct pairs) (§3.1).

- **Key settings**: Base model finetuned = Mistral-7b-v0.1 (§3.2). Dataset = 25.8M pairs total = ~22M AgentInstruct-generated + ~3.8M Orca-2.5-dataset (Orca-1/2/Math + public samples) (§3.1). Seed sources = KnowledgePile, AutoMathText, OpenStax subset, Apache-2.0 github-code-clean subset; no benchmark/task-specific seed data (§3.1). Teacher LLM used in flows = GPT-4 with tools (search APIs, code interpreter, calculator) (§1, §2). Tokenization = Mistral tokenizer, max sequence length 8192 with packing, label masking on prompt, weight decay 0.1 (§3.2). Hardware/schedule = 19 NVIDIA A100 nodes (152 A100 GPUs), batch size 10, AdamW, lr 8e-6, cosine schedule, 500-step linear warm-up, 3 epochs, ~200 hours (§3.2). Eval suite = Orca-Bench + AGIEval, MMLU, ARC, BBH, GPQA, DROP, GSM8K, FoFo, IFEval, MT-Bench, AlpacaEval, InFoBench, EQBench, plus MIRAGE (RAG), ACI-Bench/InstruSum/Orca-Sum (summarization); zero-shot unless noted (§4). `[not stated]` — exact number of agents per skill and per-pair generation cost.

## Other

- **Headline result**: Orca-3 (Mistral-7B + AgentInstruct data) vs Mistral-7B-Instruct (same base): +40% AGIEval, +19% MMLU, +54% GSM8K, +38% BBH, +45% AlpacaEval, and −31.34% hallucination micro-rate across summarization benchmarks (§1, §4.2, §4.6 / Table 7).
- **Limit / failure modes** (§5, verbatim categories): (i) **Extensibility** — building per-skill agentic flows still needs human effort; future work should auto-construct flows from a user specification. (ii) **Accuracy** — synthetic data may not capture real-world nuance; more quality-assessment work needed. (iii) **Cost** — multi-agent + LLM + tools generation is resource-intensive. (iv) **Bias** — seed biases can be reflected and amplified. (v) **Validation** — synthetic data is hard to validate against desired scenarios. (vi) **Dependency on seed data** — output quality is bounded by seed quality. Orca-3 also inherits Mistral-family limits: data biases, black-box opacity, content harms, hallucination (esp. concern for SLMs in ungrounded generation), misuse risk, and performance correlation with tuning-data distribution (underrepresented areas suffer) (§5). Note one observed regression: GPQA −4% vs Mistral-Instruct (§4.2, Table 3).
