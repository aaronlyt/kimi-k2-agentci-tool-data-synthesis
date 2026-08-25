# ToolLLM: Facilitating Large Language Models to Master 16000+ Real-World APIs

- **Title + first author + year**: "ToolLLM: Facilitating Large Language Models to Master 16000+ Real-World APIs", Yujia Qin et al., 2023 (arXiv:2307.16789).

## TL;DR

- **One-line intuition**: Build a large real-world API repository, auto-annotate multi-step tool-use trajectories with a backtracking search, then instruction-tune an open LLM on the result — a self-instruct loop for tool use (§Abstract, §1).
- **Conclusion**: ToolLLaMA (LLaMA-2 7B fine-tuned on ToolBench) matches ChatGPT, beats Text-Davinci-003/Claude-2, and generalizes to unseen APIs and to the OOD APIBench; the framework spans data construction, training, and automatic evaluation (§Abstract, §3.2).

## Problem & motivation

- **Problem**: Open-source LLMs (e.g. LLaMA) instruction-tuned only on language tasks cannot use real-world REST APIs, while SOTA tool-use capability is locked inside closed-source models like ChatGPT/GPT-4 (§1, §Abstract).
- **Why it matters**: Without open tool-use ability, the community cannot democratize agentic AI or extend LLMs as intermediaries to the application ecosystem (§1).
- **Motivation**: Prior tool datasets are limited in API scope, confined to single-tool scenarios, and rely on CoT/ReACT reasoning that propagates errors and explores only one path; the paper builds a large multi-tool dataset plus a backtracking search to close this gap (§1).

## Positioning

- **Prior work & delta** (from §1 and §4):
  - APIBench (Patil et al., 2023), ToolAlpaca (Tang et al., 2023) — use non-real or low-diversity APIs, never execute real calls → ToolLLM uses 16,464 real RESTful APIs with real call/response.
  - API-Bank (Li et al., 2023a), ToolBench (Xu et al., 2023b) — small API scope, single-tool, assume user pre-specifies APIs → ToolLLM supports multi-tool scenarios plus a learned API retriever.
  - CoT (Wei et al., 2023) / ReACT (Yao et al., 2022) prompting — no decision retraction, one-directional search, error propagation → DFSDT allows path assessment and retraction.
  - Reflexion (Shinn et al., 2023), Tree-of-Thoughts (Yao et al., 2023) — Reflexion only reflects on failure; ToT targets brute-forceable puzzles → DFSDT targets infinite decision-space multi-step API planning.
- **Feature comparison** (verbatim reproduction of Table 1, §1):

  | Resource | ToolBench (this work) | APIBench (Patil'23) | API-Bank (Li'23) | ToolAlpaca (Tang'23) | ToolBench (Xu'23) |
  |---|---|---|---|---|---|
  | Real-world API? | √ | ✗ | √ | ✗ | √ |
  | Real API Call & Response? | √ | ✗ | √ | ✗ | √ |
  | Multi-tool Scenario? | √ | ✗ | ✗ | ✗ | ✗ |
  | API Retrieval? | √ | √ | ✗ | ✗ | √ |
  | Multi-step Reasoning? | √ | ✗ | √ | √ | √ |
  | Number of tools | 3451 | 3 | 53 | 400 | 8 |
  | Number of APIs | 16464 | 1645 | 53 | 400 | 232 |
  | Number of Instances | 126486 | 17002 | 274 | 3938 | 2746 |
  | Number of Real API Calls | 469585 | 0 | 568 | 0 | 3926 |
  | Avg. Reasoning Traces | 4.0 | 1.0 | 2.1 | 1.0 | 5.9 |

## Contributions

(no explicitly enumerated list; the abstract and §1 list these — close paraphrase)

1. **ToolBench**: an automatically constructed instruction-tuning dataset for tool use covering 16,464 real-world REST APIs from RapidAPI, single- and multi-tool scenarios, with 126,486 instruction–solution-path pairs (§Abstract, §2).
2. **DFSDT** (Depth-First Search-based Decision Tree): a novel reasoning algorithm letting LLMs assess multiple reasoning paths, retract bad steps, and expand the search space (§1, §2.3).
3. **ToolEval**: an automatic ChatGPT-based evaluator with pass rate and win rate, shown to agree with humans at 87.1% / 80.3% (§1, §3.1, appendix A.5).
4. **ToolLLaMA + neural API retriever**: a LLaMA-2 7B fine-tune plus a BERT-based dense retriever yielding an automated end-to-end tool-use pipeline (§3.1, §3.2).

## Method

- **Core method**: The "construct a large API repository then annotate trajectories over it" pipeline. Solution paths are multi-round conversations where each ChatGPT action has format `"Thought: …, API Name: …, Parameters: …"` followed by a real API response; annotation uses DFSDT, a depth-first decision tree where the model either proceeds along a promising path or abandons a node via the `Finish by Giving Up` function and expands a distinct sibling (§2.3). The final dataset is `{ChatGPT([S_rel_1, Inst_1], … | API_1…API_N, seed_1…seed_3)}` for generation and `{a_1,…,a_N}` valid paths after DFSDT for annotation (§2.2, §2.3).
- **Design intuition**: CoT/ReACT propagates errors and explores only one direction; expanding the search space via a decision tree with explicit retraction lets the model recover from a mistaken action and reach at least one valid path for complex instructions that even GPT-4 fails under ReACT (§2.3).
- **Terminology**:
  - `ToolBench` — the constructed instruction-tuning dataset (instruction + solution path pairs).
  - `RapidAPI Hub` — the marketplace from which all real-world APIs are crawled; 49 coarse categories, 500+ fine collections (§2.1).
  - `DFSDT` — Depth-First Search-based Decision Tree; multi-path reasoning with retraction.
  - `pass rate` / `win rate` — ToolEval's two metrics (§3.1).
  - `I1 / I2 / I3` — single-tool / intra-category multi-tool / intra-collection multi-tool instruction settings (§2.2).
- **Named components**:
  - `API Retriever` — BERT-BASE + Sentence-BERT dense retriever trained on (instruction, relevant-API) pairs (§3.1).
  - `DFSDT` — depth-first search decision tree for trajectory annotation and inference-time reasoning (§2.3, A.4).
  - `Finish with Final Answer` — terminal function when the model produces the final answer (§2.3).
  - `Finish by Giving Up` — terminal function that abandons a node and triggers sibling expansion (§2.3).
  - `ToolEval` — ChatGPT-backed automatic evaluator (pass rate + win rate) (§3.1, A.5).
  - `ToolLLaMA` — LLaMA-2 7B fine-tune on ToolBench (§3.2, A.3).
  - `diversity_user_prompt` — prompt feeding prior child nodes to force distinct expansion in DFSDT (A.8).

![Figure 1 — Three phases of constructing ToolBench, plus API retriever and ToolLLaMA training; retriever recommends APIs to ToolLLaMA at inference and ToolEval scores the whole process.](images/c0a6861527f16537d68f65bc1294f22ae3e40c332e4619dce9cc423943e69284.jpg)

*Why this figure*: the single overview / pipeline diagram showing the data-construction → training → inference → evaluation flow.

### Workflow

1. **API collection** — Input: RapidAPI Hub. Action: crawl 10,853 tools / 53,190 APIs with full docs (name, description, HTTP method, required/optional parameters, request body, code snippets, example response); filter by initial test + response-time/quality evaluation, retaining 3,451 tools / 16,464 APIs spanning 49 categories (§2.1, A.1). Output: a reliable real-world API repository with rich per-API documentation.

   ![Figure 3 — Hierarchy of RapidAPI (tools ⊃ APIs) and the instruction-generation process.](images/144f0f90be20d4b0a974aaf033d85e65cbf336c1a3cce6a1c5e8e71e244d11d4.jpg)

   *Why this figure*: the data-construction figure showing how APIs are organised and how instructions are sampled over them.

2. **Instruction generation** — Input: sampled API subset `S_N^sub` + 3 of 12/36 (single-/multi-tool) human seed examples. Action: prompt `gpt-3.5-turbo-16k` to emit (instruction, relevant-API) pairs; for multi-tool settings select 2–5 tools from the same category (I2) or collection (I3) and ≤3 APIs per tool; filter hallucinated relevant APIs (§2.2). Output: ~200k pairs (87,413 I1 / 84,815 I2 / 25,251 I3) used both as retriever training data and as annotation targets (§2.2).

3. **Solution path annotation (DFSDT)** — Input: an instruction + sampled APIs as ChatGPT functions. Action: run DFSDT with pre-order traversal; at each node generate an action `Thought/API/Parameters`, call the real API, and on dead-ends invoke `Finish by Giving Up` to expand a distinct sibling via `diversity_user_prompt`; stop when one valid path reaches `Finish with Final Answer` (§2.3, A.4, A.8). Output: 126,486 (instruction, solution-path) pairs with avg. 4.0 reasoning traces (§1, Table 1).

   ![Figure 4 — DFSDT vs CoT/ReACT (left); part of the DFSDT annotation process using ChatGPT (right).](images/9d2aa5d665eaabd9624f97492279552473e3b50c0032cc30806dd8fc9dd6125a.jpg)

   *Why this figure*: the sub-system figure illustrating the DFSDT search tree directly under the annotation step it depicts.

4. **Model + retriever training** — Input: the 126,486 pairs. Action: fine-tune LLaMA-2 7B with positional interpolation extending context 4096 → 8192; train a BERT-BASE dense retriever contrastively with relevant APIs as positives (§3.1, §3.2, A.3). Output: ToolLLaMA + API retriever.

5. **Evaluation (ToolEval)** — Input: a candidate solution path. Action: ChatGPT evaluator emits ≥4 pass/fail votes (majority) for **pass rate**, and ≥4 pairwise win/lose/tie votes for **win rate** against ChatGPT-ReACT under six criteria (information richness, factuality, reasoning, milestone, exploration, cost) (§3.1, A.5). Output: pass rate and win rate; agreement with humans 87.1% / 80.3% (§3.1).

- **Key settings**: Backbone = LLaMA-2 7B; training data = 126,486 instruction–solution pairs over 3,451 tools / 16,464 APIs; annotator/teacher = `gpt-3.5-turbo-16k` (function-call feature); context = 8192 via positional interpolation ratio 2; LR 5e-5, warmup 0.04, batch 64, 2 epochs (§2, §3.2, A.3). Retriever = BERT-BASE + Sentence-BERT, top-5 APIs at inference (§3.1, §3.2). Eval = ToolEval pass/win rate on six I-scenarios (I1-Inst./Tool/Cat., I2-Inst./Cat., I3-Inst.) plus OOD APIBench AST accuracy / hallucination (§3.2, §3.3).

## Other

- **Headline result**: ToolLLaMA + DFSDT averages 66.7% pass rate and 60.0% win rate vs ChatGPT-ReACT, near ChatGPT-DFSDT (64.8 / 64.3) and second only to GPT-4-DFSDT (71.1 / 70.4); with the retriever it rises to 67.3 / 63.1, even above the oracle-API setting (Table 4, §3.2). On APIBench OOD, ToolLLaMA + our retriever beats Gorilla+BM25 on HuggingFace and TorchHub AST accuracy (Table 5, §3.3).
- **Limit / failure modes**: Even GPT-4 fails to find a valid path for many complex instructions under ReACT, which is what motivated DFSDT (§1, §2.3); Vicuna/Alpaca score 0 pass rate, showing general dialogue tuning gives no tool-use ability (§3.2). ToolEval win-rate agreement with humans is only 80.3% because experts themselves disagree on which of many valid paths is "better" — the authors flag tool-use evaluation as still open (A.5).
