# ACEBench: Who Wins the Match Point in Tool Usage?

- **Title + first author + year**: ACEBench: Who Wins the Match Point in Tool Usage? — Chen Chen et al. (USTC / Huawei Noah's Ark Lab), 2025.

## TL;DR

- **One-line intuition**: A bilingual (En/Zh) tool-use benchmark that triangulates LLM tool-use via three tracks — basic function calling, robustness to imperfect instructions, and dynamic multi-agent sandbox interaction — with LLM-free AST/state grading. [inferred — the abstract motivates but does not phrase it this way]
- **Conclusion**: ACEBench exposes specific weaknesses prior benchmarks miss — closed models still lead, fine-tuned tool models collapse on Special data, and most models get <50% End-to-End accuracy on Agent tasks (§4.1).

## Problem & motivation

- **Problem**: Existing tool-use benchmarks suffer from (1) limited scenarios lacking real multi-turn dialogue evaluation, (2) narrow evaluation dimensions without fine-grained / personalized / atomic-level assessments, and (3) reliance on LLMs or real API execution for grading, which is costly and unstable (§Abstract, §1).
- **Why it matters**: Tool use extends LLMs into specialised domains (math, coding, reasoning); robust, low-cost evaluation across realistic scenarios is needed to measure real capability and explainability (§1).
- **Motivation**: Real users give imperfect instructions, and tool calls are often part of dynamic multi-turn interactions whose context the model must integrate — so a benchmark must probe robustness, interactivity, atomic-level capability, and personalization simultaneously (§1, §2).

## Positioning

- **Prior work & delta** (from §2 Related Works):
  - Stable ToolBench — depends on large models for evaluation → high cost, scalability challenges; ACEBench uses LLM-free grading (§2).
  - BFCL — multi-turn dialogues are fixed/predefined concatenations, not dynamic → ACEBench adds genuine multi-agent interaction with a gpt-4o user simulator (§2).
  - τ-Bench — only two scenarios, narrow generalizability → ACEBench spans 4 agent scenarios across 8 API domains (§2).
  - HammerBench — simplistic concatenations of predefined content → ACEBench's Agent data is expert-built from real-world scenario abstraction with a sandbox (§2).
  - ToolBench / API-Bank / MetaTool etc. — lack robustness / atomic-level / personalization axes (§1).

- **Feature comparison** (verbatim reproduction of Table 1, §1):

  | Benchmark | LLM-Free | Robustness | Interactiveness | Atomic-Level | Personalization |
  |---|---|---|---|---|---|
  | MetaTool | √ | ✕ | ✕ | ✕ | ✕ |
  | API-Bank | √ | ✕ | ✕ | ✕ | ✕ |
  | Stable ToolBench | ✕ | ✕ | ✕ | ✕ | ✕ |
  | BFCL | √ | √ | ✕ | ✕ | ✕ |
  | τ-Bench | √ | ✕ | √ | ✕ | ✕ |
  | HammerBench | ✕ | √ | ✕ | ✕ | ✕ |
  | ACEBench (Ours) | √ | √ | √ | √ | √ |

  (Definitions: "LLM-Free" = result evaluation without relying on LLMs; "Robustness" = incomplete/unclear user instructions; "Interactiveness" = dynamic model↔environment interaction; "Atomic-Level" = atomic-level capability analysis; "Personalization" = inclusion of personal likes; §1 Table 1 caption.)

## Contributions

(paper's own enumerated list, §1)

1. **Comprehensive Benchmark Evaluation** — covers varied scenarios including fine-grained perspectives, assessment under imperfect instructions, and more stable metrics.
2. **Sandbox Environment and Automated Evaluation System** — end-to-end automated evaluation with a sandbox construction scheme for multi-turn / multi-step tool invocation abstracted from real-world scenarios.
3. **Extensive Experimental Validation** — demonstrates the benchmark gives more comprehensive analysis and greater distinction among models.

## Method

- **Core method**: ACEBench splits 2,000 annotated entries (bilingual En/Zh, parallel distribution) into three tracks by evaluation methodology: **Normal** (fixed QA pairs; AST-parsed against ground truth, candidate answer pool allowed; Accuracy 0/1), **Special** (imperfect instructions; model must detect missing / erroneous params or task-function mismatch; Accuracy 0/1), and **Agent** (expert-built sandbox scenarios; gpt-4o as user simulator; End-to-End Accuracy via exact instance-attribute match plus Process Accuracy = n/m where m = ideal function-call process and n = degree of match) (§3.1, §3.2). Overall Accuracy is a sample-size-√ weighted sum: `All Acc = A·Acc_Normal + B·Acc_Special + C·Acc_Agent` with `A,B,C = √n_i / (Σ√n_j)` (§3.2.4, Appendix E).

- **Design intuition**: The paper's own rationale is that combining atomic-level capability, robustness, interactivity and personalization across three complementary tracks "covers most of the tool usage scenarios for LLMs" (§1) while LLM-free grading removes the cost/instability of LLM-as-judge (§2, §1).

- **Terminology**:
  - **Normal / Special / Agent** — the three top-level data categories, defined by evaluation methodology (§3.1).
  - **Atom** — a Normal subcategory where candidate APIs have only a specific parameter type (number, enum, list, bool, object) to probe whether param type affects value filling (§A.1).
  - **Sandbox environment** — an isolated execution environment with standardized functional interfaces, dynamic attribute management, and an execution-monitoring module that logs invocations (§3.1.1).
  - **End-to-End Accuracy / Process Accuracy** — Agent metrics: exact-match of all instance attributes vs. target; and consistency of the actual vs. ideal function-call process (§3.2.3).
  - **Candidate answer pool** — set of valid answers; matching any counts as correct for multi-answer Normal cases (§3.2.1).

- **Named components**:
  - **API Synthesis module** — self-evolving generation of synthetic APIs (referencing real APIs) via a hierarchical API context tree, ensuring domain/functional breadth (§3.1.1).
  - **Dialogue Construction pipeline (Normal/Special)** — two sub-pipelines: template-based generation for simple/predefined cases, and a multi-agent (user/assistant/tool) pipeline for complex scenarios; 3–6 candidate APIs sampled per instance (random or graph-based sampling) (§3.1.1).
  - **Scenario Construction** (Agent) — human-expert abstraction of real-world interaction scenarios into functional modules with state variables and property sets (§3.1.1, §B.1).
  - **Sandbox Environment Construction** (Agent) — isolated env with standardized functional interfaces, dynamic attribute management system, and execution-monitoring module (§3.1.1).
  - **Question Design** (Agent) — iterative expert annotation of conversational questions to predefined multi-turn specs (§3.1.1).
  - **Automated Quality Inspection** — rule-based module (4 dimensions: API-definition clarity, function-call executability, dialogue accuracy, data-sample consistency) + LLM-based semantic verification with voting (§3.1.2).
  - **Human Quality Inspection** — 3-LLM-assisted screening, two-step expert review with a third consolidating expert; three rounds of optimisation (§3.1.2).
  - **AST-based evaluator** (Normal) — parses model function-call output and compares with ground truth (§3.2.1).
  - **Problem-identification evaluator** (Special) — scores whether model detects missing/erroneous params or task-function mismatch (§3.2.2).
  - **State-transition evaluator** (Agent) — compares instance attributes against target for EA, and actual vs. ideal process for PA (§3.2.3).

![Figure 1 — Dataset construction pipeline: (a) Normal/Special API synthesis + dialogue generation; (b) Agent scenario + sandbox + question design.](images/04453f94cfc954a5a67e22ea8250680f93f88fab39fe3e08f87c668bd6229cbc.jpg)

*Why this figure*: It is the canonical overview of ACEBench's three-track data-construction methodology — exactly what K2 borrows and what defines the benchmark's structure.

### Workflow

1. **Normal & Special data construction** — Input: real-world APIs as reference. Action: API Synthesis module builds synthetic APIs via a hierarchical self-evolving context tree (covering 8 major domains / 68 sub-domains / 4,538 APIs); Dialogue Construction picks 3–6 candidate APIs per instance (random, or graph-based sampling for similar APIs / multi-turn cases), uses template-based generation for simple cases and a multi-agent (user, assistant, tool) pipeline for complex ones. Output: fixed QA pairs with ground-truth function calls / reference defect annotations (§3.1.1).

   ![Figure 1 — Dataset construction pipeline; (a) shows the API synthesis + dialogue generation flow for Normal/Special.](images/04453f94cfc954a5a67e22ea8250680f93f88fab39fe3e08f87c668bd6229cbc.jpg)

   *Why this figure*: This is the data-construction pipeline figure the paper provides; (a) directly illustrates this step.

2. **Agent data construction** — Input: real-world interaction scenarios (mobile-app simulation, food-delivery, financial services, travel-booking; §A.1). Action: Scenario Construction modularises the scenario with state variables and properties; Sandbox Environment Construction builds an isolated env with standardized interfaces, dynamic attribute management, and an execution-monitoring module; Question Design uses iterative expert annotation against predefined multi-turn specs. Output: multi-turn and multi-step sandbox tasks with target attribute states and ideal function-call processes (§3.1.1, §B.1).

3. **Multi-stage data verification** — Input: generated data. Action: Automated Quality Inspection (rule-based 4-dimension check + LLM-based semantic verification with voting), then Human Quality Inspection (3-LLM-assisted screening; two experts review flagged entries, a third consolidates; three rounds of optimisation). Output: 2,000 verified bilingual entries (§3.1.2).

4. **Evaluation** — Input: model function-call outputs (Normal/Special) or model↔gpt-4o-user-simulator traces (Agent). Action: AST-based grading with candidate answer pool (Normal); problem-identification grading (Special); state-transition End-to-End Accuracy + n/m Process Accuracy (Agent). Output: per-category accuracies combined via the √-sample-size-weighted Overall Accuracy formula (§3.2, Appendix E).

   ![Figure 5 — Evaluation overview: Normal (AST parse), Special (imperfect-instruction defect diagnosis), Agent (state-transition analysis via user-model interaction).](images/683ffc3ebd5c5851fddda6bae77aa4e62c5cfd6dcf6c3e6de737c08ab8ad380f.jpg)

   *Why this figure*: The single diagram that shows how each of the three tracks is graded — the heart of ACEBench's evaluation design.

- **Key settings**: Dataset = 2,000 annotated entries, bilingual (English + Chinese, parallel distribution); 4,538 synthetic APIs over 8 major / 68 sub-domains; 3–6 candidate APIs per Normal/Special instance; Agent user simulator = gpt-4o (§3.1, §3.1.3). Evaluated models: 7 closed-source (GPT-4 series, Qwen-Max, Gemini-1.5-Pro, Claude-3.5-Sonnet, Doubao-Pro-32K) + open-source (Qwen2.5 series, Llama3 series, Phi-3-Mini, DeepSeek-V3, DeepSeek-Coder-V2) + tool-tuned (Hammer2.1-3B/7B, xLAM-7B-r, Watt-Tool-8B); Kimi-K2 and LoopTool-8B additionally reported on the English dataset (§4). Metric = Accuracy per category + sample-size-√-weighted Overall Accuracy (§3.2.4).

## Other

- **Headline result**: On ACEBench English (Table 7, §F), **Kimi-k2-0711 Overall = 77.4%** — top open-source, ahead of Qwen2.5-Coder-32B-Instruct (73.9), LoopTool-8B (73.4), DeepSeek-V3 (71.1); trailing GPT-4o (81.1) and GPT-4-Turbo (80.3). K2's Agent (English) = 65.0, the highest among all open-source models and competitive with GPT-4-Turbo (62.5). Combined En+Zh overall best = GPT-4o 85.4 (§4.1 Table 2).
- **Limit / failure modes** (paper-stated, §Limitations):
  - Test data is LLM-generated; "a gap remains when compared to data from real-world applications."
  - Agent evaluation scenarios rely on manual construction, "which somewhat limits the diversity and coverage of the evaluation framework."
  - Fine-tuned tool models (Watt-Tool-8B, xLAM-7B, Hammer2.1-7B) lose generalization on Special data — a known weakness the benchmark exposes (§4.1).
  - Most models score <50% End-to-End accuracy on Agent data due to long-horizon context integration and tool interdependency (§4.1).
