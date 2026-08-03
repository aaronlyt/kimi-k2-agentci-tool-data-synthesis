# Self-Instruct: aligning LMs with self-generated instructions

- **Title + first author + year**: "SELF-INSTRUCT: Aligning Language Models with Self-Generated Instructions", Yizhong Wang et al., 2022 (arXiv:2212.10560). §header / §Abstract.

## TL;DR

- **One-line intuition**: Bootstrap a large instruction dataset by prompting a frozen LM with a few seed tasks, then fine-tune the same LM on its own generations (§1, §2).
- **Conclusion**: Running this loop on vanilla GPT3 yields 52K instructions and gives GPT3_SELF-INST a +33.1 pt ROUGE-L lift over GPT3 on SUPERNI, on par with InstructGPT_001 and ~5% behind it on user-oriented instructions (§Abstract, §4.3).

## Problem & motivation

- **Problem**: Instruction-tuned LMs need human-written instruction data, which is costly and "limited in quantity, diversity, and creativity," skewing to popular NLP tasks (§Abstract, §1).
- **Why it matters**: Coverage/diversity of the instruction set directly drives zero-shot generalization to unseen tasks (§5, citing Wang et al. 2022; Chung et al. 2022); the human-annotation bottleneck stalls progress toward more generalizable models (§5).
- **Motivation**: A pretrained LM already carries latent task knowledge, so a "semi-automated process ... using instructional signals from the model itself" can induce new tasks that "may not have been defined before by NLP practitioners" with almost no human labeling (§1, §2).

## Positioning

- **Prior work & delta** (from §5):
  - Instruction-tuning from human annotation (SUPERNI / T0 / PROMPTSOURCE; Mishra et al. 2022; Wei et al. 2022) — limited to existing NLP tasks, human-labeled → SELF-INSTRUCT generates new task definitions from scratch with a vanilla LM, no task-specific target (§5 "Instruction-following LMs", "Language models for data generation").
  - InstructGPT (Ouyang et al. 2022) — same goal but opaque, private user data + RLHF → SELF-INSTRUCT is open and "solely rel[ies] on the vanilla LM" (§5).
  - Unnatural Instructions (Honovich et al. 2022a, parallel work) — seeds from SUPERNI and distills an already-instruct-tuned model → SELF-INSTRUCT seeds from 175 hand-written tasks and uses only the vanilla LM, yielding a different task distribution (§5).
  - Self-training / instruction-induction (Ye et al. 2022; Zhou et al. 2022b; Xie et al. 2020) — assume a specific target task or derive instructions from given examples → SELF-INSTRUCT is "task-agnostic," producing "a variety of tasks from scratch" (§5 "Model self-training", "Instruction generation").
- **Feature comparison**: `[no feature-comparison table]` (Table 3 is a benchmark-number table, excluded per rule).

## Contributions

(the paper's own list, verbatim; §1)

1. SELF-INSTRUCT, a method for inducing instruction-following capabilities with minimal human-labeled data.
2. Demonstration of its effectiveness via extensive instruction-tuning experiments.
3. A released large synthetic dataset of 52K instructions plus a set of manually-written novel tasks for building/evaluating instruction-following models.

## Method

- **Core method**: An iterative bootstrapping loop over a frozen LM. From a 175-task human seed pool, sample 8 instructions as in-context examples, prompt the LM to (i) generate new task instructions, (ii) decide if each is a classification task, (iii) generate input-output instances (output-first for classification, input-first otherwise), and (iv) filter via ROUGE-L + heuristics, then add survivors back to the pool. The accumulated data supervises fine-tuning of the original LM, with `M(I_t, X_{t,i}) = Y_{t,i}` as the target (§2.1, §2.2, §2.3).
- **Design intuition**: The paper's stated rationale is that pretrained LMs "can achieve this to a large extent when prompted with instruction-input-output in-context examples from other tasks," so existing instructions can seed broader-coverage new ones; the same self-distillation (source = target model, content = task form) is what the paper argues makes this differ from prior data-augmentation and distillation lines (§2.2 "Instance Generation"; §5 "Knowledge distillation").
- **Terminology** (≤5; the reader needs these before the workflow):
  - `Instruction data` — a set of tasks, each with an instruction `I_t` and `n_t ≥ 1` input-output instances `(X_{t,i}, Y_{t,i})` (§2.1).
  - `Task pool` — the running repository that starts as the 175 seed tasks and absorbs model-generated survivors each iteration (§1, §2.2).
  - `Classification task` — a task "with finite output labels," gated to a different instance-generation path (§A.1, §2.2).
  - `GPT3_SELF-INST` (GPT3_{S-I}) — GPT3 ("davanci", 175B) fine-tuned on the data SELF-INSTRUCT produced from itself (§4.1).
- **Named components** (verbatim modules/steps the Method introduces; §2.2–§2.3):
  - `Instruction Generation` — step 1, bootstraps new instructions from 8 sampled pool tasks (6 seed + 2 prior model-gen) (§2.2).
  - `Classification Task Identification` — step 2, a Yes/No **router**: a few-shot LM gate (12 classification + 19 non-classification seed exemplars, Table 6; prompt head "Can the following task be regarded as a classification task with finite output labels?") decides whether each new instruction is a classification task (a task "with finite output labels", §A.1). It produces no data itself — its sole purpose is to pick the instance-generation strategy in step 3 (Output-first for classification, Input-first otherwise), because input-first biases generated inputs toward one label (e.g. it "usually generates grammatical input" for grammar-error tasks, destroying class balance, §2.2). Generation is deterministic: Temp 0, beam 1, max length 3 (Table 4).
  - `Instance Generation` — step 3, produces `(X, Y)` per instruction (§2.2).
  - `Input-first Approach` — instance sub-mode for non-classification: generate input then output (§2.2).
  - `Output-first Approach` — instance sub-mode for classification: generate class label first, then condition input on it (to avoid label-biased inputs, e.g. only grammatical text for grammar-error tasks) (§2.2).
  - `Filtering and Postprocessing` — step 4, ROUGE-L < 0.7 de-dup, keyword exclusions, identical-instance / output-repeats-input filters (§2.2).
  - `Finetuning the LM to Follow Instructions` (§2.3) — supervised fine-tune with multi-template prompt encoding.

![Figure 2 — High-level overview of SELF-INSTRUCT: seed task pool → sample → LM generates instructions + instances → filter → re-add to pool → later fine-tune the LM.](images/33209519e7be3e607ee242cff3663f56a47c69e4537273a91d7b31c64364346b.jpg)

*Why this figure*: it is both the system overview and the data-construction pipeline (the load-bearing mechanism of the method), so the single allowed figure carries maximal information.

### Workflow

1. **Seed + instruction generation** — Input: 175 hand-written seed tasks (25 classification + 150 non-classification; 1 instruction + 1 instance each) (§2.2, §A.1). Action: sample 8 instructions from the pool (6 seed, 2 model-generated) as in-context examples; prompt the LM with the Table 5 template (`Temp 0.7, Top_P 0.5, presence penalty 2, max length 1024, stop sequences "\n\n"/"\n16"/"16."/"16 "`) to emit new task instructions until stop/length limit (§2.2; Table 5; Table 4). Output: candidate new instructions.
2. **Classification Task Identification** — Input: a candidate instruction. Action: few-shot LM query (12 classification + 19 non-classification seed exemplars, Table 6) returns Yes/No (`Temp 0, Top_P 0, presence penalty 0, max length 3`, stop "\n"/"Task:") (§2.2; Table 4). Output: a classification/non-classification tag per instruction — used only to route step 3 (Output-first if classification, Input-first otherwise).
3. **Instance generation** — Input: tagged instruction. Action: apply Output-first Approach to classification tasks (generate class label, then input conditioned on it, Table 8) and Input-first Approach to the rest (generate input then output, Table 7) (`Temp 0, presence penalty 1.5, max length 300`, stop "Task:") (§2.2; Tables 7–8; Table 4). Output: `(X, Y)` instance sets per instruction.
4. **Filtering and Postprocessing** — Input: candidate instructions/instances. Action: keep a new instruction only if its ROUGE-L to every existing instruction is < 0.7; drop instructions mentioning keywords the LM can't handle (image/picture/graph); drop identical instances or same-input-different-output pairs; drop invalid generations by length/repetition heuristics (§2.2). Output: valid tasks added back to the pool; loop repeats to ~52K instructions (§3.1).
5. **Fine-tune the original LM** — Input: the accumulated synthetic data. Action: concatenate instruction + instance input as prompt, train the LM to generate the output, supervised, with multiple template encodings (Task:/no prefix, Input:/no prefix, Output:/no prefix, varied blank lines); via OpenAI fine-tuning API, `prompt_loss_weight=0`, 2 epochs, otherwise defaults (§2.3, §4.1, §A.3). Output: GPT3_SELF-INST.

- **Key settings**: base/generator/fine-tune model = GPT3 "davanci" (175B), one model both produces and consumes the data (§3, §4.1, §A.3). Training data = 52,445 instructions / 82,439 instances (11,584 classification, 40,861 non-classification, 35,878 empty-input instances) after filtering (§3.1, Table 1). Cost ≈ \$600 for generation + \$338 for fine-tuning at \$0.02/1K tokens (§A.2, §A.3). Eval suites: SUPERNI evaluation set (119 tasks × 100 instances, zero-shot, deterministic decode Temp 0) with ROUGE-L (§4.3); a new 252 user-oriented instruction set with 4-level author human eval (RATING-A/B/C/D; κ=0.58 categorical, 0.75 on A/B vs C/D, ρ=0.81 Spearman) (§4.4, §B.2). Prompting hyper-parameters per stage in Table 4. Fine-tuning epochs = 2 (§4.1).

## Other

- **Headline result**: On SUPERNI zero-shot, GPT3_SELF-INST scores 39.9 ROUGE-L vs vanilla GPT3's 6.8 (+33.1 absolute) and InstructGPT_001's 40.8; combined with SUPERNI training it reaches 51.6 (Table 3, §4.3). On the 252 user-oriented instructions, counting RATING-B as valid, GPT3_SELF-INST trails InstructGPT_001 by ~5% (Figure 6, §4.4). Human quality audit (200 sampled): 92% valid instruction, 79% appropriate input, 58% correct output, 54% all-fields-valid (Table 2, §3.3).
- **Limit / failure modes** (§8): (a) inherits LM limitations, with gains expected to skew toward frequent (head) language uses and "brittleness with respect to uncommon and creative instructions"; (b) depends on large models, possibly raising access barriers; (c) iterative loop can amplify LM social biases and struggles to produce balanced class labels; (d) data-quality audit shows ~58% output-correct rate but authors argue even flawed instances "still provide useful guidance" (§3.3). Data-size scaling plateaus near 16K instructions on user-oriented eval, and far earlier on SUPERNI (§4.5).
