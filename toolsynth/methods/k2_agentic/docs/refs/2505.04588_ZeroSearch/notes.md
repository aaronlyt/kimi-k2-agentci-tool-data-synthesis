# ZeroSearch — Incentivize Search without Searching

- **Title + first author + year**: "ZEROSEARCH: Incentivize the Search Capability of LLMs without Searching", Hao Sun et al. (Tongyi Lab, Alibaba), 2025.

## TL;DR

- **One-line intuition**: Replace the real search engine during RL with an LLM fine-tuned to *play* the search engine, controlling document quality via a curriculum (§1, §3.1).
- **Conclusion**: A 3B simulator is enough to elicit real-search-level policy behavior; a 7B simulator matches Google and a 14B simulator surpasses it, at zero API cost, across base/instruct and three RL algorithms (§Abstract, §4.4).

## Problem & motivation

- **Problem**: Training LLMs to search via RL against live search engines suffers (1) uncontrolled document quality injecting noise/instability, and (2) prohibitively high API cost from frequent rollouts (§1, §2.2).
- **Why it matters**: Hundreds of thousands of paid, rate-limited search calls per RL run make real-engine training unscalable; noisy retrieval destabilises the reward signal (§1, §2.2).
- **Motivation**: LLMs already encode world knowledge and can generate relevant documents for a query, so the only real gap vs. a search engine is textual style — closable with lightweight SFT (§1). Using an LLM as the engine additionally grants *controllable* document quality, enabling a curriculum from easy to noisy retrieval (§1, §3.3).

## Positioning

- **Prior work & delta** (§2.1, §2.2):
  - Prompt-based RAG (query generation, decomposition, multi-turn retrieval) — needs meticulous prompt engineering, high reasoning demands → ZEROSearch learns search policy via RL without such engineering (§2.1).
  - SFT-based RAG (Self-RAG, RetroLLM) — depend on elaborate supervision/constrained decoding → ZEROSearch uses only outcome reward, no intermediate-step supervision (§2.1).
  - Test-time scaling / MCTS RAG (RAG-Star, AirRAG) — heavy inference compute → ZEROSearch trains search ability once, no tree search at inference (§2.1).
  - RL-to-search with static corpus (Search-R1, R1-Searcher, ReSearch) — use local Wikipedia, miss real-world complexity; live-engine variants (DeepResearcher, WebThinker) — unpredictable doc quality + huge API cost → ZEROSearch replaces the engine with a fine-tuned simulation LLM whose document quality is explicitly controllable (§2.2).
- **Feature comparison**: `[no feature-comparison table]` (paper reports benchmark-number tables only — Tables 3–8 — not a ✓/✗ property table).

## Contributions

1. ZEROSEARCH, an RL framework that incentivizes real-search-engine capability without interacting with any real search engine during training (§1, "Contributions").
2. Lightweight SFT turns an LLM into a retrieval module generating *useful or noisy* documents on demand; a curriculum rollout mechanism progressively degrades document quality to elicit reasoning (§1).
3. Extensive in/out-of-domain experiments show ZEROSEARCH outperforms real-search-engine baselines at zero API cost; generalizes across base/instruct models and across REINFORCE/PPO/GRPO (§1).

## Method

- **Core method**: During RL, the policy's `<search>query</search>` is answered not by Google but by a frozen simulation LLM $\pi_\psi$ (§3.1). Optimization maximises $\mathbb{E}[r_\phi(x,y)] - \beta\,D_{KL}[\pi_\theta(\cdot|x;\pi_\psi)\,\|\,\pi_\text{ref}(\cdot|x;\pi_\psi)]$ with $\pi_\psi$'s parameters fixed (§3.1, Eq. before §3.2). The simulator is produced by a lightweight SFT that teaches it to emit *useful* or *noisy* documents via a one-word prompt toggle; document quality is then annealed over training via the curriculum noise-probability schedule $p_i$ (§3.3, §3.4).
- **Design intuition**: Stated rationale — "LLMs have acquired extensive world knowledge during large-scale pretraining and are capable of generating relevant documents given a search query"; the only difference from a real engine is textual style, which SFT closes, and simulation gives *controllable* difficulty that a real engine cannot (§1, §3.3). Curriculum rationale: let the policy first learn output format/task basics on clean docs, then adapt to noisy retrieval (§3.4).
- **Terminology**:
  - `simulation LLM` ($\pi_\psi$) — the frozen, SFT'd LLM that plays the search engine during rollout (§3.1).
  - `policy model` ($\pi_\theta$) — the LLM being RL-trained to search and answer (§3.1).
  - `useful / noisy document` — SFT labels assigned by an LLM-judge based on whether the doc suffices to answer the query (§3.3).
  - `curriculum rollout` — schedule that raises the probability of noisy documents across training steps (§3.4).
  - `document token loss masking` — gradients are computed only on policy-generated tokens, not on simulator-returned document tokens (§3.6).
- **Named components**:
  - **Simulation LLM / retrieval module** ($\pi_\psi$) — frozen search-engine surrogate queried by the policy during rollout (§3.1, §3.3).
  - **Search Simulation Tuning (lightweight SFT)** — turns a base LLM into the simulator using query-doc pairs labelled useful/noisy by an LLM judge (§3.3).
  - **Curriculum rollout schedule** ($p_i$) — exponential schedule controlling noisy-document probability per step (§3.4).
  - **F1-based rule reward** ($r_\phi$) — F1-over-tokens reward in place of EM to prevent reward hacking via over-long answers (§3.5).
  - **Document token loss masking** — masks simulator tokens in the RL loss for stability (§3.6).
  - **Multi-turn interaction template** (`<think>`/`<search>`/`<answer>`) — fixed prompt structuring reasoning/search/answering (§3.2, Table 1).

![Figure 1 — PPO/GRPO training without a real search engine (overview).](images/21d249eb2f97bdd5cac1b997f564402102471f7fb16fcad791c28be170e0cc1e.jpg)

*Why this figure*: sole system/pipeline diagram; shows the policy-model ↔ simulation-LLM loop and where loss masking sits (§3.1, §3.6).

### Workflow

1. **Search-simulation tuning (build the engine)** — Input: a base LLM (Qwen-2.5-3B/7B/14B-Instruct) plus real multi-turn interaction trajectories collected against Google/SerpAPI. Action: extract query–document pairs; an LLM judge labels each as *useful* or *noisy*; SFT the LLM to generate useful *or* noisy docs on command via the Table-2 prompt (`[useful / noisy]` keyword, includes question + ground-truth answer to widen knowledge); learning rate 1e-6 (§3.3, Table 2, §F). Output: a frozen simulation LLM $\pi_\psi$ that can emit either doc quality.
2. **Multi-turn rollout against the simulator** — Input: a training question (NQ+HotpotQA train merge) fed through the Table-1 template to the policy $\pi_\theta$. Action: policy emits `<think>`, then `<search>query</search>`; the query goes to $\pi_\psi$ which returns five ~30-word documents inside `<information>...</information>`; loop until the policy emits `<answer>` (§3.2, §3.3, §3.4). Output: a complete trajectory mixing policy tokens and simulator tokens.
3. **Curriculum-based quality scheduling** — Input: current step $i$ out of $m=200$ total steps. Action: sample each returned document as noisy with probability $p_i = p_s + \frac{b^{i/m}-1}{b-1}(p_e - p_s)$, $b=4$ default; $p_s,p_e$ per backbone (e.g. Qwen-2.5-7B: 0→0.75; Qwen-2.5-3B: 0→0.25; LLaMA-3.2-3B: 0.25→0.5) (§3.4 Eq. 1, §F). Output: progressively noisier retrieval across training.
4. **Reward + RL update with document masking** — Input: completed trajectory + ground-truth answer. Action: compute rule-based F1 reward $r_\phi = 2\cdot IN/(PN+RN)$ (no format reward); apply REINFORCE/PPO/GRPO update (policy lr 1e-6; value lr 1e-5 for PPO; GAE $\lambda{=}1,\gamma{=}1$; 5 rollouts/prompt for REINFORCE & GRPO) with **document tokens masked out of the loss** (§3.5, §3.6, §F). Output: updated policy $\pi_\theta$; $\pi_\psi$ stays frozen.
5. **Evaluation (inference)** — Input: held-out questions. Action: the trained policy interacts with the *real* Google Web Search via SerpAPI (5 docs/query), exactly as baselines do — simulator is training-only (§4.3, §F). Output: Exact-Match (EM) scores on NQ, TriviaQA, PopQA, HotpotQA, 2Wiki, MuSiQue, Bamboogle (§4.1).

- **Key settings**: policy backbones Qwen-2.5-7B/3B and LLaMA-3.2-3B (Base/Instruct); default simulator = SFT'd Qwen-2.5-14B-Instruct; real engine = Google via SerpAPI (5 retrieved docs); training data = merged NQ + HotpotQA train sets; ~64,000 search requests / ~12h / 200 steps / batch 64 / rollout 5; hardware 4×H20 for simulator + 4×H20 for RL (§4.3, §D, §F); default RL algorithm REINFORCE (§4.3, §F); metric Exact Match (§4.1).

## Other

- **Headline result**: ZEROSEARCH-base (Qwen-2.5-7B, 14B simulator) averages 40.93 EM vs. Search-R1-base 39.51 with the real engine, across 7 datasets (§4.4, Table 3); SFT-14B simulator (34.47 avg) beats Google Search (32.81 avg) with Qwen-2.5-3B-Base policy (§5.2, Table 4); cost ≈ \$70.8 GPU vs. \$586.7 API for ~64k queries (§D, Table 8).
- **Limit / failure modes**: simulator deployment needs GPU servers (extra infrastructure cost vs. API; mitigated by sharing one simulator across multiple RL jobs); simulation-server GPU utilisation is bursty (high during rollout, low during policy update) (§6, §D). No reported capability ceiling beyond simulator size; performance scales up with simulator parameters (§5.2).
