# StableToolBench

- **Title + first author + year**: "StableToolBench: Towards Stable Large-Scale Benchmarking on Tool Learning of Large Language Models"; Zhicheng Guo; 2024 (arXiv 2403.07714).

## TL;DR

- **One-line intuition**: Replace live, drifting real-world APIs with a virtual API server that serves cached responses first, falls back to real calls, and finally has an LLM *simulate* the API from its documentation (§1, §3.1).
- **Conclusion**: ToolBench is unstable across time because real API status drifts (only 44.4% of calls succeed) and the gpt-3.5 evaluator is unreliable; StableToolBench fixes both via a cache+LLM-simulator virtual server and GPT-4-based stable metrics, delivering reproducible scores robust even when 50% of APIs are down (§3, §4.2).

## Problem & motivation

- **Problem**: Large-scale tool-learning benchmarks that rely on real online APIs are not reproducible — in ToolBench, only 44.4% of API calls succeed and reproduced Pass Rates fall well below reported ones (§1, §2.1, §2.3).
- **Why it matters**: Without stability, benchmark scores cannot be compared across systems, models, or time, undermining the entire evaluation premise of tool-learning research (§1).
- **Motivation**: The paper hypothesises two instability sources — (i) real API status drift (expired/auth-failed/unavailable APIs) and (ii) the gpt-3.5-based automatic evaluator being too weak to judge solvability or answers (§1). Because task complexity makes the evaluator unreliable *and* live APIs keep changing, the benchmark must decouple itself from both the live web and the weak judge (§1, §2).

## Positioning

- **Prior work & delta** (§5; supporting framing in §1):
  - Hand-crafted / human-selected offline or online tools (API-Bank, Gorilla, T-Eval, etc.) — high quality but small scale, "limiting their ability to accurately reflect real-world scenarios" → StableToolBench keeps ToolBench's large scale but removes its live-API instability.
  - Large-scale real-API benchmarks (ToolBench/ToolLLM) — scalable but suffer API-status instability and weak gpt-3.5 evaluation, causing non-reproducible scores → StableToolBench adds a virtual API server (cache + LLM simulator) and a GPT-4 stable evaluation system on top of ToolBench.
  - Tool-evaluation works (response comparison, tool-call accuracy, LLM-as-judge) — "there exists a gap … concerning the exploration of evaluation stability" → StableToolBench explicitly targets evaluation stability via fixed solvable-task sets and SoPR/SoWR.

- **Feature comparison**: `[no feature-comparison table]` (the paper's tables are benchmark-number tables — Tables 4/5/6/7/8 — not property-comparison tables; not reproduced here per the rule).

## Contributions

(the paper's own list, §1)

1. A tool-learning benchmark featuring a large number of cached, stable, *simulated* APIs, balancing API stability and realism, plus much more stable evaluation metrics.
2. Extensive experiments showing the benchmark provides much more stable model performance, robust to various types of API failures.
3. The virtual API system exhibits reality, diversity, and reliability comparable to the real-API system.

## Method

- **Core method**: Two systems bolted onto ToolBench. (1) A **virtual API server** = caching system (keys = category/tool/API-name/arguments) + **API simulator** (gpt-4-turbo mocked from API docs with up to 5 few-shot cached examples), combined by fixed **API calling rules**: cache hit → real-API call on miss → simulated API if real fails → write-back to cache (§3.1). (2) A **stable evaluation system**: pre-judge a fixed set of *solvable* tasks by majority vote of gpt-4-turbo, gemini-pro, claude-2, then score **Solvable Pass Rate (SoPR)** (Solved=1, Unsure=0.5, Unsolved=0) and **Solvable Win Rate (SoWR)** with gpt-4-turbo as judge (§3.2).
- **Design intuition**: "users can always get responses from APIs in an indistinguishable way as long as the LLMs are accessible" — caching pins the deterministic majority of calls, and the LLM simulator generalises to any unseen call from documentation, so the environment is fixed and always responsive instead of drifting (§1, §3.1). For evaluation, removing unsolvable/unsure tasks "eliminate[s] the randomness" of random tie-breaks in the original Pass Rate and the weak gpt-3.5 judge (§2.2, §3.2).
- **Terminology**:
  - `Virtual API server` — the cache + simulator + calling-rule system that replaces live API calls (§3.1).
  - `API simulator` — an LLM (gpt-4-turbo) that mocks an API response from the API's documentation plus few-shot cached examples when a call misses cache and the real API fails (§3.1).
  - `SoPR / SoWR` — Solvable Pass Rate / Solvable Win Rate, metrics computed only over the pre-judged solvable-task subset (§3.2).
  - `Solvable task` — a task judged solvable by ≥2 of {gpt-4-turbo, gemini-pro, claude-2} (§3.2).
  - `Cache hit` — a `(endpoint, args)` pair already present in the caching system (§3.1).
- **Named components**:
  - `Caching System` — stores all API-call responses keyed by category/tool/API-name/arguments; seeded from ToolBench train+test call history and continuously updated (§3.1).
  - `API Simulator` — gpt-4-turbo prompted with API docs and ≤5 cached few-shot examples to mock responses for cache-miss/unavailable APIs (§3.1, Table 13).
  - `API Calling Rules` — fixed lookup order (cache → real API → simulator → write-back) guaranteeing a stable, always-answered response (§3.1).
  - `Judging Solvable Tasks` — majority-vote solvability filter over three SOTA LLMs producing a static task subset (§3.2).
  - `SoPR` — Solvable Pass Rate with Solved/Unsolved/Unsure = 1/0/0.5 (§3.2).
  - `SoWR` — Solvable Win Rate judged by gpt-4-turbo (§3.2).

![Figure 5 — Virtual API server calling process: cache → real API → simulator, with write-back to cache.](images/ef5487c41358e1fb1125f908ff7ad10123dea1c84c60c9656901588201d34ccc.jpg)

*Why this figure*: The single diagram that captures the paper's core mechanism — a deterministic lookup chain that falls back to an LLM simulator — which is the direct ancestor of Kimi K2's "tool simulator" idea. Anchor: §3.1, Figure 5.

### Workflow

1. **Cache lookup (Caching System)** — Input: an API call request `(e, args)` where `e` is the endpoint and `args` the arguments. Action: the system searches the caching system for the `(e, args)` pair; on a hit it returns the cached response directly (keyed by category/tool/API-name/arguments; seeded from ToolBench train+test call history and continuously updated from new experiments; invalid records filtered by the Appendix-D keyword rule; some exception responses retained for realism). Output: a cached response, or a cache miss forwarded to step 2 (§3.1, Table 2).

2. **Real-API fallback** — Input: a cache-miss `(e, args)`. Action: the system calls the real API to "maintain the reality of the whole system"; on success the real response is returned and written back to the cache. Output: a real response, or a failure forwarded to step 3 (§3.1).

3. **LLM API simulation (API Simulator)** — Input: a cache-miss, real-API-unavailable `(e, args)` plus the API's documentation and up to 5 few-shot cached call/response pairs (all available examples used if <5). Action: gpt-4-turbo mocks a JSON response `{"error":"", "response":"..."}` following the doc and few-shots (prompt in Table 13). Output: a simulated response that is written back to the cache so future identical calls hit in step 1 (§3.1).

4. **Solvable-task judging (Judging Solvable Tasks)** — Input: the ToolBench test set (1,100 tasks across I1-I, I1-C, I1-T, I2-I, I2-C, I3-I). Action: gpt-4-turbo, gemini-pro, and claude-2 each label a task Solvable/Unsolvable via the Appendix-G prompt; a task is kept iff >2 (i.e. ≥2) judge it solvable. Output: a fixed 765-task solvable subset (Table 3) used for all scoring (§3.2).

5. **Stable scoring (SoPR / SoWR)** — Input: a candidate model's answers on the solvable subset. Action: gpt-4-turbo judges each answer Solved/Unsolved/Unsure (→ 1/0/0.5 for SoPR); for SoWR, a side wins if it is Solved while the other is Unsolved, else gpt-4-turbo makes a win/lose decision (run once, evaluated three times, averaged). Output: SoPR and SoWR scores (§3.2, Tables 4–5).

   ![Figure 6 — SoPR evaluation process: solvable-task filter then GPT-4 answer judging.](images/59057d096e5435d0c348a2b55edba48851847bc76693d236baa0c502b2119e64.jpg)

   *Why this figure*: Shows the two-phase evaluation that replaces ToolBench's unstable gpt-3.5 Pass/Win Rate. Anchor: §3.2, Figure 6.

- **Key settings**: Backbone models tested — gpt-3.5-turbo-0613, gpt-4-0613, ToolLLaMA-v2, plus gpt-3.5-turbo-1106 and gpt-4-turbo-preview, each with CoT and DFS inference (§4.1). API simulator backbone — gpt-4-turbo; ablated across 1106-preview/0125 versions and T∈{1, 0.1} (§4.2, Table 6). Evaluator — gpt-4-turbo-2024-04-09 (Tables 4–5). Cache — 164,980 records after filtration (train 25,995 / test 2,393 / new-exp 136,592), updated to 12 Feb 2024 (Table 2). Test set — 1,100 tasks → 765 solvable (Table 3). Turing test — 3 human annotators on 70 API pairs; doc-adherence check on 50 sampled simulations (§4.3). Diversity analysis — S-BERT (all-mpnet-base-v2) + UMAP (correlation metric, 15 neighbours, min-dist 0.5) over 246 Tool-category APIs (§4.4, Appendix E). Baseline / source benchmark — ToolBench (Qin et al., 2023c). `[not stated]` for any training-data/budget figures not reported.

## Other

- **Headline result**: With the virtual API server, SoPR stays effectively flat as 50% of real APIs are manually taken down — e.g. gpt-4-turbo + DFS averaged over all six groups: 0% down = 73.2±1.1, 50% down = 74.2±1.3 (averaged across groups; Table 12, §4.2) — versus the large SoPR collapse on raw ToolBench under the same perturbation (Figure 4, §2.3). Human Turing test judges simulated APIs to act *more* like real responses than real APIs on the Overall dimension, with a large tie proportion (§4.3, Figure 8); 90% of simulated outputs are deemed to reasonably follow their documentation (§4.3).
- **Limit / failure modes** (§Limitations): (1) Cost — using GPT-4 as both evaluator and simulator backbone is expensive. (2) Backbone drift — GPT-4 may be upgraded under the same version label, changing simulation behaviour; the authors argue an open-source trained LLM is the "ultimate solution" but state current open-source models are not performant enough. (3) Cache longevity — high hit rates hold for explored methods but whether the cache stays effective for future methods is uncertain; they plan slow continuous cache updates. Separately, evaluation still depends on a closed-source GPT-4 judge (§4.6, Table 8: GPT-3.5 accuracies all <70%).
