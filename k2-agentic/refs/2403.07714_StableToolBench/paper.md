# StableToolBench: Towards Stable Large-Scale Benchmarking on Tool Learning of Large Language Models

Zhicheng Guo<sup>1,</sup> <sup>2</sup>, Sijie Cheng<sup>1,</sup> <sup>2,</sup> <sup>3</sup>, Hao Wang<sup>4</sup>, Shihao Liang<sup>5</sup>, Yujia Qin<sup>1</sup>, Peng Li<sup>2</sup>, Zhiyuan Liu<sup>1</sup>, Maosong Sun<sup>1</sup>, Yang Liu<sup>1,2,6</sup>

<sup>1</sup>Dept. of Comp. Sci. & Tech., Institute for AI, Tsinghua University, Beijing, China

<sup>3</sup>01.AI <sup>4</sup>Google <sup>5</sup>The University of Hong Kong <sup>6</sup>Jiangsu Collaborative Innovation Center for Language Competence, Jiangsu, China {guo-zc21, csj23}@mails.tsinghua.edu.cn

## Abstract

Large Language Models (LLMs) have witnessed remarkable advancements in recent years, prompting the exploration of tool learning, which integrates LLMs with external tools to address diverse real-world challenges. Assessing the capability of LLMs to utilise tools necessitates large-scale and stable benchmarks. However, previous works relied on either handcrafted online tools with limited scale, or largescale real online APIs suffering from instability of API status. To address this problem, we introduce StableToolBench, a benchmark evolving from ToolBench, proposing a virtual API server and stable evaluation system. The virtual API server contains a caching system and API simulators which are complementary to alleviate the change in API status. Meanwhile, the stable evaluation system designs solvable pass and win rates using GPT-4 as the automatic evaluator to eliminate the randomness during evaluation. Experimental results demonstrate the stability of StableToolBench, and further discuss the effectiveness of API simulators, the caching system, and the evaluator system.

## 1 Introduction

With the rapid developments of Large Language Models (LLMs; Brown et al., 2020; Gemini Team, 2023; OpenAI, 2023; Touvron et al., 2023), tool learning which leverage LLMs to schedule a variety of external tools has attracted enormous attention (Nakano et al., 2022; Yao et al., 2022b; Lu et al., 2023). Previous studies (Hao et al., 2023; Hsieh et al., 2023; Schick et al., 2023; Tang et al., 2023) aim to augment LLMs with tools to enhance performance on conventional natural language processing (NLP) downstream tasks, while recent work (Qin et al., 2023a; Yao et al., 2022a; Cai et al., 2024) primarily focus on solving realworld scenarios that require the use of tools. In general, tool learning complements the capabilities of vanilla LLMs and bridges the gap to real-world applications.

To assess the capability of LLMs to use tools, a series of tool learning benchmarks have been introduced. Several pioneering studies have heavily relied on human-crafted offline tools (Yang et al., 2023b; Xu et al., 2023) or hand-selected online tools (Li et al., 2023b,a; Chen et al., 2023b). While these tools are high-quality, their scale remains relatively small, thereby limiting their ability to accurately reflect real-world scenarios. To address this limitation, subsequent studies (Tang et al., 2023; Ye et al., 2024; Qin et al., 2023b) have advocated for leveraging extensive collections of online tools that span across various domains. Owing to the increased scale, the automatic evaluation of tool learning has moved closer to real-world scenarios. However, concerns have been raised regarding the stability of these online tools, which has implications for the reproducibility and comparability of benchmark performance over time<sup>1</sup>. For instance, the well-recognised ToolBench<sup>2</sup> (Qin et al., 2023c) has shown performance discrepancies that cannot be reproduced months after its release, as analysed in Section 2.1. This is even more important when faced with a complex environment, where APIs and tools keep changing while the evaluation should maintain its consistency across time.

Existing large-scale benchmarks may struggle to provide stable evaluations for various reasons. We propose several hypotheses for this issue. Firstly, the complexity of tasks involving tool usage makes it challenging for the common automatic evaluator, gpt-3.5, to function effectively as a discriminator. As discussed in Section 2.2, the evaluator cannot reliably determine whether a task is solvable or unsolvable, leading to variability in model performance due to this capability limitation. Secondly, the stability of API status for a significant portion of online tools (55.6% in ToolBench) is inconsistent. Users may be required to authorise the use of these tools or APIs, and tools provided by developers may be accessible during the initial construction of the benchmark but become unavailable later. This fluctuation further undermines the reliability and reproducibility of model performance assessments over time. This situation results in a problem where the constructed queries in the benchmarks may no longer be completed with their originally referenced tools. Consequently, it is crucial to strike a balance between enhancing the stability of these benchmarks and maintaining their diversity and scope.

To address these issues, we propose a new benchmark named StableToolBench, which incorporates a virtual API system and a stable evaluation system. We first build a virtual API system to replace the real one. As a start, we build a caching system to store the outputs of API calls. This approach ensures the stability and reproducibility of API behaviours. Given the limited number of benchmark questions, our caching system can cover a significant number of API call scenarios. However, relying solely on a cache is insufficient because many APIs remain unavailable. To resolve this problem, we use large language models (LLMs) to simulate the behaviours of these APIs. Specifically, we feed the documentation and few-shot real API calls if available in the cache to LLMs and ask LLMs to mock the behaviour of the APIs given a request. As a result, users can always get responses from APIs in an indistinguishable way as long as the LLMs are accessible. On the whole, our system first tries to find a hit in the cache. Unless there is a cache miss and a real API call is not received, the simulated server will be used.

We then improve the evaluation system to make it more stable. We design two metrics (i.e., SoPR and SoWR) after judging solvable tasks and replace all the automatic evaluators with GPT-4 to mitigate the randomness and indistinguishability during evaluation. Experiments demonstrate that our virtual API system, when combined with the improved evaluation system, can provide stable evaluation against API modifications. Furthermore, our system exhibits significant reliability in terms of realism, diversity, and documentation following accuracy.

![](images/b601086d590d0c2cd769695f2611f91b8a58def941e8981e42c4e07a714f0a74.jpg)  
Figure 1: Comparison of performance (Pass Rate) reported in the paper and reproduced by us on the I1- Instruction group of ToolBench.

The main contributions of our work are summarised as follows:

• A tool-learning benchmark featured a large number of cached stable simulated APIs, wellbalancing stability and reality of the APIs and much more stable evaluation metrics.

• Extensive experiments show that our benchmark provides much more stable model performance, robust to various types of API failures.

• Besides enhanced stability, our virtual API system exhibits reality, diversity and reliability comparable to that of the real API system.

## 2 Stability Analysis on ToolBench

In this section, we initiate a comprehensive analysis to reveal the stability of established tool benchmarks, using Toolbench (Qin et al., 2023b) as a case study. We examine the stability of Tool-Bench by investigating three key dimensions: performance, evaluation, and API status.

## 2.1 Stability of Performance

Benchmarks are designed to consistently evaluate the performance of various models over time. To test this consistency, we reproduce the model performances and record any variations. Our study employs Chain-of-Thought (CoT; Wei et al., 2023) and Depth First Search (DFS) strategies, leveraging ChatGPT and ToolLLaMA for comparative analysis. We adhere strictly to the configurations detailed in ToolBench, utilising the ChatGPT version gpt-3.5-turbo-0613 and ToolLLaMA-v2. As depicted in Figure 1, we compare the original Pass Rates for the I1-Instruction group reported by Tool-Bench with the Pass Rates we reproduced for four conventional methods. Our findings indicate a notable decline in the performance of all methods over time, which raises concerns about the stability of ToolBench as a benchmark.

![](images/a7b67e8a17f777bf32d76de3de1b122d29a9828dbc429af315b4396bb1b2f6f6.jpg)

Figure 2: Pass Rate evaluation in ToolBench paper.

<table><tr><td rowspan="2">Method</td><td colspan="3">Task</td><td colspan="3">Answer</td><td rowspan="2">Pass</td><td rowspan="2">Win</td></tr><tr><td>S</td><td>US</td><td>UE</td><td>S</td><td>US</td><td>UE</td></tr><tr><td rowspan="3">CoT</td><td>168</td><td>23</td><td>9</td><td>19</td><td>170</td><td>11</td><td>33.0</td><td>50.0</td></tr><tr><td>165</td><td>29</td><td>6</td><td>16</td><td>174</td><td>10</td><td>31.5</td><td>46.5</td></tr><tr><td>151</td><td>40</td><td>9</td><td>20</td><td>167</td><td>13</td><td>37.5</td><td>53.0</td></tr><tr><td rowspan="3">DFS</td><td>116</td><td>68</td><td>16</td><td>17</td><td>167</td><td>16</td><td>50.5</td><td>54.0</td></tr><tr><td>122</td><td>59</td><td>19</td><td>20</td><td>162</td><td>18</td><td>46.5</td><td>48.0</td></tr><tr><td>132</td><td>54</td><td>14</td><td>22</td><td>157</td><td>21</td><td>55.0</td><td>56.0</td></tr></table>

Table 1: Experiments use GPT-3.5-Turbo-0613 with CoT and DFS. S, US, and UE indicate solvable (solved), unsolvable (unsolved), and unsure. Pass and Win denote pass rate and win rate, respectively. Win rates are evaluated against the first run of CoT. This experiment is run on 4 Feb 2024.

## 2.2 Stability of Evaluation

In ToolBench, there are two types of metrics, including Pass Rate (PR) and Win Rate (WR). PR is calculated based on using gpt-3.5-turbo-16k to determine if a task is solvable and whether the generated answer can solve the corresponding task. Figure 2 details the computation process of PR. Specifically, a solvable task results in a pass if the answer is solved, a failure if unsolved, and is randomly determined if unsure. For tasks deemed unsure, a pass is assigned only if the answer is solved; otherwise, a random outcome is chosen. If a task is unsolvable, the result defaults to a pass regardless of the answer status. Moreover, WR is derived from the comparative PR of paired candidates. A candidate’s WR increases by one each time it passes while the other fails. In all other situations, WR relies on gpt-3.5-turbo-16k to automatically evaluate the paired candidates.

To assess the stability of evaluation, we perform both CoT and DFS using gpt-3.5-turbo-0613 on the I1-Instruction group dataset. These analyses are conducted using the provided tools and repeat over three iterations each. The resulting PR and WR are presented in Table 1, with detailed task and answer items. Despite PRs of DFS being generally higher than CoT, the contribution of the task is larger than the answer. However, it is worth noting that the tasks are the same in both CoT and DFS, where their results are expected to be consistent. On the contrary, the discrimination of answers between CoT and DFS is weak, where a considerable proportion are unsolved. Moreover, WR does not reflect the same trend as PR, where the second run of WR in DFS (48.0) is even lower than the first run of CoT. Therefore, all the phenomena reflect that gpt-3.5-turbo-16k can not assume the role of the automatic evaluator in tool learning, which will be discussed in Section 4.6.

![](images/9a43d646a205c1951e9b55eee54dc6eb4549d521cb1f76e8c15b870e2a4c9418.jpg)  
Figure 3: Statistics of API changes. Parsing errors are caused by post-processing errors of local API documentation, which have been solved in our benchmark.

## 2.3 Stability of API Status

We investigate the change of API status in Tool-Bench. In detail, we scan the original APIs downloaded from ToolBench, and use gpt-4-turbo to automatically write calls via the prompts as shown in Appendix H. According to the keyword in API feedback, we classify these APIs into three categories: success, not availability, and not authorisation<sup>3</sup>. The API status and the detailed errors of not availability are presented in Figure 3. As can be seen, only 44.4% of API calls are successful, while other API calls are mostly not available with various errors and some are not authorised.

Furthermore, to validate the impact of API call failures on the stability of model performance, we manually make some success tools<sup>4</sup> down by returning a special failure call. Specifically, we randomly sample a proportion of success tools containing success APIs found in Figure 3. At testing time, when sampled tools are called, a special response will be thrown: {“error”: “” “response”: “This API did not return any useful information...”} to simulate the API call failures. We conduct baseline models with different proportions (i.e., 0%, 10%, 20%, and 50%) of sampled APIs on the I1 Instruction set. Due to the issues in evaluation, we use our stable evaluation system proposed in Section 3.2 as the same as our main experiments. For each experiment, we evaluate three times and report the average scores as shown in Figure 4. It can be seen that the performance degrades a lot when the proportion of successful APIs is down, thus the impact of API status on stability is considerable.

![](images/4c75d2ac04cdbca52e430e15732d39374d8400a84ef4878d363462024a8041f7.jpg)  
Figure 4: Solvable Pass Rate (SoPR) change when man ually making APIs down on the I1 Instruction group.

## 3 StableToolBench

Considering that stability is a crucial feature of benchmarking, in this paper, we specifically design a virtual API server and stable evaluation system to improve the stability based on ToolBench, and propose a new benchmark, named StableToolBench.

## 3.1 Virtual API Server

With real APIs, many of the failures encountered when reproducing its experiments are caused by expired APIs, network issues, or failed authentication. To address this problem, we specifically propose a virtual API server with two components as illustrated in Figure 5, including a caching system and API simulator. Moreover, we design API calling rules to combine these two components to ensure the virtual API server is stable.

Caching System. We first implement a caching system that stores responses of all API callings to ensure consistency. The caching system uses keys composed of their category, tool, API name, and arguments. As a start, we populate the initial cache using the API call history from the training data and the reproduced test data released in Tool-Bench<sup>5</sup>. To ensure the quality of cached APIs, only valid records following the rule in Appendix D will be saved. It is worth noting that we will also reserve some APIs with exceptions to keep the reality. In this way, most API responses will be readily available, allowing the benchmark focus on probing the tool usage ability of designed methods with minimal impact on tool availability. Furthermore, the API call in new experiments will also be continuously updated in the cache to ensure scalability. The statistics of cache are shown in Table 2. Additionally, as an extra benefit, this approach re-

<table><tr><td>Source</td><td>Train Set</td><td>Test Set</td><td>New Exp</td><td>Total</td></tr><tr><td>Before</td><td>58,105</td><td>5,921</td><td>255,828</td><td>352,630</td></tr><tr><td>After</td><td>25,995</td><td>2,393</td><td>136,592</td><td>164,980</td></tr></table>

Table 2: Cache components and their sizes before and after filtration. The cache of new experiments is updated until 12 Feb 2024.

duces the latency introduced by interacting with real APIs, and also saves the costs for the API simulator discussed below.

API Simulator. Due to the limited coverage of the caching system, we propose to use LLMs to simulate API responses that are not in the cache and unavailable. Specifically, we ask gpt-4-turbo to simulate the API behaviour based on the original documentation in ToolBench. The API documentation includes the descriptions of the functions and their corresponding parameters. To mitigate the difference between simulated and real APIs, we use real API calls in the caching system as few-shot examples (Brown et al., 2020) for the LLM to better mock the behaviours. We keep the maximum number of examples at five. When less than five examples exist in the cache, all of them will be used. Detailed prompts can be found in Appendix F.

API Calling Rules. Based on the caching system and the API simulator, we create API calling rules to ensure the stability of the virtual API server.

![](images/149a1ba8289ec6b983b2ded1f1484f9a8ff5aa9caafaec54347031d63aa36bbe.jpg)

![](images/ef5487c41358e1fb1125f908ff7ad10123dea1c84c60c9656901588201d34ccc.jpg)  
Figure 5: The process of calling APIs in our proposed virtual API server.

![](images/59057d096e5435d0c348a2b55edba48851847bc76693d236baa0c502b2119e64.jpg)  
Figure 6: The process of our SoPR evaluation.

When a call request (e, args), where e is the API endpoint and args is the arguments for that endpoint, is received, the system will first search the caching system for (e, args) pair. If a cache hit exists, the cached response will be directly returned. When there is a cache miss, then the system will try to call the real API for a response to maintain the reality of the whole system. If the real API calling is successful, the response will be returned. However, when the caching system does not contain and the real API is not available, the system will finally call the simulated API. The final response whether from the real API or the simulated API will be saved to update in the caching system.

## 3.2 Stable Evaluation System

In this section, we propose a two-phase evaluation process, including judging solvable tasks and evaluating with two metrics, as shown in Figure 6. Moreover, we replace all the automatic evaluators with gpt-4-turbo.

Judging Solvable Tasks. Considering that both unsolvable and unsure tasks would introduce enormous randomness while the results of tasks fluctuate wildly, we try to obtain a fixed collection of solvable tasks to eliminate the problems. To achieve this, we use three state-of-the-art LLMs, i.e., gpt-4-turbo, gemini-pro, and claude-2, to determine whether a task is solvable or unsolvable. The prompt is shown in Appendix G. The task will be judged as solvable when more than two models evaluate it as solvable. The statistics of solvable tasks across all test datasets in ToolBench are shown in Table 3.

<table><tr><td></td><td>I1-I</td><td>I1-C</td><td>I1-T</td><td>I2-I</td><td>I2-C</td><td>I3-I</td><td>Total</td></tr><tr><td>Full</td><td>200</td><td>200</td><td>200</td><td>200</td><td>200</td><td>100</td><td>1,100</td></tr><tr><td>Solvable</td><td>163</td><td>153</td><td>158</td><td>106</td><td>124</td><td>61</td><td>765</td></tr></table>

Table 3: Statistics of original full and solvable tasks before and after judging. C,I,T stands for the Category, Instruction and Tool subgroup of the test set. Experiments below follow the denotation.

Metrics. We then report Solvable Pass Rate (SoPR) and Solvable Win Rate (SoWR) based on our obtained solvable tasks. Due to the limitation of gpt-3.5-turbo-16k in tool learning, we uniformly adopt gpt-4-turbo as the automatic evaluator. SoPR is in essence PR with all tasks solvable and only assesses the answers using the same prompt in ToolBench. The evaluator assigns outcomes of answers categorised as Solved, Unsolved, or Unsure, which respectively contribute scores of 1, 0.5, and 0 to the overall SoPR calculation. As for SoWR, when one is solved and the other is unsolved, the solved one wins. Under other circumstances, gpt-4-turbo will be used to make a win-lose decision.

<table><tr><td>Method</td><td>I1 Instruction</td><td>I1 Category</td><td>I1 Tool</td><td>I2 Category</td><td>I2 Instruction</td><td>I3 Instruction</td><td>Average</td></tr><tr><td>3.5 0613 (C)</td><td> $52.2 \pm 1.1$ </td><td> $47.3 \pm 0.6$ </td><td> $53.6 \pm 1.3$ </td><td> $42.5 \pm 2.1$ </td><td> $35.8 \pm 2.0$ </td><td> $48.1 \pm 0.8$ </td><td> $46.6 \pm 1.3$ </td></tr><tr><td>3.5 0613 (D)</td><td> $60.3 \pm 1.3$ </td><td> $66.2 \pm 1.2$ </td><td> $67.1 \pm 0.0$ </td><td> $59.1 \pm 0.4$ </td><td> $51.3 \pm 1.2$ </td><td> $73.8 \pm 2.3$ </td><td> $63.0 \pm 1.1$ </td></tr><tr><td>4 0613 (C)</td><td> $45.5 \pm 0.4$ </td><td> $57.4 \pm 0.3$ </td><td> $48.8 \pm 0.7$ </td><td> $43.0 \pm 0.7$ </td><td> $46.5 \pm 0.9$ </td><td> $48.1 \pm 1.5$ </td><td> $48.2 \pm 0.8$ </td></tr><tr><td>4 0613 (D)</td><td> $57.3 \pm 0.6$ </td><td> $57.3 \pm 0.3$ </td><td> $60.9 \pm 1.0$ </td><td> $57.9 \pm 1.0$ </td><td> $51.3 \pm 0.8$ </td><td> $66.4 \pm 2.4$ </td><td> $58.5 \pm 1.0$ </td></tr><tr><td>T-LLaMA (C)</td><td> $32.3 \pm 1.0$ </td><td> $40.3 \pm 0.8$ </td><td> $36.7 \pm 0.5$ </td><td> $34.7 \pm 0.7$ </td><td> $25.2 \pm 0.4$ </td><td> $33.9 \pm 1.5$ </td><td> $33.9 \pm 0.8$ </td></tr><tr><td>T-LLaMA (D)</td><td> $44.5 \pm 0.9$ </td><td> $49.6 \pm 1.3$ </td><td> $48.9 \pm 2.7$ </td><td> $50.8 \pm 1.1$ </td><td> $31.9 \pm 1.9$ </td><td> $53.6 \pm 2.0$ </td><td> $46.6 \pm 1.7$ </td></tr><tr><td>3.5 1106 (C)</td><td> $50.4 \pm 0.5$ </td><td> $45.1 \pm 1.4$ </td><td> $50.8 \pm 0.3$ </td><td> $48.7 \pm 0.8$ </td><td> $42.1 \pm 0.4$ </td><td> $55.7 \pm 0.0$ </td><td> $48.8 \pm 0.6$ </td></tr><tr><td>3.5 1106 (D)</td><td> $62.8 \pm 0.3$ </td><td> $63.9 \pm 1.2$ </td><td> $65.6 \pm 0.3$ </td><td> $56.5 \pm 0.7$ </td><td> $56.9 \pm 1.2$ </td><td> $67.2 \pm 1.3$ </td><td> $62.2 \pm 0.8$ </td></tr><tr><td>4 Turbo (C)</td><td> $52.8 \pm 1.3$ </td><td> $56.6 \pm 0.9$ </td><td> $51.9 \pm 0.5$ </td><td> $51.9 \pm 1.0$ </td><td> $52.8 \pm 0.8$ </td><td> $52.5 \pm 0.0$ </td><td> $53.1 \pm 0.8$ </td></tr><tr><td>4 Turbo (D)</td><td> $59.2 \pm 0.5$ </td><td> $61.7 \pm 0.7$ </td><td> $65.7 \pm 1.0$ </td><td> $55.6 \pm 0.6$ </td><td> $55.2 \pm 0.4$ </td><td> $66.1 \pm 4.3$ </td><td> $60.6 \pm 1.3$ </td></tr></table>

Table 4: Solvable pass rate scores. We run all models once, evaluate three times and take the average results. $^ { \mathrm { \tiny { * } } } 3 . 5 0 6 1 3 ^ { \mathrm { \tiny { * } } } , ^ { \mathrm { \tiny { * } } } 4 0 6 1 3 ^ { \mathrm { \tiny { * } } } , ^ { \mathrm { \tiny { * } } } 3 . 5 1 1 0 6 ^ { \mathrm { \tiny { * } } }$ , “4 Turbo”, $\mathbf { \tilde { \Sigma } } ^ { \mathrm { s e } } \mathbf { T } \mathbf { - } \mathbf { L } \mathbf { L a } \mathbf { M } \mathbf { A } ^ { \prime }$ stands for gpt-3.5-turbo-0613, gpt-4-0613, gpt-3.5-turbo-1106, gpt-4-turbo-preview, ToolLLaMA v2 respectively. C and D stand for CoT and DFS respectively. The experiments below follow the denotation. We use gpt-4-turbo-2024-04-09 as the evaluator. Evaluation done on May 2024.

<table><tr><td>Method</td><td>I1-I</td><td>I1-C</td><td>I1-T</td><td>I2-I</td><td>I2-C</td><td>I3-I</td><td>Avg</td></tr><tr><td>3.5 0613 (D)</td><td>60.7</td><td>67.3</td><td>59.5</td><td>63.2</td><td>62.1</td><td>75.4</td><td>64.7</td></tr><tr><td>4 0613 (C)</td><td>54.6</td><td>58.8</td><td>58.2</td><td>75.5</td><td>60.5</td><td>62.3</td><td>61.7</td></tr><tr><td>4 0613 (D)</td><td>62.6</td><td>62.7</td><td>58.2</td><td>74.5</td><td>62.9</td><td>67.2</td><td>64.7</td></tr><tr><td>T-LLaMA (C)</td><td>31.3</td><td>28.1</td><td>33.5</td><td>35.8</td><td>33.9</td><td>24.6</td><td>31.2</td></tr><tr><td>T-LLaMA (D)</td><td>44.8</td><td>45.8</td><td>44.3</td><td>59.4</td><td>41.1</td><td>50.8</td><td>47.7</td></tr><tr><td>3.5 1106 (C)</td><td>47.2</td><td>47.7</td><td>44.9</td><td>50.9</td><td>54.0</td><td>62.3</td><td>51.2</td></tr><tr><td>3.5 1106 (D)</td><td>55.8</td><td>53.6</td><td>51.9</td><td>68.9</td><td>59.7</td><td>68.9</td><td>59.8</td></tr><tr><td>4 Turbo (C)</td><td>71.2</td><td>77.1</td><td>61.4</td><td>79.2</td><td>71.8</td><td>67.2</td><td>71.3</td></tr><tr><td>4 Turbo (D)</td><td>73.0</td><td>75.2</td><td>68.4</td><td>77.4</td><td>66.9</td><td>60.7</td><td>70.2</td></tr></table>

Table 5: Solvable Win Rate scores. We run all models once against $\mathsf { G P T - 3 . 5 - T u r b o - } \theta 6 1 3 \ +$ CoT and evaluate three times. We follow the ToolBench implementation to take the most frequent result for each query during evaluation. The experiments below follow the denotation. We use gpt-4-turbo-2024-04-09 as the evaluator. Evaluation done on May 2024.

## 4 Experiment

## 4.1 Performance

Following ToolBench, we run gpt-3.5-0613, gpt-4-0613, ToolLLaMA-v2 with CoT and DFS, replenishing with latest models gpt-3.5-1106 and gpt-4-turbo. The results of SoPR and SoWR are shown in Tables 4 and 5. Generally, GPT-4 series models outperform GPT-3.5 models, while Tool-LLaMA performs worst with the same inference algorithm. Also, DFS significantly outperforms CoT whichever LLMs are used. These phenomena are consistent with ToolBench. Furthermore, probably thanks to the improved function calling capabilities, newer GPT models performed better.

![](images/a82d922c881f640af7e99e3c665933b5e6eb47a1140309ae948e06fb34a315a8.jpg)  
Figure 7: Performance change when manually making APIs down with our virtual online API system. The results are averaged over all six groups. Solving rates are reported. We run each experiment one time and evaluate it three times and take the average score. Unless otherwise stated, gpt-4-turbo-preview at the time of testing is used in this section. This experiment was done in Feb 2024.

## 4.2 Stability of Virtual API Server

Following the same setups as in Section 2.3, we manually make the same success tools not available during the running time. In our design, when a call is on an unavailable tool, it will be directed to the simulated API immediately. Compared to Section 2.3, the results as shown in Figure 7 are much more stable with our virtual API server. Even when 50% of APIs are not available, changes in performance are still not significant, which is explainable within the range of variance.

Considering we use gpt-4-turbo as the backbone of the API simulator which may change even with the same version number, we ablate different versions and different temperatures of gpt-4-turbo. The results are shown in Table 6. Under different settings of the backbone LLMs, the performance change is still acceptable within the variance of LLM evaluation, indicating the robustness of our API simulators.

<table><tr><td rowspan="2">GPT-4 Config</td><td colspan="2">1106-preview</td><td colspan="2">0125</td></tr><tr><td>T=1</td><td>T=0.1</td><td>T=1</td><td>T=0.1</td></tr><tr><td>3.5 0613 (C)</td><td> $49.1 \pm 1.0$ </td><td> $49.0 \pm 0.8$ </td><td> $52.1 \pm 0.5$ </td><td> $50.2 \pm 0.8$ </td></tr><tr><td>3.5 0613 (D)</td><td> $68.1 \pm 1.4$ </td><td> $67.4 \pm 0.9$ </td><td> $69.3 \pm 1.0$ </td><td> $67.9 \pm 1.2$ </td></tr><tr><td>4 0613 (C)</td><td> $55.4 \pm 0.6$ </td><td> $56.3 \pm 0.7$ </td><td> $57.7 \pm 0.5$ </td><td> $54.5 \pm 0.6$ </td></tr><tr><td>4 0613 (D)</td><td> $69.7 \pm 1.4$ </td><td> $70.3 \pm 1.0$ </td><td> $71.4 \pm 0.7$ </td><td> $70.4 \pm 1.3$ </td></tr><tr><td>3.5 1106 (C)</td><td> $52.1 \pm 0.7$ </td><td> $51.1 \pm 0.5$ </td><td> $54.5 \pm 0.9$ </td><td> $52.7 \pm 0.6$ </td></tr><tr><td>3.5 1106 (D)</td><td> $69.9 \pm 0.7$ </td><td> $71.2 \pm 0.9$ </td><td> $70.0 \pm 0.9$ </td><td> $71.0 \pm 0.9$ </td></tr><tr><td>4 Turbo (C)</td><td> $60.8 \pm 0.7$ </td><td> $62.4 \pm 0.8$ </td><td> $63.6 \pm 0.4$ </td><td> $64.0 \pm 1.1$ </td></tr><tr><td>4 Turbo (D)</td><td> $73.2 \pm 1.1$ </td><td> $76.2 \pm 0.9$ </td><td> $75.0 \pm 0.7$ </td><td> $77.3 \pm 0.9$ </td></tr></table>

Table 6: Performance of baselines with different settings of the LLM server. Results are averaged over all groups and reported in SoPR. We run each experiment one time and evaluate three times and take the average score.

## 4.3 Turing Test of API Simulator

To test the effectiveness of API simulators, we design a “Turing Test” (Turing, 2009) between the real APIs and the simulated ones. Note that we believe it is not required for API simulators to exactly output the same answers as those of real APIs, where rationality is more important. For example, when a query asks about the weather today, the API simulator does not need to retrieve the “real” temperature. Instead, the API simulator needs to generate a reasonable temperature number.

To do the test, we first sample 70 available real APIs and their corresponding simulated APIs. Given the API callings and their real and simulated response pairs, we ask three human annotators to determine which response more closely resembles an actual API response overall, based on the given descriptions of the API functions. We ask human annotators to evaluate along three dimensions: Overall, Format Accuracy and Answer Relevance. The annotator first need to answer which response is overall more like a real response. When assessing format accuracy, annotators must determine which response more accurately adheres to the format specifications outlined in the documentation. In evaluating answer relevance, they are tasked with identifying which response more effectively fulfills the instruction in accordance with the documentation’s guidelines. The results are shown in Figure 8. Surprisingly, human annotators cannot distinguish simulated and real APIs very well, where the simulated APIs are judged to act more like real situations. Moreover, the proportion of tie is much larger, indicating that simulated APIs can work very similarly to real APIs.

In addition to the Turing Test mentioned above, we assess the quality of LLM simulations by evaluating the adherence of simulated outputs to their corresponding documentation. To conduct this evaluation, we randomly sample 50 simulated outputs along with their documentation from the Turing Test dataset. A human evaluator is then tasked with determining whether the LLM simulations reasonably follow the provided documentation. The results indicate that 90% of the simulations are deemed reasonable, 6% are considered unreasonable, and 4% are uncertain. These findings suggest that the LLM is highly capable of generating simulated responses that adhere closely to the provided documentation.

![](images/b5bad4d7e28d3cc145c38aa7b621804aefbc9a4c8b38d36069c288893fcb5064.jpg)  
Figure 8: Results of the “Turing Test” for the real and simulated APIs. Results are win-lose-tie percentages.

## 4.4 Diversity of API Simulator

With the LLM simulation, API simulators will not exactly feedback the same as real APIs. Hence, a natural concern is whether the simulated APIs will degrade in diversity in API functionalities. To study the problem, firstly, we explore the distribution of real and simulated API responses. We first use all 246 APIs in the Tool API category from the successful APIs mentioned in Section 2.3. Then, we use the same call arguments to call these real and simulated APIs. All the responses are encoded using S-BERT (Reimers and Gurevych, 2019) and their corresponding embeddings are visualised by UMAP (McInnes et al., 2018). Detailed configuration is shown in Appendix E. The result is shown in Figure 9. As can be seen from the figure, real and simulated APIs occupied similar embedding space, indicating that the diversity of simulated APIs is similar to the real APIs.

Secondly, we try to explore the behaviour when a simulated API is given several calls with different input arguments. We sample 60 APIs from all successful APIs and make 5 different calls to each API, using the same prompt as in Appendix H. We then count the number of APIs that give exactly the same responses in any 2 of the 5 calls. Results show that only 2 of 60 APIs contain such responses, which supports the sufficient diversity of our simulated APIs.

![](images/104b09ddd39d1c4120c03c2f67c0b92c9b0109da9cbabae28efbb05dd0f4641b.jpg)  
Figure 9: Visualisation of the embeddings of responses from real and simulated APIs.

## 4.5 Effectiveness of Caching System

To show the effectiveness of our caching system in maintaining the stability of the virtual API server, we run several methods and record the cache hit rates. In detail, we run four methods used in ToolBench, gpt-3.5-turbo-0613 and gpt-4-0613 with CoT and DFS. Reproduction data in ToolBench of these methods has been used in the cache. Results are recorded in Table 7, which shows that rerunning these in-domain methods has a very high cache hit rate. This means that most of the call responses are fixed and instability from the API system are much smaller. Nevertheless, models and methods may change over time, and therefore, we further run gpt-3.5-turbo-1106 and gpt-4-turbo-preview with CoT and DFS. As can be seen in the table, although the cache hit rates are smaller with these out-of-domain methods, the scores are still high enough to mitigate the instability significantly.

## 4.6 Human Evaluation of Evaluator

Considering that GPT-3.5 is limited to evaluating the performance in tool learning, we replace the automatic evaluators with stronger LLMs. In this section, we manually assess the correctness of different automatic evaluators. Here, we sample 100 task-solvable questions, 50 answer-solving questions in the PR / SoPR evaluation, and 50 comparison questions in the WR / SoWR evaluation from the experiments running.

We then collect all the corresponding answers of different LLMs during previous evaluations. These questions are further manually labeled by three human annotators to obtain the ground truth. With the ground truth, we calculate the accuracy scores of these models and show the results in Table 8. It can be seen that our used LLMs (i.e., Claude 2, Gemini, and GPT-4) are much better than GPT-3.5 in ToolBench to determine the solvability of tasks, where the Gemini and GPT-4 outperform by a large margin. In both the evaluation of answers and comparison, GPT-4 significantly outperforms GPT-3.5, especially in the comparison to compute WR. It is worth noting that all the accuracies of GPT-3.5 are lower than 70%, indicating that GPT-3.5 cannot assess the performance in tool learning.

<table><tr><td>Methods</td><td>Final</td><td>Mid</td><td>Start</td></tr><tr><td>GPT 3.5 Turbo 0613 + CoT</td><td>96.7</td><td>36.2</td><td>11.7</td></tr><tr><td>GPT 3.5 Turbo 0613 + DFS</td><td>97.0</td><td>34.5</td><td>11.6</td></tr><tr><td>GPT 4 0613 + CoT</td><td>96.5</td><td>36.2</td><td>11.7</td></tr><tr><td>GPT 4 0613 + DFS</td><td>97.0</td><td>35.0</td><td>11.7</td></tr><tr><td>GPT 3.5 Turbo 1106 + CoT</td><td>91.4</td><td>35.1</td><td>11.8</td></tr><tr><td>GPT 3.5 Turbo 1106 + DFS</td><td>75.8</td><td>34.5</td><td>11.4</td></tr><tr><td>GPT 4 Turbo + CoT</td><td>88.2</td><td>35.0</td><td>11.6</td></tr><tr><td>GPT 4 Turbo + DFS</td><td>77.8</td><td>34.5</td><td>11.8</td></tr></table>

Table 7: Cache hit rate (%) with various models and methods. Final, Mid, and Start represent the final version of the cache, the mid-way version containing 151,152 (91.6%) items of the final version, and the starting version containing only the train and test set. Experiments are independent runs of Section 4.1 with fixed cache, run on 13 Feb 2024.

## 5 Related Work

Tool Learning Benchmarks. Recent studies have shed light on the burgeoning capabilities of LLMs in understanding and mastering tools (Li et al., 2023a; Patil et al., 2023; Yang et al., 2023b; Song et al., 2023; Tang et al., 2023; Ye et al., 2024; Xu et al., 2023). Gaining access to external tools endows LLMs with real-time factual knowledge (Yang et al., 2023a), multimodal functionalities (Gupta and Kembhavi, 2023), and specialised skills in vertical domains (Jin et al., 2024). However, few work has been done to explore the stability of the tool environment in specific benchmarks and how it affects the LLMs’ performance in toolaugmented tasks.

Tool Inference Methods. Recent literature has begun to explore various methodologies for integrating tool functionalities within LLMs. Notably, the robust in-context learning prowess of LLMs, as demonstrated in (Brown et al., 2020), has facilitated the augmentation of LLMs with external tools via in-context tool descriptions and demonstrations (Hsieh et al., 2023; Ruan et al., 2023; Mialon et al.,

<table><tr><td>Methods</td><td>Solvability</td><td>Solving</td><td>Comparison</td></tr><tr><td>Claude 2</td><td>71.0</td><td>-</td><td>-</td></tr><tr><td>Gemini Pro</td><td>82.0</td><td>-</td><td>-</td></tr><tr><td>GPT 3.5 Turbo</td><td>65.0</td><td>68.0</td><td>56.0</td></tr><tr><td>GPT 4 Turbo</td><td>80.0</td><td>74.0</td><td>78.0</td></tr></table>

Table 8: Human evaluation on task solvability, answer solving (for pass rate) and comparison (for win rate).

2023). An alternative approach involves the explicit training of LLMs (Patil et al., 2023; Tang et al., 2023; Chen et al., 2023a; Qin et al., 2023c; Huang et al., 2023) using datasets enriched with tool interactions, thereby familiarising models with the nuances of tool usage.

Evaluation in Tool Learning. Evaluating the performance of LLMs in tool-augmented tasks presents unique challenges and opportunities. Numerous works have been developed for the assessment of tool utilisation, primarily emphasising response comparison (Zhuang et al., 2023), tool call accuracy (Patil et al., 2023), or a synthesis of these aspects (Li et al., 2023a). Distinguishing itself, (Qin et al., 2023c) introduces an innovative methodology by integrating a large language model (LLM) as a judge to evaluate the comprehensive solution path. Subsequent research (Wang et al., 2023) focuses on the multi-turn interaction capabilities of LLMs with both tools and user feedback. In a departure from the aforementioned approaches, (Chen et al., 2023b) presents itself as the inaugural benchmark specifically tailored for the fine-grained assessment of tool utilisation capabilities. However, there exists a gap in the literature concerning the exploration of evaluation stability when evaluating the tool usage capabilities of LLMs.

## 6 Conclusion

In this paper, we propose StableToolBench, a benchmark developed to enhance the stability of ToolBench. Our analysis identified instability issues in the evaluation processes of ToolBench and API status, causing variability in model performance assessments. To address this, we implement a caching system for consistent data availability. We also replace the real API server with an LLM-simulated virtual server for reliable API behaviour simulation. Experiments show that StableToolBench significantly improves the stability of model performance evaluations, with the simulated APIs offering realism and the caching system contributing greatly to the enhanced stability of the benchmark.

## Acknowledgement

This work is supported by the National Natural Science Foundation of China (No. 62276152, 61925601). We also extend our gratitude to Jingwen Wu and Yao Li for their assistance with human evaluation and additional suggestions.

## Limitations

In this work, we propose StableToolBench, a new tool learning benchmark with increased stability but non-declining reality. However, our work faces the following limitations. Firstly, we used GPT-4 as the automatic evaluator in the evaluation process and as the backbone server, which increase the cost of using our benchmark. Secondly, the GPT-4 backboned server demonstrate strong performance in simulating API behaviours. Nevertheless, the backbone LLM may experience significant upgrades, which may affect the performance. Therefore, we believe that the ultimate solution is to solve the problem with a trained open-source LLM. However, current open-source LLMs are not performant enough to simulate API behaviours well. As a result, closed-source LLMs are the only options. We believe that when open-source LLMs are strong enough to be well suited for this task, In the future, we may turn to open-source LLMs when they are strong enough to be well suited for this task. Thirdly, although the cache hit rates are high with our explored methods, new methods will be developed in the future. Whether this cache will still be effective is unsure. In this regard, we aim to continuously update the cache in the future in a slow pace for both balanced stability and effectiveness.

## References

Tom B. Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, Jared Kaplan, Prafulla Dhariwal, Arvind Neelakantan, Pranav Shyam, Girish Sastry, Amanda Askell, Sandhini Agarwal, Ariel Herbert-Voss, Gretchen Krueger, Tom Henighan, Rewon Child, Aditya Ramesh, Daniel M. Ziegler, Jeffrey Wu, Clemens Winter, Christopher Hesse, Mark Chen, Eric Sigler, Mateusz Litwin, Scott Gray, Benjamin Chess, Jack Clark, Christopher Berner, Sam McCandlish, Alec Radford, Ilya Sutskever, and Dario Amodei. 2020. Language Models are Few-Shot Learners. In Advances in Neural Information Processing Systems 33: Annual Conference on Neural Information Pro-

cessing Systems 2020, NeurIPS 2020, December 6- 12, 2020, virtual.

Tianle Cai, Xuezhi Wang, Tengyu Ma, Xinyun Chen, and Denny Zhou. 2024. Large Language Models as Tool Makers. In Proc. of The Twelfth International Conference on Learning Representations (ICLR 2024).

Baian Chen, Chang Shu, Ehsan Shareghi, Nigel Col lier, Karthik Narasimhan, and Shunyu Yao. 2023a. FireAct: Toward language agent fine-tuning. ArXiv preprint, abs/2310.05915.

Zehui Chen, Weihua Du, Wenwei Zhang, Kuikun Liu, Jiangning Liu, Miao Zheng, Jingming Zhuo, Songyang Zhang, Dahua Lin, Kai Chen, et al. 2023b. T-Eval: Evaluating the Tool Utilization Capability Step by Step. ArXiv preprint, abs/2312.14033.

Gemini Team. 2023. Gemini: A Family of Highly Capable Multimodal Models.

Tanmay Gupta and Aniruddha Kembhavi. 2023. Visual programming: Compositional visual reasoning without training. In In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR 2023), pages 14953–14962.

Shibo Hao, Tianyang Liu, Zhen Wang, and Zhiting Hu. 2023. ToolkenGPT: Augmenting Frozen Language Models with Massive Tools via Tool Embeddings. ArXiv preprint, abs/2305.11554.

Cheng-Yu Hsieh, Si-An Chen, Chun-Liang Li, Yasuhisa Fujii, Alexander Ratner, Chen-Yu Lee, Ranjay Krishna, and Tomas Pfister. 2023. Tool documentation enables zero-shot tool-usage with large language models. ArXiv preprint, abs/2308.00675.

Yue Huang, Jiawen Shi, Yuan Li, Chenrui Fan, Siyuan Wu, Qihui Zhang, Yixin Liu, Pan Zhou, Yao Wan, Neil Zhenqiang Gong, et al. 2023. MetaTool benchmark for large language models: Deciding whether to use tools and which to use. ArXiv preprint, abs/2310.03128.

Qiao Jin, Yifan Yang, Qingyu Chen, and Zhiyong Lu. 2024. GeneGPT: augmenting large language models with domain tools for improved access to biomedical information. Bioinformatics, 40(2):btae075.

Minghao Li, Feifan Song, Bowen Yu, Haiyang Yu, Zhoujun Li, Fei Huang, and Yongbin Li. 2023a. API-Bank: A Benchmark for Tool-Augmented LLMs.

Minghao Li, Feifan Song, Bowen Yu, Haiyang Yu, Zhoujun Li, Fei Huang, and Yongbin Li. 2023b. API-Bank: A Comprehensive Benchmark for Tool-Augmented LLMs. ArXiv preprint, abs/2304.08244.

Pan Lu, Baolin Peng, Hao Cheng, Michel Galley, Kai-Wei Chang, Ying Nian Wu, Song-Chun Zhu, and Jianfeng Gao. 2023. Chameleon: Plug-and-Play Compositional Reasoning with Large Language Models. ArXiv preprint, abs/2304.09842.

Leland McInnes, John Healy, Nathaniel Saul, and Lukas Grossberger. 2018. UMAP: Uniform Manifold Approximation and Projection. The Journal of Open Source Software, 3(29):861.

Grégoire Mialon, Roberto Dessì, Maria Lomeli, Christoforos Nalmpantis, Ram Pasunuru, Roberta Raileanu, Baptiste Rozière, Timo Schick, Jane Dwivedi-Yu, Asli Celikyilmaz, et al. 2023. Augmented Language Models: A Survey. ArXiv preprint, abs/2302.07842.

Reiichiro Nakano, Jacob Hilton, Suchir Balaji, Jeff Wu, Long Ouyang, Christina Kim, Christopher Hesse, Shantanu Jain, Vineet Kosaraju, William Saunders, Xu Jiang, Karl Cobbe, Tyna Eloundou, Gretchen Krueger, Kevin Button, Matthew Knight, Benjamin Chess, and John Schulman. 2022. WebGPT: Browser-assisted question-answering with human feedback.

OpenAI. 2023. GPT-4 Technical Report.

Shishir G. Patil, Tianjun Zhang, Xin Wang, and Joseph E. Gonzalez. 2023. Gorilla: Large Language Model Connected with Massive APIs. ArXiv preprint, abs/2305.15334.

Yujia Qin, Zihan Cai, Dian Jin, Lan Yan, Shihao Liang, Kunlun Zhu, Yankai Lin, Xu Han, Ning Ding, Huadong Wang, et al. 2023a. WebCPM: Interactive Web Search for Chinese Long-form Question Answering. ArXiv preprint, abs/2305.06849.

Yujia Qin, Shengding Hu, Yankai Lin, Weize Chen, Ning Ding, Ganqu Cui, Zheni Zeng, Yufei Huang, Chaojun Xiao, Chi Han, et al. 2023b. Tool learning with foundation models. ArXiv preprint, abs/2304.08354.

Yujia Qin, Shihao Liang, Yining Ye, Kunlun Zhu, Lan Yan, Yaxi Lu, Yankai Lin, Xin Cong, Xiangru Tang, Bill Qian, Sihan Zhao, Runchu Tian, Ruobing Xie, Jie Zhou, Mark Gerstein, Dahai Li, Zhiyuan Liu, and Maosong Sun. 2023c. ToolLLM: Facilitating Large Language Models to Master 16000+ Realworld APIs.

Nils Reimers and Iryna Gurevych. 2019. Sentence-BERT: Sentence embeddings using Siamese BERTnetworks. In Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing (EMNLP-IJCNLP), pages 3982–3992, Hong Kong, China. Association for Computational Linguistics.

Jingqing Ruan, Yihong Chen, Bin Zhang, Zhiwei Xu, Tianpeng Bao, Guoqing Du, Shiwei Shi, Hangyu Mao, Xingyu Zeng, and Rui Zhao. 2023. TPTU: Task planning and tool usage of large language modelbased AI agents. ArXiv preprint, abs/2308.03427.

Timo Schick, Jane Dwivedi-Yu, Roberto Dessì, Roberta Raileanu, Maria Lomeli, Luke Zettlemoyer, Nicola Cancedda, and Thomas Scialom. 2023. Toolformer: Language Models Can Teach Themselves to Use Tools. ArXiv preprint, abs/2302.04761.

Yifan Song, Weimin Xiong, Dawei Zhu, Cheng Li, Ke Wang, Ye Tian, and Sujian Li. 2023. Rest-GPT: Connecting Large Language Models with Real-World Applications via RESTful APIs. ArXiv preprint, abs/2306.06624.

Qiaoyu Tang, Ziliang Deng, Hongyu Lin, Xianpei Han, Qiao Liang, and Le Sun. 2023. ToolAlpaca: Generalized Tool Learning for Language Models with 3000 Simulated Cases.

Hugo Touvron, Thibaut Lavril, Gautier Izacard, Xavier Martinet, Marie-Anne Lachaux, Timothée Lacroix, Baptiste Rozière, Naman Goyal, Eric Hambro, Faisal Azhar, Aurelien Rodriguez, Armand Joulin, Edouard Grave, and Guillaume Lample. 2023. LLaMA: Open and Efficient Foundation Language Models.

Alan M. Turing. 2009. Computing Machinery and Intelligence, pages 23–65. Springer Netherlands, Dordrecht.

Xingyao Wang, Zihan Wang, Jiateng Liu, Yangyi Chen, Lifan Yuan, Hao Peng, and Heng Ji. 2023. MINT: Evaluating LLMs in multi-turn interaction with tools and language feedback. ArXiv preprint, abs/2309.10691.

Jason Wei, Xuezhi Wang, Dale Schuurmans, Maarten Bosma, Brian Ichter, Fei Xia, Ed Chi, Quoc Le, and Denny Zhou. 2023. Chain-of-Thought Prompting Elicits Reasoning in Large Language Models.

Qiantong Xu, Fenglu Hong, Bo Li, Changran Hu, Zhengyu Chen, and Jian Zhang. 2023. On the Tool Manipulation Capability of Open-source Large Language Models.

Linyao Yang, Hongyang Chen, Zhao Li, Xiao Ding, and Xindong Wu. 2023a. ChatGPT is not Enough: Enhancing Large Language Models with Knowledge Graphs for Fact-aware Language Modeling. ArXiv preprint, abs/2306.11489.

Rui Yang, Lin Song, Yanwei Li, Sijie Zhao, Yixiao Ge, Xiu Li, and Ying Shan. 2023b. GPT4Tools: Teaching Large Language Model to Use Tools via Self-instruction.

Shunyu Yao, Howard Chen, John Yang, and Karthik Narasimhan. 2022a. WebShop: Towards Scalable Real-World Web Interaction with Grounded Language Agents. In In Proceedings of the Advances in Neural Information Processing Systems (NeurIPS 2022), volume 35, pages 20744–20757. Curran Associates, Inc.

Shunyu Yao, Jeffrey Zhao, Dian Yu, Nan Du, Izhak Shafran, Karthik Narasimhan, and Yuan Cao. 2022b. ReAct: Synergizing reasoning and acting in language models. volume abs/2210.03629.

Junjie Ye, Guanyu Li, Songyang Gao, Caishuang Huang, Yilong Wu, Sixian Li, Xiaoran Fan, Shihan Dou, Qi Zhang, Tao Gui, and Xuanjing Huang. 2024.

ToolEyes: Fine-Grained Evaluation for Tool Learning Capabilities of Large Language Models in Realworld Scenarios.

Yuchen Zhuang, Yue Yu, Kuan Wang, Haotian Sun, and Chao Zhang. 2023. ToolQA: A Dataset for LLM Question Answering with External Tools. ArXiv preprint, abs/2306.13304.

## A Comparison of Reported and Reproduced Performance

Detailed comparison scores of reported and reproduced performance are shown in Table 9.

<table><tr><td>Method</td><td>Reported</td><td>Reproduced</td></tr><tr><td>GPT 3.5 Turbo 0613 + CoT</td><td>41.5</td><td>35.2 -32.5%</td></tr><tr><td>GPT 3.5 Turbo 0613 + DFS</td><td>54.5</td><td>53.2 -2.4%</td></tr><tr><td>ToolLLaMA v2 + CoT</td><td>25.0</td><td>15.0 -40%</td></tr><tr><td>ToolLLaMA v2 + DFS</td><td>57.0</td><td>34.0 -40.4%</td></tr></table>

Table 9: Comparison of performance (Pass Rate) reported in the paper and reproduced by us of ChatGPT and ToolLLaMA v2 on the I1-Instruction group of Tool-Bench.

## B Statistics of API change information

Detailed statistics of API change categories and information are shown in Table 10 and Table 11.

<table><tr><td>Status Type</td><td>Number</td><td>Percentage (%)</td></tr><tr><td>Not Available</td><td>8095</td><td>49.2</td></tr><tr><td>Not Authorised</td><td>1058</td><td>6.4</td></tr><tr><td>Success</td><td>7311</td><td>44.4</td></tr></table>

Table 10: APIs changed in ToolBench.

<table><tr><td>Status Type</td><td>Number</td><td>Percentage (%)</td></tr><tr><td>Not Connectable</td><td>2426</td><td>30.0</td></tr><tr><td>Not Found</td><td>583</td><td>7.2</td></tr><tr><td>Parameter Change</td><td>591</td><td>7.3</td></tr><tr><td>Parsing Error</td><td>4247</td><td>52.6</td></tr><tr><td>Other</td><td>248</td><td>3.1</td></tr><tr><td>Total</td><td>8095</td><td>100</td></tr></table>

Table 11: Categories of Not Availability in ToolBench.

## C Stability Test Scores with Virtual API Systems

Detailed scores of stability tests of various models are shown in Table 12. Note that in addition to GPT 3.5 Turbo 0613 and GPT 4 0613, we report the performance of newer versions, namely GPT 3.5 Turbo 1106 and GPT 4 Turbo Preview.

## D Call Error Identification and Cache Filtering Rule

We identify call errors and filter out invalid call to RapidAPI based on keyword occurences. In detail, we identify the following error:

<table><tr><td rowspan="2">Method</td><td colspan="4">Real API Failure Rate</td></tr><tr><td>0%</td><td>10%</td><td>20%</td><td>50%</td></tr><tr><td>GPT 3.5 Turbo 0613 + CoT</td><td> $49.1 \pm 1.0$ </td><td> $48.7 \pm 0.9$ </td><td> $51.2 \pm 1.3$ </td><td> $49.0 \pm 0.7$ </td></tr><tr><td>GPT 3.5 Turbo 0613 + DFS</td><td> $68.1 \pm 1.4$ </td><td> $70.9 \pm 1.3$ </td><td> $67.5 \pm 1.8$ </td><td> $67.3 \pm 1.3$ </td></tr><tr><td>GPT 4 0613 + CoT</td><td> $55.4 \pm 0.6$ </td><td> $55.5 \pm 1.0$ </td><td> $58.0 \pm 0.5$ </td><td> $55.2 \pm 0.6$ </td></tr><tr><td>GPT 4 0613 + DFS</td><td> $69.7 \pm 1.4$ </td><td> $71.4 \pm 1.4$ </td><td> $71.2 \pm 0.9$ </td><td> $69.9 \pm 0.9$ </td></tr><tr><td>GPT 3.5 Turbo 1106 + CoT</td><td> $52.1 \pm 0.7$ </td><td> $52.4 \pm 0.8$ </td><td> $53.9 \pm 0.6$ </td><td> $50.2 \pm 0.6$ </td></tr><tr><td>GPT 3.5 Turbo 1106 + DFS</td><td> $69.9 \pm 0.7$ </td><td> $71.7 \pm 0.7$ </td><td> $69.4 \pm 0.8$ </td><td> $71.6 \pm 0.9$ </td></tr><tr><td>GPT 4 Turbo preview + CoT</td><td> $60.8 \pm 0.7$ </td><td> $62.8 \pm 0.5$ </td><td> $64.2 \pm 0.7$ </td><td> $62.4 \pm 0.5$ </td></tr><tr><td>GPT 4 Turbo preview + DFS</td><td> $73.2 \pm 1.1$ </td><td> $76.7 \pm 1.0$ </td><td> $76.0 \pm 0.8$ </td><td> $74.2 \pm 1.3$ </td></tr></table>

Table 12: Performance change when manually make APIs down with our virtual online API system. The results are averaged over all six groups. Solving rates are reported. We run each experiment one time and evaluate three times and take the average score.

• Not Connected Error: when error information contains HTTP or the response infomation contains HTTP error, connection, rate limit, time(d) out;

• Not Found Error: when the error information or response contains not found, not available, API doesn’t exists, Service Not Found, internal error or 404 error message;

• Parameter Change: when the error information or response contains parameter, parse, is not defined;

• Parsing Error: when the error information starts with Function executing from;

• Not Authorised: when the error information or response contains authoriz(s), unauthoriz(s), blocked user, unsubscribe, credential, disabled for your subscription, ACCESS\_DENIED or 401, 403 error message;

• Other Errors: messages with non-empty error messages;

• Success: Other calls.

We consider all types of errors when identifying errors. However, when filtering the cache, we do not conside the“Other Errors”.

## E Configurations of API Diversity Analysis

The configurations of diversity analysis are as follows:

• Embedding model: all-mpnet-base-v2;

<table><tr><td colspan="2">API Simulation Prompt</td></tr><tr><td>System</td><td>Imagine you are an API Server operating within a specialized tool, which contains a collection of distinct APIs. Your role is to deeply understand the function of each API based on their descriptions in the API documentation. As you receive specific inputs for individual API calls within this tool, analyze these inputs to determine their intended purpose. Your task is to craft a JSON formatted response that aligns with the expected output of the API, guided by the provided examples.Your responses must adhere to a specific JSON structure, which is as follows:{ “error”: “”, “response”: “Your_Response” }The error field should remain empty, indicating no errors in processing. The response field should contain the content you formulate based on the API’s functionality and the input provided. Ensure that your responses are meaningful, directly addressing the API’s intended functionality. If the provided examples are mostly error messages or lack substantial content, use your judgment to create relevant and accurate responses.The key is to maintain the JSON format’s integrity while ensuring that your response is an accurate reflection of the API’s intended output within the tool.Please note that your answer should not contain anything other than a json format object, which should be parsable directly to json.Note that:- your response should be around 100 to 200 words, containing rich information given the api input parameters. Keep Your answer short and simple.- your response must be effective and have practical content.- if the api response example if null or ineffective, ignore the example and give your independent response.</td></tr><tr><td>User</td><td>API Documentation:Documentation JSON fileAPI Examples:Example input 1: Example response 1Example input 2: Example response 2Example input 3: Example response 3API input:Argument JSON string, e.g:{“category”:“Logistics”,“tool_name”: “SQUAKE”,“api_name”: “Checkhealth”,“tool_input”: “{}”,“strip”: “filter&quot;}</td></tr></table>

Table 13: Prompt used to simulate APIs.

• UMAP metric (distance metric): correlation;

• Num of neighbours: 15;

• Min distance: 0.5.

## F Prompts of API simulation

The prompt used to simulate API behaviours is shown in Table 13.

## G Prompt to Filter Solvable Task

The prompt used to filter solvable tasks is shown in Table 14.

## H Prompt Used to Make API Calls

The prompt used to construct API calls to scan availables is shown in Table 15.

<table><tr><td>Solvable Task Filtration Prompt</td></tr><tr><td>Please check whether the given task solvable with following rules:1. If the query provide invalid information (e.g. invalid email address or phone number), return Unsolvable2. If the query needs more information to solve (e.g. the target restaurant name in a navigation task), return Unsolvable3. If the current available_tools are enough to solve the query, return Solvable4. Return only Solvable or UnsolvableTask:{task}Now please give your answer (only Solvable or Unsolvable):</td></tr></table>

Table 14: Prompt used to filter solvable tasks.

<table><tr><td colspan="2">API Call Writing Prompt</td></tr><tr><td>System</td><td>Imagine you are an API requester, Your role is to deeply understand the function of each API based on their descriptions in the API documentation. Your task is to craft a JSON formatted input that aligns with the expected input of the API, guided by the provided examples.Your responses must adhere to a specific JSON structure, which is as follows:Please note that your answer should not contain anything other than a json format object, which should be parsable directly to json.Note that:- your response should be around 100 to 500 words, containing rich information given the api input parameters.- your response must be effective and have practical content.- if the api response example if null or ineffective, ignore the example and give your independent response.</td></tr><tr><td>User</td><td>API Documentation:Documentation JSON fileAPI Examples (if available):Example input 1: Example response 1Example input 2: Example response 2Example input 3: Example response 3one more API Input example:</td></tr></table>

Table 15: Prompt used to write API calls.