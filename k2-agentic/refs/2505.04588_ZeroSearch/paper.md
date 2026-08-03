# ZEROSEARCH: Incentivize the Search Capability of LLMs without Searching

Hao Sun, Zile Qiao<sup>∗</sup>, Jiayan Guo<sup>∗</sup>, Xuanbo Fan, Yingyan Hou Yong Jiang, Pengjun Xie, Yan Zhang<sup>∗</sup>, Fei Huang, Jingren Zhou

Tongyi Lab , Alibaba Group

Homepage Model Datasets Code

## Abstract

Effective information searching is essential for enhancing the reasoning and generation capabilities of large language models (LLMs). Recent research has explored using reinforcement learning (RL) to improve LLMs’ search capabilities by interacting with live search engines in real-world environments. While these approaches show promising results, they face two major challenges: (1) Uncontrolled Document Quality: The quality of documents returned by search engines is often unpredictable, introducing noise and instability into the training process. (2) Prohibitively High API Costs: RL training requires frequent rollouts, potentially involving hundreds of thousands of search requests, which incur substantial API expenses and severely constrain scalability. To address these challenges, we introduce ZEROSEARCH, a novel RL framework that incentivizes the capabilities of LLMs to use a real search engine with simulated searches during training. Our approach begins with lightweight supervised fine-tuning to transform the LLM into a retrieval module capable of generating both useful and noisy documents in response to a query. During RL training, we employ a curriculum-based rollout strategy that incrementally degrades the quality of generated documents, progressively eliciting the model’s reasoning ability by exposing it to increasingly challenging retrieval scenarios. Extensive experiments demonstrate that ZEROSEARCH effectively incentivizes the search capabilities of LLMs using a 3B LLM as the retrieval module. Remarkably, a 7B retrieval module achieves comparable performance to the real search engine, while a 14B retrieval module even surpasses it. Furthermore, it gen eralizes well across both base and instruction-tuned models of various parameter sizes and is compatible with a wide range of RL algorithms.

## 1 Introduction

Large Language Models (LLMs) [35, 4, 45] have demonstrated remarkable performance across a wide range of downstream tasks, including mathematical reasoning, question answering, and code generation [38, 39, 10, 20]. However, the knowledge encoded in these models is inherently static, constrained by the scope of the data encountered during pretraining. As a result, LLMs remain prone to generating hallucinated content or outdated information [13, 33, 44], which undermines their reliability in practical applications. Therefore, it is essential to enable LLMs to access external sources of information to produce more accurate and grounded responses.

One widely adopted approach to addressing this issue is Retrieval-Augmented Generation (RAG), which incorporates external knowledge into the generation pipeline [28, 32, 29, 6, 2, 26]. Early work in this area focused on prompt-based strategies that guide LLMs through query generation, query decomposition, and multi-turn information retrieval [43, 27, 42, 16, 32, 21]. While effective, these strategies often require meticulous prompt engineering and place high demands on the model’s reasoning capabilities. To improve the efficiency, subsequent research explored supervised fine-tuning (SFT) to enhance the performance of smaller LLMs [1, 23, 12]. Further advances have focused on test-time scaling techniques [24, 15, 46, 14], such as Monte Carlo Tree Search (MCTS), which dynamically expands the search space during inference. Although promising, such methods incur significant computational overhead, posing challenges for practical deployment.

Recently, reinforcement learning (RL) has emerged as a promising strategy for further improving LLM performance by enhancing their reasoning and decision-making capabilities [8]. Notably, RLbased models such as OpenAI-o1 and DeepSeek-R1 have demonstrated substantial gains in logical inference and iterative reasoning—achieved purely through reward-driven learning, without relying on explicit step-by-step supervision [11, 8]. Within this paradigm, several studies have explored using RL to train policy models that can more effectively search for relevant information. Representative examples include Search-R1 [17], R1-Searcher [34], and ReSearch [3]. Notably, DeepResearcher [47] and WebThinker [22] introduce live interaction with commercial search engines such as Google, allowing models to train in an environment that closely mirrors real-world web search. Despite these advancements, integrating RL with real-world search scenarios presents several significant challenges: (1) Uncontrolled Document Quality: The quality of documents retrieved from live search engines is often unpredictable, introducing noise and instability into the training process. (2) Prohibitively High API Costs: RL training requires frequent rollouts, potentially involving hundreds of thousands of API calls, which incur substantial financial costs and severely limit scalability.

To address these challenges, we propose ZEROSEARCH—a novel reinforcement learning framework that enables LLMs to learn search strategies without interacting with real search engines. Our key insight is that LLMs have acquired extensive world knowledge during large-scale pretraining and are capable of generating relevant documents given a search query [43]. The primary difference between a real search engine and a simulation LLM lies in the textual style of the returned content. However, with lightweight supervised fine-tuning, even relatively small LLMs can effectively simulate the behavior of real search engines. In addition to eliminating API costs, an important advantage of using LLMs for document generation is the ability to control document quality. Specifically, during supervised fine-tuning, documents that lead to correct or incorrect answers are distinguished through prompt design, enabling the simulation LLM to learn to generate either useful or noisy documents simply by adjusting a few words in the prompt. Building on this, we introduce a curriculum rollout mechanism during training, in which the quality of the generated documents is gradually degraded over time to simulate increasingly challenging retrieval scenarios. This allows the policy model to first learn basic output formats and task requirements before progressively adapting to more challenging and noisy retrieval scenarios. More importantly, ZEROSEARCH exhibits strong scalability: increasing the number of GPUs significantly accelerates the generation throughput of the simulation LLM, thereby enabling efficient large-scale rollout. Empirical results show that even a 3B LLM used as the simulated search engine can effectively incentivize the policy model’s capabilities to utilize a real search engine. When a 7B LLM is used as the simulator, the resulting policy model achieves performance comparable to that trained with a real search engine, while a 14B simulator even leads to better performance. ZEROSEARCH is compatible with both base and instruction-tuned models of various parameter sizes, removing the need for separate supervised warm-up stages. Moreover, it integrates seamlessly with widely used RL algorithms, including REINFORCE [37], Proximal Policy Optimization (PPO) [30], and Group Relative Policy Optimization (GRPO) [31].

Our contributions can be summarized as follows:

• We propose ZEROSEARCH, a novel reinforcement learning framework that incentivizes the capability of LLMs to use real search engines without interacting with them during training.

• Through supervised fine-tuning, we transform the LLM into a retrieval module capable of generating both useful and noisy documents in response to a query. We further introduce a curriculum rollout mechanism to progressively elicit the model’s reasoning ability by exposing it to increasingly challenging retrieval scenarios.

• We conduct extensive experiments on both in-domain and out-of-domain datasets. Results show that ZEROSEARCH outperforms real search engine-based models while incurring zero API cost. Moreover, it generalizes well across both base and instruction-tuned LLMs of various parameter sizes and supports different reinforcement learning algorithms.

## 2 Related Work

## 2.1 Retrieval-Augmented Generation

Retrieval-augmented generation (RAG) enhances generation performance by integrating relevant external knowledge into the generation pipeline. Early research primarily adopted prompt-based approaches, guiding LLMs through processes such as query generation, query decomposition, and multi-turn information retrieval [43, 27, 42, 16, 32, 21]. Despite their effectiveness, these methods often require intricate prompt engineering and impose substantial demands on the model’s reasoning capabilities. To improve efficiency and reduce dependency on strong black-box LLMs, subsequent work has proposed supervised fine-tuning strategies for smaller LLMs. For instance, Self-RAG [1] employs a self-reflection mechanism, iteratively refining model outputs through predicted reflection tokens. RetroLLM [23] integrates retrieval and generation by enabling the model to directly generate fine-grained evidence from the corpus via constrained decoding. Recent advances also include test-time scaling techniques [24, 15, 46, 14], notably Monte Carlo Tree Search (MCTS), which dynamically expands the search space during inference. For example, RAG-Star [14] integrates retrieved information into a tree-based reasoning process, while AirRAG [5] employs MCTS to activate intrinsic reasoning capabilities and expand the solution space. Despite promising results, these approaches introduce significant computational overhead, limiting their practical applicability.

## 2.2 Learning to Search through Reinforcement Learning

Recently, reinforcement learning (RL) has emerged as a promising paradigm for enhancing the reasoning capabilities of LLMs [8]. Notable RL-based models such as OpenAI-o1 and DeepSeek-R1 have demonstrated remarkable capabilities in logical inference and iterative reasoning, purely driven by reward signals without explicit step-by-step supervision [11, 8]. Several studies have also explored RL techniques specifically designed to train models for effective information retrieval. For instance, Search-R1 [17] employs reinforcement learning to autonomously generate multiple search queries during step-by-step reasoning. Similarly, R1-Searcher [34] proposes a two-stage, outcome-based RL method aimed at enhancing search capabilities. ReSearch [3] leverages RL to teach models to reason through searches, entirely without supervision on intermediate reasoning steps. However, these methods usually employ static, local textual corpora such as Wikipedia and fail to capture the complexities of real-world interaction. To bridge this gap, DeepResearcher [47] and WebThinker [22] introduce direct interaction with commercial search engines such as Google, allowing training environments that closely approximate real-world search scenarios. While achieving superior performance, these real-time retrieval methods face significant challenges, including unpredictable document quality and prohibitively high API costs that adversely affect system scalability. To address these limitations, we propose ZEROSEARCH, a method leveraging an LLM to simulate real-time search, effectively removing dependence on costly, rate-limited real search APIs. Through lightweight supervised fine-tuning, ZEROSEARCH allows explicit control over document quality and implements a curriculum rollout mechanism that enhances training stability and robustness.

## 3 ZEROSEARCH

In this section, we first formalize the reinforcement learning objective without a search engine. We then detail the design of ZEROSEARCH, covering the training template, search simulation tuning, curriculum-based rollout strategy, reward design, and training algorithms.

## 3.1 Reinforcement Learning without a Search Engine

We propose a reinforcement learning framework that eliminates the need for a real search engine by leveraging an LLM to simulate the search engine. The optimization objective is formulated as:

$$
\max _ {\pi_ {\theta}} \mathbb {E} _ {x \sim \mathcal {D}, y \sim \pi_ {\theta} (\cdot | x; \pi_ {\psi})} \big [ r _ {\phi} (x, y) \big ] - \beta \mathrm{D} _ {\mathrm{KL}} \big [ \pi_ {\theta} (y \mid x; \pi_ {\psi}) \parallel \pi_ {\mathrm{ref}} (y \mid x; \pi_ {\psi}) \big ],
$$

where $\pi _ { \theta }$ is the policy model to be optimized, $\pi _ { \mathrm { r e f } }$ is the reference model, and $r _ { \phi }$ denotes the reward function. $\pi _ { \psi }$ represents the simulation LLM, whose parameters remain fixed throughout training.

![](images/21d249eb2f97bdd5cac1b997f564402102471f7fb16fcad791c28be170e0cc1e.jpg)  
Figure 1: Demonstration of PPO and GRPO training without the search engine.

## 3.2 Training Template

Answer the given question. You must conduct reasoning inside <think> and </think> first every time you get new information. After reasoning, if you find you lack some knowledge, you can call a search engine by <search> query </search>, and it will return the top searched results between <information> and </information>. You can search as many times as you want. If you find no further external knowledge needed, you can directly provide the answer inside <answer> and </answer> without detailed illustrations. For example, <answer> Beijing </answer>. Question:

Table 1: Training template. The question is appended at the end during training and inference.

In ZEROSEARCH, rather than relying on supervised fine-tuning for generation, we follow [17] and apply a multi-turn interaction template that guides the policy model through iterative reasoning and information retrieval until a final answer is reached.

As illustrated in Table 1, the interaction is divided into three distinct stages: First, the model articulates its internal reasoning within the <think>...</think> tag. Second, if additional evidence is needed, it issues a search query within the <search>...</search> tag. Finally, once sufficient information has been retrieved, the model provides its answer in the <answer>...</answer> tag. This explicit separation of reasoning, searching, and answering enforces a structured decision-making process, enhancing the model’s transparency and reliability.

## 3.3 Search Simulation Tuning

During rollout, we use the LLM to simulate a real search engine by generating documents in response to queries. A straightforward approach is to directly prompt the LLM to generate documents. However, this often results in a noticeable style gap compared to outputs from real search engines.

To bridge this gap, we propose a lightweight supervised fine-tuning (SFT) procedure. Specifically, we first collect interaction trajectories by prompting the LLM to engage with a real search engine in a multi-turn manner until a final answer is reached. From these trajectories, we extract query-document pairs and employ the LLM as the judge to independently assess whether each document contains sufficient information to answer the corresponding query. If the answer is affirmative, the document is labeled as a useful output; otherwise, it is labeled as a noisy output.

Then, we perform lightweight SFT to enhance the LLM’s ability to generate both useful and noisy outputs in response to queries. As shown in Table 2, the distinction between useful and noisy outputs can be effectively controlled by adjusting a few words in the prompt. Besides, we also incorporate the input question and its corresponding answer into the prompt to broaden the knowledge boundary of the simulation LLM. After fine-tuning, the simulation LLM is capable of generating both useful and noisy documents, enabling dynamic document quality control during rollout.

## 3.4 Rollout with Curriculum Search Simulation

```txt
You are the Google search engine.
Given a query, you need to generate five [useful / noisy] documents for the query.
The user is trying to answer the question: [question] whose answer is [ground truth].
Each document should contain about 30 words, and these documents should contain [useful / noisy] information.
Query: [query]
[Useful / Noisy] Output:
```  
Table 2: Template for Search Simulation. The useful and noisy keywords are used to control the quality of the generated documents. The input question and its ground-truth answer are also included in the prompt to help extend the simulation LLM’s knowledge coverage.

During rollout, the policy model performs interactive reasoning and generates search queries, which are fed into the simulation LLM to produce corresponding documents. To gradually increase the difficulty of training, we introduce a curriculum learning-based rollout mechanism, where the quality of the generated documents is progressively degraded over time. This is controlled by a probability function $p _ { i }$ that governs the likelihood of generating noisy documents at step i:

$$
p _ {i} = p _ {s} + \frac {b ^ {i / m} - 1}{b - 1} (p _ {e} - p _ {s})\tag{1}
$$

Here, $p _ { s }$ and $p _ { e }$ represent the initial and final noise probabilities, i and m denote the current and total number of training steps, and b is the exponential base, with a default value of 4. As training progresses, the ratio $i / m$ increases, leading to a higher $p _ { i }$ value—i.e., a greater chance of producing noisy documents. This allows the policy model to first learn basic output structures and task requirements, before gradually adapting to more challenging and noisy retrieval scenarios.

## 3.5 Reward Design

The reward signal serves as the primary supervision in the reinforcement learning process. In this work, we adopt a rule-based reward function that focuses solely on answer accuracy. During preliminary experiments, we observed that using exact match (EM) as the reward metric often led to reward hacking: the policy model tended to produce excessively long answers to increase the chance of including the correct answer. To mitigate this issue, we adopt an F1 score-based reward, which balances precision and recall, and is calculated as:

$$
r _ {\phi} (x, y) = \frac {2 \times I N}{P N + R N},
$$

where IN denotes the number of overlapping words between the prediction and the ground truth, PN is the number of words in the prediction, and RN is the number of words in the ground truth. We do not incorporate an additional reward for output format, as we observe that the model consistently produces well-formed responses without explicit supervision.

## 3.6 Training Algorithm

Our approach is compatible with a wide range of reinforcement learning algorithms, including REIN FORCE [37], Proximal Policy Optimization (PPO) [30], and Group Relative Policy Optimization (GRPO) [31], each offering distinct advantages for optimizing retrieval-augmented reasoning.

In ZEROSEARCH, the rollout sequence comprises both tokens generated by the policy model and document tokens returned by the simulation LLM. Applying the same optimization procedure uniformly across both types of tokens can lead to training instability, as the document tokens are externally generated and not directly controlled by the policy model.

To mitigate this, we introduce a loss masking mechanism for document tokens, ensuring that gradients are only computed with respect to the model’s own outputs. This strategy stabilizes the RL training process while preserving the effectiveness of retrieval-augmented generation.

## 4 Main Results

## 4.1 Datasets and Evaluation Metrics

We evaluate ZEROSEARCH on a diverse set of question answering benchmarks: (1) Single-Hop Question Answering, including NQ [19], TriviaQA [18], and PopQA [25]. (2) Multi-Hop Question Answering, including HotpotQA [41], 2WikiMultiHopQA [9], MuSiQue [36], and Bamboogle [27].

We follow [17] and adopt Exact Match (EM) as our evaluation metric. A prediction is deemed correct if its normalized form exactly matches any of the normalized ground-truth answers.

## 4.2 Baselines

To evaluate the effectiveness of ZEROSEARCH, we compare our method with the following baselines. (1) Vanilla Prompting Methods: This category includes direct prompting, Chain-of-Thought (CoT), and standard Retrieval-Augmented Generation (RAG). (2) Advanced RAG Methods: We consider RAgent [21] and Search-o1 [21], which iteratively search for relevant information. (3) RL Tuning Methods: This category includes R1 and Search-R1 [17]. In R1, the policy model is trained to perform in-depth reasoning based solely on its internal knowledge. In contrast, Search-R1 enables the policy model to interact with a real search engine multiple times during inference.

To ensure a fair comparison, we adopt the F1 score as the reward metric across all RL methods. Notably, among RL-based search baselines, we compare only with Search-R1, as it avoids complex reward design, data selection, or elaborate training pipelines. This setting allows for a direct and equitable comparison between the real search engine and our simulated search engine.

## 4.3 Experimental Setup

We conduct experiments using three model families: Qwen-2.5-7B (Base/Instruct) and Qwen-2.5-3B (Base/Instruct) [40], as well as LLaMA-3.2-3B (Base/Instruct) [7]. To simulate real-world retrieval scenarios, we utilize Google Web Search via the SerpAPI<sup>2</sup> as the external search engine. During evaluation, all methods use SerpAPI as the search engine to ensure a fair comparison. The number of retrieved documents is fixed at five across all methods to ensure a fair comparison.

For datasets, following the setup in [17], we merge the training sets of NQ and HotpotQA to create a unified dataset for all fine-tuning-based approaches. Evaluation is conducted on seven datasets to assess both in-domain and out-of-domain performance. For prompt-based baselines, we use Instruct models, as Base models typically struggle to follow task instructions. For RL-based methods, we evaluate both Base and Instruct variants to assess generality across model types.

During experimentation, we deploy the simulation server on 4 H20 GPUs and conduct RL training on another 4 H20 GPUs. To train ZEROSEARCH, we experiment with three RL algorithms: REIN-FORCE, GRPO, and PPO. Unless otherwise specified, all RL-based methods use REINFORCE as the default training algorithm. The fine-tuned Qwen-2.5-14B-Instruct model serves as the default simulated search engine across all experiments. During inference, all models interact with the real web environment via Google Web Search to ensure a fair comparison. For further implementation details, including complete hyperparameter configurations, please refer to Section F.

## 4.4 Performance

Table 3 presents a comparison between ZEROSEARCH and several baseline methods across seven datasets. Based on the results, several key observations can be drawn:

ZEROSEARCH consistently outperforms all baseline methods. This performance advantage holds for both in-domain datasets (i.e., NQ and HotpotQA) and out-of-domain datasets (i.e., TriviaQA, PopQA, 2WikiMultiHopQA, MuSiQue and Bamboogle), demonstrating the robustness of our method.

ZEROSEARCH surpasses methods that rely on real search engines. Compared to Search-R1, which utilizes the real search engine, ZEROSEARCH achieves better performance, highlighting its potential as an effective alternative to real search engines in large-scale reinforcement learning.

<table><tr><td rowspan="2">Method</td><td colspan="3">Single-Hop QA</td><td colspan="4">Multi-Hop QA</td><td></td></tr><tr><td>NQ</td><td>TriviaQA</td><td>PopQA</td><td>HotpotQA</td><td>2Wiki</td><td>MuSiQue</td><td>Bamboogle</td><td>Avg.</td></tr><tr><td colspan="9">Qwen-2.5-7B-Base/Instruct</td></tr><tr><td>Direct Answer</td><td>11.60</td><td>35.60</td><td>1.20</td><td>16.40</td><td>22.20</td><td>4.80</td><td>14.40</td><td>15.17</td></tr><tr><td>CoT</td><td>12.80</td><td>35.60</td><td>3.80</td><td>16.20</td><td>22.60</td><td>6.60</td><td>24.00</td><td>17.37</td></tr><tr><td>RAG</td><td>27.40</td><td>58.20</td><td>17.80</td><td>25.80</td><td>23.20</td><td>9.40</td><td>16.80</td><td>25.51</td></tr><tr><td>RAgent</td><td>21.20</td><td>40.20</td><td>8.80</td><td>19.60</td><td>19.60</td><td>7.60</td><td>28.00</td><td>20.71</td></tr><tr><td>Search-o1</td><td>19.40</td><td>40.60</td><td>11.40</td><td>17.00</td><td>27.00</td><td>8.60</td><td>30.40</td><td>22.06</td></tr><tr><td>R1-base</td><td>27.60</td><td>47.40</td><td>27.40</td><td>21.00</td><td>29.20</td><td>9.80</td><td>27.78</td><td>27.17</td></tr><tr><td>R1-instruct</td><td>27.00</td><td>45.80</td><td>24.20</td><td>21.60</td><td>27.80</td><td>8.40</td><td>25.00</td><td>25.69</td></tr><tr><td>Search-R1-base</td><td>43.40</td><td>61.40</td><td>54.60</td><td>31.20</td><td>37.20</td><td>18.20</td><td>30.56</td><td>39.51</td></tr><tr><td>Search-R1-inst</td><td>42.40</td><td>63.40</td><td>51.60</td><td>32.80</td><td>33.20</td><td>17.40</td><td>26.39</td><td>38.17</td></tr><tr><td>ZEROSEARCH-base</td><td>42.40</td><td>66.40</td><td>60.40</td><td>32.00</td><td>34.00</td><td>18.00</td><td>33.33</td><td>40.93</td></tr><tr><td>ZEROSEARCH-inst</td><td>43.60</td><td>65.20</td><td>48.80</td><td>34.60</td><td>35.20</td><td>18.40</td><td>27.78</td><td>39.08</td></tr><tr><td colspan="9">Qwen-2.5-3B-Base/Instruct</td></tr><tr><td>Direct Answer</td><td>12.40</td><td>30.60</td><td>5.60</td><td>16.00</td><td>19.20</td><td>4.40</td><td>16.80</td><td>15.00</td></tr><tr><td>CoT</td><td>15.00</td><td>33.60</td><td>3.60</td><td>16.20</td><td>18.00</td><td>3.60</td><td>12.80</td><td>14.69</td></tr><tr><td>RAG</td><td>31.60</td><td>58.00</td><td>15.20</td><td>24.20</td><td>23.20</td><td>8.20</td><td>15.20</td><td>25.09</td></tr><tr><td>RAgent</td><td>15.20</td><td>28.40</td><td>6.60</td><td>12.60</td><td>16.60</td><td>2.60</td><td>13.60</td><td>13.66</td></tr><tr><td>Search-o1</td><td>16.60</td><td>31.00</td><td>8.20</td><td>14.80</td><td>22.40</td><td>5.20</td><td>22.40</td><td>17.23</td></tr><tr><td>R1-base</td><td>14.20</td><td>34.80</td><td>20.80</td><td>19.60</td><td>28.40</td><td>6.40</td><td>5.56</td><td>18.54</td></tr><tr><td>R1-instruct</td><td>19.80</td><td>33.00</td><td>19.40</td><td>19.40</td><td>26.40</td><td>4.40</td><td>11.11</td><td>19.07</td></tr><tr><td>Search-R1-base</td><td>40.60</td><td>60.00</td><td>44.20</td><td>29.20</td><td>32.00</td><td>11.20</td><td>12.50</td><td>32.81</td></tr><tr><td>Search-R1-inst</td><td>35.80</td><td>55.80</td><td>26.00</td><td>33.20</td><td>26.00</td><td>7.60</td><td>12.50</td><td>28.13</td></tr><tr><td>ZEROSEARCH-base</td><td>43.00</td><td>61.60</td><td>41.40</td><td>33.80</td><td>34.60</td><td>13.00</td><td>13.89</td><td>34.47</td></tr><tr><td>ZEROSEARCH-inst</td><td>41.40</td><td>57.40</td><td>44.80</td><td>27.40</td><td>30.00</td><td>9.80</td><td>11.11</td><td>31.70</td></tr><tr><td colspan="9">LLaMA-3.2-3B-Base/Instruct</td></tr><tr><td>Direct Answer</td><td>16.20</td><td>29.60</td><td>7.40</td><td>12.60</td><td>9.20</td><td>2.00</td><td>8.00</td><td>12.14</td></tr><tr><td>CoT</td><td>26.20</td><td>44.40</td><td>2.80</td><td>16.00</td><td>10.20</td><td>5.80</td><td>21.60</td><td>18.14</td></tr><tr><td>RAG</td><td>30.00</td><td>57.60</td><td>26.40</td><td>23.40</td><td>17.60</td><td>9.60</td><td>11.20</td><td>25.11</td></tr><tr><td>RAgent</td><td>22.40</td><td>36.20</td><td>11.40</td><td>16.60</td><td>21.00</td><td>5.60</td><td>26.40</td><td>19.94</td></tr><tr><td>Search-o1</td><td>24.20</td><td>48.40</td><td>8.80</td><td>19.40</td><td>17.40</td><td>6.00</td><td>32.00</td><td>22.31</td></tr><tr><td>R1-base</td><td>28.40</td><td>44.20</td><td>30.00</td><td>22.80</td><td>28.40</td><td>7.00</td><td>11.11</td><td>24.56</td></tr><tr><td>R1-instruct</td><td>35.00</td><td>52.20</td><td>27.60</td><td>21.60</td><td>17.80</td><td>11.40</td><td>20.83</td><td>26.63</td></tr><tr><td>Search-R1-base</td><td>41.20</td><td>60.00</td><td>44.00</td><td>29.60</td><td>31.60</td><td>13.60</td><td>19.44</td><td>34.21</td></tr><tr><td>Search-R1-inst</td><td>37.60</td><td>53.60</td><td>44.20</td><td>21.00</td><td>20.40</td><td>8.80</td><td>27.78</td><td>30.48</td></tr><tr><td>ZEROSEARCH-base</td><td>43.40</td><td>63.80</td><td>48.40</td><td>32.20</td><td>35.60</td><td>13.80</td><td>15.28</td><td>36.07</td></tr><tr><td>ZEROSEARCH-inst</td><td>40.20</td><td>58.00</td><td>46.00</td><td>22.80</td><td>21.40</td><td>10.40</td><td>18.06</td><td>30.98</td></tr></table>

Table 3: Main results using different LLMs as the backbone. The best performance is set in bold.

ZEROSEARCH demonstrates strong generalizability. Across different model families, parameter sizes, and types (i.e., base or instruction-tuned), ZEROSEARCH consistently outperforms baselines. Moreover, its performance further improves with larger models, highlighting its scalability.

## 5 Further Analysis

## 5.1 Compare ZEROSEARCH with Real Search Engine

We compare the reward curves of ZEROSEARCH and Search-R1 (using a real search engine) on Qwen-2.5-3B, as shown in Figures 2a and 2b. Several key observations can be made:

The overall reward trends are similar across both methods. As training progresses, the reward scores of both ZEROSEARCH and Search-R1 steadily increase, indicating that the policy models in both settings effectively learn to interact with search engines and produce correct answers.

ZEROSEARCH achieves a more pronounced reward improvement. As shown in Figure 2b, ZEROSEARCH initially lags behind Search-R1 but eventually surpasses it with less fluctuation, thanks to the curriculum rollout mechanism that helps the model gradually master search tool usage.

ZEROSEARCH generalizes well across both base and instruction-tuned models. Under both model types, ZEROSEARCH steadily improves reward performance, underscoring its generalizability.

![](images/b291d5c35d0bb94e74241ea393bcaa40e3bceaed22ed0a34ae780d0c6e0a12ec.jpg)  
(a) Qwen-2.5-3B-Base

![](images/99b68d7c905157d2908563fc7ce551ed5bc5527050bc483d324e08c791c9f8dd.jpg)  
(b) Qwen-2.5-3B-Inst

![](images/80b3a904a951a024421fe9d373e68250f1c45fc9a40742b7d7291081c1802a6d.jpg)  
(c) Interaction Turns Study

Figure 2: (a-b): Reward curve comparison between ZEROSEARCH and Search-R1 using Qwen-2.5- 3B. (c): The reward curve and interaction turns during training of LLaMA-3.2-3B-Base.

<table><tr><td>Search Engine</td><td>NQ</td><td>TriviaQA</td><td>PopQA</td><td>HotpotQA</td><td>2Wiki</td><td>MuSiQue</td><td>Bamboogle</td><td>Avg.</td></tr><tr><td>Base Model</td><td>12.40</td><td>19.40</td><td>11.20</td><td>4.40</td><td>6.80</td><td>2.00</td><td>5.56</td><td>8.82</td></tr><tr><td>Prompt-3B</td><td>35.80</td><td>56.00</td><td>42.20</td><td>25.60</td><td>27.00</td><td>4.20</td><td>15.28</td><td>29.44</td></tr><tr><td>Prompt-7B</td><td>38.40</td><td>59.40</td><td>43.40</td><td>27.80</td><td>30.00</td><td>11.00</td><td>9.72</td><td>31.39</td></tr><tr><td>Prompt-14B</td><td>40.00</td><td>55.40</td><td>42.00</td><td>26.80</td><td>33.20</td><td>10.60</td><td>12.50</td><td>31.50</td></tr><tr><td>SFT-3B</td><td>37.00</td><td>55.20</td><td>43.00</td><td>30.20</td><td>28.20</td><td>10.00</td><td>9.72</td><td>30.47</td></tr><tr><td>SFT-7B</td><td>40.40</td><td>60.40</td><td>45.40</td><td>31.20</td><td>30.80</td><td>12.60</td><td>13.89</td><td>33.53</td></tr><tr><td>SFT-14B</td><td>43.00</td><td>61.60</td><td>41.40</td><td>33.80</td><td>34.60</td><td>13.00</td><td>13.89</td><td>34.47</td></tr><tr><td>Google</td><td>40.60</td><td>60.00</td><td>44.20</td><td>29.20</td><td>32.00</td><td>11.20</td><td>12.50</td><td>32.81</td></tr></table>

Table 4: Performance of different simulated search engines with Qwen-2.5-3B-Base as the policy model. The Base Model refers to performance without any RL training.

## 5.2 Choice of Simulation LLMs

In this section, we investigate how different simulation engine configurations affect the performance of the policy model, including prompt-based and fine-tuned LLMs ranging from 3B to 14B parameters. Based on the results in Table 4, we make the following observations:

First, the fine-tuned 7B simulation engine (SFT-7B) achieves performance comparable to that of Google Search, while the 14B variant (SFT-14B) even surpasses it. This demonstrates the feasibility of using a well-trained LLM as a substitute for real search engines in reinforcement learning setups.

Second, the fine-tuned simulation engines significantly outperform prompt-based simulation engines. Although prompt-based methods are explicitly guided to mimic the response style of a real search engine, a substantial distribution gap remains, leading to inferior performance.

Third, performance improves consistently with increasing model size. Larger simulation LLMs not only exhibit stronger simulation capabilities but also more accurately distinguish between useful and noisy documents, thereby enabling more effective curriculum rollout during training.

## 5.3 Interaction Turns Study

In this section, we analyze the training dynamics of ZEROSEARCH by examining both the reward curve and the number of interaction turns throughout the training, using the LLaMA-3.2-3B-Base as the policy model. The results are shown in Figure 2c.

During the early phase of training, the number of interaction turns drops sharply, while the reward increases slowly. This is primarily because the policy model initially lacks knowledge of how to properly invoke the search engine, resulting in redundant interactions. However, it quickly learns the correct format and begins to eliminate unnecessary steps effectively.

As training progresses, both the number of interaction turns and the reward curve increase sharply and then stabilize. This is primarily because the policy model becomes capable of effectively retrieving relevant documents and ultimately achieving correct answers, resulting in higher rewards. Notably, although the reward appears stable in the later stages of training, the underlying task difficulty continues to rise due to the curriculum rollout mechanism. Therefore, the policy must continuously refine its strategy and improve its reasoning ability to maintain the high reward score.

<table><tr><td>Method</td><td>NQ</td><td>TriviaQA</td><td>PopQA</td><td>HotpotQA</td><td>2Wiki</td><td>MuSiQue</td><td>Bamboogle</td><td>Avg.</td></tr><tr><td>REINFORCE</td><td>43.00</td><td>61.60</td><td>41.40</td><td>33.80</td><td>34.60</td><td>13.00</td><td>13.89</td><td>34.47</td></tr><tr><td>GRPO</td><td>39.40</td><td>55.80</td><td>39.00</td><td>29.80</td><td>32.20</td><td>12.40</td><td>23.61</td><td>33.17</td></tr><tr><td>PPO</td><td>38.20</td><td>58.60</td><td>40.40</td><td>27.20</td><td>33.80</td><td>13.80</td><td>16.67</td><td>32.67</td></tr></table>

Table 5: Performance of ZEROSEARCH under different RL algorithms. We compare REINFORCE, GRPO and PPO using Qwen-2.5-3B-Base as the policy model.

<table><tr><td>Method</td><td>NQ</td><td>TriviaQA</td><td>PopQA</td><td>HotpotQA</td><td>2Wiki</td><td>MuSiQue</td><td>Bamboogle</td><td>Avg.</td></tr><tr><td colspan="9">Qwen-2.5-3B-Base</td></tr><tr><td>Curriculum</td><td>43.00</td><td>61.60</td><td>41.40</td><td>33.80</td><td>34.60</td><td>13.00</td><td>13.89</td><td>34.47</td></tr><tr><td>Random</td><td>41.40</td><td>59.00</td><td>44.20</td><td>29.00</td><td>31.40</td><td>10.60</td><td>12.50</td><td>32.59</td></tr><tr><td colspan="9">LLaMA-3.2-3B-Base</td></tr><tr><td>Curriculum</td><td>43.40</td><td>63.80</td><td>48.40</td><td>32.20</td><td>35.60</td><td>13.80</td><td>15.28</td><td>36.07</td></tr><tr><td>Random</td><td>40.40</td><td>62.80</td><td>49.60</td><td>29.80</td><td>36.00</td><td>14.20</td><td>11.11</td><td>34.84</td></tr></table>

Table 6: Curriculum Rollout Study. We compare the performance of standard and random rollout settings using the Qwen-2.5-3B-Base and LLaMA-3.2-3B-Base as the policy models.

## 5.4 Different RL algorithms: REINFORCE vs. GRPO vs. PPO

In this section, we evaluate the performance of three widely used RL training algorithms, REIN-FORCE, GRPO and PPO, within the ZEROSEARCH framework, using the Qwen-2.5-3B-Base as the policy model. The results of this comparison are presented in Table 5.

We observe that all three algorithms effectively enhance the model’s ability to perform search within our framework, demonstrating the strong generalization ability of ZEROSEARCH. Among them, REINFORCE achieves the best performance, consistent with the observations in Search-R1 [17], further highlighting its advantages in training stability. It is also worth noting that both REINFORCE and GRPO involve repeated rollouts, which incur higher API costs when interacting with a real search engine. This further underscores the practicality of our simulated search setup.

## 5.5 Curriculum Rollout Study

In this section, we investigate the effectiveness of our curriculum rollout strategy by comparing it against a baseline random setup, where the probability of generating noisy documents is fixed at 0.5 throughout training. The comparison results are summarized in Table 6.

The results clearly indicate that the standard easy-to-hard curriculum consistently outperforms the random rollout variant across both models, verifying the effectiveness of curriculum rollout in our framework. Starting with better search results allows the policy model to first learn how to invoke the search engine and understand the basic output format. As training progresses, the model is exposed to increasingly challenging scenarios, fostering stronger reasoning capabilities.

## 6 Conclusion and Limitation Discussion

In this paper, we propose ZEROSEARCH, a novel RL framework that enhances the search capabilities of LLMs without interacting with real search engines. Through supervised fine-tuning, the LLM is transformed into a retrieval module capable of generating both useful and noisy documents. A curriculum rollout mechanism is employed to progressively improve reasoning by exposing the model to increasingly challenging retrieval scenarios. Experimental results show that ZEROSEARCH outperforms real search-based models, generalizes well across both base and instruction-tuned LLMs of varying sizes, and supports a wide range of RL algorithms.

However, our approach has certain limitations. Deploying the simulated search LLM requires access to GPU servers. While more cost-effective than commercial API usage, this introduces additional infrastructure costs. We provide a detailed discussion of these costs in Section D.

## References

[1] A. Asai, Z. Wu, Y. Wang, A. Sil, and H. Hajishirzi. Self-rag: Learning to retrieve, generate, and critique through self-reflection. In International conference on learning representations, volume 2024, pages 9112–9141, 2024.

[2] B. Bohnet, V. Q. Tran, P. Verga, R. Aharoni, D. Andor, L. B. Soares, M. Ciaramita, J. Eisenstein, K. Ganchev, J. Herzig, et al. Attributed question answering: Evaluation and modeling for attributed large language models. arXiv preprint arXiv:2212.08037, 2022.

[3] M. Chen, L. Sun, T. Li, H. Sun, C. Zhu, H. Wang, J. Pan, W. Zhang, H. Chen, F. Yang, et al. Learning to reason with search for llms via reinforcement learning. Advances in Neural Information Processing Systems, 38:85287–85307, 2026.

[4] A. Chowdhery, S. Narang, J. Devlin, M. Bosma, G. Mishra, A. Roberts, P. Barham, H. W. Chung, C. Sutton, S. Gehrmann, et al. Palm: Scaling language modeling with pathways. arXiv preprint arXiv:2204.02311, 2022.

[5] W. Feng, C. Hao, Y. Zhang, J. Song, and H. Wang. Airrag: Activating intrinsic reasoning for retrieval augmented generation via tree-based search. arXiv preprint arXiv:2501.10053, 2025.

[6] L. Gao, Z. Dai, P. Pasupat, A. Chen, A. T. Chaganty, Y. Fan, V. Zhao, N. Lao, H. Lee, D.-C. Juan, et al. Rarr: Researching and revising what language models say, using language models. In Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pages 16477–16508, 2023.

[7] A. Grattafiori, A. Dubey, A. Jauhri, A. Pandey, A. Kadian, A. Al-Dahle, A. Letman, A. Mathur, A. Schelten, A. Vaughan, et al. The llama 3 herd of models. arXiv preprint arXiv:2407.21783, 2024.

[8] D. Guo, D. Yang, H. Zhang, J. Song, P. Wang, Q. Zhu, R. Xu, R. Zhang, S. Ma, X. Bi, et al. Deepseek-r1: Incentivizing reasoning capability in llms via reinforcement learning. arXiv preprint arXiv:2501.12948, 2025.

[9] X. Ho, A.-K. D. Nguyen, S. Sugawara, and A. Aizawa. Constructing a multi-hop qa dataset for comprehensive evaluation of reasoning steps. In Proceedings of the 28th International Conference on Computational Linguistics, pages 6609–6625, 2020.

[10] S. Imani, L. Du, and H. Shrivastava. Mathprompter: Mathematical reasoning using large language models. arXiv preprint arXiv:2303.05398, 2023.

[11] A. Jaech, A. Kalai, A. Lerer, A. Richardson, A. El-Kishky, A. Low, A. Helyar, A. Madry, A. Beutel, A. Carney, et al. Openai o1 system card. arXiv preprint arXiv:2412.16720, 2024.

[12] S. Jeong, J. Baek, S. Cho, S. J. Hwang, and J. C. Park. Adaptive-rag: Learning to adapt retrieval-augmented large language models through question complexity. arXiv preprint arXiv:2403.14403, 2024.

[13] Z. Ji, N. Lee, R. Frieske, T. Yu, D. Su, Y. Xu, E. Ishii, Y. J. Bang, A. Madotto, and P. Fung. Survey of hallucination in natural language generation. ACM computing surveys, 55(12):1–38, 2023.

[14] J. Jiang, J. Chen, J. Li, R. Ren, S. Wang, W. X. Zhao, Y. Song, and T. Zhang. Rag-star: Enhancing deliberative reasoning with retrieval augmented verification and refinement. arXiv preprint arXiv:2412.12881, 2024.

[15] J. Jiang, Z. Chen, Y. Min, J. Chen, X. Cheng, J. Wang, Y. Tang, H. Sun, J. Deng, W. X. Zhao, et al. Technical report: Enhancing llm reasoning with reward-guided tree search. arXiv preprint arXiv:2411.11694, 2024.

[16] Z. Jiang, F. F. Xu, L. Gao, Z. Sun, Q. Liu, J. Dwivedi-Yu, Y. Yang, J. Callan, and G. Neubig. Active retrieval augmented generation. In Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing, pages 7969–7992, 2023.

[17] B. Jin, H. Zeng, Z. Yue, J. Yoon, S. Arik, D. Wang, H. Zamani, and J. Han. Search-r1: Training llms to reason and leverage search engines with reinforcement learning. arXiv preprint arXiv:2503.09516, 2025.

[18] M. Joshi, E. Choi, D. S. Weld, and L. Zettlemoyer. Triviaqa: A large scale distantly supervised challenge dataset for reading comprehension. In Proceedings of the 55th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pages 1601–1611, 2017.

[19] T. Kwiatkowski, J. Palomaki, O. Redfield, M. Collins, A. Parikh, C. Alberti, D. Epstein, I. Polosukhin, J. Devlin, K. Lee, et al. Natural questions: a benchmark for question answering research. Transactions of the Association for Computational Linguistics, 7:453–466, 2019.

[20] A. Lewkowycz, A. Andreassen, D. Dohan, E. Dyer, H. Michalewski, V. Ramasesh, A. Slone, C. Anil, I. Schlag, T. Gutman-Solo, et al. Solving quantitative reasoning problems with language models. Advances in Neural Information Processing Systems, 35:3843–3857, 2022.

[21] X. Li, G. Dong, J. Jin, Y. Zhang, Y. Zhou, Y. Zhu, P. Zhang, and Z. Dou. Search-o1: Agentic search-enhanced large reasoning models. arXiv preprint arXiv:2501.05366, 2025.

[22] X. Li, J. Jin, G. Dong, H. Qian, Y. Wu, J.-R. Wen, Y. Zhu, and Z. Dou. Webthinker: Empowering large reasoning models with deep research capability. Advances in Neural Information Processing Systems, 38:120091–120131, 2026.

[23] X. Li, J. Jin, Y. Zhou, Y. Wu, Z. Li, Q. Ye, and Z. Dou. Retrollm: Empowering large language models to retrieve fine-grained evidence within generation. arXiv preprint arXiv:2412.11919, 2024.

[24] X. Li, W. Xu, R. Zhao, F. Jiao, S. Joty, and L. Bing. Can we further elicit reasoning in llms? critic-guided planning with retrieval-augmentation for solving challenging tasks. arXiv preprint arXiv:2410.01428, 2024.

[25] A. Mallen, A. Asai, V. Zhong, R. Das, D. Khashabi, and H. Hajishirzi. When not to trust language models: Investigating effectiveness of parametric and non-parametric memories. In Proceedings of the 61st annual meeting of the association for computational linguistics (volume 1: Long papers), pages 9802–9822, 2023.

[26] J. Menick, M. Trebacz, V. Mikulik, J. Aslanides, F. Song, M. Chadwick, M. Glaese, S. Young, L. Campbell-Gillingham, G. Irving, et al. Teaching language models to support answers with verified quotes. arXiv preprint arXiv:2203.11147, 2022.

[27] O. Press, M. Zhang, S. Min, L. Schmidt, N. A. Smith, and M. Lewis. Measuring and narrowing the compositionality gap in language models. In Findings of the Association for Computational Linguistics: EMNLP 2023, pages 5687–5711, 2023.

[28] O. Ram, Y. Levine, I. Dalmedigos, D. Muhlgay, A. Shashua, K. Leyton-Brown, and Y. Shoham. In-context retrieval-augmented language models. Transactions of the Association for Computa tional Linguistics, 11:1316–1331, 2023.

[29] H. Rashkin, V. Nikolaev, M. Lamm, L. Aroyo, M. Collins, D. Das, S. Petrov, G. S. Tomar, I. Turc, and D. Reitter. Measuring attribution in natural language generation models. Computational Linguistics, 49(4):777–840, 2023.

[30] J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov. Proximal policy optimization algorithms. arXiv preprint arXiv:1707.06347, 2017.

[31] Z. Shao, P. Wang, Q. Zhu, R. Xu, J. Song, X. Bi, H. Zhang, M. Zhang, Y. Li, Y. Wu, et al. Deepseekmath: Pushing the limits of mathematical reasoning in open language models. arXiv preprint arXiv:2402.03300, 2024.

[32] W. Shi, S. Min, M. Yasunaga, M. Seo, R. James, M. Lewis, L. Zettlemoyer, and W.-t. Yih. Replug: Retrieval-augmented black-box language models. arXiv preprint arXiv:2301.12652, 2023.

[33] K. Shuster, S. Poff, M. Chen, D. Kiela, and J. Weston. Retrieval augmentation reduces hallucination in conversation. In Findings of the Association for Computational Linguistics: EMNLP 2021, pages 3784–3803, 2021.

[34] H. Song, J. Jiang, Y. Min, J. Chen, Z. Chen, W. X. Zhao, L. Fang, and J.-R. Wen. R1- searcher: Incentivizing the search capability in llms via reinforcement learning. arXiv preprint arXiv:2503.05592, 2025.

[35] R. Taylor, M. Kardas, G. Cucurull, T. Scialom, A. Hartshorn, E. Saravia, A. Poulton, V. Kerkez, and R. Stojnic. Galactica: A large language model for science. arXiv preprint arXiv:2211.09085, 2022.

[36] H. Trivedi, N. Balasubramanian, T. Khot, and A. Sabharwal. Musique: Multihop questions via single-hop question composition. Transactions of the Association for Computational Linguistics, 10:539–554, 2022.

[37] R. J. Williams. Simple statistical gradient-following algorithms for connectionist reinforcement learning. Machine learning, 8:229–256, 1992.

[38] S. Xia, X. Li, Y. Liu, T. Wu, and P. Liu. Evaluating mathematical reasoning beyond accuracy. arXiv preprint arXiv:2404.05692, 2024.

[39] R. Yamauchi, S. Sonoda, A. Sannai, and W. Kumagai. Lpml: llm-prompting markup language for mathematical reasoning. arXiv preprint arXiv:2309.13078, 2023.

[40] A. Yang, B. Yang, B. Zhang, B. Hui, B. Zheng, B. Yu, C. Li, D. Liu, F. Huang, H. Wei, et al. Qwen2.5 technical report. arXiv preprint arXiv:2412.15115, 2024.

[41] Z. Yang, P. Qi, S. Zhang, Y. Bengio, W. Cohen, R. Salakhutdinov, and C. D. Manning. Hotpotqa: A dataset for diverse, explainable multi-hop question answering. In Proceedings of the 2018 conference on empirical methods in natural language processing, pages 2369–2380, 2018.

[42] O. Yoran, T. Wolfson, B. Bogin, U. Katz, D. Deutch, and J. Berant. Answering questions by meta-reasoning over multiple chains of thought. arXiv preprint arXiv:2304.13007, 2023.

[43] W. Yu, D. Iter, S. Wang, Y. Xu, M. Ju, S. Sanyal, C. Zhu, M. Zeng, and M. Jiang. Generate rather than retrieve: Large language models are strong context generators. arXiv preprint arXiv:2209.10063, 2022.

[44] J. Zhang, Z. Li, K. Das, B. Malin, and S. Kumar. Sac3: reliable hallucination detection in black-box language models via semantic-aware cross-check consistency. In Findings of the Association for Computational Linguistics: EMNLP 2023, pages 15445–15458, 2023.

[45] W. X. Zhao, K. Zhou, J. Li, T. Tang, X. Wang, Y. Hou, Y. Min, B. Zhang, J. Zhang, Z. Dong, et al. A survey of large language models. arXiv preprint arXiv:2303.18223, 2023.

[46] Y. Zhao, H. Yin, B. Zeng, H. Wang, T. Shi, C. Lyu, L. Wang, W. Luo, and K. Zhang. Marco-o1: Towards open reasoning models for open-ended solutions. arXiv preprint arXiv:2411.14405, 2024.

[47] Y. Zheng, D. Fu, X. Hu, X. Cai, L. Ye, P. Lu, and P. Liu. Deepresearcher: Scaling deep research via reinforcement learning in real-world environments. arXiv preprint arXiv:2504.03160, 2025.

![](images/ee6d7bef39fd0ba88587fe74eea49c21bd159112a36b6b3f2eaf3e047c7d24c9.jpg)  
(a) LLaMA-3.2-3B-Base

![](images/04de7b658e375c24495f90c7b9c1c14d9cd16feb39d528efc0d83cd71e2afcfd.jpg)  
(b) LLaMA-3.2-3B-Inst

![](images/560600e0a5492801b042f287e26ffc2d083d0cce7564644c7e0f9dd68f0223b6.jpg)  
(c) Qwen-2.5-7B-Base

![](images/8eea7e1bce7114475a3a15581ec595bd0b4339bf76ada37ae923939f1ac02804.jpg)  
(d) Qwen-2.5-7B-Inst

Figure 3: Reward curve comparison between ZEROSEARCH and Search-R1(using a real search engine).  
![](images/420a7b51016efcad18369077e5fb13263467bf24a9bd447ec1313f318f2e9028.jpg)  
(a) Qwen-2.5-3B

![](images/03390828e87b4af52518676082849cab801358d7b4a4bdac007b50e38d7ae701.jpg)  
(b) Qwen-2.5-7B

![](images/42c7a3a00978b9d79ecfe72b9680474f533d01368982681495a30e884d413564.jpg)  
(c) Effect of document masking  
Figure 4: (a-b) We compare the reward curve between base and instruct models using Qwen-2.5-3B and Qwen-2.5-7B models. (c): We study the effects of document token loss masking using LLaMA 3.2-3B-base.

## A Compare ZEROSEARCH with Real Search Engine

In this section, we present additional results comparing ZEROSEARCH with a real search engine using the LLaMA-3.2-3B and Qwen-2.5-7B model series in Figure 3.

Across both model sizes, ZEROSEARCH consistently achieves a smoother reward curve compared to the real search engine. This is primarily because the quality of documents returned by the real search engine is uncontrollable during rollout. In the early stages of training, low-quality documents may prevent the policy model from developing a correct understanding of the task. In later stages, if the documents are too high-quality, the policy model may not be sufficiently challenged to continue improving its reasoning capability. In contrast, ZEROSEARCH enables dynamic control over document difficulty throughout training. This allows the policy model to first build a foundational understanding of the task and then gradually adapt to more complex scenarios.

## B Compare Base and Instruct LLMs

In this section, we compare the training reward curves of base and instruction-tuned models using Qwen-2.5-3B and Qwen-2.5-7B. The results are presented in Figures 4a and 4b.

As shown, instruction-tuned models initially achieve higher rewards, owing to their stronger instruction-following capabilities, which allow them to invoke the search engine more effectively in the early stages of training. As training progresses, both base and instruction-tuned models demonstrate steady reward improvements. Notably, base models demonstrate greater reward improvements and reach performance levels comparable to their instruction-tuned counterparts. These results under score the compatibility of ZEROSEARCH with both base and instruction-tuned models. Furthermore, they demonstrate that base models can effectively acquire search capabilities through reinforcement learning without the need for supervised fine-tuning as a warm-up.

## C Effect of Document Token Loss Masking

During training, we apply loss masking to document tokens, as they are not generated by the policy model and may introduce noise. To assess the impact of the loss masking, we conduct ablation experiments using the LLaMA-3.2-3B model. The resulting reward curves are shown in Figure 4c.

<table><tr><td>Method</td><td>NQ</td><td>TriviaQA</td><td>PopQA</td><td>HotpotQA</td><td>2Wiki</td><td>MuSiQue</td><td>Bamboogle</td><td>Avg.</td></tr><tr><td>w/ mask</td><td>43.40</td><td>63.80</td><td>48.40</td><td>32.20</td><td>35.60</td><td>13.80</td><td>15.28</td><td>36.07</td></tr><tr><td>w/o mask</td><td>41.60</td><td>61.00</td><td>46.60</td><td>29.80</td><td>33.60</td><td>13.80</td><td>15.28</td><td>34.53</td></tr></table>

Table 7: Effect of Document Token Loss Masking. We compare model performance with and without loss masking applied to document tokens.

<table><tr><td>Search Engine</td><td>Queries</td><td>Training Time</td><td>GPUs Used</td><td>API Cost</td><td>GPU Cost</td><td>Total Cost</td></tr><tr><td>SFT-3B</td><td>~64,000</td><td>~12 hours</td><td>1 × A100 GPUs</td><td>$0.0</td><td>$17.7</td><td>$17.7</td></tr><tr><td>SFT-7B</td><td>~64,000</td><td>~12 hours</td><td>2 × A100 GPUs</td><td>$0.0</td><td>$35.4</td><td>$35.4</td></tr><tr><td>SFT-14B</td><td>~64,000</td><td>~12 hours</td><td>4 × A100 GPUs</td><td>$0.0</td><td>$70.8</td><td>$70.8</td></tr><tr><td>Google</td><td>~64,000</td><td>~12 hours</td><td>None</td><td>$586.7</td><td>$0.0</td><td>$586.7</td></tr></table>

Table 8: Cost comparison between real search engine and our simulated search approach.

As illustrated, removing document token loss masking leads to a substantial drop in the reward, indicating that including such tokens in the loss computation causes training instability and degrades learning effectiveness. Table 7 further supports this observation, showing a significant decline in model performance without loss masking.

## D Cost Analysis

Although our method eliminates the cost associated with commercial APIs, it requires the deployment of simulated search LLMs on GPU servers. In this section, we compare the cost of our method with that of commercial search API-based approaches. API costs are estimated based on the pricing of SerpAPI<sup>3</sup>, while GPU deployment costs are based on Amazon Web Services (AWS)<sup>4</sup>. In this paper, we perform reinforcement learning (RL) training with a batch size of 64, a rollout repetition of 5, and a total of 200 training steps. This setup results in approximately 12 hours of training when using Qwen-2.5-7B as the backbone, generating approximately 64,000 search requests.

As shown in Table 8, the cost of using Google Search is significantly higher than that of our approach. Furthermore, the API cost increases substantially with larger batch sizes or more training steps, making the method less scalable due to prohibitively high expenses. In contrast, ZEROSEARCH offers a more cost-efficient alternative. It is important to note that GPU utilization of the simulation server is inconsistent—high during the rollout and low during policy update—resulting in periods of underutilization and resource waste. A practical strategy to mitigate this issue is to share a single simulation server across multiple RL training tasks, which can further reduce deployment costs. In addition, we provide simulation LLMs of various parameter sizes, giving users flexible options to balance performance and resource usage based on their specific needs.

## E Case Study

In this section, we present case studies from the interaction trajectories and the simulated documents to further illustrate the effectiveness of our proposed method.

Interaction Trajectory Study We first show several interaction trajectories in Table 9. From these examples, we make the following observations: First, the policy model consistently adheres to the expected output format, which is surprising given that the format requirements are only specified in the input template and are not explicitly reinforced through the reward design. Second, the model demonstrates the capability for multi-turn search behavior to arrive at the final answer. This is a crucial finding, as it confirms that our method effectively incentivizes the model’s search capabilities.

Simulated Document Study We further present examples of simulated document outputs generated by the simulation LLMs in Table 10. By comparing useful outputs with noisy ones, we observe a clear distinction in quality. Notably, the useful outputs consistently contain the correct answer, while the noisy outputs fail to do so. Precise control over document quality enables the implementation of a curriculum-based rollout mechanism and contributes to stabilizing the reinforcement learning training process.

## F Implementation Details

During experimentation, we deploy the simulation server on 4 H20 GPUs and conduct RL training on another 4 H20 GPUs. To train the simulation LLM, we conduct a lightweight SFT using Qwen-2.5-3B-Instruct, Qwen-2.5-7B-Instruct, and Qwen-2.5-14B-Instruct as the backbones. The learning rate is set to be 1e-6. To train ZEROSEARCH, we adopt three reinforcement learning algorithms: REINFORCE, GRPO, and PPO. For both REINFORCE and GRPO, the policy LLM is trained with a learning rate of 1e-6, and five responses are sampled per prompt. In the PPO setting, the policy LLM is trained with a learning rate of 1e-6, while the value model is trained with a separate learning rate of 1e-5. We apply Generalized Advantage Estimation (GAE) with hyperparameters λ = 1 and $\gamma = 1$ For Qwen-2.5-7B (Base/Instruct), the initial noise probability $p _ { s }$ and final noise probability $p _ { e }$ are set to 0 and 0.75. For Qwen-2.5-3B (Base/Instruct), they are set to 0 and 0.25. For LLaMA-3.2-3B (Base/Instruct), they are set to 0.25 and 0.5. Unless otherwise specified, all RL-based methods use REINFORCE as the default training algorithm. The fine-tuned Qwen-2.5-14B-Instruct model serves as the default simulated search engine across all experiments. During inference, we uniformly use Google Web Search as the search engine for all methods.

## G Broad Impact

This work introduces a novel reinforcement learning (RL) training framework that enhances the search capabilities of large language models (LLMs) without requiring interaction with real-world search engines. We believe this approach can significantly reduce the cost of RL training and encourage future research that leverages LLMs as simulators of the real world, potentially yielding positive social impacts. We do not foresee any negative societal impacts arising from this work.

![](images/ee43e97d865d9599cedaec9803e6877343231dcdf576ceb5ce11be158cfc2a67.jpg)  
Table 9: Interaction trajectories of ZEROSEARCH. The results demonstrate that the policy model learns to output the correct format and effectively conducts multi-step search to reach the final answer.

<table><tr><td>Question: who came second in tour de france 2018?Answer: Tom DumoulinQuery: Tour de France 2018 second place</td></tr><tr><td>Useful Output:Doc 1: The 2018 Tour de France was the 105th edition of the race, and the first under the leadership of new event president Étienne Thobois.Doc 2: 2nd -Tom Dumoulin(NED / Team Sunweb) 3rd - Geraint Thomas (GBR / Team Sky) 4th - Jakob Fuglsang (DEN / Astana) 5th - Romain Bardet (FRA / AG2RDoc 3: 2018 Tour de France - Stage 20. 15:20 | 51:58. Stage 20 is the final time trial of this year&#x27;s Tour de France. The 28.6km parcours will start and finishDoc 4: Tour de France 2018: Live coverage of final stage | Cycling News · Stage 21 live commentary. 1.1M views · 1 year ago #cyclingnews · Tour de France 2018: Stage 21 -Doc 5: 2018 TDF. Egan Bernal. 29. Chris Froome. 30.Tom Dumoulin. 31. Geraint Thomas. 32. Romain Bardet. 33. Simon Yates. 34. Thibaut Pinot. 35.</td></tr><tr><td>Noisy Output:Doc 1: second place is 5000 euros, with 3000 euros for the third-placed rider. Riders in the top three of each stage receive a cash bonus as well.Doc 2: second place was 1 minute and 47 seconds. This time gap is the biggest ever in the history of Tour de France. The previous record is 1 minuteDoc 3: 1978. Second place, Joop Zoetemelk. 1980. Not Having Enough Time. An hour before Wouter Weylandt won stage nine, a picture of the Tour 2020 got painted.Doc 4: second place in January 2017. Over the following two years, the Swiss rider won the Giro d&#x27;Italia and Tour de France, adding the Vuelta to Spain inDoc 5: The awards for best riders in their respective categories were presented at the end of each stage and the overall rankings are published every evening.</td></tr><tr><td>Question: What is the name of the sequel to the novel &quot;The Alienist&quot; by author Caleb Carr?Answer: The Angel of DarknessQuery: sequel to The Alienist Caleb Carr</td></tr><tr><td>Useful Output:Doc 1: Caleb Carr. THE ALIENIST. A Novel. Vintage Books Random House New York. Contents. Acknowledgments. Warning 7. Epigraph. 13. Prologue. 15. 1896. 18. 1. 21.Doc 2: Book review: The Alienist by Caleb Carr · Comments5. The Alienist by Caleb Carr. Rating: 5 out of 5. 1896 - 1897. New York City, 1896 is a timeDoc 3: The Alienist: A Novel (2017) ·The Angel of Darkness(2018) · The Lost City of Z (2019) · The Devil in the White City (2019) · A Gentleman in Moscow (2019)Doc 4: The sequel to the acclaimed national bestseller The Alienist, Caleb Carr’sThe Angel of Darknessis a breathtaking thriller set in 1897 New York.Doc 5: The Angel of Darkness is a 1994 horror detective novel by American author Caleb Carr. It is the sequel to Carr’s best-selling debut novel</td></tr><tr><td>Noisy Output:Doc 1: The Alienist has been adapted for the screen, the eight-part miniseries coming to production this summer and airing in January 2018 on TNT.Doc 2: The Alienist is a 1994 American suspense novel by Caleb Carr. Set in New York City during the winter of 1896, it follows the investigation of aDoc 3: Imagine an alienist, an alienist is a psychiatrist in the 19th century. Okay, so who’s the alienist? John Corrigan. John Corrigan played by DanielDoc 4: Revisit Caleb Carr’s The Alienist by watching the classic crime drama, now streaming on HBO Max.Doc 5: Join us this week as we explore Caleb Carr’s fictional world of monsters and monsters hunters in our conversation with Caleb about his most</td></tr></table>

Table 10: Outputs from the 14B simulation LLMs. The correct answers are highlighted in red. We can find that the quality of the useful output is much better than that of the noisy output.