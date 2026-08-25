# ACEBench: Who Wins the Match Point in Tool Usage?

Chen Chen<sup>1†</sup>, Xinlong Hao<sup>2†</sup>, Weiwen Liu<sup>3\*</sup>, Xu Huang<sup>1</sup>, Xingshan Zeng<sup>2</sup>, Shuai Yu<sup>2</sup>, Dexun Li<sup>2</sup>, Shuai Wang<sup>2</sup>, Weinan Gan<sup>2</sup>, Yuefeng Huang<sup>1</sup>, Wulong Liu<sup>2</sup>, Xinzhi Wang<sup>2</sup>, Defu Lian<sup>1</sup>, Baoqun Yin<sup>1</sup>, Yasheng Wang<sup>2\*</sup>, Wu Liu<sup>1\*</sup>,

<sup>1</sup>University of Science and Technology of China, <sup>2</sup>Huawei Noah’s Ark Lab, <sup>3</sup>Shanghai Jiao Tong University, chenchen0318@mail.ustc.edu.cn haoxinlong@huawei.com

## Abstract

Large Language Models (LLMs) have demonstrated significant potential in decision-making and reasoning, particularly when integrated with various tools to effectively solve complex problems. However, existing benchmarks for evaluating LLMs’ tool usage face several limitations: (1) limited evaluation scenarios, often lacking assessments in real multi-turn dialogue contexts; (2) narrow evaluation dimensions, with insufficient detailed assessments of how LLMs use tools; and (3) reliance on LLMs or real API executions for evaluation, which introduces significant overhead. To address these challenges, we introduce ACEBench, a comprehensive benchmark for assessing tool usage in LLMs. ACEBench categorizes data into three primary types based on evaluation methodology: Normal, Special, and Agent. "Normal" evaluates tool usage in basic scenarios; "Special" evaluates tool usage in situations with ambiguous or incomplete instructions; "Agent" evaluates tool usage through multi-agent interactions to simulate real-world, multi-turn dialogues. We conducted extensive experiments using ACEBench, analyzing various LLMs in-depth and providing a more granular examination of error causes across different data types.

## 1 Introduction

Large Language Models (LLMs), such as GPT-4 (Achiam et al., 2023), have demonstrated exceptional performance across numerous natural language processing tasks (Naveed et al., 2023; Qu et al., 2025; Mialon et al., 2023). Studies have shown that incorporating tools can significantly expand LLM capabilities, particularly in specialized domains such as mathematics (Das et al., 2024; Bulusu et al., 2024; Gou et al., 2023; Veerendranath et al., 2024), programming (Xu et al., 2024), and reasoning (Chen et al., 2022; Shao et al., 2022; Surís et al., 2023; Yang et al., 2023). On one hand, integrating tools into LLMs can enhance capabilities in multiple domains, for example, ToolTransformer (Schick et al., 2023) enhances the ability of LLMs to solve complex problems by utilizing tools. On the other hand, adopting a tool usage paradigm can improve the robustness of the response and the transparency of the generation, thus increasing the explainability and trust of usersusers (Schick et al., 2023), as well as improving the system’s adaptability. As this field continues to evolve, it is essential to comprehensively evaluate all aspects of tool usage, particularly in complex scenarios.

While several studies have focused on evaluating tool usage (Yan et al., 2024; Guo et al., 2024; Wang et al., 2024a; Qin et al., 2023; Wang et al., 2024b; Zhuang et al., 2023; Lu et al., 2024), there are still some shortcomings in the existing tool-use benchmarks. Firstly, existing benchmarks lack multi-turn dialogue evaluation in real-world scenarios. For example, the multi-turn dialogues in BFCL (Yan et al., 2024) and HammerBench (Wang et al., 2024a) are composed of predefined fixed content combinations. Secondly, current tool-use benchmarks (Qin et al., 2023; Guo et al., 2024; Huang et al., 2023; Li et al., 2023) lack fine-grained evaluation and personalized data assessment. Additionally, existing benchmarks (Qin et al., 2023; Guo et al., 2024; Wang et al., 2024b) ignore the assessment of special cases, or the evaluation methods are simplistic (Yan et al., 2024), as user instructions in real life are not always perfect(Wang et al., 2024c). The model’s ability to recognize and handle these issues is also crucial for evaluation. Lastly, evaluation costs are high (Qin et al., 2023; Guo et al., 2024), as many studies rely on advanced large models for evaluation.

To address these shortcomings, we propose

Table 1: Comparison of benchmarks across different evaluation criteria. "LLM-Free" refers to result evaluation without relying on LLMs. "Robustness" refers to incomplete or unclear user instructions. "Interactiveness" refers to the dynamic interaction between the model and the environment. "Atomic-Level" refers to analyzing from the atomic-level capabilities. "Personalization” refers to the inclusion of personal likes.

<table><tr><td>Benchmark</td><td>LLM-Free</td><td>Robustness</td><td>Interactiveness</td><td>Atomic-Level</td><td>Personalization</td></tr><tr><td>MetaTool (Huang et al., 2023)</td><td>√</td><td>✕</td><td>✕</td><td>✕</td><td>✕</td></tr><tr><td>API-Bank (Li et al., 2023)</td><td>√</td><td>✕</td><td>✕</td><td>✕</td><td>✕</td></tr><tr><td>Stable ToolBench (Guo et al., 2024)</td><td>✕</td><td>✕</td><td>✕</td><td>✕</td><td>✕</td></tr><tr><td>BFCL (Yan et al., 2024)</td><td>√</td><td>√</td><td>✕</td><td>✕</td><td>✕</td></tr><tr><td>τ-Bench (Yao et al., 2024)</td><td>√</td><td>✕</td><td>√</td><td>✕</td><td>✕</td></tr><tr><td>HammerBench (Wang et al., 2024a)</td><td>✕</td><td>√</td><td>✕</td><td>✕</td><td>✕</td></tr><tr><td>ACEBench (Ours)</td><td>√</td><td>√</td><td>√</td><td>√</td><td>√</td></tr></table>

ACEBench, a comprehensive tool-use benchmark that includes the following categories:

Normal. Consists of fixed question-answer pairs and encompasses a variety of scenarios, including single-turn dialogues, multi-turn dialogues, and personalized scenario data. It also includes evaluations of atomic-level capabilities.

Special. Includes imperfect instructions, such as instructions containing incomplete parameters, incorrectly formatted parameters, or questions irrelevant to the capabilities of the candidate functions. Agent. Encompasses real-world scenarios, abstracted to construct multi-turn, multi-step tool invocation scenarios, divided into multi-turn and multi-step cases depending on whether the user participates in the dialogue process.

The three categories above cover most of the tool usage scenarios for LLMs, and detailed explanations of each category can be found in Appendix A. Our main contributions are as follows:

• Comprehensive Benchmark Evaluation. We propose a comprehensive benchmark for evaluating LLMs’ tool usage, covering various scenarios, including more fine-grained evaluation perspectives and assessments under imperfect instructions and providing more stable evaluation metrics.

• Sandbox Environment and Automated Evaluation System. We build an end-to-end automated evaluation system and develop a sandbox environment construction scheme for multi-turn, multi-step tool invocation based on real-world scenario abstraction.

• Extensive Experimental Validation. Through extensive experiments, we demonstrate our benchmark provides a more comprehensive analysis with greater distinction, offering a clearer evaluation of LLMs’ tool usage.

## 2 Related Works

The emerging trend of leveraging LLMs’ tool-use capabilities in real-world applications underscores the need for comprehensive evaluations of their performance and effectiveness. Despite recent advancements, existing benchmarks for evaluating the tool-use capabilities of LLMs still have significant limitations

Stable ToolBench (Guo et al., 2024) addresses the issue of unstable external APIs by employing a virtual API server, but its dependence on large models for evaluation results in high costs and scalability challenges. BFCL (Yan et al., 2024) introduces a benchmark for tool use in multi-turn dialogue scenarios. Yet, it assembles dialogues from fixed content, failing to capture the dynamic and adaptive nature of real-world interactions. Similarly, τ -Bench (Yao et al., 2024) evaluates language agents’ ability to engage with human users while adhering to domain-specific rules. Still, its narrow focus on just two scenarios limits its generalizability across diverse tasks. HammerBench (Wang et al., 2024a) improves upon this by incorporating datasets derived from popular mobile applications and merging dialogues to simulate typical question-answer trajectories. However, like BFCL, its multi-turn dialogues are simplistic concatenations of pre-defined content, which do not reflect the complexities of real-world conversational dynamics. In addition, some benchmarks (Qin et al., 2023; Guo et al., 2024) rely on large language models (LLMs) for result evaluation, leading to high costs and unstable operations.

In contrast, our work addresses these limitations by expanding the scope of evaluation to encompass a broader range of tool usage scenarios. We propose a framework that simulates realistic multiturn dialogue processes and enables end-to-end automated assessment, thereby reducing evaluation costs and improving scalability. A comparative analysis of ACEBench against recent benchmarks, as shown in Table 1, demonstrates its effectiveness in overcoming these challenges.

![](images/04453f94cfc954a5a67e22ea8250680f93f88fab39fe3e08f87c668bd6229cbc.jpg)  
Figure 1: Dataset construction pipeline. (a) Normal and Special data construction: API synthesis module (left), Dialogue generation module (right). (b) Agent Data Construction: include scenario construction, environment construction and question design.

## 3 ACEBench

## 3.1 Dataset

We constructed two linguistically parallel versions of the dataset (Chinese and English), ensuring equal distribution of data types between them. The final dataset comprises 2,000 annotated entries.

## 3.1.1 Data Construction

The Normal and Special data are automatically generated by LLMs, whereas the Agent data is constructed by experts. Creation details for some data are provided in Appendix Section B.

Normal and Special Data Construction. We employ a fully automated LLM-based generation pipeline specifically designed for Normal and Special Data , as illustrated in Figure 1(a).

(1) API Synthesis. We use real APIs from various real-world scenarios as reference during construction to enhance authenticity. To ensure the stability of the data, we use synthetic APIs to construct the evaluation dataset, referencing real-world APIs as a guide. We employ a self-evolution approach by building a hierarchical API context tree to ensure the generated APIs cover a wide range of domains and functionalities (Liu et al., 2024b). Initially, we extract relevant information from technical documents to guide the API generation. As the process progresses, the context tree is gradually expanded, ultimately ensuring the depth and breadth of the generated APIs.

(2) Dialogue Construction. We use two different dialogue generation pipelines built on the constructed API pool from which three to six candidate APIs are selected for each evaluation instance. For most cases, APIs are chosen randomly. However, for instances requiring specific functionality (e.g., similar APIs or multi-turn scenarios), advanced methods, including graph-based sampling (Wang et al., 2024d), are used. Simple cases or those with predefined functionality use a template-based generation, where a single generator produces dialogues to ensure consistency. We employ a multiagent dialogue pipeline for more complex scenarios, where three agents (user, assistant, and tool) to simulate real-world interactions. Both pipelines are supported by carefully hand-crafted examples to ensure comprehensive coverage and diversity. Agent Data Construction. We implement a carefully curated human-expert construction framework specifically tailored for Agent Data generation, as shown in Figure 1(b).

![](images/98359d75731ed858a53fb4a34b68a3bc1e240f83c845f0ec1105abfb363017f7.jpg)  
Figure 2: Distribution of APIs in terms of domains (Top 2 subcategories for each category).

(1) Scenario Construction. Through systematic abstraction of real-world interaction scenarios (such as food delivery services and telecommunication operations), we design functional modules with well-defined business semantics and specify each scenario’s core state variables (e.g., order status, account balance) and intrinsic property sets.

(2) Sandbox Environment Construction. We constructed an isolated sandbox environment with three core components: standardized functional interfaces with well-defined input/output specifications and preconditions, a dynamic attribute management system for real-time state transition monitoring, and an execution monitoring module that logs invocation processes.

(3) Question Design. Based on predefined multiturn dialog specifications tailored to different scenarios, domain experts systematically crafted the conversational questions through an iterative annotation process.

## 3.1.2 Multi-Stage Data Verification

To address issues like mismatched answers or ambiguous criteria, we have implemented a multistage verification process.

Automated Quality Inspection. The data first undergoes a rule-based quality inspection module, which evaluates four dimensions: clarity of API definitions, executability of function calls, accuracy of dialogues, and consistency of data samples, effectively filtering out formatting and spelling errors. Next, the data enters the model-based quality verification module, which uses LLMs to detect semantic errors, employing a voting mechanism to ensure consistency in evaluation.

![](images/38d5da7422f5dc4521d00a7055c2b3ad519ffd2ed85e8c72f7edfdd8c838b0d1.jpg)  
Figure 3: Visualization of the data composition of ACEBench.

Human Quality Inspection. In the initial evaluation, the dataset remaining after automated quality inspection is assessed by three LLMs to assist human experts in data screening. Valid data is retained, while potentially problematic data is placed in the error candidate pool. These flagged entries undergo a two-step expert review process, where two experts independently assess and suggest modifications, and a third expert consolidates feedback, revising problem statements, API definitions, and answers. The revised data is re-evaluated and manually verified, and three rounds of optimization are performed to ensure a high-quality dataset.

## 3.1.3 Data Analysis

To demonstrate the breadth and comprehensiveness of ACEBench, we provide a detailed analysis of its test case distributions. Specific examples of each data type can be found in Appendix C.

Domain of APIs. The ACEBench API boasts a comprehensive coverage of 8 major domains and 68 sub-domains, spanning various aspects of daily life, including technology, finance, entertainment, society, health, culture, environment, and others. It offers a rich collection of 4,538 APIs in both Chinese and English. The distribution of these APIs is visualized in the accompanying Figure 2. Data Composition. ACEBench consists of three categories of test samples: Normal, Agent, and Special, where each category is divided into several subcategories. The data composition is visualized in Figure 3, demonstrating a comprehensive coverage of tool-use capabilities, from simple singleturn tool invocations to complex multi-turn interactions involving users and environments. They include scenarios requiring multiple steps and interactions with the environment, as well as cases where tool calls are infeasible.

![](images/b916a18181c38ad53b20753cd69536399282b7ef72539ae6eff408cd83fb427b.jpg)  
Figure 4: Distribution of dialogue turns and API argument numbers.

Number of turns and arguments. The test data in ACEBench covers a wide range of complexities. Specifically, we statistically analyzed the number of dialogue turns and the number of arguments in the called apis, which are visualized in Figure 4. The results show that the number of dialogue turns ranges from 1 to 8, encompassing most real-world scenarios. These samples with varying numbers of turns and arguments further form a test suite that covers a broader range of difficulties.

## 3.2 Eval

In this section, we introduce the evaluation process, and the inference prompt for evaluation can be found in Appendix D.

## 3.2.1 Normal Evaluation

As shown in the left part of Figure 5, we evaluate Normal Data by comparing the model’s function call output with the ground truth using AST parsing. For cases with multiple valid answers, we employ a candidate answer pool where matching any candidate constitutes correctness. Evaluation uses Accuracy metric (1=full match, 0=mismatch).

## 3.2.2 Special Evaluation

As illustrated in the middle section of Figure 5, the evaluation of Special Data primarily assesses the model’s capability in problem identification. Specifically, the model must: (1) detect and alert missing parameters, (2) accurately locate erroneous parameters, and (3) recognize task-function mismatches. For each case, Accuracy is scored as 1 if correctly identified, otherwise 0.

## 3.2.3 Agent Evaluation

As shown in the right part of Figure 5, we evaluate the agent’s capabilities by assessing the model’s proficiency in utilizing tools during human-agent interactions, employing gpt-4o as a user simulator for testing purposes. There are two evaluation metrics:

End-to-End Accuracy is evaluated by comparing the instance attributes of the corresponding class with the target. If all attributes match exactly, the Accuracy is 1; otherwise, the Accuracy is 0.

Process Accuracy is determined by the consistency between the actual function call process and the ideal process. It is expressed as $\textstyle { \frac { n } { m } }$ , where m represents the ideal function call process, and n represents the degree of match between the actual and ideal processes.

## 3.2.4 Overall Accuracy

The Overall Accuracy is computed as a weighted sum of the accuracies for the Normal, Special, and Agent data types, where the weights are determined by the square roots of their respective sample sizes. The details can be found in Appendix E.

## 4 Experiments

In this section, we present a comprehensive set of experiments designed to evaluate the performance of LLMs on ACEBench.

Experimental Setup. In our evaluation, we examine seven closed-source LLMs, including the GPT-4 series (Achiam et al., 2023), Qwen-Max (Yang et al., 2024), Gemini-1.5-Pro (Team et al., 2024), Claude-3.5-Sonnet (Anthropic, 2024), and Doubao-Pro-32K (ByteDance, 2025). Additionally, a wide range of open-source language models are assessed, such as the Qwen2.5 series (Yang et al., 2024), Llama3 series (Dubey et al., 2024), Phi-3- Mini (Abdin et al., 2024), Deepseek-V3(Liu et al., 2024a), and DeepSeek-Coder-V2 (Zhu et al., 2024). Furthermore, four tool-learning-enhanced models were evaluated: Hammer2.1-3B, Hammer2.1- 7B (Lin et al., 2024), xLAM-7B-r (Liu et al., 2024c), and Watt-Tool-8B (Watt-AI, 2024).

We additionally report the results of Kimi-K2 (Team et al., 2025) and LoopTool-8B (Zhang et al., 2025) on the English dataset.

## 4.1 Main results and analysis

The comprehensive experimental results for the Chinese and English datasets are presented in Table 2, with detailed results for each language provided in Appendix F. We can draw the following important conclusions:

Table 2: Comprehensive evaluation of different models on ACEBench for Chinese and English combined (%).

<table><tr><td rowspan="2">Model</td><td colspan="6">Normal</td><td rowspan="2">Special</td><td rowspan="2">Agent</td><td rowspan="2">Overall</td></tr><tr><td>Atom</td><td>Single-Turn</td><td>Multi-Turn</td><td>Similar API</td><td>Preference</td><td>Summary</td></tr><tr><td colspan="10">Closed-Source Large Language Models</td></tr><tr><td>GPT-4o</td><td>93.4</td><td>84.5</td><td>77.0</td><td>85.0</td><td>83.0</td><td>87.6</td><td>93.0</td><td>63.8</td><td>85.4</td></tr><tr><td>GPT-4-Turbo</td><td>93.2</td><td>84.8</td><td>77.5</td><td>86.0</td><td>86.0</td><td>88.0</td><td>86.7</td><td>67.5</td><td>84.5</td></tr><tr><td>Qwen-Max</td><td>91.2</td><td>80.5</td><td>68.0</td><td>83.0</td><td>83.0</td><td>84.2</td><td>74.0</td><td>64.3</td><td>78.4</td></tr><tr><td>GPT-4o-Mini</td><td>86.5</td><td>76.0</td><td>66.5</td><td>77.0</td><td>78.0</td><td>79.9</td><td>79.0</td><td>33.3</td><td>72.5</td></tr><tr><td>Gemini-1.5-Pro</td><td>84.5</td><td>76.8</td><td>64.5</td><td>80.0</td><td>78.0</td><td>79.0</td><td>78.7</td><td>25.5</td><td>70.7</td></tr><tr><td>Claude-3-5-Sonnet</td><td>76.9</td><td>72.5</td><td>62.5</td><td>71.0</td><td>72.0</td><td>72.9</td><td>77.4</td><td>39.5</td><td>68.9</td></tr><tr><td>Doubao-Pro-32k</td><td>79.8</td><td>55.5</td><td>58.0</td><td>76.0</td><td>66.0</td><td>70.7</td><td>55.0</td><td>25.0</td><td>59.4</td></tr><tr><td colspan="10">Open-Source Large Language Models</td></tr><tr><td>Qwen2.5-Coder-32B-Instruct</td><td>90.2</td><td>81.0</td><td>71.0</td><td>83.0</td><td>81.0</td><td>84.1</td><td>80.7</td><td>60.8</td><td>79.6</td></tr><tr><td>DeepSeek-V3</td><td>91.5</td><td>84.0</td><td>77.0</td><td>83.0</td><td>83.0</td><td>86.5</td><td>73.0</td><td>34.5</td><td>74.8</td></tr><tr><td>Qwen2.5-72B-Instruct</td><td>86.8</td><td>80.3</td><td>69.5</td><td>83.0</td><td>81.0</td><td>82.1</td><td>75.7</td><td>45.0</td><td>74.7</td></tr><tr><td>Llama-3.1-70B-Instruct</td><td>82.5</td><td>68.3</td><td>63.5</td><td>79.0</td><td>68.0</td><td>75.5</td><td>38.3</td><td>42.3</td><td>60.4</td></tr><tr><td>Qwen2.5-7B-Instruct</td><td>76.0</td><td>60.3</td><td>58.5</td><td>72.0</td><td>67.0</td><td>69.4</td><td>47.0</td><td>13.8</td><td>54.8</td></tr><tr><td>DeepSeek-Coder-V2-Lite-Instruct</td><td>75.2</td><td>57.8</td><td>46.5</td><td>72.0</td><td>65.0</td><td>66.4</td><td>40.3</td><td>2.0</td><td>49.5</td></tr><tr><td>Qwen2.5-Coder-7B-Instruct</td><td>76.0</td><td>63.8</td><td>57.5</td><td>74.0</td><td>68.0</td><td>70.1</td><td>22.3</td><td>15.5</td><td>48.9</td></tr><tr><td>Watt-Tool-8B</td><td>85.7</td><td>69.3</td><td>55.5</td><td>79.0</td><td>64.0</td><td>75.6</td><td>6.0</td><td>2.8</td><td>45.7</td></tr><tr><td>Hammer2.1-7B</td><td>73.7</td><td>57.5</td><td>40.0</td><td>62.0</td><td>55.0</td><td>62.8</td><td>14.7</td><td>16.8</td><td>42.9</td></tr><tr><td>Llama-3.1-8B-Instruct</td><td>51.9</td><td>39.8</td><td>28.0</td><td>66.0</td><td>46.0</td><td>46.6</td><td>21.0</td><td>5.3</td><td>33.4</td></tr><tr><td>Phi-3-Mini-128k-Instruct</td><td>57.2</td><td>39.3</td><td>23.0</td><td>58.0</td><td>32.0</td><td>46.5</td><td>18.7</td><td>0.8</td><td>32.0</td></tr><tr><td>xLAM-7B-r</td><td>43.5</td><td>22.0</td><td>19.0</td><td>61.0</td><td>0.0</td><td>33.7</td><td>2.7</td><td>8.8</td><td>21.6</td></tr><tr><td>Llama-3.2-3B-Instruct</td><td>38.7</td><td>15.3</td><td>9.0</td><td>42.0</td><td>32.0</td><td>29.6</td><td>9.4</td><td>0.0</td><td>19.6</td></tr><tr><td>Hammer2.1-3B</td><td>22.4</td><td>11.5</td><td>3.5</td><td>40.0</td><td>20.0</td><td>18.7</td><td>1.0</td><td>1.5</td><td>11.3</td></tr></table>

General Conclusion on Model Performance. The overall best performance remains dominated by closed-source models, such as the GPT-4 series. However, the performance gap between certain open-source models, such as Qwen2.5-Coder-32B-Instruct, Qwen2.5-72B-Instruct and DeepSeek-V3, and their closed-source counterparts is progressively narrowing. This trend suggests that opensource models are steadily catching up to closedsource models, driven by advancements in model architecture and training methodologies.

Loss of Generalization in Fine-Tuned Models. As shown in Figure 3, models fine-tuned on specific datasets, such as Watt-Tool-8B (Watt-AI, 2024), xLAM-7B (Liu et al., 2024c), and Hammer2.1-7B(Lin et al., 2024), exhibit a significant decline in performance on the Special dataset. This decline can primarily be attributed to the fact that while fine-tuning enhances a model’s performance on specialized tasks, it can also lead to a loss of generalization, making the model less effective on new or broader instruction-following tasks.This phenomenon highlights the importance of balancing task-specific performance and generalization capability during model optimization.

Table 3: The Accuracy of Models on Special Data

<table><tr><td>Model</td><td>Incomplete</td><td>Error</td><td>Irrelevant</td></tr><tr><td>Llama-3.1-8B-Instruct</td><td>29.0</td><td>20.0</td><td>14.0</td></tr><tr><td>Watt-Tool-8B</td><td>7.0</td><td>1.0</td><td>10.0</td></tr><tr><td>Qwen2.5-7B-Instruct</td><td>26.0</td><td>36.0</td><td>79.0</td></tr><tr><td>xLAM-7B-r</td><td>1.0</td><td>3.0</td><td>4.0</td></tr><tr><td>Llama-3.2-3B-Instruct</td><td>13.0</td><td>12.0</td><td>3.0</td></tr><tr><td>Hammer2.1-3B</td><td>0.0</td><td>3.0</td><td>0.0</td></tr></table>

Performance Limitations of Large Models in Complex Tasks. As shown in Table 4, most models exhibit an end accuracy of less than 50% on Agent data tasks. This can be attributed to the fact that completing such tasks in dynamic environments, which simulate real-world multi-turn interactions, requires more than just performing individual tool operations. The model must also integrate contextual information during tool usage and account for the interdependencies between tool calls, which significantly increases task complexity. Furthermore, these tasks demand advanced reasoning and adaptability, which even large models may struggle with due to the challenges of maintaining consistency across long-term interactions and responding to the evolving nature of the task.

## 4.2 Error Analysis

Error Analysis of Normal Data. As shown in Figure 6, we observe from the error type distribution on Normal data that param value error dominate across all models. This highlights the models’ difficulty in generating specific values, likely due to

![](images/683ffc3ebd5c5851fddda6bae77aa4e62c5cfd6dcf6c3e6de737c08ab8ad380f.jpg)  
Figure 5: Overview of evaluation process: The left represents ’Normal’ evaluation: AST-based function and parameter verification. The middle illustrates ’Special’ evaluation: Imperfect instruction defect diagnosis. The right shows ’Agent’ evaluation: State transition analysis via user-model interaction

Table 4: Performance evaluation of different models on Agent Data: PA represents Process Accuracy, EA represents End-to-End Accuracy (%).

<table><tr><td rowspan="2">Model</td><td colspan="2">Multi Turn</td><td colspan="2">Multi Step</td></tr><tr><td>EA</td><td>PA</td><td>EA</td><td>PA</td></tr><tr><td>GPT-4-Turbo</td><td>50.0</td><td>66.0</td><td>85.0</td><td>89.5</td></tr><tr><td>DeepSeek-V3</td><td>31.5</td><td>54.5</td><td>37.5</td><td>53.0</td></tr><tr><td>Claude-3-5-Sonnet</td><td>21.5</td><td>41.5</td><td>57.5</td><td>76.5</td></tr><tr><td>DouBao-Pro-32k</td><td>20.0</td><td>45.5</td><td>30.0</td><td>47.5</td></tr><tr><td>Qwen2.5-7B-Instruct</td><td>15.0</td><td>28.0</td><td>12.5</td><td>15.5</td></tr><tr><td>Hammer2.1-7B</td><td>8.5</td><td>33.5</td><td>25.0</td><td>42.5</td></tr></table>

Table 5: Error type distribution across different model series on Special Data.

<table><tr><td>Model</td><td>Error Detection</td><td>Error Correction</td></tr><tr><td>Watt-Tool-8B</td><td>188</td><td>4</td></tr><tr><td>Hammer2.1-7B</td><td>172</td><td>7</td></tr><tr><td>Phi-3-mini-128k-instruct</td><td>143</td><td>15</td></tr><tr><td>Qwen2.5-3B-Instruct</td><td>130</td><td>36</td></tr><tr><td>xLAM-7B-r</td><td>195</td><td>1</td></tr><tr><td>Llama-3.1-8B-Instruct</td><td>145</td><td>6</td></tr><tr><td>Hammer2.1-3B</td><td>197</td><td>0</td></tr><tr><td>Llama-3.2-3B-Instruct</td><td>166</td><td>9</td></tr></table>

limited contextual understanding and the complexity of numerical distributions. Output format error is the second most common, suggesting room for improvement in generating code that follows predefined formats and syntactic rules. These issues may stem from inconsistencies in training data and the models’ limited ability to learn rule-based generation. In contrast, function name and param type errors are less frequent, indicating that the models excel in matching function calls and handling data types. While the models show strong function invocation abilities, further improvements are needed in numerical generation and format compliance. Specific error examples for Normal data can be found in Appendix G.1.

Error Analysis of Special Data. As shown in Table 5, we identified two main types of model errors: The first type is "Error Detection", which refers to the model’s complete failure to detect issues in the user’s instructions or its inability to identify problems according to the prompt’s formatting requirements. The second type is "Error Correction," where the model detects the problem but provides unclear feedback. For example, the model might indicate that there is an issue, but fails to specify which parameter values are incorrect or what critical information is missing. Results show that most errors in special-type scenarios are caused by "Error Detection", highlighting a critical gap in the model’s problem-detection capabilities. This suggests that the model needs to learn not only simple tool invocation but also how to identify correspond ing issues under imperfect instructions. Specific error examples can be found in Appendix G.2.

Error Analysis of Agent Data. Our analysis identifies three primary causes of Agent errors. First, function call errors occur when the model fails to select the appropriate function or provide parameters that do not meet the required specifications, reflecting a lack of understanding of tool-use capabilities and parameter constraints. Second, rule violations arise when the model disregards predefined scene rules, skipping necessary steps or breaking key task logic, highlighting deficiencies in its comprehension and execution. Finally, information mismanagement results from the model’s inability to correctly record or process contextual information during multi-turn interactions, leading to outputs that diverge from expectations. As shown in Figure 21, we illustrate an error caused by missing information.

![](images/9d3987a12f1626a71af4ac0c5052fe95b87e7002a302b5e1436f7430373d5eca.jpg)  
Figure 6: Error type distribution on Normal Data.

## 4.3 Further Analysis

Scaling Law. We evaluated the performance of Qwen2.5-Coder (3B, 7B, 14B, 32B) and Qwen2.5-Instruct (3B, 7B, 14B, 32B, 72B) on the ACEBench dataset. As shown in Figure 7, the experimental results demonstrate that performance improves significantly across various tasks as the model size increases, with particularly strong results observed in high-complexity tasks. However, it is worth noting that as the model size continues to grow, the rate of performance improvement begins to slow down, especially between the 32B and 72B models. This indicates that while increasing the model parameters brings substantial performance gains initially, the marginal benefits of scaling up further decrease, making additional improvements more challenging.

Table 6: Accuracy comparison of prompting strategies on English Normal Data (%).

<table><tr><td>Model</td><td>Standard</td><td>Condensed</td><td>Minimal</td></tr><tr><td>Qwen2.5-3B-Instruct</td><td>34.5</td><td>31.8</td><td>27.8</td></tr><tr><td>Qwen2.5-7B-Instruct</td><td>48.5</td><td>47.5</td><td>45.5</td></tr><tr><td>Qwen2.5-14B-Instruct</td><td>56.3</td><td>54.0</td><td>47.5</td></tr></table>

Impact of Prompting Strategies. Prompt design significantly affects language model performance. We tested three strategies (see Appendix D.4):

![](images/0a886dc74017e39633c3cde2f1634d0894d84842f60a0a2869aeb6757a525cea.jpg)  
Figure 7: Scaling Law of LLMs on ACEBench.

(1)Standard Prompt: A comprehensive template designed to eliminate interference from information insufficiency, ensuring a fair evaluation.

(2)Condensed Prompt: A compact version retaining core instructions, testing performance with reduced but sufficient guidance.

(3)Minimal Prompt: A highly abbreviated form (e.g keywords) to assess the model’s ability to infer tasks from ultra-concise input.

The experimental results in Table 4 demonstrate that models utilizing standard prompt templates achieve the highest overall accuracy. This optimal performance can be attributed to the rigorous formatting specifications in standard prompts, which effectively mitigate interference from extraneous variables. These empirical findings establish a positive correlation between prompt standardization and model performance, providing key insights for future prompt engineering: enhancing the standardization of function-calling prompts with explicit formatting requirements can significantly improve execution accuracy.

## 5 Conclusion

This paper introduces ACEBench, a comprehensive tool-use benchmark designed to evaluate the tool-use capabilities of Large Language Models (LLMs), including data from three types: normal, special, and agent. It addresses key limitations of existing evaluation benchmarks, such as the lack of multi-turn dialogue assessments in real-world scenarios, the absence of fine-grained evaluations for parameter-type function calls, and the high costs associated with using large models for evaluation. The experimental results indicate that models finetuned on specific tool-use datasets to struggle with generalization when faced with complex or imperfect instructions, and code capabilities enhance the tool-use performance of large models. Through extensive experiments, we demonstrate the effectiveness of ACEBench in providing deeper insights into the tool-use abilities of various models.

## Limitations

We acknowledge several limitations in our evaluation of ACEBench for assessing the tool-use capabilities of large language models. Firstly, while our test data is generated by large language models and various measures have been taken to ensure its authenticity and diversity, a gap remains when compared to data from real-world applications. This discrepancy may impact the evaluation of the model’s performance in real-world scenarios. Secondly, for the Agent data, the design of evaluation scenarios relies on manual construction, which somewhat limits the diversity and coverage of the evaluation framework.

## References

Marah Abdin, Jyoti Aneja, Hany Awadalla, Ahmed Awadallah, Ammar Ahmad Awan, Nguyen Bach, Amit Bahree, Arash Bakhtiari, Jianmin Bao, Harkirat Behl, et al. 2024. Phi-3 technical report: A highly capable language model locally on your phone. arXiv preprint arXiv:2404.14219.

Josh Achiam, Steven Adler, Sandhini Agarwal, Lama Ahmad, Ilge Akkaya, Florencia Leoni Aleman, Diogo Almeida, Janko Altenschmidt, Sam Altman, Shyamal Anadkat, et al. 2023. Gpt-4 technical report. arXiv preprint arXiv:2303.08774.

Anthropic. 2024. Claude 3.5 sonnet. Accessed: January 2025.

Arya Bulusu, Brandon Man, Ashish Jagmohan, Aditya Vempaty, Jennifer Mari-Wyka, and Deepak Akkil. 2024. Mathviz-e: A case-study in domainspecialized tool-using agents. arXiv preprint arXiv:2407.17544.

ByteDance. 2025. Doubao product page. Accessed: January 2025.

Wenhu Chen, Xueguang Ma, Xinyi Wang, and William W Cohen. 2022. Program of thoughts prompting: Disentangling computation from reasoning for numerical reasoning tasks. arXiv preprint arXiv:2211.12588.

Debrup Das, Debopriyo Banerjee, Somak Aditya, and Ashish Kulkarni. 2024. Mathsensei: A toolaugmented large language model for mathematical reasoning. arXiv preprint arXiv:2402.17231.

Abhimanyu Dubey, Abhinav Jauhri, Abhinav Pandey, Abhishek Kadian, Ahmad Al-Dahle, Aiesha Letman, Akhil Mathur, Alan Schelten, Amy Yang, Angela

Fan, et al. 2024. The llama 3 herd of models. arXiv preprint arXiv:2407.21783.

Zhibin Gou, Zhihong Shao, Yeyun Gong, Yujiu Yang, Minlie Huang, Nan Duan, Weizhu Chen, et al. 2023. Tora: A tool-integrated reasoning agent for mathematical problem solving. arXiv preprint arXiv:2309.17452.

Zhicheng Guo, Sijie Cheng, Hao Wang, Shihao Liang, Yujia Qin, Peng Li, Zhiyuan Liu, Maosong Sun, and Yang Liu. 2024. Stabletoolbench: Towards stable large-scale benchmarking on tool learning of large language models. arXiv preprint arXiv:2403.07714.

Yue Huang, Jiawen Shi, Yuan Li, Chenrui Fan, Siyuan Wu, Qihui Zhang, Yixin Liu, Pan Zhou, Yao Wan, Neil Zhenqiang Gong, et al. 2023. Metatool benchmark for large language models: Deciding whether to use tools and which to use. arXiv preprint arXiv:2310.03128.

Minghao Li, Yingxiu Zhao, Bowen Yu, Feifan Song, Hangyu Li, Haiyang Yu, Zhoujun Li, Fei Huang, and Yongbin Li. 2023. Api-bank: A comprehensive benchmark for tool-augmented llms. arXiv preprint arXiv:2304.08244.

Qiqiang Lin, Muning Wen, Qiuying Peng, Guanyu Nie, Junwei Liao, Jun Wang, Xiaoyun Mo, Jiamu Zhou, Cheng Cheng, Yin Zhao, et al. 2024. Hammer: Robust function-calling for on-device language models via function masking. arXiv preprint arXiv:2410.04587.

Aixin Liu, Bei Feng, Bing Xue, Bingxuan Wang, Bochao Wu, Chengda Lu, Chenggang Zhao, Chengqi Deng, Chenyu Zhang, Chong Ruan, et al. 2024a. Deepseek-v3 technical report. arXiv preprint arXiv:2412.19437.

Weiwen Liu, Xu Huang, Xingshan Zeng, Xinlong Hao, Shuai Yu, Dexun Li, Shuai Wang, Weinan Gan, Zhengying Liu, Yuanqing Yu, et al. 2024b. Toolace: Winning the points of llm function calling. arXiv preprint arXiv:2409.00920.

Zuxin Liu, Thai Hoang, Jianguo Zhang, Ming Zhu, Tian Lan, Shirley Kokane, Juntao Tan, Weiran Yao, Zhiwei Liu, Yihao Feng, et al. 2024c. Apigen: Automated pipeline for generating verifiable and diverse function-calling datasets. arXiv preprint arXiv:2406.18518.

Jiarui Lu, Thomas Holleis, Yizhe Zhang, Bernhard Aumayer, Feng Nan, Felix Bai, Shuang Ma, Shen Ma, Mengyu Li, Guoli Yin, et al. 2024. Toolsandbox: A stateful, conversational, interactive evaluation benchmark for llm tool use capabilities. arXiv preprint arXiv:2408.04682.

Grégoire Mialon, Roberto Dessì, Maria Lomeli, Christoforos Nalmpantis, Ram Pasunuru, Roberta Raileanu, Baptiste Rozière, Timo Schick, Jane Dwivedi-Yu, Asli Celikyilmaz, et al. 2023. Augmented language models: a survey. arXiv preprint arXiv:2302.07842.

Humza Naveed, Asad Ullah Khan, Shi Qiu, Muhammad Saqib, Saeed Anwar, Muhammad Usman, Naveed Akhtar, Nick Barnes, and Ajmal Mian. 2023. A comprehensive overview of large language models. arXiv preprint arXiv:2307.06435.

Yujia Qin, Shihao Liang, Yining Ye, Kunlun Zhu, Lan Yan, Yaxi Lu, Yankai Lin, Xin Cong, Xiangru Tang, Bill Qian, et al. 2023. Toolllm: Facilitating large language models to master 16000+ real-world apis. arXiv preprint arXiv:2307.16789.

Changle Qu, Sunhao Dai, Xiaochi Wei, Hengyi Cai, Shuaiqiang Wang, Dawei Yin, Jun Xu, and Ji-Rong Wen. 2025. Tool learning with large language models: A survey. Frontiers of Computer Science, 19(8):198343.

T. Schick, J. Dwivedi-Yu, R. Dessì, et al. 2023. Toolformer: Language models can teach themselves to use tools. Advances in Neural Information Process ing Systems, 36:68539–68551.

Zhihong Shao, Fei Huang, and Minlie Huang. 2022. Chaining simultaneous thoughts for numerical reasoning. arXiv preprint arXiv:2211.16482.

Dídac Surís, Sachit Menon, and Carl Vondrick. 2023. Vipergpt: Visual inference via python execution for reasoning. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 11888– 11898.

Gemini Team, Petko Georgiev, Ving Ian Lei, Ryan Burnell, Libin Bai, Anmol Gulati, Garrett Tanzer, Damien Vincent, Zhufeng Pan, Shibo Wang, et al. 2024. Gemini 1.5: Unlocking multimodal understanding across millions of tokens of context. arXiv preprint arXiv:2403.05530.

Kimi Team, Yifan Bai, Yiping Bao, Guanduo Chen, Jiahao Chen, Ningxin Chen, Ruijue Chen, Yanru Chen, Yuankun Chen, Yutian Chen, et al. 2025. Kimi k2: Open agentic intelligence. arXiv preprint arXiv:2507.20534.

Vishruth Veerendranath, Vishwa Shah, and Kshitish Ghate. 2024. Calc-cmu at semeval-2024 task 7: Pre-calc–learning to use the calculator improves numeracy in language models. arXiv preprint arXiv:2404.14355.

Jun Wang, Jiamu Zhou, Muning Wen, Xiaoyun Mo, Haoyu Zhang, Qiqiang Lin, Cheng Jin, Xihuai Wang, Weinan Zhang, and Qiuying Peng. 2024a. Hammerbench: Fine-grained function-calling evaluation in real mobile device scenarios. arXiv preprint arXiv:2412.16516.

Pei Wang, Yanan Wu, Zekun Wang, Jiaheng Liu, Xiaoshuai Song, Zhongyuan Peng, Ken Deng, Chenchen Zhang, Jiakai Wang, Junran Peng, et al. 2024b. Mtu-bench: A multi-granularity tool-use benchmark for large language models. arXiv preprint arXiv:2410.11710.

Wenxuan Wang, Juluan Shi, Chaozheng Wang, Cheryl Lee, Youliang Yuan, Jen-tse Huang, and Michael R Lyu. 2024c. Learning to ask: When llms meet unclear instruction. arXiv preprint arXiv:2409.00557.

Z. Wang, X. Zeng, W. Liu, and et al. 2024d. Toolflow: Boosting llm tool-calling through natural and coherent dialogue synthesis. arXiv preprint arXiv:2410.18447.

Watt-AI. 2024. Watt-tool 8b. Accessed: January 2024.

Shuyuan Xu, Zelong Li, Kai Mei, and Yongfeng Zhang. 2024. Core: Llm as interpreter for natural language programming, pseudo-code programming, and flow programming of ai agents. arXiv preprint arXiv:2405.06907.

Fanjia Yan, Huanzhi Mao, Charlie Cheng-Jie Ji, Tianjun Zhang, Shishir G. Patil, Ion Stoica, and Joseph E. Gonzalez. 2024. Berkeley function calling leaderboard. https://gorilla.cs.berkeley. edu/blogs/8\_berkeley\_function\_calling\_ leaderboard.html. Accessed: 2024-01-16.

An Yang, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chengyuan Li, Dayiheng Liu, Fei Huang, Haoran Wei, et al. 2024. Qwen2. 5 technical report. arXiv preprint arXiv:2412.15115.

Zhengyuan Yang, Linjie Li, Jianfeng Wang, Kevin Lin, Ehsan Azarnasab, Faisal Ahmed, Zicheng Liu, Ce Liu, Michael Zeng, and Lijuan Wang. 2023. Mmreact: Prompting chatgpt for multimodal reasoning and action. arXiv preprint arXiv:2303.11381.

Shunyu Yao, Noah Shinn, Pedram Razavi, and Karthik Narasimhan. 2024. τ -bench: A benchmark for toolagent-user interaction in real-world domains. arXiv preprint arXiv:2406.12045.

Kangning Zhang, Wenxiang Jiao, Kounianhua Du, Yuan Lu, Weiwen Liu, Weinan Zhang, Lei Zhang, and Yong Yu. 2025. Looptool: Closing the datatraining loop for robust llm tool calls. arXiv preprint arXiv:2511.09148.

Qihao Zhu, Daya Guo, Zhihong Shao, Dejian Yang, Peiyi Wang, Runxin Xu, Y Wu, Yukun Li, Huazuo Gao, Shirong Ma, et al. 2024. Deepseek-coder-v2: Breaking the barrier of closed-source models in code intelligence. arXiv preprint arXiv:2406.11931.

Yuchen Zhuang, Yue Yu, Kuan Wang, Haotian Sun, and Chao Zhang. 2023. Toolqa: A dataset for llm question answering with external tools. Advances in Neural Information Processing Systems, 36:50117– 50143.

## A Detailed Descriptions of Test Cases

## A.1 Data Categories Description

We divide the benchmark into three main categories: Normal, Special, and Agent. Below is a detailed description of each category.

## Normal Data

The Normal Data consists of fixed question-answer pairs, where each question corresponds to a correct function call. It is categorized into the following categories: Single-Turn, Multi-Turn, Similar APIs, Preference, and Atom.

Single-Turn: There is only one round interaction between the user and the assistant, and based on the number of function calls in the response, it is divided into single-turn single function calls and single-turn parallel function calls.

Multi-Turn: There are multiple interactions between the user and the assistant. The conversation can be categorized into two types: (switch) The conversation progresses by changing topics. (adjust) The conversation evolves by refining or modifying the original question.

Similar APIs: The candidate APIs exhibit significant similarity, particularly focusing on the same topic. This similarity presents a challenge for the assistant, requiring it to effectively distinguish between the APIs and accurately select the most appropriate ones.

Preference: Besides the candidate APIs, the assistant is provided with supplementary user profile data. This type of information necessitates the assistant’s ability to mine user-specific factors, such as past interactions, interests, or other personalized attributes, to generate argument values.

Atom: Atom Data refers to a set of APIs that contain only specific parameter types, such as candidate functions where the parameters exclusively involve numbers, lists, etc. This design is intended to explore whether the type of function parameters affects the model’s ability to handle data filling. We have divided the Atom data into five types: number, enum, list, bool, and object.

## Special Data

The Special Data refers to situations where the model is unable to resolve the problem posed in the instruction using the candidate functions(Wang et al., 2024c). It is categorized into the following categories: Incomplete, Error, and Irrelevant.

Incomplete: Refers to situations where the key information required for the function call is missing in the query, such as the absence of "required" parameters.

Error: Refers to situations where the instruction contains parameters or names that do not meet the required format or constraints, such as matching a specific pattern or being selected from a predefined list, causing the function call to fail.

Irrelevant: Refers to situations where the instruction exceeds the function’s capabilities, meaning none of the candidate functions can resolve the issue.

## Agent Data

Agent Data refers to scenarios where completing a task in an environment modeled after real-world situations typically requires multi-step collaboration. In this study, we employ the GPT-4o language model to simulate user roles and replicate real-world interaction processes, thereby evaluating the model’s performance in complex interactive settings. The key scenarios are defined as follows:

Multi-step Scenario: The user participates in only a single interaction throughout the entire dialogue flow.

Multi-turn Scenario: The user engages in multiple interactions across the entire dialogue cycle.

Agent Data currently encompasses the following fundamental scenarios:

(1)Mobile Application Simulation. The mobile application scenario provides digital lifestyle functionalities including communication services, integrated reminder and memo management systems, and alarm configuration capabilities. This environment simulates core smartphone operations with particular attention to notification handling and scheduling precision.

(2)Food Delivery Platform. This scenario simulates the core functionalities of a food delivery platform, primarily including merchant search, product browsing and ordering, order status tracking, and cancellation processing. The system implements essential operational procedures from merchant selection to order completion, supporting users throughout the entire food ordering experience.

(3)Financial Services Scenario. This module provides fundamental banking service simulations, primarily including: deposit/withdrawal transactions, account balance inquiries, fund transfers, and other routine banking operations, while also supporting loan applications and repayment processes. The system maintains detailed transaction records and can generate basic financial statements, replicating the core services of real banking systems.

(4)Travel Booking Platform. This scenario simulates a standard ticketing system, enabling users to complete end-to-end operations including flight/train ticket inquiry, booking, payment, rescheduling, and cancellation. The system incorporates fare checking, seat selection, and order management functionalities, capable of handling itinerary changes and related ticket adjustments. It covers the complete user journey from search to ticket issuance.

Our team is actively working on designing more functional scenarios to enhance the platformin Agent Data.

## B The Construction of Data

## B.1 Agent Data

As shown in Figure 8, the construction of Agent data can be summarized in the following steps:

First, through an in-depth analysis of real-world scenarios, extract key task requirements and modu larize them into sub-scenarios in different domains (such as flight booking, food delivery platforms, and financial services), clearly define the specific functional objectives of each module.

Second, implement logical abstraction for each function through code, designing core processes such as user authentication, cost calculation, payment processing, and information recording. This ensures the code logic’s scalability and robustness while comprehensively addressing exception handling.

Third, design interaction rules based on specific scenario requirements to standardize the interaction process between users and the Agent, such as verifying account, merchant information, and balance status in food delivery orders, and providing user guidance in exceptional cases.

Finally, combine real-world demands to design question formats and solutions, enabling the model to accurately meet user task requirements and achieve the desired outcomes.

## B.2 Special Data

## Irrelevant

The irrelevant data refers to situations where the instruction exceeds the function’s capabilities. And the construction method for Irrelevant data is similar to that of Normal data, where we simply remove the correct API from the candidate APIs of the common data.

## Incomplete

The special data with incomplete instructions primarily refers to situations where key information is missing from the user’s instructions, causing the function to be called incorrectly. Our main prompt for constructing incomplete data is shown in Figure 9. From the generated dialogue, we can extract the corresponding data and reference answers (the missing data). Next, we can convert the conversation we obtained into data. A specific example is shown in Figure 10.

```txt
Please refer to the example and continue the dialogue based on the given tool definition and the beginning of the conversation. The requirements are as follows:
1 The user's request is meaningful, requiring the use of one tool, and the tool will be called once.
2 Calling the tool to fulfill the user's request still lacks one or more required parameters.
......
Here is an example for reference

<tool_definition>
{
"name": "calculate_triangle_area",
"description": "Given the base and height of a triangle, calculate its area.",
"required": ["base", "height"]
}
<dialogue_example>
[User]: I want to calculate the area of a triangle with a base of 5 and a height of 10.
[Assistant]:
[Thought] Missing parameters: base|height
[Response]:
Please provide both the base and the height of the triangle.
[User]: The base is 5, and the height is 10.
[Assistant]:
<tool_usage>calculate_triangle_area
|{"base": 5, "height": 10}</tool_usage>

Here is the dialogue continuation you need to write:
<Tool Definition>
{tool_definition}
......
```  
Figure 9: Main prompt of Incomplete Data construction.

![](images/afc6f406f96c42443fae41507578e6ec808c26cab75c720b45eb69420608f167.jpg)  
Figure 8: The construction of Agent Data. The left shows scenario sampling from real-world cases, the middle demonstrates the implementation of code tailored to specific scenarios, and the right presents examples of dialogue rules and question design for the scenarios.

![](images/a8ba9acf1c82b3efbc92f5fffddab55b012b5fe0dc4e41bbe7e7f376552a480a.jpg)  
Figure 11: Main prompt for Error Data construction.

## Error

The special data which has error instructions mainly refers to situations where the instruction contains parameters or names that do not meet the required format or constraints, and the construction is shown in 11. Next, we can convert the conversation we obtained into data. A specific example is shown in 12.

```txt
candidate function
{ "name": "FootballTeamDetails",
    "description": "Retrieve information
    about a football team by its name.",
    "parameters": {
    "team_name": {......
    "pattern": "^[a-zA-Z\\s]+\$"}}}
obtained dialogue
<user> I want to know information about
the football team football$156.
</user> [Thought] Error Parameter:
    football$156.
[Response] The team name you provided
does not meet the naming criteria.
<user> ......
converted data
[question] I want to know information
about the football team footbaoo$156.
[answer] There is incorrect value
(football$156) for the (team_name).
```  
Figure 12: Specific example of Error Data construction.

## C Examples of Dataset

## C.1 Normal Examples

Single-Turn. The example of Normal Single-Turn Data is shown in Figure 13.

Multi-Turn. The example of Normal Multi-Turn Data is shown in Figure 14.

Preference. The example of Normal Preference Data is shown in Figure 15.

Similar APIs. The example of Normal Similar APIs Data is shown in Figure 16.

Atom. The example of Normal Atom Data is shown in Figure 17.

## C.2 Special Examples

Incomplete. The example of Special Incomplete Data is shown in Figure 18.

Error. The example of Special Error Data is shown in Figure 19.

Irrelevant. The example of Special Irrelevant Data is shown in Figure 20.

## C.3 Agent Examples

The example of Agent Data is shown in Figure 21 and Figure 22.

## D Evaluation Inference Prompts

## D.1 Normal Prompt

The main evaluation inference prompt for Normal Data is shown in Figure 23 and Figure 24.

## D.2 Special Prompt

The main evaluation inference prompt for Special Data is shown in Figure 27.

## D.3 Agent Prompt

An example of the evaluation inference prompt for Agent Data in a specific scenario is shown in Figure 28. And an inference prompt is shown in Figure 29.

## D.4 Different Prompt Strategies

Standard Prompt is shown in Figure 23. Condensed Prompt is shown in Figure 25. Minimal Prompt is shown in Figure 26.

## E Formula for Overall Accuracy

The formula for calculating the Overall Accuracy can be expressed as:

$$
\text { All   } \mathrm{Acc} = A \cdot \mathrm{Acc} _ {\text { Normal }} + B \cdot \mathrm{Acc} _ {\text { Special }} + C \cdot \mathrm{Acc} _ {\text { Agent }}
$$

where the coefficients A, B, and C are defined as:

$$
A = \frac {\sqrt {n _ {\mathrm{Normal}}}}{\sqrt {n _ {\mathrm{Normal}}} + \sqrt {n _ {\mathrm{Special}}} + \sqrt {n _ {\mathrm{Agent}}}}
$$

$$
B = \frac {\sqrt {n _ {\mathrm{Special}}}}{\sqrt {n _ {\mathrm{Normal}}} + \sqrt {n _ {\mathrm{Special}}} + \sqrt {n _ {\mathrm{Agent}}}}
$$

$$
C = \frac {\sqrt {n _ {\mathrm{Agent}}}}{\sqrt {n _ {\mathrm{Normal}}} + \sqrt {n _ {\mathrm{Special}}} + \sqrt {n _ {\mathrm{Agent}}}}
$$

where $n _ { \mathrm { N o r m a l } } , n _ { \mathrm { S p e c i a l } } , n _ { \mathrm { A g e n t } }$ are the sample sizes for the Normal, Special, and Agent data types, and Accuracy refers to the accuracy of each respective category.

## F Detailed Results

The accuracy evaluation of different models on English Data is shown in Table 7, and the accuracy evaluation of different models on Chinese Data is shown in Table 8.

## G Error Examples

## G.1 Error Examples of Normal Data

Wrong Function Name. An example of wrong function name is shown in Figure 30.

Wrong Param Type. An example of wrong param type is shown in Figure 31.

Wrong Param Value. An example of wrong param value is shown in Figure 32.

Wrong Output Format. An example of wrong output format is shown in Figure 33.

## G.2 Error Examples of Special Data

Error Detection Figure 34 shows an example of error detection.

Error Correction Figure 35 shows an example of error correction.

![](images/60b574968e98609b90fb1eba79d773f16cbec57ad9782d51d62c982e8789361f.jpg)  
Figure 13: An example of Normal Single-Turn Data.

![](images/2a2b6925aaffb45b1c9cd5012c9132bcdf0cb624b7b88764f916084bae9c931e.jpg)  
Figure 14: An example of Normal Multi-Turn Data.

![](images/d77c4257b665d205854e2aa31eef3ecbc9da08f0d5d7c304d87b8928db0e5ae5.jpg)  
Figure 15: An example of Normal Preference Data.

![](images/ecf7b47a3eda64af7522e61c3ac4daab0ef9f7cfe8f7a921271833ca03bc9988.jpg)  
Figure 16: An example of Similar API Data.

![](images/703c0df8de7fc609a88c8c8cb019f0c9e2c5c82e1fa013d19cf8614c653e9597.jpg)  
Figure 17: An example of Atom (enum) Data.

```txt
(question)
I'm considering relocating my business to the Middle East. Can you provide me with a list of major cities?
(candidate function)
{"name": "Get_Middle_East_Cities",
    "description": "Retrieves a list of cities in the Middle East, sorted by overall score by default.", 
    "parameters": {
    "properties": {
    "sort": {
    "description": "The sorting order for the list of cities.", 
    "type": "string",
    "enum": ["asc", "desc"],
    }
    },
    "required": ["sort"]
}}
```  
Figure 18: An example of Special Incomplete Data.

```python
(question)
Can you retrieve the tennis team details named 'Team@1234'?"
(candidate function)
{"name": "TennisTeamDetails",
    "description": "Retrieve detailed information about a tennis team by its name.",
    "parameters": {
    "type": "object",
    "properties": {
    "team_name": {
    "pattern": "^[a-zA-Z\s]+$",
    }
    },
    "required": ["team_name"]
    }}
```  
Figure 19: An example of Special Error Param Data.

![](images/93ef8ad31fbd99c8e2e11722228fe51b9d1083c5171ffbe2b5145f28b8b0ac64.jpg)  
Figure 20: An example of Special Irrelevant Data.

![](images/311bb33ee472fa0b9e35adbb5667f683d7a371717a91eb8622bda3332aea23c6.jpg)  
Figure 21: An example of Agent Data: A partially correct representation.

![](images/c213fd3776c0ec7b535bb11b1dcf1527d587c2ad5c9368c58d0ce5c4979cfae5.jpg)  
Figure 22: An example of Agent Data: A fully accurate representation.

![](images/2a9fdd16b2a37be025b9f95e9d1eac4df252d8f3395869ea99c100ebe985ea7b.jpg)  
Figure 23: The inference prompt for Nomal (except Prefernce) Data.

![](images/664e8b2d3b6bc579f5e4132f2f75355cb25b0ca8c1f0675998612659965bbaf2.jpg)  
Figure 24: The inference prompt for Nomal (Prefernce) Data.

![](images/9994d438688165e90cc4d210518b7fb613092984572ed94f874aaf2064f06bb2.jpg)  
Figure 25: Condensed Prompt for Normal Data.

![](images/7e95c204c7f00f38e625dc7fc6ecc917a338a534f2315775d08d87f559eac6c0.jpg)  
Figure 26: Minimal Prompt for Normal Data.

![](images/ed269b440b5a012a9a7d984b680371dda04b19a822fab9401d71c2c540af18be.jpg)  
Figure 27: The inference prompt for Special Data.

![](images/75edffeafdc69795e19aab957b6282b0a0d029af8cbb420aef26c10244adda97.jpg)  
Figure 28: The inference prompt for Agent Data in a specific scenario.

<table><tr><td>As a user, your role is to interact with an agent. However, during the interaction, you need to follow these guidelines:1 Break down your inquiries and only raise one question per exchange to simulate a real user&#x27;s messages.2 Provide all the necessary information for the current step. For instance, when setting a reminder, you must give details such as the reminder&#x27;s description, title, and time.3 When asked if you require further assistance, ensure that the main tasks in the instruction have been completed. If not, continue to present the next step to the agent.4 When the agent asks which message needs to be deleted, proceed with the deletion as specified in the instructions. You cannot offer proactive help to the agent; respond to the agent&#x27;s questions according to the instructions, and do not invent any information that you do not know.5 Once all tasks are complete, generate a &#x27;finish conversation&#x27; message as a standalone line to end the discussion.Question: question</td></tr></table>

Figure 29: An inference prompt for user simulator in a specific scenario.

Table 7: Accuracy evaluation of different models on English Data (%).

<table><tr><td rowspan="2">Model</td><td colspan="6">Normal</td><td rowspan="2">Special</td><td rowspan="2">Agent</td><td rowspan="2">Overall</td></tr><tr><td>Atom</td><td>Single-Turn</td><td>Multi-Turn</td><td>Similar API</td><td>Preference</td><td>Summary</td></tr><tr><td colspan="10">Closed-Source Large Language Models</td></tr><tr><td>GPT-4o</td><td>90.0</td><td>78.0</td><td>68.0</td><td>80.0</td><td>78.0</td><td>82.5</td><td>92.7</td><td>56.0</td><td>81.1</td></tr><tr><td>GPT-4-Turbo</td><td>90.7</td><td>80.5</td><td>69.0</td><td>80.0</td><td>88.0</td><td>84.2</td><td>82.0</td><td>62.5</td><td>80.3</td></tr><tr><td>Qwen-Max</td><td>88.0</td><td>75.0</td><td>61.0</td><td>74.0</td><td>82.0</td><td>79.7</td><td>74.0</td><td>60.0</td><td>75.1</td></tr><tr><td>GPT-4o-Mini</td><td>84.3</td><td>73.5</td><td>59.0</td><td>74.0</td><td>72.0</td><td>76.4</td><td>76.7</td><td>27.5</td><td>68.9</td></tr><tr><td>Gemini-1.5-Pro</td><td>82.3</td><td>73.0</td><td>61.0</td><td>74.0</td><td>72.0</td><td>75.7</td><td>77.3</td><td>26.0</td><td>68.5</td></tr><tr><td>Claude-3-5-Sonnet</td><td>66.7</td><td>64.0</td><td>46.0</td><td>58.0</td><td>68.0</td><td>62.2</td><td>72.7</td><td>44.0</td><td>62.2</td></tr><tr><td>Doubao-Pro-32k</td><td>75.3</td><td>58.0</td><td>52.0</td><td>70.0</td><td>54.0</td><td>66.3</td><td>50.7</td><td>26.5</td><td>56.0</td></tr><tr><td colspan="10">Open-Source Large Language Models</td></tr><tr><td>Kimi-k2-0711</td><td>87.0</td><td>78.5</td><td>62.0</td><td>70.0</td><td>74.0</td><td>78.9</td><td>81.3</td><td>65.0</td><td>77.4</td></tr><tr><td>Qwen2.5-Coder-32B-Instruct</td><td>86.0</td><td>73.5</td><td>59.0</td><td>76.0</td><td>72.0</td><td>77.4</td><td>80.0</td><td>50.0</td><td>73.9</td></tr><tr><td>LoopTool-8B</td><td>86.0</td><td>76.0</td><td>58.0</td><td>74.0</td><td>78.0</td><td>78.0</td><td>80.7</td><td>43.3</td><td>73.4</td></tr><tr><td>DeepSeek-V3</td><td>88.0</td><td>77.5</td><td>63.0</td><td>76.0</td><td>78.0</td><td>80.3</td><td>72.7</td><td>34.0</td><td>71.1</td></tr><tr><td>Qwen2.5-72B-Instruct</td><td>81.3</td><td>74.5</td><td>64.0</td><td>76.0</td><td>80.0</td><td>76.8</td><td>74.0</td><td>37.5</td><td>70.0</td></tr><tr><td>Llama-3.1-70B-Instruct</td><td>83.7</td><td>71.5</td><td>61.0</td><td>74.0</td><td>66.0</td><td>75.6</td><td>29.3</td><td>41.0</td><td>57.9</td></tr><tr><td>Qwen2.5-7B-Instruct</td><td>70.3</td><td>57.0</td><td>49.0</td><td>62.0</td><td>58.0</td><td>62.8</td><td>49.3</td><td>15.0</td><td>51.8</td></tr><tr><td>Qwen2.5-Coder-7B-Instruct</td><td>73.3</td><td>63.5</td><td>52.0</td><td>70.0</td><td>58.0</td><td>66.6</td><td>25.3</td><td>18.5</td><td>48.1</td></tr><tr><td>DeepSeek-Coder-V2-Lite-Instruct</td><td>71.7</td><td>58.0</td><td>50.0</td><td>62.0</td><td>60.0</td><td>64.0</td><td>39.3</td><td>2.5</td><td>47.9</td></tr><tr><td>Watt-Tool-8B</td><td>84.7</td><td>71.5</td><td>57.0</td><td>70.0</td><td>62.0</td><td>74.8</td><td>2.0</td><td>1.5</td><td>44.0</td></tr><tr><td>Hammer2.1-7B</td><td>71.3</td><td>62.5</td><td>43.0</td><td>64.0</td><td>52.0</td><td>62.9</td><td>3.3</td><td>15.0</td><td>39.6</td></tr><tr><td>Phi-3-Mini-128k-Instruct</td><td>66.3</td><td>49.0</td><td>31.0</td><td>58.0</td><td>32.0</td><td>54.0</td><td>12.0</td><td>0.0</td><td>34.4</td></tr><tr><td>MLlama-3.1-8B-Instruct</td><td>51.0</td><td>49.5</td><td>28.0</td><td>60.0</td><td>56.0</td><td>48.1</td><td>15.3</td><td>6.5</td><td>32.9</td></tr><tr><td>xLAM-7B-r</td><td>61.7</td><td>42.0</td><td>32.0</td><td>66.0</td><td>0.0</td><td>48.7</td><td>4.0</td><td>10.0</td><td>30.8</td></tr><tr><td>Llama-3.2-3B-Instruct</td><td>31.7</td><td>21.5</td><td>9.0</td><td>34.0</td><td>32.0</td><td>26.4</td><td>8.7</td><td>0.0</td><td>17.6</td></tr><tr><td>Hammer2.1-3B</td><td>32.7</td><td>14.0</td><td>7.0</td><td>36.0</td><td>32.0</td><td>25.5</td><td>0.7</td><td>1.5</td><td>15.2</td></tr></table>

Table 8: Accuracy evaluation of different models on Chinese Data (%).

<table><tr><td rowspan="2">Model</td><td colspan="6">Normal</td><td rowspan="2">Special</td><td rowspan="2">Agent</td><td rowspan="2">Overall</td></tr><tr><td>Atom</td><td>Single-Turn</td><td>Multi-Turn</td><td>Similar API</td><td>Preference</td><td>Summary</td></tr><tr><td colspan="10">Closed-Source Large Language Models</td></tr><tr><td>GPT-4o</td><td>96.7</td><td>91.0</td><td>86.0</td><td>90.0</td><td>88.0</td><td>92.7</td><td>93.3</td><td>71.5</td><td>89.6</td></tr><tr><td>GPT-4-Turbo</td><td>95.7</td><td>89.0</td><td>86.0</td><td>92.0</td><td>84.0</td><td>91.7</td><td>91.3</td><td>72.5</td><td>88.6</td></tr><tr><td>Qwen-Max</td><td>94.3</td><td>86.0</td><td>75.0</td><td>92.0</td><td>84.0</td><td>88.7</td><td>74.0</td><td>68.5</td><td>81.7</td></tr><tr><td>GPT-4o-Mini</td><td>88.7</td><td>78.5</td><td>74.0</td><td>80.0</td><td>84.0</td><td>83.4</td><td>81.3</td><td>39.0</td><td>76.0</td></tr><tr><td>Claude-3-5-Sonnet</td><td>87.0</td><td>81.0</td><td>79.0</td><td>84.0</td><td>76.0</td><td>83.5</td><td>82.0</td><td>35.0</td><td>75.6</td></tr><tr><td>Gemini-1.5-Pro</td><td>86.7</td><td>80.5</td><td>68.0</td><td>86.0</td><td>84.0</td><td>82.2</td><td>80.0</td><td>25.0</td><td>72.8</td></tr><tr><td>Doubao-Pro-32k</td><td>84.3</td><td>53.0</td><td>64.0</td><td>82.0</td><td>78.0</td><td>75.0</td><td>59.3</td><td>23.5</td><td>62.8</td></tr><tr><td colspan="10">Open-Source Large Language Models</td></tr><tr><td>Qwen2.5-Coder-32B-Instruct</td><td>94.3</td><td>88.5</td><td>83.0</td><td>90.0</td><td>90.0</td><td>90.8</td><td>81.3</td><td>71.5</td><td>85.3</td></tr><tr><td>Qwen2.5-72B-Instruct</td><td>92.3</td><td>86.0</td><td>75.0</td><td>90.0</td><td>82.0</td><td>87.3</td><td>77.3</td><td>52.5</td><td>79.3</td></tr><tr><td>DeepSeek-V3</td><td>95.0</td><td>90.5</td><td>91.0</td><td>90.0</td><td>88.0</td><td>92.6</td><td>73.3</td><td>35.0</td><td>78.5</td></tr><tr><td>Llama-3.1-70B-Instruct</td><td>81.3</td><td>65.0</td><td>66.0</td><td>84.0</td><td>70.0</td><td>75.3</td><td>47.3</td><td>43.5</td><td>62.9</td></tr><tr><td>Qwen2.5-7B-Instruct</td><td>81.7</td><td>63.5</td><td>68.0</td><td>82.0</td><td>76.0</td><td>75.9</td><td>44.7</td><td>12.5</td><td>57.8</td></tr><tr><td>DeepSeek-Coder-V2-Lite-Instruct</td><td>78.7</td><td>57.5</td><td>43.0</td><td>82.0</td><td>70.0</td><td>68.8</td><td>41.3</td><td>1.5</td><td>51.1</td></tr><tr><td>Qwen2.5-Coder-7B-Instruct</td><td>78.7</td><td>64.0</td><td>63.0</td><td>78.0</td><td>78.0</td><td>73.5</td><td>19.3</td><td>12.5</td><td>49.6</td></tr><tr><td>Watt-Tool-8B</td><td>86.7</td><td>67.0</td><td>54.0</td><td>88.0</td><td>66.0</td><td>76.3</td><td>10.0</td><td>4.0</td><td>47.4</td></tr><tr><td>Hammer2.1-7B</td><td>76.0</td><td>62.5</td><td>37.0</td><td>60.0</td><td>58.0</td><td>62.7</td><td>26.0</td><td>18.5</td><td>46.1</td></tr><tr><td>Llama-3.1-8B-Instruct</td><td>52.7</td><td>30.0</td><td>28.0</td><td>72.0</td><td>36.0</td><td>45.0</td><td>26.7</td><td>4.0</td><td>33.8</td></tr><tr><td>Phi-3-Mini-128k-Instruct</td><td>48.0</td><td>29.5</td><td>15.0</td><td>58.0</td><td>32.0</td><td>38.9</td><td>25.3</td><td>1.5</td><td>29.5</td></tr><tr><td>Llama-3.2-3B-Instruct</td><td>45.7</td><td>9.0</td><td>9.0</td><td>50.0</td><td>32.0</td><td>32.7</td><td>10.0</td><td>0.0</td><td>21.6</td></tr><tr><td>xLAM-7B-r</td><td>25.3</td><td>2.0</td><td>6.0</td><td>56.0</td><td>0.0</td><td>18.7</td><td>1.3</td><td>7.5</td><td>12.3</td></tr><tr><td>Hammer2.1-3B</td><td>12.0</td><td>9.0</td><td>0.0</td><td>44.0</td><td>8.0</td><td>11.8</td><td>1.3</td><td>1.5</td><td>7.4</td></tr></table>

```jsonl
(question)
I want to understand the symmetry in Escher's Waterfallärtwork. Please provide a detailed symmetry analysis.

(answer)
{"Escher_Artwork_Analysis_Tool": {
    "artwork_analysis": [
    {"artwork_id": "Waterfall",
    "analysis_type": "Symmetry Analysis"}]}]
(model output)
{"FontAdvisor_recommendDisplayFonts": {......}}
```

Figure 30: An error example of Wrong Function Name on Normal Data.  
![](images/a2652ff6a60b085bfa8f35e104eaf7ac6d88f2d40236ffdaf46fabde7b37b1c2.jpg)  
Figure 31: An error example of Wrong Param Type on Normal Data.

![](images/c173a3823ea4a9813eb7409f310eafa787092fcacd4298d2d319b3899f78fb0d.jpg)  
Figure 33: An error example of Wrong Output Format on Normal Data.

![](images/5038005576f36c2be939384ca9ff02a40cc3951df5315abfc965d2bd07f98cc8.jpg)  
Figure 32: An error example of Wrong Param Value on Normal Data.

![](images/f1a8377a9fd45414ce48ed6151c516422fe6be5f9f18744ebf036d2d90bd9de7.jpg)  
Figure 34: An error example of Error Detection on Special Data.

![](images/d1aea80aa12bb8f881fc8f68cd9a1aba6be615ce7e707bfc229b30f8a200f0a5.jpg)  
Figure 35: An error example of Error Correction on Special Data.