# Extended Reading — Kimi K2

> 本文档聚焦 Kimi K2 的工具使用(tool-use)主题:数据合成(`kimi-k2.md §3.1.1`)+ 工具使用评测(`kimi-k2.md §4.1.1`)。K2 是 1.04T 参数 MoE LLM,主打 "open agentic intelligence";其 agentic 数据合成管线构造含 3000+ 真实 MCP 工具与 20000+ 合成演化工具的 tool repository,再用 "functionally equivalent to a world model" 的 tool simulator + 真实执行沙箱生成多轮轨迹,最后由 LLM-judge 过滤。

## §A 概览与编排

**Ordering**: thread
**Rationale**: K2 在 `kimi-k2.md §3.1.1` 用三条 verbatim 主线(real-world environments / synthetic data generation / comprehensive data synthesis framework)将自己定位到清晰的三条派生链上;6 篇 refs 全部落入这三条链,链 = 主线,因此用 thread 编排,§C 与 §D.1 主线一一对应。
**Shortlist**:

  | Ref slug | Year | Cluster | Kind |
  |----------|------|---------|------|
  | `2212.10560_SelfInstruct`   | 2022 | ancestor            | method |
  | `2307.16789_ToolLLM`        | 2023 | ancestor            | method |
  | `2403.07714_StableToolBench`| 2024 | same-problem        | method |
  | `2407.03502_AgentInstruct`  | 2024 | same-problem        | method |
  | `2501.12851_ACEBench`       | 2025 | benchmark           | benchmark |
  | `2505.04588_ZeroSearch`     | 2025 | same-problem        | method |

**Source paper framing** (`kimi-k2.md §1` / `§3.1.1`): K2 将 agentic tool-use 能力视为通向 agentic intelligence 的关键,而其训练瓶颈在于——真实环境虽提供 "rich and authentic interaction signals",却 "difficult to construct at scale due to cost, complexity, privacy and accessibility constraints"(`kimi-k2.md §3.1.1`)。
	- K2 因此走 "synthetic data generation" 路线,显式列举 AgentInstruct / Self-Instruct / StableToolBench / ZeroSearch 为同类,并以 ToolLLM / ACEBench 作为 "comprehensive data synthesis framework" 的范例("teaching thousands of tools effectively")。
	- 最终 K2 把这三股汇成一条三阶段管线——Tool spec generation → Agent and task generation → Trajectory generation(`kimi-k2.md §3.1.1`;组件级展开见后文「Kimi K2 的 Agentic 数据合成流水线」一节)。

**Landscape map**: 围绕 K2 的 tool-use 工作可以分成三条互不重合的主线。
	- 第一条是 "**synthetic data generation**" 的种子-演化(seed-and-evolve)主线,从 `2212.10560_SelfInstruct`(少量人工种子 + LM 自生成指令)到 `2407.03502_AgentInstruct`(原始文档驱动的多 agent 三段流,涵盖 tool-use flow),核心是用合成代替人工标注。
	- 第二条是 "**comprehensive data synthesis framework**" 主线,从 `2307.16789_ToolLLM`(RapidAPI 16464 APIs + ChatGPT 标注多步轨迹 + DFSDT + ToolEval)到 `2501.12851_ACEBench`(4538 合成 APIs + 三轨 Normal/Special/Agent + LLM-free 评分),关注如何在数千工具规模上同时做训练数据与评测。
	- 第三条是 "**real-world environments**" 的环境替代主线,`2403.07714_StableToolBench` 用 cache→真实调用→LLM 模拟器的虚拟 API server 解决 ToolBench 的 API 漂移,`2505.04588_ZeroSearch` 则把搜索引擎替换成被 SFT 成 "扮演搜索引擎" 的 frozen simulation LLM。
	- **Kimi K2** 落在三条主线的交点(`kimi-k2.md §3.1.1`):以 Self-Instruct/AgentInstruct 风格的合成 + 演化(hierarchical domain evolution of synthetic tools)构造 tool repository,以 ACEBench/ToolLLM 风格的 rubric-based 任务 + 多 agent 轨迹生成做大规模框架,并把 StableToolBench/ZeroSearch 的环境模拟器升级为 "functionally equivalent to a world model" 的 tool simulator + 真实执行沙箱的混合。

**Evolution at a glance**:
  - T1(synthetic data generation 主线):`2212.10560_SelfInstruct`(2022)→ `2407.03502_AgentInstruct`(2024)→ **Kimi K2**;贯穿问题——如何在不依赖人工标注/真实交互的前提下大规模合成多样、高质量的指令-响应数据(`2212.10560_SelfInstruct §1`;`kimi-k2.md §3.1.1`)。
  - T2(comprehensive data synthesis framework 主线):`2307.16789_ToolLLM`(2023)→ `2501.12851_ACEBench`(2025)→ **Kimi K2**;贯穿问题——如何在数千真实/合成工具的规模上同时构造训练轨迹与可稳定评测的基准(`2307.16789_ToolLLM §1`;`kimi-k2.md §3.1.1`)。
  - T3(real-world environments 主线):`2403.07714_StableToolBench`(2024)→ `2505.04588_ZeroSearch`(2025)→ **Kimi K2**;贯穿问题——真实工具环境代价高、不稳定,如何用 LLM 自身充当环境/世界模型去替代真实调用(`2403.07714_StableToolBench §1`;`kimi-k2.md §3.1.1`)。

## §B 背景速览 (Primer)

> 面向 NLP researcher:标准 NLP 背景(transformer、pretraining、RLHF、常规 eval)不解释,只讲这批文献自己引入的东西。

- **基础概念**:

  | Term | 一句话定义 | Anchor |
  |------|-----------|--------|
  | `ToolBench` | ToolLLM 构造的 16464 真实 API / 126486 多步轨迹指令-解数据集 | `2307.16789_ToolLLM §2` |
  | `DFSDT` | Depth-First Search-based Decision Tree,允许多路评估与回退的推理/标注算法 | `2307.16789_ToolLLM §2.3` |
  | `ToolEval` | ChatGPT-as-judge 的自动评测器,给 pass rate / win rate | `2307.16789_ToolLLM §3.1` |
  | `Virtual API server` | cache→真实 API→LLM-simulated response 的固定调用链,替代漂移的真实 API | `2403.07714_StableToolBench §3.1` |
  | `SoPR / SoWR` | Solvable Pass Rate / Solvable Win Rate,只在预判为可解的子任务上算分 | `2403.07714_StableToolBench §3.2` |
  | `simulation LLM` (`π_ψ`) | ZeroSearch 中被 SFT 成扮演搜索引擎的 frozen LLM,按需吐 useful/noisy 文档 | `2505.04588_ZeroSearch §3.1` |
  | `Normal / Special / Agent` | ACEBench 的三条评测轨:固定 QA / 不完美指令 / 多 agent 沙箱交互 | `2501.12851_ACEBench §3.1` |
  | MCP tools / tool simulator | K2 的真实工具来源(Model Context Protocol);"functionally equivalent to a world model" 的工具执行模拟器 | `kimi-k2.md §3.1.1` |

- **问题设定**: 训练目标 = 让 LLM 在面对陌生 tool-set 时,以多轮 reasoning→tool-call→observation→error-correction 的形式完成任务轨迹;评测则在多轮 tool-calling 基准上以准确率度量——K2 报告 `τ²-Bench` 66.1 Pass@1 与 `ACEBench (En)` 76.5(`kimi-k2.md §4.1.1`, `§4.1.2`)。同批文献内部用到的评测包括 ToolEval 的 pass/win rate(`2307.16789_ToolLLM §3.1`)、StableToolBench 的 SoPR/SoWR(`2403.07714_StableToolBench §3.2`)、ACEBench 的 End-to-End / Process Accuracy 与 √-样本量加权 Overall Acc(`2501.12851_ACEBench §3.2`)。

- **核心挑战**:
  - 真实交互信号稀缺且不可规模化——"real-world environments … difficult to construct at scale due to cost, complexity, privacy and accessibility constraints"(`kimi-k2.md §3.1.1`);ToolBench 上仅 44.4% API 调用成功也是其症状(`2403.07714_StableToolBench §1`)。
  - 单线 CoT/ReACT 误差传播、无法回退——多步 tool-use 一旦走错就难恢复,这是 DFSDT 的直接动机(`2307.16789_ToolLLM §1`, `§2.3`)。
  - 真实环境不稳定 → 评测不可复现——live API 漂移 + 弱 gpt-3.5 evaluator 使基准分数无法跨系统/跨时间比较(`2403.07714_StableToolBench §1`, `§2`)。
  - LLM-as-judge / 真实 API 评分成本高且不稳——ACEBench 因此显式追求 LLM-free 评分(`2501.12851_ACEBench §1`, `§2`)。
  - 真实搜索引擎做 RL 训练成本极高、文档质量不可控——ZeroSearch 报告 64000 次查询的 API 成本与噪声问题(`2505.04588_ZeroSearch §1`, `§2.2`)。

- **方法直觉**:
  - T1(synthetic data generation):押注 "frozen LM 已隐含任务知识" —— 用少量种子 + LM 自生成 + 过滤就能滚出大规模指令数据;后续把种子从手工 prompt 换成原始文档,并加 agent 化的 refine 提升复杂度(`2212.10560_SelfInstruct §1`, `§2.2`;`2407.03502_AgentInstruct §1`, `§2`)。
  - T2(comprehensive data synthesis framework):押注 "tool repository 规模 + 自动轨迹标注 + 自动评测" 三件套同时搭起来 —— 数据、模型、评测一起构造,才能让开源模型在数千真实 API 上接近闭源 SOTA(`2307.16789_ToolLLM §1`;`2501.12851_ACEBench §1`)。
  - T3(real-world environments → simulated):押注 "LLM 本身能扮演环境" —— 用 cache + LLM 模拟器(StableToolBench)或被 SFT 成搜索引擎的 simulation LLM(ZeroSearch)取代真实调用,在保真度可接受的前提下换得稳定性、可控性与零 API 成本(`2403.07714_StableToolBench §1`, `§3.1`;`2505.04588_ZeroSearch §1`, `§3.1`)。

## Kimi K2 的 Agentic 数据合成流水线(源论文方法)

> 本节是源论文 Kimi K2 自身的方法,也是后文 §C 每篇 ref 的 "Position relative to Kimi K2" 与 §D / §E 比较的共同基准。K2 把 agentic tool-use 数据合成组织成**三段流水线**:`tool spec 生成 → agent/task 生成 → trajectory 生成与过滤`(`kimi-k2.md §3.1.1`,Fig 8)。下面按论文命名的各组件展开;标注 `[inference]` 处为读者推断、非论文原话。

**流水线总览(Fig 8)**

![Figure 8(a)：合成 tool specs、agents、tasks 的流水线](images/f543c55731e798d6f9adffaefa42963516c6dadb115df8ebe5fed212e48198e9.jpg)

*读图 8(a)*:从真实工具(GitHub 上的 MCP,即 Model Context Protocol,一种工具调用协议 `[inference]`)与合成工具(层次化领域演化)汇成工具库;再给每组工具集合成一个 agent(系统提示 + 工具子集),并为每个 agent 合成带 rubric 的任务(`§3.1.1`)。

![Figure 8(b)：多 agent 轨迹生成与过滤](images/a4b7b2893b028f119ad8b072426771298caeeb7117a5dc5cf6d92af2a945080b.jpg)

*读图 8(b)*:一个多 agent 流程——用户与 agent 多轮对话,工具调用结果回流,最后由裁判按 rubric 过滤(机制细节见下)(`§3.1.1`)。

**组件逐项**

- **Domain Evolution and Tool Generation** — 工具库两路互补。一路直接从 GitHub 抓 **3000+ 真实 MCP 工具**;另一路走**层次化领域演化**:先定大类(金融交易、软件应用、机器人控制),在每个大类下演化出具体应用域,再为每个域合成专门工具,共得 **20000+ 合成工具**。两类工具在 t-SNE 上覆盖互补区域(Figure 9,本文化叙述、不嵌图)(`§3.1.1`)。
- **Agent Diversification** — 合成上千个 distinct agent;每个 agent 由**一个系统提示 + 一组工具子集**定义,由此产生能力、专长、行为模式各异的一批 agent,覆盖尽量多的使用场景(`§3.1.1`)。
- **Rubric-Based Task Generation** — 对每个 agent 配一组从简到繁的任务;每个任务带一份显式 **rubric**(可逐项核对的评分细则 `[inference]`),内容包括成功判据、预期的工具使用模式、评估检查点。rubric 化让后续过滤有客观、一致的依据(`§3.1.1`)。
- **Multi-turn Trajectory Generation** — 多轮轨迹由两个组件合成:
  - **User Simulation**:LLM 生成带有不同沟通风格与偏好的虚拟用户画像(persona),与 agent 多轮对话,造出自然的交互模式(`§3.1.1`)。
  - **Tool Execution Environment**:一个工具执行模拟器扮演 RL 中的环境角色(论文称其**功能上等价于一个世界模型** `[inference]`)——它执行工具调用、维护并更新状态、引入可控随机性,产出成功 / 部分失败 / 边缘情形(`§3.1.1`)。
- **Quality Evaluation and Filtering** — 一个 LLM 裁判按任务 rubric 给每条轨迹打分;只留满足成功判据的轨迹用于训练,同时允许任务完成策略的自然变化(`§3.1.1`)。
- **Hybrid Approach with Real Execution Environments** — 模拟器保真度有限;对保真度至关重要的场景(尤其编码与 SWE),再用**真实执行沙箱**补足:实际跑代码、跑测试,用测试通过率作奖励真值(ground-truth)反馈(`§3.1.1`)。

**设计取舍(读者推断)**

- **为什么用工具执行模拟器而不只用真实沙箱** `[inference]`:真实环境没法扩到这种广度与多样性。工具执行模拟器用 "保真度换覆盖",再用真实沙箱把编码子集的 ground truth 锚定回来。本文描述了这套设计,但未显式把它表述成 "保真度 vs 覆盖度" 的折中 `[inference]`。
- **本质是大规模 rejection sampling** `[inference]`:用一个廉价分布提议候选,再用一个昂贵真值接受 / 拒绝——对应到这里:模拟器扩广度,真实沙箱锚正确性,rubric 做过滤(`§3.1.1`)。

> 各组件的渊源(模拟器 ← StableToolBench / ZeroSearch;rubric 过滤 ← Self-Instruct / ToolLLM / ACEBench;合成 + 演化 ← Self-Instruct / AgentInstruct;三件套框架 ← ToolLLM / ACEBench)见 §D 演化脉络与 §E 深度对比。

## §C 逐篇阅读

> 三条 thread 主线作为 §C 的 sub-heading(与 §D.1 一一对应);每条主线内部按 `year` 升序。每篇条目统一字段:**Title** · **Problem & motivation** · **Core contributions** · **Workflow**(from notes,以 bullet 呈现)· **Figures** · **Headline result** · **Limit** · **Position relative to Kimi K2**。

### T1 — Synthetic data generation (seed-and-evolve)

#### `2212.10560_SelfInstruct` (2022, ancestor)

- **Title**: "SELF-INSTRUCT: Aligning Language Models with Self-Generated Instructions", Yizhong Wang et al., 2022(`§header / §Abstract`)。
- **Problem & motivation**:
  - **Problem**: 指令微调依赖人工标注,数据 "limited in quantity, diversity, and creativity",且偏向流行 NLP 任务,限制 zero-shot 泛化(`§Abstract`, `§1`)。
  - **Why it matters**: 指令集的覆盖/多样性直接驱动 zero-shot 泛化,人工标注 bottleneck 阻碍通向更可泛化模型(`§5`)。
  - **Motivation**: 预训练 LM 已隐含任务知识,可用 "semi-automated process using instructional signals from the model itself" 诱导出新任务,几乎不需人工标注(`§1`, `§2`)。
- **Core contributions** (§1):
  - SELF-INSTRUCT:用极少人工标注数据诱导 instruction-following 能力的方法。
  - 用大量指令微调实验证明其有效性。
  - 发布 52K 指令合成数据集 + 一组人工新任务供建模/评测。
- **Workflow** (from notes;`§2.2`–`§2.3`):
  - **(1) Seed + instruction generation** — 从 175 条人工种子任务(25 classification + 150 non-classification)出发,每轮采样 8 条(6 seed + 2 已生成)做 in-context example,提示 frozen GPT3 生成新指令(Table 5,Temp 0.7)。
  - **(2) Classification Task Identification** — Yes/No 路由:用 12 条 classification + 19 条 non-classification few-shot 示例(Table 6)判定指令是否 "输出为有限标签集" 的分类任务;仅用于决定第 (3) 步走哪种 instance 生成策略。
  - **(3) Instance generation** — 分类任务走 Output-first(先生成 label 再条件化生成 input,避免 input 偏置 label);其余走 Input-first(先生成 input 再 output)。
  - **(4) Filtering and Postprocessing** — ROUGE-L<0.7 去重 + 关键词排除 + 相同实例/输出重复输入过滤,幸存者回灌 task pool。
  - **(5) Finetune the LM** — 多模板编码把累积合成数据(滚到 52K 指令)SFT 回原 GPT3,2 epochs;总成本 ≈ \$600 + \$338。
- **Figures** (1):

  ![Figure 2 — High-level overview of SELF-INSTRUCT: seed task pool → sample → LM generates instructions + instances → filter → re-add to pool → later fine-tune the LM.](refs/2212.10560_SelfInstruct/images/33209519e7be3e607ee242cff3663f56a47c69e4537273a91d7b31c64364346b.jpg)

  *Why this figure*: 既是系统总览又是数据构造管线本身,承载方法核心机制。Anchor `§2.2`。
- **Headline result** (Table 3, `§4.3`):
  - SUPERNI zero-shot 上 GPT3_SELF-INST = 39.9 ROUGE-L,vs vanilla GPT3 的 6.8(+33.1 abs)。
  - 与 InstructGPT_001(40.8)并驾齐驱;配 SUPERNI 训练后到 51.6。
  - 数据审计(200 样本):92% 有效指令、79% 输入合适、58% 输出正确(`§3.3`, Table 2)。
- **Limit** (`§8`, `§4.5`):
  - 继承 LM 局限,对 uncommon / 创意指令脆弱。
  - 迭代循环放大 LM 偏见,分类任务难产出均衡标签。
  - 数据规模在 ~16K 指令后 plateau(SUPERNI 上更早)。
- **Position relative to Kimi K2** (`kimi-k2.md §3.1.1`):
  - 直接原型:K2 的 "hierarchical domain evolution of synthetic tools" + rubric-based task generation + LLM-judge 过滤 = Self-Instruct "种子→生成→过滤→回灌" 范式在 tool 语境下的扩展。
  - K2 显式把 Self-Instruct 列入 synthetic-data-generation 同类,承袭其过滤与种子-演化结构。

#### `2407.03502_AgentInstruct` (2024, same-problem)

- **Title**: "AgentInstruct: Toward Generative Teaching with Agentic Flows", Arindam Mitra et al. (Microsoft Research), 2024(`§header`)。
- **Problem & motivation** (`§1`):
  - **Problem**: 大规模多样、高质量合成 post-training 数据难做——朴素模仿教师模型会 model collapse、只学风格不学能力,且先验配方依赖手工 seed prompt + 重人工过滤。
  - **Why it matters**: 合成数据的规模与多样性是 post-training/SLM 的瓶颈,缺多样性/复杂度控制反而损害模型。
  - **Motivation**: 带 reflection、工具、迭代的 multi-agent workflow 能超越底层 LLM、模拟场景同时生成 prompt 与 response、并自动化 curate;故从丰富的原始文档(而非手工 prompt)生成数据,促进学更通用的能力。
- **Core contributions** (§Abstract / §1):
  - AgentInstruct:只用原始文档/代码作 seed、同时生成 prompt 与 response 的可扩展 agentic 框架(Generative Teaching)。
  - 一个覆盖 17 项能力(阅读理解 / 文本修改 / tool-API use / coding / RAG / 创意写作 等)的 ≈25.8M-pair post-training 数据集。
  - Orca-3(Mistral-7B 微调),相对 Mistral-7B-Instruct 与 Orca-2.5 取得大幅提升。
- **Workflow** (from notes;`§2`–`§2.3`):
  - **(1) Seed assembly** — 从 KnowledgePile / AutoMathText / OpenStax / github-code-clean 收集原始 seed(文档 / 代码 / API 描述),无 benchmark/task-specific seed。
  - **(2) Content Transformation Flow** — Content Transformation Agent(如 API Library Reconstruction agent / Argument Passage Generator)把 raw seed 转成结构化中间表示;tool-use 时由 `API Retrieval Agent` 迭代搜索相似代码扩展 API 列表。
  - **(3) Seed Instruction Generation Flow** — 按 taxonomy(阅读理解 43 / 文本修改 18 / tool-use 6 类)由各 agent 生成多样 (passage, question) / 任务。
  - **(4) Instruction Refinement Flow** — Suggester-Editor agent 对迭代加复杂度:把题改不可答、翻转答案、加 distractor、增多步。
  - **(5) Response generation + verification/filtering** — agentic flow(LLM + 工具:search / code interpreter / calculator)生成 response 并自动验证/过滤,产出 ≈22M AgentInstruct pairs。
- **Figures** (1):

  ![Figure 3 — Thematic overview: Content Transformation Flow converts the seed; Seed Instruction Generation Flow creates task instances following a taxonomy; Refinement Flow explores the neighborhood of each seed point.](refs/2407.03502_AgentInstruct/images/1df76ffe4ca7d2077396a97149a881b9e5d1bbad25321eb7c58e9566dfd2ccaf.jpg)

  *Why this figure*: 唯一一张三段流总览图,直接承载 "原始 seed → 多 agent → refined instruction" 这一核心机制。Anchor `§2` / Figure 3 caption。
- **Headline result** (`§1`, `§4.2` / Table 7):
  - Orca-3 vs Mistral-7B-Instruct:AGIEval +40%、MMLU +19%、GSM8K +54%、BBH +38%、AlpacaEval +45%。
  - summarization 微幻觉率 −31.34%(`§4.6`)。
- **Limit** (`§5`):
  - 仍需人工为每 skill 搭建 agentic flow(扩展性)。
  - 合成数据难捕捉真实世界细微差异;输出质量受 seed 质量上界约束。
  - multi-agent + LLM + tools 生成资源密集;seed bias 会被放大。
- **Position relative to Kimi K2** (`kimi-k2.md §3.1.1`):
  - 直接原型:K2 的 "Tool spec generation → Agent and task generation → Trajectory generation" 是 AgentInstruct 三段流的 tool-use 对应(tool spec ↔ Content Transformation,task generation ↔ Seed Instruction,trajectory + LLM-judge ↔ Refinement + 验证/过滤)。
  - K2 显式把 AgentInstruct 列为 synthetic-data-generation 同类,承袭其 "agentic flow 合成 prompt+response" 与 Suggester-Editor 风格的复杂度升级(WizardLM-style evolve)。

### T2 — Comprehensive data synthesis framework (thousands of tools)

#### `2307.16789_ToolLLM` (2023, ancestor)

- **Title**: "ToolLLM: Facilitating Large Language Models to Master 16000+ Real-World APIs", Yujia Qin et al., 2023(`§header`)。
- **Problem & motivation** (`§1`, `§Abstract`):
  - **Problem**: 开源 LLM(LLaMA)只在语言任务上 instruction-tune,无法用真实 REST API;SOTA tool-use 能力锁在 ChatGPT/GPT-4 等闭源模型里。
  - **Why it matters**: 缺开源 tool-use 能力,社区无法 democratize agentic AI、把 LLM 延伸到应用生态。
  - **Motivation**: 先验 tool 数据集 API 范围小、限单工具、靠 CoT/ReACT 误差传播只走一条路;故建大规模多工具数据集 + 可回退搜索来补缺。
- **Core contributions** (§Abstract / §1):
  - **ToolBench**:覆盖 16464 真实 REST API(RapidAPI)、单/多工具场景、126486 指令-解路径对的自动构造数据集。
  - **DFSDT**:Depth-First Search-based Decision Tree,允许多路评估、回退坏步、扩展搜索空间的推理/标注算法。
  - **ToolEval**:ChatGPT-as-judge 自动评测器(pass rate / win rate),与人一致率 87.1% / 80.3%。
  - **ToolLLaMA + neural API retriever**:LLaMA-2 7B 微调 + BERT 检索器,端到端 tool-use 管线。
- **Workflow** (from notes;`§2`–`§3.2`):
  - **(1) API collection** — 爬 RapidAPI(10853 tools/53190 APIs)→ 测试 + 质量过滤 → 3451 tools / 16464 APIs(49 类)。
  - **(2) Instruction generation** — I1/I2/I3(单工具 / 类内多工具 / 集合内多工具)每 setting 采 2–5 tools + 3 条 seed,提示 `gpt-3.5-turbo-16k` 出 (instruction, relevant-API) 对,过滤幻觉 API。
  - **(3) Solution path annotation (DFSDT)** — pre-order 遍历,每节点 `Thought/API/Parameters` + 真实调用 API;遇死路发 `Finish by Giving Up` 触发 `diversity_user_prompt` 走不同 sibling,直到一条 valid path 到 `Finish with Final Answer`。
  - **(4) Model + retriever training** — LLaMA-2 7B 位置插值扩 4096→8192 微调;BERT-BASE + Sentence-BERT 对比训练 API retriever。
  - **(5) Evaluation (ToolEval)** — ChatGPT ≥4 票多数决 pass rate,≥4 票 pairwise(六准则)win rate。
- **Figures** (3):

  ![Figure 1 — Three phases of constructing ToolBench, plus API retriever and ToolLLaMA training.](refs/2307.16789_ToolLLM/images/c0a6861527f16537d68f65bc1294f22ae3e40c332e4619dce9cc423943e69284.jpg)

  *Why this figure*: 全流程总览——数据构造 → 训练 → 推理 → 评测。Anchor `§2`, `§3`。

  ![Figure 3 — Hierarchy of RapidAPI (tools ⊃ APIs) and the instruction-generation process.](refs/2307.16789_ToolLLM/images/144f0f90be20d4b0a974aaf033d85e65cbf336c1a3cce6a1c5e8e71e244d11d4.jpg)

  *Why this figure*: 直接说明 tool 与 API 的层级关系及 instruction 如何在 API 子集上采样。Anchor `§2.2`。

  ![Figure 4 — DFSDT vs CoT/ReACT (left); part of the DFSDT annotation process using ChatGPT (right).](refs/2307.16789_ToolLLM/images/9d2aa5d665eaabd9624f97492279552473e3b50c0032cc30806dd8fc9dd6125a.jpg)

  *Why this figure*: 直接展示 DFSDT 这一核心标注/推理子系统的搜索树结构。Anchor `§2.3`。
- **Headline result** (Table 4, `§3.2`):
  - ToolLLaMA + DFSDT 平均 66.7% pass rate / 60.0% win rate,接近 ChatGPT-DFSDT(64.8 / 64.3),仅次 GPT-4-DFSDT(71.1 / 70.4)。
  - 带 retriever 升至 67.3 / 63.1,甚至超过 oracle-API 设定。
  - APIBench OOD 上 ToolLLaMA + retriever 胜 Gorilla+BM25(`§3.3`, Table 5)。
- **Limit** (`§1`, `§2.3`, `§3.2`, A.5):
  - 即便 GPT-4 在 ReACT 下也找不到 valid path(DFSDT 的动机)。
  - Vicuna/Alpaca pass rate=0,说明通用对话微调不带来 tool-use 能力。
  - ToolEval win-rate 与人一致率仅 80.3%,tool-use 评测仍是开放问题。
- **Position relative to Kimi K2** (`kimi-k2.md §3.1.1`):
  - 直接原型:K2 的 "Tool spec generation → Agent and task generation → Trajectory generation" 三阶段与 ToolLLM 的 "API 库 → 指令生成 → DFSDT 轨迹标注" 结构同构。
  - K2 显式把 ToolLLM 引为 "comprehensive data synthesis framework" 范例("teaching thousands of tools effectively"),承袭其大规模 tool repository(3000+ MCP + 20000+ synthetic)与 multi-turn trajectory 标注思想。
  - 但 K2 把 ChatGPT 真实调用标注换成 simulator + 真实沙箱混合执行,把 ToolEval 的 pass/win judge 升级为大规模 rejection sampling。

#### `2501.12851_ACEBench` (2025, benchmark)

- **Title**: "ACEBench: Who Wins the Match Point in Tool Usage?", Chen Chen et al. (USTC / Huawei Noah's Ark Lab), 2025(`§header`)。
- **Problem & motivation** (`§Abstract`, `§1`):
  - **Problem**: 已有 tool-use benchmark 场景有限、缺真实多轮对话评测、评测维度窄、且依赖 LLM 或真实 API 执行做评分,代价高且不稳。
  - **Why it matters**: tool use 把 LLM 延伸到 math/coding/reasoning 等专门域,需稳健、低成本、跨真实场景的评测度量真实能力与可解释性。
  - **Motivation**: 真实用户给的指令常不完美,tool call 常是多轮动态交互的一部分;故基准须同时探测 robustness、interactivity、atomic-level 能力与 personalization。
- **Core contributions** (§1):
  - **Comprehensive Benchmark Evaluation**:覆盖多场景,含细粒度视角、不完美指令下的评估、及更稳定的度量。
  - **Sandbox Environment and Automated Evaluation System**:从真实场景抽象出的 sandbox 构造方案 + 端到端自动评测,支持多轮/多步 tool 调用。
  - **Extensive Experimental Validation**:证明基准给出更全面的分析与更强的模型区分度。
- **Workflow** (from notes;`§3.1`, `§3.2`):
  - **(1) Normal & Special data construction** — 以真实 API 为参考,`API Synthesis module` 用分层 self-evolving 上下文树造合成 API(4538 个,8 域 / 68 子域);`Dialogue Construction pipeline` 每实例采样 3–6 candidate API,简单用模板、复杂用多 agent(user/assistant/tool)管线。
  - **(2) Agent data construction** — `Scenario Construction` 把真实场景(移动 app / 外卖 / 金融 / 出行)模块化(状态变量 + 属性集);`Sandbox Environment Construction` 建隔离环境 + 标准化接口 + 动态属性管理 + execution-monitoring;`Question Design` 按预定义多轮 spec 迭代专家标注。
  - **(3) Multi-stage verification** — `Automated Quality Inspection`(4 维规则 + LLM 语义验证 + 投票)+ `Human Quality Inspection`(3-LLM 辅助 + 两专家评审 + 第三专家合并,三轮优化)→ 2000 条双语条目。
  - **(4) Evaluation** — Normal 走 AST 评分(允许多答案 candidate pool);Special 走 problem-identification 评分;Agent 走 state-transition 的 End-to-End Accuracy(所有 instance attribute 精确匹配)+ Process Accuracy(n/m);Overall Acc = √-样本量加权。
- **Figures** (2):

  ![Figure 1 — Dataset construction pipeline: (a) Normal/Special API synthesis + dialogue generation; (b) Agent scenario + sandbox + question design.](refs/2501.12851_ACEBench/images/04453f94cfc954a5a67e22ea8250680f93f88fab39fe3e08f87c668bd6229cbc.jpg)

  *Why this figure*: ACEBench 三轨数据构造方法的总览——也正是 K2 借鉴的 "comprehensive data synthesis framework"。Anchor `§3.1.1`。

  ![Figure 5 — Evaluation overview: Normal (AST parse), Special (imperfect-instruction defect diagnosis), Agent (state-transition analysis via user-model interaction).](refs/2501.12851_ACEBench/images/683ffc3ebd5c5851fddda6bae77aa4e62c5cfd6dcf6c3e6de737c08ab8ad380f.jpg)

  *Why this figure*: 直接展示三条轨各自如何评分——ACEBench 评测设计的核心。Anchor `§3.2`。
- **Headline result** (Table 7, `§F`;K2 自报 `kimi-k2.md §4.1.2`):
  - ACEBench English 上 Kimi-k2-0711 Overall = 77.4%,开源第一,胜 Qwen2.5-Coder-32B-Instruct(73.9)、LoopTool-8B(73.4)、DeepSeek-V3(71.1)。
  - K2 的 Agent(English)= 65.0,为所有开源最高,与 GPT-4-Turbo(62.5)同档。
  - ⚠️ K2 自报 ACEBench (En) Overall = 76.5(`§4.1.2`),与论文的 77.4 存在口径差异(不同 split/版本)。
- **Limit** (`§Limitations`, `§4.1`):
  - 测试数据是 LLM 生成,与真实应用仍有差距。
  - Agent 场景靠人工构造,限制多样性与覆盖。
  - fine-tuned tool 模型在 Special 数据上崩塌;多数模型 Agent End-to-End < 50%。
- **Position relative to Kimi K2** (`kimi-k2.md §3.1.1`, `§4.1.1`):
  - 双重角色——(a) **benchmark**:K2 的旗舰 tool-use 评测之一(76.5);(b) **直接原型**:K2 自陈 "inspired by ACEBench's comprehensive data synthesis framework"。
  - 承袭其分层 self-evolving API 合成 + 多 agent(user/assistant/tool)轨迹生成 + sandbox + 自动/人工两阶段质检思想。
  - K2 把 ACEBench 的 `Sandbox Environment Construction` 与 `API Synthesis module` 升级为规模化的 tool repository + tool simulator,并保留 rubric + LLM-judge 过滤做大规模 rejection sampling。

### T3 — Real-world environments → simulated environment

#### `2403.07714_StableToolBench` (2024, same-problem)

- **Title**: "StableToolBench: Towards Stable Large-Scale Benchmarking on Tool Learning of Large Language Models", Zhicheng Guo et al., 2024(`§header`)。
- **Problem & motivation** (`§1`, `§2`):
  - **Problem**: 依赖真实在线 API 的大规模 tool-learning 基准不可复现——ToolBench 上仅 44.4% API 调用成功,复现的 Pass Rate 远低于原报。
  - **Why it matters**: 不稳定就无法跨系统/模型/时间比较分数,动摇 tool-learning 评测的前提。
  - **Motivation**: 两个不稳定源——(i) 真实 API 状态漂移(过期/鉴权失败/不可用);(ii) gpt-3.5 自动 evaluator 太弱,判不了可解性与答案;故基准须同时脱离 live web 与弱 judge。
- **Core contributions** (§1):
  - 一个含大量 cached、stable、simulated API 的 tool-learning 基准,兼顾 API 稳定性与真实性,配更稳定的评测度量。
  - 实验证明基准在各类 API 失败下仍给出稳定的模型表现。
  - 虚拟 API 系统在 reality、diversity、reliability 上与真实 API 系统可比。
- **Workflow** (from notes;`§3.1`, `§3.2`):
  - **(1) Cache lookup (Caching System)** — 对 `(e, args)` 查 cache(键为 category/tool/API-name/arguments),命中直接返回,miss 转步骤 2。
  - **(2) Real-API fallback** — 真实调用以 "maintain the reality",成功写回 cache,失败转步骤 3。
  - **(3) LLM API simulation (API Simulator)** — gpt-4-turbo 凭 API 文档 + ≤5 条 few-shot cached 例子 mock `{"error":"", "response":"..."}`,写回 cache。
  - **(4) Solvable-task judging** — gpt-4-turbo / gemini-pro / claude-2 多数票筛可解任务,得 765/1100 静态可解子集。
  - **(5) Stable scoring** — gpt-4-turbo 评 Solved/Unsolved/Unsure 给 SoPR(1/0/0.5),pairwise 评 SoWR。
- **Figures** (2):

  ![Figure 5 — Virtual API server calling process: cache → real API → simulator, with write-back to cache.](refs/2403.07714_StableToolBench/images/ef5487c41358e1fb1125f908ff7ad10123dea1c84c60c9656901588201d34ccc.jpg)

  *Why this figure*: 这张图是 K2 "tool simulator" 思想的直接祖先——一条确定性查询链,失败时退化到 LLM 模拟器。Anchor `§3.1`, Figure 5。

  ![Figure 6 — SoPR evaluation process: solvable-task filter then GPT-4 answer judging.](refs/2403.07714_StableToolBench/images/59057d096e5435d0c348a2b55edba48851847bc76693d236baa0c502b2119e64.jpg)

  *Why this figure*: 直接展示替换 ToolBench 不稳定 gpt-3.5 Pass/Win Rate 的两阶段评测。Anchor `§3.2`, Figure 6。
- **Headline result** (Table 12, `§4.2`, `§4.3`):
  - 虚拟 API server 下,即使手动关掉 50% 真实 API,SoPR 仍基本不变(gpt-4-turbo + DFS 全六组平均:0% down = 73.2±1.1,50% down = 74.2±1.3)。
  - Turing test 中人类判定模拟 API "Overall" 上比真实 API 还更像真实;90% 模拟输出被认为合理遵循文档。
- **Limit** (`§Limitations`):
  - GPT-4 既是 evaluator 又是 simulator backbone,代价高。
  - GPT-4 在同名版本下可能被升级,改变模拟行为;cache 长期有效性对未见方法未明。
  - 评测仍依赖闭源 GPT-4 judge(GPT-3.5 准确率全 <70%,Table 8)。
- **Position relative to Kimi K2** (`kimi-k2.md §3.1.1`):
  - 直接原型:K2 的 "tool simulator (functionally equivalent to a world model)" 直接对应 StableToolBench 的 `API Simulator`,但 K2 把它从评测时的 fallback 提升为训练数据生成的主路径,并额外维护 tool 执行后的状态以支持多步持久交互。
  - K2 显式把 StableToolBench 列为 synthetic-data-generation 同类,承袭其 "用 LLM 模拟器替代真实 API" 与混合调用思想(K2 表述为 "hybrid simulation + real execution sandboxes")。

#### `2505.04588_ZeroSearch` (2025, same-problem)

- **Title**: "ZEROSEARCH: Incentivize the Search Capability of LLMs without Searching", Hao Sun et al. (Tongyi Lab, Alibaba), 2025(`§header`)。
- **Problem & motivation** (`§1`, `§2.2`):
  - **Problem**: 用真实搜索引擎做 RL 训练 LLM 的搜索能力有两个病灶:(1) 文档质量不可控,注入噪声/不稳;(2) 频繁 rollout 带来 prohibitively 高 API 成本。
  - **Why it matters**: 每 RL run 数十万次付费、限流搜索调用使真实引擎训练不可规模化;噪声检索使 reward signal 不稳。
  - **Motivation**: LLM 已编码世界知识,与真实搜索引擎的唯一差距是文本风格,轻量 SFT 即可弥合;用 LLM 当引擎还能获得 *可控* 的文档质量,支持由易到噪的 curriculum。
- **Core contributions** (§1):
  - ZEROSEARCH:训练时完全不与真实搜索引擎交互、却能激发真实引擎级搜索能力的 RL 框架。
  - 轻量 SFT 把 LLM 变成按需吐 useful/noisy 文档的检索模块;curriculum rollout 逐步降质文档以激发推理。
  - 广泛 in/out-of-domain 实验证明零 API 成本下胜过真实引擎基线,且跨 base/instruct、跨 REINFORCE/PPO/GRPO 通用。
- **Workflow** (from notes;`§3.1`–`§3.6`):
  - **(1) Search-simulation tuning** — 从真实多轮轨迹抽 query-doc 对,LLM-judge 标 useful/noisy,SFT 教 base LLM(Qwen-2.5-3B/7B/14B-Instruct)按一字 prompt 开关吐对应文档,lr 1e-6。
  - **(2) Multi-turn rollout** — 训练问题(NQ+HotpotQA 合)按 template 喂 policy,policy 发 `<think>`→`<search>query</search>`,frozen π_ψ 返回 5 篇 ~30 词文档封在 `<information>`,循环到 policy 发 `<answer>`。
  - **(3) Curriculum scheduling** — 按指数退火 $p_i = p_s + \frac{b^{i/m}-1}{b-1}(p_e - p_s)$(默认 $b=4$, $m=200$)控制每步 noisy 文档概率,先干净后噪声。
  - **(4) Reward + RL update with document masking** — F1-over-tokens reward(防 EM 过长答案 reward hacking)+ REINFORCE/PPO/GRPO,policy lr 1e-6;document token 被 mask(梯度只算 policy token)。
  - **(5) Evaluation (inference)** — 训练好的 policy 推理时换回真实 Google via SerpAPI,EM 评测。
- **Figures** (1):

  ![Figure 1 — PPO/GRPO training without a real search engine (overview).](refs/2505.04588_ZeroSearch/images/21d249eb2f97bdd5cac1b997f564402102471f7fb16fcad791c28be170e0cc1e.jpg)

  *Why this figure*: 唯一的系统/管线图——展示 policy-model ↔ simulation-LLM 循环及 loss masking 所在位置。Anchor `§3.1`, `§3.6`。
- **Headline result** (Table 3/4, `§4.4`, `§5.2`, `§D`):
  - ZEROSEARCH-base(Qwen-2.5-7B,14B simulator)7 数据集均 40.93 EM,胜 Search-R1-base 用真实引擎的 39.51。
  - SFT-14B simulator(34.47 avg)甚至胜 Google Search(32.81 avg)。
  - 成本 ≈ \$70.8 GPU vs ≈ \$586.7 API(64k 查询)。
- **Limit** (`§6`, `§D`):
  - simulator 部署需 GPU 服务器(与 API 比多了基础设施成本,但可被多 RL job 共享缓解)。
  - simulation server GPU 利用率 bursty(rollout 高、policy update 低);性能随 simulator 参数规模上升,3B 仅够用、14B 才反超。
- **Position relative to Kimi K2** (`kimi-k2.md §3.1.1`):
  - 直接原型:K2 的 "tool simulator (functionally equivalent to a world model)" 与 ZeroSearch 的 `simulation LLM` 思想同源("LLM 本身能扮演环境"),但 K2 把搜索引擎换成 tool 执行环境。
  - K2 的 "maintains and updates state after each tool execution, enabling complex multi-step interactions with persistent effects" + "controlled stochasticity … successes, partial failures, and edge cases" 是 ZeroSearch 的 useful/noisy 文档 + curriculum 退火思想在工具执行结果上的对应。
  - K2 显式把 ZeroSearch 列为 synthetic-data-generation 同类,承袭其 "用 frozen LLM 扮演环境" 的核心赌注。

### Skipped refs (if any)

- (无 skipped refs;6 篇全部为完整条目。)

## §D 演化脉络 (Evolution lineages)

> 仍按 thread 主线组织(与 §E.1 各 paper 的画像一一对应);每条主线/组件链以 **bullet 逐跳**呈现(替代大段连续文本)。每跳一行:`paper (year)` · 该跳的 delta(承袭了什么 → 改了什么)· `痛点 → 推下一跳`,终止于 **Kimi K2**。每跳 anchor 到下游 ref 的 `Problem` / `Position relative to Kimi K2` 或 `kimi-k2.md §1` / `§3.1.1`。

### §D.1 主线演化 (per-family derivation chains)

**T1 — Synthetic data generation (seed-and-evolve)**

- *Thread problem*:人工指令/响应数据 bottleneck → 需在不依赖人工标注的前提下大规模合成多样、高质量数据(`2212.10560_SelfInstruct §1`)。
- **`SelfInstruct` (2022)** · 首立 "种子→生成→过滤→演化" 范式:175 人工种子 + frozen LM 自生成 + ROUGE-L<0.7 过滤 + 回灌。`§1`, `§2.2`
  - *痛点 → 推下一跳*:仍依赖手工 prompt 集,且复杂度不足。
- **`AgentInstruct` (2024)** · 种子从 prompt 换成原始文档;加 **Content Transformation → Seed Instruction → Suggester-Editor Refinement** 三段流,prompt 与 response 都由 agent 合成、复杂度可控。`§1`, `§2`
  - *痛点 → 推下一跳*:通用合成未对准 tool-use,且要规模到数千工具。
- **Kimi K2** · 承袭三段流思想 → 改写为 **Tool spec generation → Agent/task generation → Trajectory generation**;hierarchical domain evolution 构 20000+ 合成工具(= Self-Instruct/WizardLM-style evolve 的工具版);rubric-based task generation 锚定可验证成功标准;LLM-judge 过滤 = 大规模 rejection sampling。`kimi-k2.md §3.1.1`

**T2 — Comprehensive data synthesis framework (thousands of tools)**

- *Thread problem*:如何在数千真实/合成工具的规模上同时构造训练轨迹与可稳定评测的基准,使开源 tool-use 接近闭源 SOTA(`2307.16789_ToolLLM §1`)。
- **`ToolLLM` (2023)** · 首搭端到端三件套——RapidAPI 16464 API + **DFSDT** 多步轨迹标注 + **ToolEval** 自动评测——奠定 "tool repository → trajectory generation → automatic eval" 范式。`§1`, `§2`
  - *痛点 → 推下一跳*:依赖 live API + 弱 gpt-3.5 judge,不可复现、评测维度太窄。
- **`ACEBench` (2025)** · 用分层 self-evolving API 合成 + 三轨(Normal/Special/Agent)+ **LLM-free AST/state 评分**替代,把 tool repository + 轨迹生成 + 评测一起做成稳定基准。`§1`, `§3.1`, `§3.2`
  - *痛点 → 推下一跳*:合成规模(4538 API)与多样性仍受限,Agent 场景须人工构造。
- **Kimi K2** · 承袭 ACEBench 的合成框架(API 合成 + 多 agent 轨迹 + sandbox + 质检)→ 把 4538 合成 API 扩成 **3000+ 真实 MCP + 20000+ 合成演化工具**,把静态 sandbox 升级为带状态/随机性的 **tool simulator + 真实执行沙箱混合**;评测侧直接用 ACEBench(76.5)与 τ²-Bench(66.1)做旗舰。`kimi-k2.md §3.1.1`, `§4.1.2`

**T3 — Real-world environments → simulated environment**

- *Thread problem*:真实工具/检索环境代价高、不稳定、不可规模化 → 需用 LLM 自身充当环境/世界模型替代真实调用(`2403.07714_StableToolBench §1`;`kimi-k2.md §3.1.1`)。
- **`StableToolBench` (2024)** · 首提 cache→真实调用→LLM `API Simulator` 的固定 `API Calling Rules`,证明 LLM 模拟器可让基准在 50% API 下线时仍稳。`§3.1`, `§4.2`
  - *痛点 → 推下一跳*:模拟器只是评测期 fallback,且无状态、保真度听天由命。
- **`ZeroSearch` (2025)** · 把 "LLM 模拟器" 从评测期 fallback 推进到**训练期主环境**:frozen `simulation LLM` π_ψ + useful/noisy SFT + curriculum 退火 + document token masking,使 policy 在模拟环境里学到搜索能力、推理时换回真实引擎即胜真实引擎训练。`§1`, `§3.1`, `§3.3`, `§3.4`
  - *痛点 → 推下一跳*:只吐单文档、无持久副作用,撑不住 tool-use 的多步带状态交互。
- **Kimi K2** · 承袭 "LLM 扮演环境" 核心赌注 → 把 ZeroSearch 的 `simulation LLM` 换成 **"functionally equivalent to a world model" 的 tool simulator**——"maintains and updates state after each tool execution" + "controlled stochasticity … successes, partial failures, and edge cases";并按 StableToolBench 混合思想补**真实执行沙箱**(coding/SWE 拿 ground-truth),以 "hybrid simulation + real execution" 实现 "large-scale rejection sampling"。`kimi-k2.md §3.1.1`

### §D.2 组件谱系 (cross-cutting component genealogies)

**LLM-simulated tool / environment(跨 T2、T3 的平行分支)** — 核心组件:用 LLM 自身扮演工具执行环境。

- **`ToolLLM` (2023)** · 数据生成时坚持**真实 API 调用**——正是它的痛点(44.4% 成功率、不可复现)催生了模拟器分支。`§1` → `2403.07714_StableToolBench §1`
- **`StableToolBench` (2024)** · `API Simulator`(gpt-4-turbo 凭文档 + few-shot mock 响应)把 LLM 模拟器变成**评测期 fallback**。`§3.1`
- **`ZeroSearch` (2025)** · `simulation LLM` 把它推进到**训练期主环境**,并加 useful/noisy + curriculum,把模拟质量从 "保真" 升级到 "可控"。`§3.1`, `§3.3`
- **Kimi K2** · "tool simulator (functionally equivalent to a world model)":在 ZeroSearch 的 "frozen LLM 扮演环境" 之上,新增**执行后状态维护** + **受控随机**(successes/partial failures/edge cases),补上 ZeroSearch 没覆盖的多步持久副作用;并按 StableToolBench 混合思想补真实沙箱(coding/SWE 拿 ground-truth)。`kimi-k2.md §3.1.1`

**LLM-as-judge quality filter(跨 T1、T2 的平行分支)** — 核心组件:用 LLM-judge 在大规模合成数据上做筛选/评分。

- **`SelfInstruct` (2022)** · `Filtering and Postprocessing`:ROUGE-L + 启发式去重。`§2.2`
- **`ToolLLM` (2023)** · `ToolEval`:升级为 ChatGPT-as-judge 的 pass/win rate。`§3.1`
- **`StableToolBench` (2024)** · GPT-4 judge + 三模型多数票筛可解任务,把 "LLM-judge 评测" 稳化为 SoPR/SoWR。`§3.2`
- **`AgentInstruct` (2024)** · 把验证/过滤 flow 内嵌进 agentic pipeline,使 LLM-judge 自动化规模化。`§1`, `§2`
- **`ACEBench` (2025)** · 反向纠偏:为避 LLM-as-judge 代价高且不稳,改用 **LLM-free AST/state 评分** + 仅语义层用 LLM 验证。`§1`, `§3.2`
- **Kimi K2** · 收口为 "LLM-based judge evaluates each trajectory against the task rubrics. Only trajectories that meet the success criteria are retained",并显式表述为 **"large-scale rejection sampling"**——把 Self-Instruct 的 ROUGE-L、ToolEval 的 pass/win、ACEBench 的 rubric 汇成对 trajectory 的 rubric-based rejection sampling。`kimi-k2.md §3.1.1`

*Self-Instruct 的种子-演化组件与 T1 主线链完全重合,指回 §D.1 T1,不在此重述。*

## §E 深度对比 (Comparison — why the differences exist)

> §A–§D 回答了 "每篇是什么" 与 "它们如何演化到 K2"。§E 回答一个不同的问题:**为什么差异存在** —— 后来的工作为什么不沿用前人的假设、改了什么设计、是被什么逼的、换来什么又牺牲什么。§E.1 把对比拆成 **5 张 layer 小表**(Assumption / Core insight / Design / Tradeoff / Failure),每张表横读 = 同一 layer 上各 paper 立场 + 该层 K2 怎么改;纵贯 5 张表看同一 paper = 该篇跨 layer 画像;§E.2 再逐层写成因 prose。Problem 层不单列——6 篇 + K2 实际都在解同一个 "让 tool-use 数据/评测在不依赖真实环境代价的前提下规模化" 的问题,差异不在问题定义而在假设/机制/权衡,故并入各 layer 论证。

### §E.1 逐层对比(5 张 layer 小表)

> 每个 layer 一张窄表:左列 = 该篇在本层的立场,右列 = K2 在本层怎么承袭 / 改写。细节与完整 anchor 见 §C 逐篇条目;成因论证见 §E.2。StableToolBench 不单列成行——它作为第三篇 simulation 工作,与 ZeroSearch / K2 的同构关系在下方 Design 表后的注与 §E.2 Design choice 段展开。

#### Assumption 层(默认假设)

| Paper | 该篇默认假设 → K2 怎么改 |
|-------|--------------------------|
| **SelfInstruct** (2022) | frozen LM 隐含任务知识;环境 = 单轮 prompt→response,无需外部执行 `§1`, `§2.2` → K2 接受 "LM=环境" 但拒绝 "单轮":tool 调用有外部副作用 |
| **ToolLLM** (2023) | 真实 REST API 可大规模稳定调用,故直接打真实 API `§2.3` → K2 不再信其稳定(StableToolBench 复现 44.4% 失败),改用 simulator + 真实沙箱混合 |
| **ACEBench** (2025) | LLM-free AST/state 评分 + 静态 sandbox 足以稳定评测三轨 `§1`, `§3.2` → K2 把静态 sandbox 升级为带状态 / 随机的 simulator |
| **ZeroSearch** (2025) | LLM 已编码世界知识,轻量 SFT 即可弥合;环境 = 一次性文档返回 `§1` → K2 承袭 "LLM=环境" 但拒绝 "一次性",加状态维护 + 受控失败 |
| **Kimi K2** | simulator 必须维持执行后状态、注入受控失败;保真度敏感(coding/SWE)放弃纯模拟、回退真实沙箱 `§3.1.1` |

#### Core insight 层(最核心新思想)

| Paper | 该篇核心新思想 → vs K2 |
|-------|------------------------|
| **SelfInstruct** (2022) | 用模型自身生成做监督源(seed→generate→filter→re-feed) `§1`, `§2.2` → K2 承袭此范式,监督源从指令换成 tool 轨迹 |
| **ToolLLM** (2023) | "tool repository + 多步轨迹标注 + 自动评测" 三件套同时搭起来 `§1` → K2 承袭三件套结构 |
| **ACEBench** (2025) | 互补三轨三角定位 tool-use,评分做成 LLM-free 去代价 / 去不稳 `§1`, `§3.2` → K2 承袭多轨 + 合成框架思想 |
| **ZeroSearch** (2025) | 把搜索引擎替换成 SFT 过的 frozen LLM,curriculum 把质量从 "保真" 升级为 "可控" `§1`, `§3.3` → K2 承袭 "LLM 扮演环境" + "可控质量" |
| **Kimi K2** | **tool simulator ≡ world model**:不是检索替身,而是带状态 + 受控随机(successes/partial failures/edge cases)的执行环境 `§3.1.1` |

#### Design choice 层(机制,为何这样设计)

| Paper | 该篇机制 → vs K2 |
|-------|------------------|
| **SelfInstruct** (2022) | 单一 frozen LM 兼任数据源 + 被微调对象;过滤用 ROUGE-L<0.7 + 启发式 `§2.2` → K2 把 ROUGE-L 换成 rubric LLM-judge rejection sampling |
| **ToolLLM** (2023) | DFSDT(允许回退的深度优先决策树)替代 CoT/ReACT——单线推理遇死路无法回退 `§1`, `§2.3` → K2 把 ChatGPT 真实调用标注换成 simulator + 真实沙箱混合执行 |
| **ACEBench** (2025) | gpt-4o 扮 user simulator 在静态 sandbox 多轮交互;分层 self-evolving 树合成 4538 API `§3.1.1` → K2 扩成 3000+ MCP + 20000+ 合成,静态 sandbox 升级为带状态 simulator |
| **ZeroSearch** (2025) | frozen π_ψ + useful/noisy SFT + curriculum 退火 + document token masking `§3.3`, `§3.4` → K2 把 "一次性文档" 换成 "状态维护 + 受控失败" |
| **Kimi K2** | tool simulator(状态维护 + controlled stochasticity)+ 真实执行沙箱(coding/SWE 用 test-suite pass rate 作 ground-truth)+ rubric rejection sampling;3000+ 真实 MCP + 20000+ 合成演化工具 `§3.1.1` |

> *Abstraction(本层最关键):StableToolBench(cache→真实 API→LLM 模拟器的固定调用链,杠杆 = cache 命中率 `§3.1`)、ZeroSearch(训练期主环境,杠杆 = 文档有用率退火)、K2(训练期主环境,杠杆 = 状态一致性 + 失败覆盖率)三者都是 "LLM 扮演环境" 的实例化,差异只在 simulator 的落点与保真度杠杆——详见 §E.2 Design choice 段。*

#### Tradeoff 层(换来 / 牺牲什么)

| Paper | 换来 / 牺牲什么 → vs K2 |
|-------|--------------------------|
| **SelfInstruct** (2022) | 换 ~\$600+\$338 低成本 + 52K 数据;牺牲——继承 LM 局限,审计仅 58% 输出正确 `§8`, `§3.3` → K2 同样赌低成本合成,但用 rubric + rejection sampling 压质量 |
| **ToolLLM** (2023) | 换真实交互信号 + 16464 API 规模;牺牲——API 漂移致 44.4% 失败、不可复现,ToolEval win-rate 一致率仅 80.3% `2403.07714 §1`, `A.5` → K2 用混合执行保规模、真实沙箱锚正确性 |
| **ACEBench** (2025) | 换稳定低成本的 LLM-free 评测 + 三轴覆盖;牺牲——Agent 场景须人工构造、多样性受限 `§Limitations` → K2 用合成 + 演化把多样性扩到 20000+ 工具 |
| **ZeroSearch** (2025) | 换零 API 成本(\$70.8 GPU vs \$586.7 API)+ 可控文档质量,14B simulator 反超 Google;牺牲——simulator 需 GPU、利用率 bursty `§5.2`, `§6` → K2 承袭 "零 API 成本" 杠杆,但为多步交互加状态维护 |
| **Kimi K2** | 换规模化 + 多步持久交互 + 可控失败覆盖 + 保真度敏感场景的 ground-truth;牺牲——simulation fidelity 有上限须真实沙箱补救,不达标轨迹整体丢弃为 rejection sampling 成本 `§3.1.1` |

#### Failure mode 层(何时失效)

| Paper | 何时失效 → K2 补上了吗 |
|-------|--------------------------|
| **SelfInstruct** (2022) | ~16K 指令后 plateau;迭代放大偏见;分类任务难出均衡标签 `§8`, `§4.5` → K2 未直接解 plateau,但 rubric 过滤压低质量问题 |
| **ToolLLM** (2023) | 真实 API 下线 / 鉴权失效即不可复现;GPT-4 在 ReACT 下也找不到 valid path;通用对话微调 pass rate=0 `§1`, `§2.3`, `§3.2` → K2 用 simulator 脱离 live API,绕开不可复现 |
| **ACEBench** (2025) | fine-tuned tool 模型在 Special 数据上崩塌;多数模型 Agent End-to-End <50% `§4.1`, `§Limitations` → K2 用大规模合成轨迹 + rejection sampling 训更强 base |
| **ZeroSearch** (2025) | simulator 受限于参数规模——3B 仅够用、7B 持平、14B 才反超 Google `§5.2` → K2 同样面临 simulator 保真度边界,但用真实沙箱为保真度敏感场景兜底 |
| **Kimi K2** | 模拟保真度不足时 simulator 输出与真实环境发散 → 对策:凡保真度要紧(coding/SWE)就退回真实沙箱拿 test-suite pass rate 作 ground-truth `§3.1.1` |

### §E.2 逐层 prose(每个段落解释一个差异的成因,不复述事实)

**Assumption —— 为什么 K2 不能沿用前人的环境假设。** 成因是一条被逐步证伪的假设链:每往后一篇,前一篇 "环境是什么" 的假设都在 tool-use 的实际要求下露出破绽,迫使后一篇改写。

- Self-Instruct / AgentInstruct 假设环境是单轮 prompt→response、模型自身即监督源——这对纯指令成立,但对 tool-use 不成立:工具调用有外部副作用,单轮假设承载不了。
- ToolLLM 因此把假设换成 "真实 API 可大规模稳定调用",但这条被复现实验证伪——StableToolBench 测得 ToolBench 仅 44.4% 调用成功(`2403.07714_StableToolBench §1`),基准无法跨时间复现。
- 由此分裂出两条补救:StableToolBench 把模拟器降为**评测期兜底**(`§3.1`),ZeroSearch 把它升为**训练期主环境**(`§1`)——但二者都隐含同一个缺口:"环境一次性返回、无持久副作用"。
- K2 必须再改一次,因为 tool-use 的本质是多步带状态交互。它接受 "LLM=环境",却拒绝 "一次性返回":故把假设改写为 simulator 必须维持执行后状态 + 注入受控失败,保真度敏感处再回退真实沙箱(`kimi-k2.md §3.1.1`)。

**一句话:假设被改,不是因为口味变了,而是前人的假设在 tool-use 的多步持久性下站不住。**

**Core insight —— K2 的新思想到底新在哪。** 成因在于 "LLM 扮演环境" 这个思想的承袭点发生了位移。

- 前人各自最先押注的思想,都针对自己那层的瓶颈(具体见 §E.1 Core insight 列);K2 不是任一条的复述,而是把它们在 tool-use 语境下收口成一个新命题——**tool simulator 等价于一个 world model**。
- 这个新命题与 ZeroSearch 的区别是结构性的:不是按 query 吐文档的检索替身,而是带状态、能产生 partial failure / edge case 的执行环境。
- 位移的成因是:tool-use 要求环境有**持久副作用**与**可控失败**,而前人的模拟器(无状态 fallback / 单文档退火)在结构上根本无法承载这两点(`kimi-k2.md §3.1.1`)。

**Design choice —— 为什么是 "world-model simulator + 真实沙箱混合"。** 这一层的成因最能看出 "被迫",可拆成四个递进的为什么。

- **同一动作,三种落点。** 三篇 simulation 工作(StableToolBench / ZeroSearch / K2)实为同一底层动作——用 LLM 扮演工具环境——的实例化,差异只在 simulator 的落点与保真度杠杆:
  - StableToolBench 是确定性调用链最末环(杠杆 = cache 命中率,`§3.1`);
  - ZeroSearch 是训练期主环境(杠杆 = 文档有用率退火,`§3.3`);
  - K2 也是训练期主环境,但杠杆换成 "执行后状态一致性 + 失败模式覆盖率"。
- **为什么不停在 ZeroSearch。** 搜索查询彼此独立、无副作用,useful/noisy 文档即够;而 tool 调用有持久副作用(余额 / 文件 / DB),simulator 不维护状态,多步轨迹的逻辑就断裂。这逼着 K2 把状态维护写进 simulator。
- **为什么不停在纯模拟。** K2 自陈承认 simulation fidelity 天然有上限(`kimi-k2.md §3.1.1`),故按 StableToolBench 的混合思想补真实沙箱——但它把沙箱从 "兜底" 提升为 "保真度敏感场景的主路径",靠 test-suite pass rate 拿 ground-truth(coding / SWE 尤甚)。
- **配套的过滤也跟着改。** 同理,K2 把 Self-Instruct 的 ROUGE-L、ToolEval 的 pass/win、ACEBench 的 rubric 统一收口为 rubric-based rejection sampling——成因是 tool-use 的成功标准(状态是否到达目标)无法用字面重叠度量,只能用 rubric 判。

**Tradeoff —— K2 换来什么、牺牲什么。** 成因是每个差异都伴随一次权衡,而 K2 的权衡是前人权衡的 "合"。

- **前人各以一物换一物**(具体见 §E.1 Tradeoff 列);K2 要同时拿到 ACEBench 的合成框架质量 + ToolLLM 的真实工具规模——而这两者通常不可兼得。
- **代价随之升级。** 为同时拿到两者,K2 必须维护一个比所有前人都复杂的执行环境:状态维护 + 受控随机 + 真实沙箱三件并行;并把不达标轨迹整体丢弃,作为 rejection sampling 的成本(`kimi-k2.md §3.1.1`)。
- **为什么必须升级。** K2 把模拟器推到了**训练数据生成期**的主路径,而前人只让模拟器承担评测或单文档返回。主路径对保真度的要求严格得多,故必须用 "混合 + 过滤" 来补——否则生成的轨迹本身就是错的。

**Failure mode —— 差异在哪失效,K2 补上了吗。** 成因是各篇自报的失效模式,恰好是其假设的边界外露(具体见 §E.1 Failure mode 列)。

- **K2 新增了一个前人没有的失效面**——模拟保真度不足时,simulator 输出与真实环境发散。前人模拟器要么无状态、要么一次性,根本到不了这个失效面;K2 把模拟器推上主路径,才第一次撞上它。
- **对策不是否认,而是结构性地承认。** K2 以真实沙箱补之(`kimi-k2.md §3.1.1`)——这正是 hybrid 设计的真正动机:它不是锦上添花,而是 K2 把模拟器推到主路径后、为限制其失效面而被迫加的补救。

### §E.3 贯穿主线 (Through-line)

一句话:**Kimi K2 把 "用 LLM 扮演工具环境" 从一个保真度听天由命的模拟器,改造成了一个带状态、带受控失败、且对保真度敏感就回退真实沙箱的混合世界模型。**

- *为什么必须这样改*:它要把模拟器从评测期的可选 fallback(StableToolBench)或训练期但只吐单文档的主环境(ZeroSearch),推进到**训练数据生成期唯一可规模化的主路径**;而前人的模拟器(无状态 cache fallback / 单文档退火 / 纯人工 sandbox)撑不住 tool-use 的两个本质要求——多步持久副作用与可控失败模式覆盖。
- *落地为三合一*:**world-model simulator + 真实沙箱混合 + rubric rejection sampling**——即 K2 在 `§3.1.1` 把 Self-Instruct 的过滤、ToolLLM 的三件套、ACEBench 的合成框架、ZeroSearch/StableToolBench 的环境模拟各取一肢后,为让它们在数千工具规模上同时成立而不得不做的改造。
