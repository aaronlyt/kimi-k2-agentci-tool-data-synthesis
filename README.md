# K2-Agentic 数据合成 · 整体复现说明

> 本目录复现 **Kimi K2** 的 **Agentic 数据合成流水线**（`kimi-k2.md §3.1.1`）：从真实 MCP 仓库 + API 相关预训练文档出发，产出一份 **工具调用轨迹的 SFT 语料**（多轮对话：教师智能体在 LLM-judge 接受时才算通过地完成任务）。
>
> K2 论文本身对 §3.1.1 只有**散文式描述**——它点名了每个组件（工具生成、智能体多样化、rubric 任务、用户模拟、"world-model"工具模拟器、LLM-judge 拒绝采样、混合真实执行），却**没有给出任何一个的机制**。因此本目录把流水线拆成 5 个独立复现的"祖先"子项目，再用 `k2-agentic` 把它们融合成一条端到端流水线。每个机制都溯源到 K2 继承它的那篇祖先论文。

---

## 1. 目标与定位

**目标**：忠实复现 K2 §3.1.1 的**方法**（算法、数据结构、一个端到端驱动器 + 可运行的集成层），而不是复现论文的实验数字、benchmark、消融或对 K2 模型本身的 SFT/RL 训练。

**K2 §3.1.1 的骨架（复现的对象）**——论文只给散文，点名了 **3 个 stage + 7 个命名组件**，但**没有给任何一个的机制**；本目录的每个机制都从祖先论文填充：

| Stage | K2 一句话 | 机制来源 |
|---|---|---|
| **① 工具规格生成** | 真实工具 + LLM 合成 → 大型工具仓库 | ToolACE（Speciation/Adaptation/Evolution）+ SelfInstruct（去重/覆盖） |
| **② 智能体 & 任务生成** | 每个工具集配一个 agent + 对应任务 | AgentInstruct（人格/种子指令）+ ToolACE（H_M 难度） |
| **③ 轨迹生成** | 每个 (agent, task) 生成"调用工具完成任务"的多轮轨迹 | ACEBench（状态/user-sim）+ ToolACE（工具执行） |

7 个命名组件（K2 只给一句话，机制全靠重建）：

| 组件 | K2 一句话 | 机制来源 |
|---|---|---|
| Domain Evolution & Tool Generation | 3000+ 真实 MCP + 层级 domain evolution → 20000+ 合成工具 | ToolACE TSS |
| Agent Diversification | system-prompt + tool-subset 组合 → 数千 agent | ToolLLM I1/I2/I3（refs/，未单独复现）+ AgentInstruct 人格 |
| **Rubric-Based Task Generation** | 任务 simple→complex；每个任务带 **rubric =（success criteria, expected tool-use patterns, evaluation checkpoints）** | ToolACE self-guided complication + ACEBench EA/PA + ToolEval |
| User Simulation | LLM 生成用户 persona，不同沟通风格/偏好，多轮 | ACEBench gpt-4o user-simulator |
| Tool Execution Environment | "**tool simulator (functionally equivalent to a world model)**"——执行调用、维护/更新状态、受控随机性 → 成功/部分失败/边界 | StableToolBench + ACEBench + ZeroSearch（refs/）的**复合**，K2 的唯一新贡献 |
| Quality Evaluation & Filtering | LLM-judge 按 rubric 给每条轨迹打分，只留成功的 = **"large-scale rejection sampling"** | ToolACE DLV + ToolEval 投票 + SelfInstruct 过滤 |
| Hybrid Real Execution | coding/SWE 用真实沙盒，test-suite pass-rate 作 ground truth | §3.2.1 K8s 沙盒复用 |

> **rubric 是 K2 的关键评估契约**：每个任务携带一份 rubric（成功标准、期望工具使用模式、评估检查点），它既是 Stage 2 任务的产物，也是 Stage 4 LLM-judge 拒绝采样的打分依据。`k2-agentic` 用 `schemas/rubric.py` 把它实现为 `Rubric = {success_criteria, expected_tool_use, checkpoints, difficulty}`，并在 Alg-13 里用 ACEBench 的 End-to-End Accuracy（全部 `success_criteria` 精确匹配 final state）+ Process Accuracy（`expected_tool_use` 的 n/m ≥ τ）做接受判定。

**"不保证完整复现"的诚实声明**：
- 除 **ACEBench** 外，其余 4 个子项目都已**用真实测试样本跑通整体流程**（DeepSeek `deepseek-v4-flash` 作为生成端点，部分子项目额外用本地 Qwen 做 NLL 打分）。
- 但"跑通"= 小规模真实样本能端到端产出预期产物（验证机制与接线正确），**不代表**达到了论文规模（3000+ MCP / 20000+ 合成工具 / 1000 智能体）或论文报告的质量指标。
- 所有子项目都是 **method-only**：不含训练、不含评估数字、不含下游 benchmark。

**为什么是这 5 个子项目**（祖先谱系，K2 的每个机制都继承自其中之一）：

```
                          kimi-k2 §3.1.1 (散文，无伪代码)
                                      │
   ┌──────────────────┬───────────────┼────────────────┬──────────────────┐
   ▼                  ▼               ▼                ▼                  ▼
 SelfInstruct     AgentInstruct     ACEBench         ToolACE          k2-agentic
 (2212.10560)     (2407.03502)     (2501.12851)      (grandparent)     (融合驱动器)
   │                  │               │                │
 去重/过滤         人格/种子指令      状态模型/        Speciation/Adaptation/
 (Alg-6 dedup      (Alg-8/9 辅助)    EA·PA/user-sim   Evolution + H_M + DLV
  祖先)                              (Alg-10/11/13)   (Alg-3/4/5/9/13 主干)
```

> 注：K2 还继承了 ToolLLM (2307.16789)、StableToolBench (2403.07714)、ZeroSearch (2505.04588)，但这三者**只作为参考文献**放在 `k2-agentic/refs/`，**没有单独复现**。本目录复现的是上表 5 个。

---

## 2. 子项目总览

| 子项目目录 | 论文 (arXiv) | 在 K2 流水线中的角色 | 真实样本端到端 | 入口 |
|---|---|---|---|---|
| `k2-agentic` | Kimi K2 §3.1.1 | **目标流水线**：14 个算法 / 4 个 stage 的融合驱动器 | ✅ 已跑通 | `python -m k2_agentic.runner.run` |
| `2212.10560_SelfInstruct` | SelfInstruct 2212.10560 | 嵌入/ROUGE 去重 + 过滤启发式（Alg-6 祖先）；监督指令微调参考 | ✅ 已跑通 | `run.py` |
| `2407.03502_AgentInstruct` | AgentInstruct 2407.03502 | 智能体人格 + 种子指令 + Suggester-Editor 精炼（Alg-8/9 辅助） | ✅ 已跑通 | `run.py` |
| `2501.12851_ACEBench` | ACEBench 2501.12851 | 场景状态模型 + 三组件沙盒 + EA/PA 评估 + 用户模拟器（Alg-10/11/13） | ⚠️ **未端到端** | `python -m src.run` |
| `ToolACE` | ToolACE（K2 的"祖父"） | Speciation/Adaptation/Evolution 工具合成 + H_M 难度 + DLV 双层验证（Alg-3/4/5/9/13 主干） | ✅ 已跑通 | `python -m toolace` |

**祖先 → K2 stage 的映射**：

| K2 Stage | 主要继承自 | 算法 |
|---|---|---|
| Stage 1 工具生成 | **ToolACE**（Speciation/Adaptation/Evolution + DLV rule layer）+ SelfInstruct（去重/覆盖过滤祖先） | Alg-3/4/5/6 |
| Stage 2 智能体 & 任务 | **AgentInstruct**（人格/种子指令）+ **ToolACE**（H_M self-guided complication） | Alg-8/9 |
| Stage 3 轨迹生成 | **ACEBench**（状态模型/user-sim/EA·PA）+ ToolACE（per-call 工具执行器） | Alg-7/10/11/12 |
| Stage 4 质量过滤 | **ToolACE**（DLV 双层）+ SelfInstruct（过滤）+ ACEBench（EA/PA） | Alg-13 |

---

## 3. 统一环境（所有子项目共用）

| 项 | 值 |
|---|---|
| Python | **3.12.13**（共享 venv） |
| 共享虚拟环境 | `papers/.venv`（即 `../../.venv`，从任一子项目目录看） |
| 生成端点 | OpenAI 兼容；默认 `https://api.deepseek.com`，模型 `deepseek-v4-flash` |
| 本地 NLL 打分模型 | k2-agentic 用本地 Qwen（StudentModel，Alg-9 的 H_M）；ToolACE 用本地 Qwen（Alg-3 复杂度评估） |
| 密钥约定 | **从不硬编码**：SelfInstruct/AgentInstruct/ACEBench 读各自 `config.local.py`；ToolACE/k2-agentic 读环境变量 + CLI flag |

> ⚠️ `deepseek-v4-flash` 是**推理模型**（先吐 `reasoning_content` 再吐 `content`）；各适配器不设输出 token 上限，`json_object` 调用偶发空/乱回复时会重试。

---

## 4. 各子项目详解

> 下方所有命令默认**在对应子项目目录下执行**，统一用共享 venv 的解释器 `../../.venv/bin/python`。先讲目标流水线 `k2-agentic`（4.1），再按祖先谱系讲其余 4 个（4.2–4.5）。

### 4.1 `k2-agentic` ✅ 已跑通（目标流水线）

**架构**：14 个算法 / 4 个 stage 的融合驱动器 `pipeline.py::kimi_k2_agentic_synthesis`。`pipeline.py` **只做编排**（stage 顺序 + 环境 routing 谓词），自身不含任何算法——每个 `Alg-X` 恰好落在一个 owner 模块（`Alg-X → file ↔ file names Alg-X` 的对称性已双向审计）。
```
PipelineDeps (一个对象：每个协议实例 + 外部输入 + 论文未定的标量)
  │
  ├─ Stage 1 工具生成 : Alg-3 ingest_real_mcp → Alg-4 build_context_tree(ToolACE Speciation)
  │                    → Alg-5 synthesize_tools(ToolACE Adaptation+Evolution, 4 算子)
  │                    → Alg-6 assemble_repository(去重 + t-SNE 覆盖过滤)
  ├─ Stage 2 智能体&任务: Alg-8 generate_agents(ToolLLM I1/I2/I3) → Alg-9 generate_tasks(H_M 难度带 + rubric)
  ├─ Stage 3 轨迹生成  : Alg-7 outcome_dist(ZeroSearch Eq.1 退火) → Alg-10 user_simulator
  │                    → Alg-11 WorldModelSimulator(6 步复合) → Alg-12 generate_trajectory(混合 routing)
  └─ Stage 4 质量过滤  : Alg-13 rejection_sample(rule 层 + ToolEval ≥4/8 投票 + ACEBench EA/PA)
        ▼ accepted trajectories → SFT 语料
```

**分层 & 所有权**：
- **四个 stage ↔ 四个包**：`stage1/`=工具规格生成（Alg-3/4/5/6）、`stage2/`=智能体与任务（Alg-8/9）、`stage3/`=环境+rollout（Alg-7/10/11/12）、`stage4/`=质量（Alg-13）。`stage4/rule_layer.py` 的 ToolACE-DLV 检查被 Alg-5（单发合成门）和 Alg-13（轨迹级）共用，唯一的向前引用通过把 `rule_checker` 作为 `Callable` 传入解决（无 import 环——`rule_layer.py` 只依赖 schemas + stdlib `re`）。
- **一个编排入口，驱动器内无算法**：`pipeline.py` 拥有 stage 顺序与环境 routing 谓词，但不点名任何 `Alg-X`；**没有 CLI**——公共面是 `PipelineDeps` + `kimi_k2_agentic_synthesis`（一个库，不是命令）。
- **阶段间类型契约**：`schemas/`（`ToolSpec`/`State`/`Obs`/`Rubric`/`Agent`/`Trajectory`/`Task`）是每个产物流动的内存表示；`schemas/predicates.py` 是 `preconditions`/`effect.condition`/`Checkpoint.predicate` 的安全表达式求值器（在 `(state,args,obs,outcome)` 命名空间上沙箱求值，**不执行任意代码**）。
- **混合环境 routing**：`task.domain ∈ SANDBOX_DOMAINS`（coding/SWE）走 `RealSandbox`（K8s 提交，`pass_rate` 是 ground-truth reward）；其余走有状态 `WorldModelSimulator`（6 步复合：precondition → cache → 受控 outcome → outcome-conditioned response → 状态转移 → cache+log）。
- **诚实超参**：重建文档未固定的每个论文沉默标量（τ、H_M 难度带、`max_turns` T、K、覆盖平衡比、各算子突变概率、rubric 目标数、预训练文档语料切片）都是**必填** `PipelineDeps` 字段、无捏造默认，各在 `plan.md` 带 `[UNRESOLVED — search target]`；文档**明确**给的常量（`targets=20000`、`n_agents=1000`、ZeroSearch `m=200`/`b=4`）是模块级可覆盖常量。

**外部 LLM 边界**（10 个 `typing.Protocol`，I/O 契约显式；实现的方法 = 这些接口周围的编排/数据结构/确定性逻辑）：

| Protocol | 拥有 | 绑定 |
|---|---|---|
| `LLMClient` | 基础 chat-completion I/O | OpenAI 兼容端点 |
| `TeacherModel` | rollout 生成 + tool-calls（Alg-12） | 端点 |
| `Judge` | 逐子查询投票（Alg-13） | 端点 |
| `UserSimulatorModel` | user 轮次（Alg-10） | 端点 |
| `ToolSpecSynthesizer` | 合成/突变/补全（Alg-3,5） | 端点 |
| `ContextTreeExtractor` | 域/功能抽取（Alg-4） | 端点 |
| `SystemPromptSynthesizer` | agent persona→prompt（Alg-8） | 端点 |
| `TaskGenerator` | 种子/复杂化/简化/rubric（Alg-9） | 端点 |
| `OutcomeResponseEmitter` | outcome-conditioned 响应（Alg-11） | 端点 |
| `StudentModel` | Eq.1 `H_M` 逐 token loss（Alg-9） | **本地前向** |

8 个 chat-style 协议由集成层 `src/k2_agentic/adapters/` + `runner/` 接成可运行：每个适配器构建 prompt → 真实 DeepSeek 调用 → 解析 JSON → 返回方法算法期望的类型对象（pydantic 校验、剥未知 key 让 `extra="forbid"` 通过）；`StudentModel` 是本地 Qwen 计算 mean NLL。

**测试命令**：
```bash
cd k2-agentic
# 默认（读 src/config.local.py + src/sample_seed.json）
PYTHONPATH=src ../../.venv/bin/python -m k2_agentic.runner.run

# 显式小规模运行（自带种子 + 自定规模）
PYTHONPATH=src ../../.venv/bin/python -m k2_agentic.runner.run \
  --seed my_seeds.json --targets 5 --agents 1 --max-turns 3 --out my_corpus.jsonl
```
- **配置**（优先级 **CLI > 环境变量 > `src/config.local.py` > 默认**）：
  - DeepSeek key：`src/config.local.py` 的 `DEFAULT_API_KEY`，或 `--api-key`，或环境变量 `OPENAI_API_KEY`
  - 本地 Qwen：`QWEN_STUDENT_PATH`（或 `--qwen-path`，或 `config.local.py`）
  - `config.local.py` 已设 `DEFAULT_BASE_URL`、`DEFAULT_MODEL=deepseek-v4-flash` 及 `K2_*` 规模/标量默认
- **种子数据**：`src/sample_seed.json`（`{"api_docs":[...], "github_repos":[...]}`）喂 Stage 1；空 `github_repos` → 100% 合成。
- **输出**：`corpus.jsonl`（接受轨迹）+ `debug/rollouts.jsonl`（全部 rollout）+ `debug/stages.jsonl`（逐阶段产物）。
- **主要 flag**：`--targets/--agents/--tasks-per-agent/--traj-per-task/--max-turns/--m/--coverage-balance-ratio/--tau-process-accuracy/--loss-lower/--loss-upper/--teacher-temperature/--device/--out/--debug/--log`。

**依赖**：`pydantic>=2.5,<3`、`scikit-learn>=1.4`、`numpy`（t-SNE/KMeans/余弦覆盖过滤是顶层导入，必装）；`sentence-transformers`、`openai>=1`、`torch`/`transformers`（本地 Qwen）按需 lazy；`kubernetes` **仅**混合真实执行（coding/SWE）路径需要。

**注意事项**：
- **重建方法**：K2 不给机制，每个算法从祖先填充并在 `pipeline_reconstruction.md` 标 `[paper]`/`[inf:⟨ancestor⟩]`/`[inf:reason]`。能端到端跑，但 agent 提示词的**确切措辞**是推断的。
- **小规模 smoke 的 3 处运行时覆盖**（不改方法源码）：
  1. `ingest_real_mcp.TARGETS_REAL → 0`（论文 3000 真实工具底线在小规模达不到；`github_repos=[]` 时 100% 合成）。
  2. `rejection_sample` 被包了一层，把每个 rollout 都写 `debug/rollouts.jsonl`，便于诊断空语料。
  3. Alg-6 嵌入骨干（`all-mpnet-base-v2`）在小规模/离线时换成**本地 TF-IDF**（scikit-learn），免 HF 下载；HF 可达后删 `runner.run._apply_smoke_overrides` 里那段补丁即用真实嵌入。
- **`[UNRESOLVED]` 标量无捏造默认**：τ（Alg-13 PA 阈值）、H_M 难度带（Alg-9）、`max_turns` T、K（Alg-14 采样数）、覆盖平衡比（Alg-6）、各算子突变概率（Alg-5）、rubric 目标数（Alg-9）、预训练文档语料切片（Alg-4）——在 `plan.md` 各带具体搜索目标。
- **混合真实执行需基础设施**：`RealSandbox`（coding/SWE）提交到 K8s（§3.2.1 的 >10000 实例沙盒）；只跑非沙盒域的运行永不 import `kubernetes`。
- 静态审核：`.verify/plan-verify-iter-0.md`、`.verify/integration-review-iter-0.md` 均 **PASS**；并由 DeepSeek + 本地 Qwen 的实况端到端运行验证（每 stage 均被触发）。

---

### 4.2 `2212.10560_SelfInstruct` ✅ 已跑通

**架构**：忠实复现 SelfInstruct §2。代码按 **4 个实现阶段**分层（`plan.md`），每层只依赖下层；底座 LM 通过一个适配器 seam 注入，**方法模块不感知后端**（论文用闭源 `davinci`/Completions，本实现用 `deepseek-v4-flash`/Chat——是后端替换而非方法变更）。

- **Phase 1 数据模型 + 种子**：`data.py`（`Task`/`Instance` 模型 `M(I_t, X)=Y`，强制 `n_t≥1` 不变量）、`seed.py`（加载 175 条人类种子 = 25 分类 + 150 非分类，8-shot 上下文采样器 + Table 6 示例）。
- **Phase 2 生成（Alg-2/3/4/5）**：`instruction_generation`(Table 5 + Table 4 参数) → `classification_identification`(Table 6 少样本 Yes/No) → `instance_generation`(非分类 Table 7 输入优先 / 分类 Table 8 输出优先)。
- **Phase 3 过滤（Alg-6）**：`filtering.py`，ROUGE-L < 0.7 增量去重 + 关键词/长度/实例启发式。
- **Phase 4 微调（Alg-8）**：`finetune.py`，trl `SFTTrainer`（多模板、completion-only loss = 论文 `prompt_loss_weight=0`、2 epoch、贪婪推理）。
- **控制器**：`pipeline.py::SelfInstructPipeline.run()`（Alg-1）——迭代引导，循环跑 Phase 2/3 直到 `target_num_instructions`。
- **底座 seam（唯一后端接缝）**：`lm_client.py::DeepSeekLMClient` 把方法模块已审计的 Completions 风格调用适配成 DeepSeek Chat 调用（few-shot prompt 原样包成单条 `user` 消息），并吸收 3 个 DeepSeek 行为（加 `continuation` system 消息、禁用 thinking、退化 `top_p=0` 钳到 epsilon），**不修改任何方法模块**。

模块 → 算法映射（paper §2 → code）：

| 模块 | 算法 | 作用 |
|---|---|---|
| `src/self_instruct/data.py` | Alg-7 | `Task`/`Instance` 数据模型 |
| `seed.py` | Alg-1/3 | 种子加载 + 8-shot 上下文采样 |
| `instruction_generation.py` | Alg-2 | Table 5 生成新指令 |
| `classification_identification.py` | Alg-3 | Table 6 少样本 Yes/No |
| `instance_generation.py` | Alg-4/5 | Table 7 输入优先 / Table 8 输出优先 |
| `filtering.py` | Alg-6 | ROUGE-L 去重 + 启发式 |
| `pipeline.py` | Alg-1 | 迭代引导控制器 |
| `finetune.py` | Alg-8 | trl SFT + 贪婪推理 |
| `lm_client.py` | *(infra)* | `DeepSeekLMClient` 后端适配器 |

**运行时数据流**：175 种子 → 8-shot 采样 → Alg-2 生成 → Alg-3 分类识别 → Alg-4/5 实例生成 → Alg-6 过滤 → 循环至 ~52K → Alg-8 在（种子 ∪ 生成）上微调。**实例生成在过滤之前**（保持论文 §2.2/Fig 2 字面顺序，未像参考仓库那样为省 API 重排）。

**测试命令**：
```bash
cd 2212.10560_SelfInstruct
# 单批次（默认 175 种子 + 1 = 176 任务）
PYTHONPATH=src ../../.venv/bin/python -u run.py
# 放大规模 / 自定义
PYTHONPATH=src ../../.venv/bin/python -u run.py --target 1000 --seed 42 --out data/my_tasks.jsonl
```
- **输入**：`config.local.py` 配 `DEFAULT_API_KEY`（或 `DEEPSEEK_API_KEY` 环境变量）；`data/seed_tasks.jsonl`（175 条种子）。
- **输出**：`data/machine_tasks.jsonl`。

**依赖**：`openai>=1`、`rouge-score`、`trl>=0.11`、`transformers>=4.40`、`datasets>=2`、`torch>=2`（微调阶段需 GPU；纯数据生成只需 API）。

**注意事项**：
- **后端替换而非方法变更**：论文用 OpenAI `davinci`（Completions），本实现用 `deepseek-v4-flash`（Chat）。`DeepSeekLMClient` 处理三个差异：加 `continuation` 系统消息、禁用 thinking、把退化的 `top_p=0` 钳到 epsilon。同样的少样本提示、同样的解码超参。
- **保持论文字面顺序**：实例生成（Alg-4/5）在过滤（Alg-6）**之前**跑（匹配 §2.2/Fig 2），未像参考仓库那样为省 API 而重排。
- **微调表面偏差**：论文走 OpenAI 微调 API，本实现走 HF `trl`，基础模型从闭源 `davinci` 改为可配置 HF 因果 LM（方法不变：completion-only loss、2 epoch）。微调超参留在 trl 默认（论文称"当前不可用"）。
- 静态审核：`.verify/plan-verify-iter-1.md`、`.verify/integration-review-iter-1.md` 均 **PASS**。

---

### 4.3 `2407.03502_AgentInstruct` ✅ 已跑通

**架构**：两个视角——**构建时（模块组合）**与**运行时（Figure-2 循环）**。整个框架跑在**裸 `openai` Chat Completions** 上，**不依赖** OpenAI Agents SDK；多轮 tool use 用显式 `messages`+`tools`+`tool_calls`+`role:"tool"` 驱动。

**构建时——模块组合**：`taxonomies/*` 造 `Agent`；`flows/*` 驱动它们；`skills/*` 把 flows 捆成一束 `SkillFlows`（每技能一束）；`orchestrator.py` 注册这些束并运行。
```
orchestrator.py
├─ SkillRegistry(Alg-14) ........ 17 个 Table-1 名字；build_default_registry 接线 3 个 case study
└─ AgentInstructOrchestrator(Alg-5) 每次跑一个 SkillFlows (registry.get(skill))
        │
        ▼
   SkillFlows (src/types.py) ── 每技能一束，由 skills/* 装配
   ┌────────────────────────────────────────────────────────────┐
   │ content_transformation │ seed_instruction │ refinement     │
   └────┬───────────────────┴────────────────┴──────────────────┘
        ▼  每个 flow 持有/消费
     Agent (src/agent.py, Alg-1) ── role + system msg (+temp)；裸 openai Chat Completions
        ▲  由 build_*_agents 从 VERBATIM 数据构建
   taxonomies/*（reading_comprehension: 9 转换+15 问型；text_modification: 18 任务型；
                tool_use: 7 叶类 + API-use system msg）
```

**组件职责（所有权）**：
- **Agent（§2/Alg-1）**：带 role + system message（+ 可选温度）的 LLM，`Agent.run(msg)->str` 只发一次 `chat.completions.create`——这是 RC/Text-Mod 两个 flow 唯一依赖的契约；Tool-Use 的多轮 tool-calling 另走 `run_tool_conversation`（共用 `Backend`）。
- **Backend（`src.llm_client.Backend`）**：一个 `openai.OpenAI` client + model id，由 `src.pipeline.configure_backend` 一次性构建并穿过所有 builder——整个框架复用**同一个** client（`resolve_backend` 对已建 Backend 原样返回）。
- **Taxonomies（`taxonomies/*`）**：构建 agent 的**逐字** per-skill 数据（RC 9 转换 agent + 15 问型 App.A.1；Text-Mod 18 任务型 App.A.2；Tool-Use 7 叶类 + API-use system msg §2.3）。
- **三个 Flow**：Content Transformation（Alg-2，随机选一个转换 agent）/ Seed Instruction（Alg-3，engage taxonomy agents 产生多样指令）/ Refinement（Alg-4，迭代 **Suggester-Editor** 对：Suggester 提复杂化方案、Editor 重写）。
- **Skill wiring（`skills/*`）**：`build_rc_skill`/`build_textmod_skill`/`build_tooluse_skill` 装配每个技能的 `SkillFlows`（选对该技能的转换/taxonomy agent 与精炼对，交给三个 flow）。
- **Registry（`SkillRegistry` Alg-14）**：17 个 Table-1 名字 → `SkillFlows` 束；`build_default_registry` 接线 3 个 case study，其余 14 个用户注册。

**3 个 case-study 技能**（论文完整指定的只有这 3 个）：

| 技能 | 转换 agent | 种子指令 taxonomy | 精炼对 | SI engagement |
|---|---|---|---|---|
| Reading Comprehension（§2.1） | 9（App.A.1） | 15 问型（共 43） | 多对（默认 3，论文沉默） | random_one |
| Text Modification（§2.2） | identity no-op | 18 任务型（App.A.2） | 恰好 1 对 | random_one |
| Tool Use（§2.3） | API 合成/库重建 | 7 叶类 | 1 对 | 跑全部 7 类 |

**运行时数据流**（Figure-2 循环 Alg-5）：`for seed in seeds: transformed = content_transformation.run(seed) → instructions = seed_instruction.run(transformed) → refined = refinement.run(instructions) → dataset.extend(filter(refined))`。

**测试命令**：
```bash
cd 2407.03502_AgentInstruct
# 列出可用技能
../../.venv/bin/python run.py --list-skills
# 三个已接线技能，跑同一批种子
../../.venv/bin/python run.py --skill all --seed-file samples/seeds.txt --output dataset.json
# 单技能示例
../../.venv/bin/python run.py --skill "Reading Comprehension" --seed-file samples/seeds.txt
../../.venv/bin/python run.py --skill "Tool Use" --kind code --seed-file samples/snippet.py --strategy hypothesize
```
- **输入**：`config.local.py`（`DEFAULT_BASE_URL` / `DEFAULT_API_KEY` / `DEFAULT_MODEL`）或 `OPENAI_API_KEY`；种子文件 `samples/seeds.txt`（按空行切分）/ `samples/snippet.py`。
- **输出**：JSON（含 `skill` / `strategy` / `num_instructions` / `instructions[]`）。

**依赖**：`openai>=1.50`、`pydantic>=2.5,<3.0`（仅 Tool-Use 的 `ApiSpec` 校验用）。**未用** OpenAI Agents SDK。

**注意事项**：
- **17 技能中只 3 个已实现**：论文完整指定的只有 Reading Comprehension / Text Modification / Tool Use；其余 14 个（Web Agent、Coding、RAG、Fermi…）标 `[UNRESOLVED]`，需用户经 `SkillRegistry.register()` 自行注册。
- **Tool-Use 底座差异**：论文系统消息（§2.3）假定 markdown 文本协议，本实现用**原生 `tool_calls`**。提供两版：`TOOL_USE_SYSTEM_MESSAGE_TEMPLATE`（逐字，仅参考）与 `TOOL_USE_SYSTEM_MESSAGE_NATIVE`（运行版，语义保留）。API 结果由 `ApiOutputSimulator` 模拟，**不真实执行 API**。
- 论文沉默默认（均可配、有引用）：解码温度 `None`、RC Suggester-Editor 对数 `3`、Tool-Use 检索迭代 `5`、Tool-Use 对话轮 `10`、验证过滤 = no-op（全保留）。
- 静态审核：`.verify/plan-verify-iter-1.md`、`.verify/integration-review-iter-0.md` 均 **PASS**。

---

### 4.4 `2501.12851_ACEBench` ⚠️ 未端到端跑通（唯一）

**架构**：一套**分层的纯函数（graders + Overall 公式）**架在**小型运行时 substrate（沙盒 + 多智能体循环）**之上，贯穿一条**共享解析脊柱**。每个模块只依赖下层，**无环**。

**分层与依赖方向**：
```
            ┌─ agent/loop.py (Alg-7) ── 手动轮次 + tool-call 循环
  入口点    ├─ data/construction.py · data/quality.py (Alg-9)
            └─ overall.py (Alg-5) ── 纯 √-加权公式（无依赖）
     │              imports 向下流——每层只依赖下层
     ▼
  模型脊柱   src/llm.py ── build_client + chat_complete（DeepSeek，OpenAI 兼容）
     ▼
  运行时     ┌─ sandbox/base.py (Alg-6): FunctionalInterface · Instance · ExecutionMonitor · Sandbox
  substrate  │  + tool_definitions(暴露 DeepSeek tools 列表)  +  sandbox/registry.py
             └─ sandbox/scenarios/*.py (Alg-8) —— 4 个场景沙盒（mobile/food_delivery/financial/travel）
     ▼
  评分核心   ┌─ eval/ast_utils.py ── Call + parse_function_calls   ◀ 共享脊柱
             └─ eval/{normal,special,agent}.py ── graders Alg-1/2/3/4
     ▼
  叶子       prompts/*.py ── 逐字/重建模板（仅标准库）
     │
     ▼
  外部边界（唯一第三方 import，import 时不实例化）：openai，仅 src/llm.py 用 → https://api.deepseek.com
```

**一行一层**：
- **入口点**：`agent/loop.py` 驱动 Agent 评估；`data/*` 驱动数据构造；`overall.py` 是独立聚合入口（只依赖 `math`）。
- **模型脊柱**：`src/llm.py` 是**唯一**模型接口（`build_client`+`chat_complete`），Agent 循环与数据管线共用同一机制（旧的 Agents-SDK vs 裸 chat 的分裂已消除）。
- **运行时 substrate**：`sandbox/base.py`(Alg-6) 持状态与工具分发（`tool_definitions` 暴露 DeepSeek `tools`）；`sandbox/scenarios/*.py`(Alg-8) 是 4 个具体沙盒。
- **评分核心**：`eval/ast_utils.py` 是共享脊柱；三个 grader 建其上，全是纯函数、无 I/O。
- **叶子**：4 个 prompt 模块持逐字 Figure 9/11/29 + ToolFlow Tables 14/16-18（+ 重建的 ToolACE §2.1 提示词），只依赖标准库。

**共享脊柱 `Call` + `parse_function_calls`**：一个 `TypedDict`（`Call={name,arguments}`）+ 一个解析器，按序试 4 种格式（①`ast.parse` 收集 source-order 的 `Call` 节点 / ②Fig9 `<tool_usage>name|{json}</tool_usage>` / ③ToolFlow 裸 `name|{json}` 管道格式 / ④`json.loads` 兼容 OpenAI `{"name","arguments"}` 与 Fig30 `{"<fn>":{...}}` 两种 shape），返回 `list[Call]` 或 `None`（**绝不返回 `[]`**，以区分"解析为空"与"无法解析"）。Normal/Special/Agent grader 与 Alg-9 质量检查共用这一"模型吐了什么"的统一判定。

**关键设计 seam**：
- `overall_accuracy` 吃**标量**（三个准确率 + 三个样本量）不吃实例列表——grader 拥有逐实例评分 + MICRO 聚合，公式拥有 √-加权。
- **手动 tool-call 循环，不用编排框架**：助手↔user-simulator 是两 peer **交替**（谁都不永久交出控制权），实现成显式 `while` 循环跑 `chat_complete`，不是 handoff/delegation 框架；助手轮次内部再跑 tool-call 小循环。
- **评分与执行解耦**：Agent 评分只吃 `{final_instance, actual_process}`，所以存档对话可**完全离线**评分；只有 Agent *执行* 与数据 *构造* 才调 DeepSeek。

**三条运行时数据流**：(A) **Grading**（离线确定）：`model_output → parse_function_calls → 等价性比较 → 逐实例{accuracy} → MICRO 聚合 → 类别准确率`；(B) **Agent 执行**（Alg-6/7/8 产出 Alg-3/4 的输入）：`Scenario.build_sandbox → tool_definitions → run_agent_dialogue（助手 tool-call 内循环 + user-sim 交替）→ {final_instance, actual_process} → evaluate_agent`；(C) **数据构造 + 质量**（Alg-9）：`build_special_data` / `build_normal_data → automated_quality_inspection（4 维规则门 + n_judges LLM 多数投票）`。

**Normal vs Special 区别**：Normal 要**格式规范的函数调用输出**（`[ApiName(key='value')]`）；Special 要**缺陷诊断的文本声明**（Incomplete/Error/Irrelevant 三类模板）。

**测试命令**：
```bash
cd 2501.12851_ACEBench
# 单元测试（fake client，无需真实 API）—— 当前唯一稳定可跑的入口
PYTHONPATH=src ../../.venv/bin/python -m pytest tests/ -q        # 76 个测试全过

# 以下为完整管道命令（需真实 API key，会产生费用）：
PYTHONPATH=src ../../.venv/bin/python -m src.run --mode construct --subcategory single_turn --n 5 --languages en zh
PYTHONPATH=src ../../.venv/bin/python -m src.run --mode special  --category incomplete --n 10
PYTHONPATH=src ../../.venv/bin/python -m src.run --mode agent    --scenario financial --max-turns 8
PYTHONPATH=src ../../.venv/bin/python -m src.run --mode grade    --instances data.jsonl --outputs model_out.jsonl
PYTHONPATH=src ../../.venv/bin/python -m src.run --mode overall  --normal-graded g.jsonl --special-graded s.jsonl --agent-results a.jsonl
```
- **输入**：`config.local.py` 配 `DEEPSEEK_API_KEY`（端点 `https://api.deepseek.com`，用户模拟器固定 `gpt-4o`）。
- **依赖**：仅 `openai>=1.50`（AST 评估用标准库）。

**注意事项（为何未端到端）**：
1. **Figure 28 提示词缺失**：Agent 模式的 assistant 场景提示词是 Appendix D.3 的**图片**，无法机器读取，标 `[UNRESOLVED — Appendix D.3 Figure 28]`（`src/agent/loop.py`）。→ Agent 的 EA/PA 只能验证实时接线，**无法与论文对比**；运行时会显式 WARNING。
2. **真实 API 成本**：代码完全可运行，但端到端要大量 API 调用；76 个测试全用 fake client，**没有真实样本的端到端产出**。
3. **ToolACE §2.1 提示词**：从 prose 重建并标 `[UNRESOLVED]`。
4. 其余 `[UNRESOLVED]`：Alg-1 参数容差（严格结构相等）、Alg-3 n/m 匹配（用 LCS）、Alg-6 接口签名（最小合约）、Alg-7 Fig28（调参传入）、Alg-8 状态变量（仅 paper 命名变量）、Alg-9 法官数（默认奇数 3 多数投票）、Alg-9 ToolACE 树种子（注入 8 域）、Alg-9 ToolFlow 嵌入器（注入或词法回退）。
5. 无 stub / 无 TODO；唯一 `NotImplementedError` 是 `Scenario.build_task`（抽象 hook）。静态审核 0 blocker。

---

### 4.5 `ToolACE` ✅ 已跑通（K2 的"祖父"）

**架构**：三阶段由一个驱动器串联。`pipeline.py` 是**纯编排**——拥有控制流（Step-G4 自引导循环 + Alg-5→Alg-6 验证级联）但自身不实现任何算法；每个 `Alg-X` 恰好落在一个 owner 模块（`tss/`/`sdg/`/`dlv/`）。
```
          CLI (run.py: flags+env → PipelineConfig)
           │
           ▼
   ToolACEPipeline.run()   ◄── pipeline.py（纯编排；拥有 Step-G4 循环 + Alg-5→Alg-6 级联）
           │
   ┌───────┴──────── PHASE 1 — TSS (Alg-1, §2.1) ─────────────────────┐
   │  raw_docs → S1 Speciation(speciation.py) → API 上下文树            │
   │           → S2 Adaptation(adaptation.py) 采子树/API                │
   │           → S3 Evolution(evolution.py) → 新 ApiDef ──┐            │
   └──────────────────────────────────────────────────────┼────────────┘
   ┌───────┴──────── PHASE 2 — SDG (Alg-2/3/4, §2.2) ──────────────────┐
   │  per dialog (type ∈ {single,parallel,dependent,non_tool_use}):     │
   │   A0 采 k API(api_sampler) ◄────────────────────────────┘ pool     │
   │    Step-G4 循环：Alg-2 multi_agent(UserAgent⇄AssistantAgent(vote)⇄ToolAgent)│
   │    → Alg-3 complexity[本地 𝓜, Eq.1] → guidance{}                   │
   │      in_range? yes→break；no→Alg-4 complication 重写 → 重生成整个对话│
   └───────┬────────────────────────────────────────────────────────────┘
   ┌───────┴──────── PHASE 3 — DLV (Alg-5→Alg-6, §2.3) ────────────────┐
   │  Alg-5 rule_verifier（无 LLM，结构）：R1 api_def · R2 executability ·│
   │                                       R3 dialog_correctness · R4 consistency│
   │     any fail → drop                                                 │
   │  Alg-6 model_verifier（LLM 专家，JSON，合取）：M2 hallucination ·    │
   │                                       M3 consistency · M4 tool_response│
   │     any fail → drop                                                 │
   │  → verified DialogSample → dataset.jsonl（+ 人工复核）               │
   └────────────────────────────────────────────────────────────────────┘
```

**分层 & 所有权**：
- **三个包 ↔ 三个阶段**：`tss/`=Alg-1（合成）、`sdg/`=Alg-2/3/4（复杂度引导下生成）、`dlv/`=Alg-5/6（验证）。
- **一个编排入口，驱动器内无算法**：`pipeline.py` 拥有 Step-G4 循环（`Alg-2→Alg-3→Alg-4` 重生成重打分）与 `Alg-5→Alg-6` 级联，但按对称规则不点名任何 `Alg-X`；`run.py` 是薄 CLI 壳，把 flags+env 解析成 `PipelineConfig` 再调驱动器。
- **一个共享生成 client**：Alg-1/2/4/6 的所有 LLM 调用走同一个 `LLMClient`（默认 `deepseek-v4-flash`）；DLV 专家额外请求 `response_format=json_object` 带尽力回退。
- **一个 LOCAL 引擎边界**：Alg-3 评估器 𝓜 是**唯一**脱离 OpenAI 兼容路径的组件——`transformers` 加载一次，被 Eq.1(Alg-3) 与 R3.2 token 长度规则(Alg-5) 共用；懒导入，import 包时永不拉 `torch`。
- **阶段间类型契约**：`schemas.py`（`ApiDef`/`Turn`/`ToolCall`/`DialogSample`/`ComplexityGuidance`/`Verdict`）是每个产物流动的内存表示。
- **推断标量单一真相源**：所有论文沉默旋钮（温度、投票数、重试、轮次预算、规则阈值）都是 `config.py` 里命名的、env 可覆盖的常量，各标 `[INFERRED — <basis>, §X line Y]`。

**引擎切分**（reproduction 指令 `addendum.md`）：生成 + 验证 LLM（Alg-1/2/4/6）走 OpenAI 兼容 API（`deepseek-v4-flash`）；**Eq.1 复杂度评估器 𝓜（Alg-3）走本地 `transformers` 模型**（默认 `Qwen/Qwen3-0.6B`）——逐 token 对数似然需要精确本地前向，不走端点。

**测试命令**（已验证的真实样本运行，见 `examples/run_tss_verify.sh`，3/3 对话通过 DLV）：
```bash
cd ToolACE
# 已验证的小规模真实运行
TOOLACE_MAX_TREE_DEPTH=2 \
TOOLACE_MAX_CHILDREN_PER_NODE=3 \
TOOLACE_DUMP_CANDIDATES=examples/tss_verify_candidates.jsonl \
PYTHONPATH=src ../../.venv/bin/python -m toolace \
  --raw-docs examples/raw_docs_tss.json \
  --target-api-count 4 --n-dialogs 3 \
  --out examples/tss_verify.jsonl --log-level DEBUG --seed 0

# 自带 4-API 池的 smoke
PYTHONPATH=src ../../.venv/bin/python -m toolace \
  --api-pool examples/sample_pool.json --n-dialogs 4 --out smoke.jsonl --log-level DEBUG --seed 0

# 跳过 TSS（用缓存 API 池）
PYTHONPATH=src ../../.venv/bin/python -m toolace --api-pool pool.json --n-dialogs 1000 --out dataset.jsonl
```
- **配置（环境变量，无 config.local.py）**：
  - `OPENAI_API_KEY`（必需）、`OPENAI_BASE_URL`（默认 `https://api.deepseek.com`）、`TOOLACE_MODEL`（默认 `deepseek-v4-flash`）
  - `TOOLACE_EVALUATOR_MODEL`（Alg-3 复杂度评估的本地模型，默认 `Qwen/Qwen3-0.6B`，**不走 API，本地前向**）
- **输出**：JSONL，每行含 `api_pool_subset` / `system_prompt` / `dialog`(tool_calls+responses) / `dialog_type`{single,parallel,dependent,non_tool_use} / `guidance`(loss,in_range,...)。

**依赖**（`requirements.txt`）：`openai>=1`、`transformers>=4`、`torch`、`jsonschema`、`regex`。

**注意事项**：
- **所有 agent 提示词均为重建**：论文 Appendix F 只有 benchmark 示例、无真实 agent 提示词；按 addendum D2 从 prose 重建并标 `[INFERRED from §X, line Y]`。能端到端跑，只是措辞是推断的。
- **5 个多样性算子**：加功能/加参数/加约束/改类型/改返回（第二个 LLM rewrite pass 完成，语义操作无法程序化）。
- **校准微调近似**：Alg-3 Step C5 论文要 post-fine-tuning loss 作上界；实现提供可选 `finetune_fn` hook，为 `None` 时用 pre-fine-tune 分位数近似，标 `[APPROXIMATION]`。
- **人工监督未自动化**：§2.3 要求人工复核 DLV 输出，运行日志会提示但不自动执行。
- 推断默认（均可配、`config.py` 内有引用）：`MAX_TREE_DEPTH=4`、`MAX_CHILDREN_PER_NODE=16`、`API_BUFFER_SIZE=512`、`N_CONSISTENCY_VOTES=3`、`TARGET_TURN_LENGTH=8`、`H_M` 带 `Q_LOWER=0.90`/`Q_UPPER=0.10` 分位。
- 集成审核 `.verify/integration-review`（iter-2）**PASS**，0 blocker。

---

## 5. 端到端测试命令汇总

| 子项目 | 命令（在子项目目录下） | 真实样本端到端 | 产物 |
|---|---|---|---|
| k2-agentic | `PYTHONPATH=src ../../.venv/bin/python -m k2_agentic.runner.run` | ✅ | `corpus.jsonl` + `debug/*.jsonl` |
| SelfInstruct | `PYTHONPATH=src ../../.venv/bin/python -u run.py` | ✅ | `data/machine_tasks.jsonl` |
| AgentInstruct | `../../.venv/bin/python run.py --skill all --seed-file samples/seeds.txt --output dataset.json` | ✅ | `dataset.json` |
| ACEBench | `PYTHONPATH=src ../../.venv/bin/python -m pytest tests/ -q`（仅单测，fake client） | ⚠️ 未端到端 | 测试报告 |
| ToolACE | 见 `examples/run_tss_verify.sh`（`python -m toolace --raw-docs … --n-dialogs 3`） | ✅ | `examples/tss_verify.jsonl` |

> 首次配置：SelfInstruct/AgentInstruct/ACEBench 在各自目录建 `config.local.py` 填 `DEFAULT_API_KEY`（或 `DEEPSEEK_API_KEY`）；ToolACE/k2-agentic 用环境变量 `OPENAI_API_KEY`（+ k2 的 `QWEN_STUDENT_PATH` / ToolACE 的 `TOOLACE_EVALUATOR_MODEL`）。**密钥切勿提交**。

---

## 6. 全局注意事项

1. **method-only**：5 个子项目都只复现**方法**，不含训练 / benchmark / 论文报告数字。"跑通"指机制与接线正确，**不保证**达到论文规模或质量。
2. **后端统一为 DeepSeek**：所有生成端点默认 `deepseek-v4-flash`（推理模型，需处理 `reasoning_content`），是后端替换而非方法变更——同样的提示与超参。
3. **NLL 打分用本地 Qwen**：k2-agentic（Alg-9 H_M）与 ToolACE（Alg-3 复杂度）各有一个本地 Qwen 前向，**不走 API**；论文的"待调优 LLM"很大，小本地打分会改变 loss 绝对尺度。
4. **重建 vs 逐字**：所有 agent 提示词在 ToolACE/k2-agentic/ACEBench 中多为**从 prose 重建**（标 `[INFERRED]`/`[inf:...]`），能跑但措辞非逐字 recovered。
5. **ACEBench 是唯一未端到端的子项目**：根因是 Figure 28 assistant 提示词是图片未转录（Agent EA/PA 不可与论文对比）+ 真实 API 成本；76 个单测全过但用 fake client。
6. **小规模 smoke 覆盖**：k2-agentic（3 处）、各子项目的"默认小规模运行"都做了让小规模/离线可跑的妥协（如 TF-IDF 替嵌入、TARGETS_REAL→0），放大规模时需按各自 README 删除补丁。
7. **混合真实执行（k2-agentic RealSandbox）需 K8s**：仅 coding/SWE 域触发；其余用 WorldModelSimulator。
8. **`[UNRESOLVED]` 标量**：论文沉默的超参在各子项目里都作为**必填**字段 / 显式默认 + 引用，没有静默捏造。

---

## 7. 各子项目自有文档索引

| 子项目 | 关键文档 |
|---|---|
| k2-agentic | `README.md`、`pipeline_reconstruction.md`（**权威方法规格**）、`plan.md`、`extended_reading.md`、`kimi-k2.md` |
| SelfInstruct | `README.md`、`plan.md`、`notes.md`、`paper.md` |
| AgentInstruct | `README.md`、`plan.md`、`notes.md`、`paper.md` |
| ACEBench | `README.md`、`normal_data_construction.md`、`normal_special_dialogue_pipeline.md`、`plan.md`、`notes.md` |
| ToolACE | `README.md`、`TEST.md`、`addendum.md`、`plan.md`、`examples/run_tss_verify.sh` |
