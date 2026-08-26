# toolsynth 数据格式说明（Data Formats）

> 本文档说明 6 个方法产物的**确切数据格式**，并从训练使用视角（SFT / RL、混训兼容性）做对照。
> 格式事实以 `tests/golden/` fixture 与各方法 `emit` 序列化代码为准（引用处标注文件位置）；真实端点产物（`runs/`）与 fixture 逐字段一致。
>
> 类型术语（SFT-Turn / SFT-Trajectory / RL-Turn / RL-Trajectory）沿用社区为方便比较而采用的工作分类，**不是官方标准**；判断数据类型以是否包含工具 Observation、环境状态和多步交互为准（归纳参考：[知乎讨论](https://www.zhihu.com/question/1987238915518795812/answer/2066648674344739336)）。

## 1. 类型与术语

| 类型 | 定义 | 关键特征 |
|---|---|---|
| SFT-Turn | 一次用户请求对应一次或一组模型 Tool Call | 静态示范，通常较短；可含同轮并行调用 |
| SFT-Trajectory | 包含多次模型动作、工具 Observation 或用户反馈 | 静态示范，序列较长；可表示多步/多轮行为 |
| RL-Turn | 模型在静态任务上采样单轮输出，由规则或 Verifier 评分 | 不要求有状态环境，但需在线采样与可靠 Reward |
| RL-Trajectory | 模型在 rollout 中与环境多步交互 | 依赖可调用环境、状态转移、终止条件与轨迹 Reward |

**本仓库 6 个方法全部产出静态示范数据**（可直接服务 SFT；无 preference/RL 数据）。但注意三点：toolace 与 k2 的产物是**验证器筛选后**的子集（拒绝采样语义，`dialog_type`/`accepted` 标志即筛选痕迹）；k2 的 rollout 在生成期于 WorldModelSimulator / RealSandbox 中真实交互（RL-Trajectory 的环境侧），落盘形态仍是静态轨迹；k3-kg 的产物是**通过质量闸门的任务对象**（带可验证答案 / 可执行测试），Phase-F 丢弃的 `RejectedTask` 不落盘。

## 2. 产物总览

| 方法 | 数据类型 | 产物文件 | 工具调用表示 | 调用特征 | 质量元数据（落盘） |
|---|---|---|---|---|---|
| self-instruct | SFT-Turn（无工具） | `machine_tasks.jsonl`（JSONL） | —— 无对话 | 纯 instruction/instances | 无（过滤在写盘前） |
| agent-instruct | SFT-Turn / Trajectory | `instructions.json`（单 JSON 文档） | **完整 OpenAI wire 格式**（`tool_calls` 带 id + `tool` 轮带 `tool_call_id`） | 多轮（默认 ≤10 轮）；`tool_calls` 为列表、可表示并行 | 无 |
| acebench | SFT-Turn / Trajectory + 评测 | `construct/special/agent/grade .jsonl`、`overall.json` | OpenAI `tool_calls`（但 `tool` 轮**缺** `tool_call_id`）；gold 答案为管道文本 | 单轮（含 `single_turn_parallel` 并行）/ 多轮（switch/adjust）/ agent 多步（`multi_turn`/`multi_step`）；双语 en/zh | special 记录内 `_quality`（规则门 + 3 judge 多数）；agent 记录内 EA/PA |
| toolace | SFT-Turn / Trajectory | `toolace_dataset.jsonl`（JSONL） | 自定义 `{api_name, arguments}` + `tool_responses`（非 OpenAI wire） | `dialog_type ∈ {single, parallel, dependent, non_tool_use}`；目标 8 轮 | `guidance`（Eq.1 NLL loss + 区间标志） |
| k2-agentic | SFT-Trajectory（拒绝采样筛选） | `corpus.jsonl` + `debug/rollouts.jsonl`、`debug/rejections.jsonl` | **仅 `{role, content}`**——工具调用/观察不落盘 | 多轮 + 内层工具步（`max_tool_steps`） | rollouts 带 `accepted` 标志；rejections 带分层拒绝原因 |
| k3-kg | SFT-Turn（无对话，可验证任务对象） | `tasks.jsonl`（JSONL，`task_kind` 判别） | —— 无对话（Coding 任务的 `tests` 是可执行验证器） | 每实例一种任务类型（QATask / CodingTask / VisualReasoningTask） | 无（RejectedTask 在闸门处丢弃，不落盘） |

序列化均为原子写（`toolsynth/core/io.py`）；除 agent-instruct 为单个 pretty JSON 外，其余为 JSONL。

## 3. 各方法格式详解

### 3.1 self-instruct — `machine_tasks.jsonl`

每行一个机器生成的任务（`SelfInstructPipeline.emit`，`methods/self_instruct/pipeline.py`）：

| 字段 | 类型 | 含义 |
|---|---|---|
| `id` | str | `machine_{abs(hash(instruction))}` |
| `instruction` | str | 自然语言任务指令 |
| `instances` | list of `{input, output}` | (X, Y) 样本对；`input` 可为空串 |
| `is_classification` | bool | Alg-3 分类标注 |
| `instances_input_first` | bool | Table-7 / Table-8 两种生成顺序 |

```json
{"id": "machine_5640557399021393864",
 "instruction": "Given a list of numbers, find the median and mode...",
 "instances": [{"input": "- Input: [3, 1, 4, 1, 5, 9, ...]",
                "output": "Median = 4, Mode = [5]"}],
 "is_classification": false, "instances_input_first": true}
```

**训练视角**：无角色、无工具，是最"裸"的 instruction–instance 对；混训时作为通用指令数据单独采样，不存在协议统一问题。质量过滤（ROUGE-L 去重阈值 0.7、关键词排除、长度带 4–150 词、实例一致性规则）全部发生在写盘前，记录内不携带痕迹。

### 3.2 agent-instruct — `instructions.json`

单个 pretty-printed JSON 文档（非 JSONL；`methods/agent_instruct/pipeline.py` 的 `emit`）。顶层：

- 单技能：`{skill, strategy, num_seeds, num_instructions, instructions: [Instruction]}`
- `--skill all`：`{runs: [ <单技能结果> | {skill, error} ]}`

每个 `Instruction = {skill, category, payload}`，`payload` 随技能变化：

| 技能 | payload |
|---|---|
| Text Modification | `{context, instruction}` |
| Reading Comprehension | 文档/问答载荷 |
| Tool Use | `{system_message, user_turn, api_list_json, conversation}` |
| Refinement 流程 | 以上之一，另加 `refined_from`（嵌套原 Instruction） |

**Tool Use 的 `conversation` 是全仓库唯一的完整 OpenAI wire 形态**：

```json
[{"role": "assistant", "content": "...",
  "tool_calls": [{"id": "call-1", "type": "function",
                  "function": {"name": "get_weather", "arguments": "{\"city\": \"北京\"}"}}]},
 {"role": "tool", "tool_call_id": "call-1", "content": "{\"temp_c\": 22}"}]
```

`api_list_json` 是 JSON 编码的 API 定义数组（`{name, description, parameters, required}`）。**训练视角**：可直接套用标准 Chat Template 与 tool-call loss mask；`system_message` 内含 FINAL_ANSWER/FAILED 协议，可作为输出协议约束保留。多轮上限默认 10；`tool_calls` 为列表故并行调用可表示（现有 fixture 均为单调用）。

### 3.3 acebench — 五模式产物

| 模式 | 文件 | 形态 |
|---|---|---|
| construct | `construct.jsonl` | 每行一个 instance×language |
| special | `special.jsonl` | 缺陷样本（incomplete/error/irrelevant） |
| agent | `agent.jsonl` + `agent.summary.json` | agent 场景轨迹 + 汇总 |
| grade | `grade.jsonl` | 逐样本判分 |
| overall | `overall.json` | √-加权总评（`Acc_Normal/Acc_Special/Acc_Agent/Overall`） |

construct 记录主要字段：`question`（首用户轮或渲染后的多轮转写）、`candidate_apis`（3–6 个 `{name, description, parameters, required}`）、`answer`（gold 调用，管道文本 `name|{json-args}` 每行一个）、`reference`（`subcategory`、`multi_turn`、`ground_truth: [[{name, arguments}]]`、`language` 等）、`dialogue`（OpenAI 形轮次）。

`dialogue` 中 assistant 轮带完整 `tool_calls`（`id/type/function`），**但 `tool` 轮只有 `{role, content}`、缺 `tool_call_id`**。special 记录另带 `reference.defect_type` 与 `_quality = {pass, rule_checks, llm_votes}`（规则门短路 + 3 judge 多数，平票拒绝）；agent 记录带 `process_acc / end_to_end_acc / error_kind`。

**训练视角**：construct/special 可作 SFT-Turn（单轮，含 `single_turn_parallel` 并行子类，gold 按 multiset 评分）与多轮（switch/adjust）；若与其他 OpenAI 形数据混训需先给 `tool` 轮补齐 `tool_call_id` 配对，或统一改用 `reference.ground_truth` 重建结构化调用。special 是天然的"不调用/调用错误"负样本来源，但属缺陷数据，混训时应与正常样本分层采样。

### 3.4 toolace — `toolace_dataset.jsonl`

每行一个通过 DLV 双层验证的对话（`DialogSample.to_json()`，`methods/toolace/schemas.py`）：

| 字段 | 类型 | 含义 |
|---|---|---|
| `api_pool_subset` | list[ApiDef] | 本对话可用的 API 子集（Alg-5 R1 的 5 必要字段 + `diversity_level?`） |
| `system_prompt` | str | 声明约束的系统提示（R4.2 检查对象） |
| `dialog` | list[Turn] | 轮次数组（见下） |
| `dialog_type` | str | `single` / `parallel` / `dependent` / `non_tool_use` |
| `guidance` | dict \| null | Alg-3 复杂度：`{loss, in_range, too_simple, too_complex, range}` |

`Turn = {role: user|assistant|tool, content, tool_calls?: [{api_name, arguments}], tool_responses?: [dict]}`——**自定义表示，非 OpenAI wire**：无 `id`，`arguments` 是 dict 而非 JSON 字符串；工具结果放在 `tool` 轮的 `tool_responses` 列表里而非按 `tool_call_id` 配对。

```json
{"api_pool_subset": [{"name": "get_current_weather", "description": "...",
                       "parameters": {...}, "required": ["city"], "returns": {...}}],
 "system_prompt": "You are a helpful assistant...",
 "dialog": [{"role": "user", "content": "北京今天适合跑步吗？"},
            {"role": "assistant", "content": "",
             "tool_calls": [{"api_name": "get_current_weather",
                             "arguments": {"city": "北京"}}]},
            {"role": "tool", "tool_responses": [{"temperature_c": 22}]}],
 "dialog_type": "single",
 "guidance": {"loss": 1.876, "in_range": false, "too_complex": true,
              "range": [0.4, 0.85]}}
```

**训练视角**：`dialog_type` 直接给出单轮/并行/依赖/非调用分层，是混训采样比例的控制面；`guidance.loss`（Eq.1，本地 Qwen NLL）可用于课程学习或难度分层。转入 OpenAI 形训练管线需三步转换：`api_name→function.name`、`arguments` dict→JSON 字符串、`tool_responses`→按序配对生成 `tool_call_id`。注意：**HF 公开 ToolACE 数据集是 `{system, conversations}` 且调用以文本内嵌**——与本仓库产物格式不同，二者混用需各自转换，不可直接拼接。

### 3.5 k2-agentic — `corpus.jsonl` 与 debug 流

三路产物（`methods/k2_agentic/pipeline.py`）：

| 流 | 内容 |
|---|---|
| `corpus.jsonl`（或 `--out`） | 通过 Alg-13 全部三层的接受轨迹 |
| `debug/rollouts.jsonl` | 全部被评判的 rollout（含 `accepted` 标志） |
| `debug/rejections.jsonl` | 拒绝原因：`{layer: rule\|model\|ea\|pa, detail}` |

rollout/corpus 记录（`_traj_to_record`，历史 runner 形态、golden fixture 锁定）：

| 字段 | 类型 | 含义 |
|---|---|---|
| `task` | str | 任务指令 |
| `domain` | str | `{coding, SWE}` 路由到 RealSandbox，其余走 WorldModelSimulator |
| `difficulty` | str | rubric 难度标签 |
| `n_messages` | int | 消息数 |
| `final_state` | dict | rollout 结束时的环境状态（如 `{"balance": 100}`） |
| `messages` | list of `{role, content}` | **仅此二字段** |
| `accepted` | bool | 仅 rollouts 流 |

**训练视角（重要缺口）**：内存中的 `Message` 本携带 `tool_calls`（`{id, tool, args}`）、`tool_call_id`、`tool_obs`，但 `_traj_to_record` 序列化时**全部丢弃**——corpus 文件中工具调用与观察不可恢复。若要用于 tool-call SFT，需扩展 emit（新增旁路流或字段；受 golden fixture 约束，应以新增而非修改的方式落盘）。`final_state` + rubric `success_criteria` 保留了 EA 可验证性，适合作为轨迹级 reward 校准或过滤依据；`rejections.jsonl` 的分层原因可用于诊断与负样本分析（注意被拒样本不等于"错误答案"，多数是未达成 rubric 终态）。

### 3.6 k3-kg — `tasks.jsonl`（task_kind 判别）

每行一个通过 Phase-F 四谓词闸门的任务（`K3KGPipeline.emit` 的 `_serialize_task`，`methods/k3_kg/pipeline.py`）：pydantic `model_dump()` + `task_kind` 判别字段（历史 `main.py` 形态逐字保留）。

| `task_kind` | 字段 | 含义 |
|---|---|---|
| `QATask` | `question` / `answer` / `evidence` | 混淆后的多跳问题、精确答案、`Material` 证据列表（`url/markdown/summary/type/query/image_urls`，dataclass 序列化为 dict） |
| `CodingTask` | `spec` / `tests` / `sandbox=true` | `CodingSpec{title, problem_statement, function_signature, ...}` + 可执行 `Test{name, test_code, expected_output}`（verifiable reward） |
| `VisualReasoningTask` | `images` / `question` / `verifier` | `Image{url}` 列表、多步视觉问题、code-exec verifier（**callable 序列化为函数名字符串，不可逆**） |
| `RejectedTask` | —— | **不落盘**：闸门丢弃的标记对象，仅存在于流水线内部 |

```json
{"question": "Which project, whose name starts with a certain letter, ...?",
 "answer": "Alpha Project",
 "evidence": [{"url": "...", "summary": "...", "type": "blog", "query": "...", "image_urls": []}],
 "task_kind": "QATask"}
```

**训练视角**：不是对话数据——是"任务 + 可验证答案/测试"的实例池。QATask 直接作指令数据（question→answer）；CodingTask 的 `tests` 构成 RL-Turn 式可验证 reward（`sandbox=true`）；VisualReasoningTask 需自接 verifier（落盘仅名字）。与对话语料混训时按独立来源采样。

## 4. 工具调用表示对照与混训兼容性

| 表示族 | 方法 | 与 OpenAI wire 的差异 | 混训注意事项 |
|---|---|---|---|
| 完整 OpenAI messages | agent-instruct（Tool Use） | 无（基准形态） | 直接套用 Chat Template；统一 roles/loss mask 即可 |
| OpenAI 变体 | acebench | `tool` 轮缺 `tool_call_id`；gold 为管道文本 | 需补齐 id 配对（或由 `reference.ground_truth` 重建） |
| 自定义调用对象 | toolace | `{api_name, arguments:dict}` + `tool_responses`，无 id | 需显式转换 name/arguments/配对；`dialog_type` 提供采样分层 |
| 仅 role/content | k2-agentic | 工具调用/观察不落盘 | 需扩展序列化后才能用于 tool-call 训练 |
| 无对话 | self-instruct、k3-kg | ——（k3 为任务对象：可验证答案 / 可执行测试） | 作为通用指令 / 可验证任务数据独立采样 |

通用混训要点（对应社区总结的五个差异面）：**角色**（各方法 user/assistant/tool 语义一致，但 system 内容差异大——toolace 的约束声明 vs agent-instruct 的协议声明，混训建议保留原 system）；**工具格式**（上表转换）；**Loss Mask**（工具 Observation 轮一律不计算 loss；gold 管道文本与结构化调用二选一，不可同时作为目标）；**序列长度**（SFT-Turn 短、Trajectory 长，注意打包截断别切断轮次边界）；**采样比例**（toolace 的 `dialog_type`、acebench 的 `single_turn_parallel`/special、self-instruct 的无工具数据天然构成分层维度）。

## 5. Teacher 与验证流程对照

5 个对话方法共享同一个 OpenAI 兼容 client（默认 `deepseek-v4-flash`；论文原设定见各方法 docs）；k3-kg 的 LLM 走方法内 `.parse` 结构化输出 client + 共享 embeddings。差异在验证层级：

| 方法 | 生成（Teacher 角色） | 验证/过滤 | 关键常量 |
|---|---|---|---|
| self-instruct | 单 client（Completions shim） | Alg-6：ROUGE-L 去重 + 长度/关键词/实例规则 | ROUGE-L 阈值 0.7；词数 4–150 |
| agent-instruct | Refinement suggester/editor 对、种子流、技能 agents 共用单 client | Tool-Use 流程 best-effort 结果验证（FINAL_ANSWER/FAILED 标签检查 + 重生成） | 多轮上限 10 |
| acebench | 异步单 client（含 user-sim） | special：规则门 + 3 judge 多数（平票拒绝）；agent：EA/PA | `n_judges=3`；agent `max_turns=8` |
| toolace | SDG 三 agent（User/Assistant/Tool）+ 复杂度评估器（本地 Qwen NLL） | 助手动作 3 票一致性 → DLV 规则层 R1–R4 → DLV 模型层 3 专家（幻觉/一致性/工具响应）+ 重复检测 → Eq.1 复杂度带 | `N_CONSISTENCY_VOTES=3`；校准分位 0.90/0.10；复杂度带 [0.40, 0.85] |
| k2-agentic | DeepSeek 8 角色适配器（teacher/user-sim/输出模拟器/judge 等）+ 本地 Qwen student（Alg-9 loss 带） | Alg-13 三层：规则层（DLV R1–R4 桥接）→ 模型层（3 子查询 × 8 票，≥4/8）→ EA 终态精确匹配 + PA ≥ τ | `N_VOTES=8, THRESHOLD=4`；loss 带 `[loss_lower, loss_upper]` |
| k3-kg | 方法内结构化输出 LLM（chat + `.parse`）+ 共享 Embedder（去重/相关召回）+ 真实网页检索栈（searcher / Jina-Reader fetcher / 摘要器） | Phase F 四谓词闸门：`verifier_valid`（确定性，最先）→ `is_grounded` → `is_solvable` → `is_trivial_or_leaked`（词边界泄漏检查 + LLM judge） | `WEB_SEARCH_TOPK=10`；`RECALL_K=10`；`p_joint=0.4` |

多数投票在三个方法中重复出现（3/3/8 票），语义同源（ToolACE DLV 一致性投票的谱系）；NLL 复杂度带同时服务于 toolace（校准分位）与 k2（固定区间）。

## 6. 与公开数据集的对照（社区参考）

| 本仓库产物 | 对应/相近的公开数据集 | 格式关系 |
|---|---|---|
| toolace 产物 | ToolACE（HF `Team-ACE/ToolACE`，11,300 条） | **格式不同**：公开集为 `{system, conversations}` 且调用以文本内嵌；本仓库为 `DialogSample` 自定义对象，混用需各自转换 |
| agent-instruct 产物 | AgentInstruct（HF `THUDM/AgentInstruct`，1,866 条） | 公开集为 ShareGPT + 纯文本 ReAct；本仓库 Tool-Use 载荷为结构化 OpenAI messages |
| k2-agentic 产物 | 无直接对应公开集（K2 论文未放出 §3.1.1 语料） | 本仓库为独立复现格式 |
| k3-kg 产物 | 无直接对应公开集（K3 技术报告未放出 §4.2.2 语料） | 本仓库为独立复现格式（task_kind JSONL） |
| acebench 产物 | ACEBench 评测集（论文发布） | construct/special 与评测集同构，供评测流水线消费 |
| self-instruct 产物 | Self-Instruct 52k 谱系 | 同为 `{instruction, instances}` 任务池形态 |

（公开数据集的规模、split 与占比信息以各数据卡为准；上表仅说明格式关系。）

## 7. 已知缺口与注意

- **k2 corpus 的 lossy 序列化**是当前最大的训练侧缺口（见 §3.5）——受 golden fixture 约束的历史形态，扩展时以新增旁路流/字段为宜。
- k3-kg 视觉任务的 `verifier` 是 callable，`tasks.jsonl` 里只留函数名（不可逆）；复训前需按名字重新注册 verifier，或在 emit 侧补一份可序列化的 verifier 规格。
- 并行调用：toolace 的 `parallel` 型与 acebench 的 `single_turn_parallel` 提供结构性支持；agent-instruct 表示上可容纳但现有 fixture 无实证样本。
- 本仓库为 method-only 复现：产物格式以论文与历史代码重建为准，含 `[INFERRED]` 标注的环节（详见各方法 `docs/`）；不承诺论文规模的数据量。
