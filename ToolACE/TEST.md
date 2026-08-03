# TEST.md — ToolACE 复现测试报告

> 记录在本地复现 ToolACE（arXiv 2409.00920，合成工具调用数据生成流水线）过程中发现的缺陷、修复内容，以及修复前后的端到端测试结果。
>
- 测试日期：2026-07-29
- 测试目录：仓库根 `papers/ToolACE/`（本文件所在目录）
- 引擎：生成 / 验证走 OpenAI 兼容 API（**真 DeepSeek**，`deepseek-v4-flash`，`https://api.deepseek.com`）；Alg-3 的 Eq.(1) 复杂度由 **真本地 Qwen**（`models/Qwen3.5-0.8B`，transformers，CPU）计算。

---

## 1. 测试目标

验证整条流水线 **TSS → SDG → DLV**（Alg-1/2/3/4/5/6）能否端到端跑通并产出**非空**的已验证数据集（`*.jsonl`）。最小代价配置：

| 参数 | 值 | 说明 |
|---|---|---|
| `--raw-docs` | `examples/raw_docs_tss.json` | 1 条 Weather 领域文档（TSS 物种形成的种子） |
| `--target-api-count` | 4 | TSS 合成目标池大小 |
| `--n-dialogs` | 3（验证）/ 1（诊断） | 生成并验证的对话数 |
| `TOOLACE_MAX_TREE_DEPTH` | 2 | 物种形成递归深度上限（config.py 默认 4，这里压低以控成本） |
| `TOOLACE_MAX_CHILDREN_PER_NODE` | 3 | 每节点子 API 上限（config.py 默认 16） |
| `--seed` | 0 | 可复现的对话类型采样 |

> ⚠️ `--target-api-count` 与 `--n-dialogs` **不**约束物种形成（Alg-1）的开销；只有 `MAX_TREE_DEPTH` / `MAX_CHILDREN_PER_NODE` 约束。这两项已改为可通过环境变量覆盖。

---

## 2. 发现的两个缺陷（根因）

初次诊断跑（`n_dialogs=1`，seed 0）产出空数据集（0/1 通过 DLV）。开 `--log-level DEBUG` 后定位到两个**真实缺陷**（既不是"验证器天生过严"，也不是"推理模型保守失败"）：

### 缺陷 #1：Alg-6 的幻觉/一致性专家只看到**第一条**用户发言

- 位置：`src/toolace/dlv/prompts.py` 的 `_first_user_query()`，被 `build_hallucination_prompt` 与 `build_consistency_prompt` 调用。
- 现象：幻觉专家要审计**全部**工具调用（`_collect_tool_calls` 展开整段对话），却只拿到**第一条** user turn 作为"用户发言"。
- 后果：任何**多轮**对话里，参数取自**后续**用户轮的工具调用，都会被误判为"捏造（fabricated）"。
- 证据（诊断跑里被拒的那条对话）：
  - `[0] user`：问 Paris 温度（坐标 48.86, 2.35）
  - `[6] user`：问 NYC 温度（坐标 40.71, -74.01，要 fahrenheit）
  - `[7] asst`：调用 `get_temperature({"locations":[[40.71,-74.01]], "unit":"fahrenheit"})`
  - 幻觉专家判定："`Location [40.71,-74.01]` 和 `fahrenheit` 在用户发言里没提到" —— **错判**，因为审计器只看到了 `[0]`（Paris）那条。

### 缺陷 #2：Alg-2 不强制 `dialog_type`，`non_tool_use` 类型仍含工具调用

- 位置：`src/toolace/sdg/multi_agent.py` 的 `generate()` 调用 `assistant.decide(...)` 时**没有传入 `dialog_type`**；`build_assistant_prompt` 也不接收类型。
- 现象：对话类型由 `rng.choice` 以 1/4 概率取到 `non_tool_use`，但助手仍自由选择 `call_api`。
- 后果：一致性专家（Alg-6 M3）正确地标记"类型=non_tool_use 却出现了工具调用" → 这类对话（约占 1/4）必然被拒。

> 次要观察：一致性专家出现过 1 次 JSON 不可解析（推理模型偶发），但重试机制成功恢复——**非阻塞**。

---

## 3. 修复内容

### Fix #1：专家看到**全部**用户轮（`src/toolace/dlv/prompts.py`）
- `_first_user_query` → 新增 `_all_user_queries`：按序编号返回**每一条** user turn。
- `build_hallucination_prompt` / `build_consistency_prompt` 改用它，标签改为 "User queries (every user turn, in order)"。

### Fix #2：生成器遵守 `dialog_type`
- `src/toolace/sdg/prompts.py`
  - `build_assistant_prompt(..., dialog_type="single")`：当 `non_tool_use` 时，强制要求助手选 `no_tool_answer`（或必要时 `ask_info`），**禁止** `call_api`。
  - `build_user_init_prompt`：当 `non_tool_use` 时，引导用户提出**无需工具**的问题（常识 / 建议 / 观点），使助手的"不调用工具"回答真正完成任务。
- `src/toolace/sdg/agents.py`：`AssistantAgent.decide(..., *, dialog_type="single")` 透传给 `build_assistant_prompt`。
- `src/toolace/sdg/multi_agent.py`：`generate()` 把 `dialog_type` 传入 `assistant.decide(...)`。

### 配套（可观测性）
- `src/toolace/pipeline.py`：DLV 循环现在在 DEBUG 打印**完整对话内容**、在 INFO 打印**被拒原因**（哪条规则 / 哪个 aspect + reason）；新增 `TOOLACE_DUMP_CANDIDATES` 环境变量，把所有候选对话（DLV 之前）落盘。
- `src/toolace/run.py`：屏蔽 `httpx` / `httpcore` / `openai` / `urllib3` 的逐请求日志（降到 WARNING），让 DEBUG 只显示**算法过程**而非每条 HTTP 请求。

### 单元级自检（无需跑流水线）
`$CLAUDE_JOB_DIR/tmp/check_fixes.py` 构造一条两用户轮的样本，断言：
- 幻觉 / 一致性 prompt 现在包含 `user turn 1` 与 `user turn 2`（含 NYC 坐标与 fahrenheit）；
- `non_tool_use` 的助手 prompt 含 `no_tool_answer` 约束、用户 prompt 含 `NON-TOOL-USE` 引导；`single` 类型不被污染。
- 结果：`ALL_FIX_CHECKS_PASSED`。

---

## 4. 测试运行记录

### 4.1 诊断跑（修 bug 前，产物已清理）
- 配置：`n_dialogs=1`，seed 0，DEBUG。
- 结果：**0/1 通过 DLV** → `tss_test.jsonl` 为 0 字节。共 76 次 chat-completion 调用。
- 价值：暴露并定位了上述两个缺陷。

### 4.2 验证跑（修 bug 后，`examples/run_tss_verify.sh`）
- 配置：`n_dialogs=3`，seed 0（与诊断跑同一种子，便于前后对比），DEBUG，HTTP 噪声已屏蔽。
- 结果：**3/3 通过 DLV**，落盘 3 条 → `examples/tss_verify.jsonl` 非空。日志 0 条 `httpcore`/`HTTP Request` 噪声。

**时间线（取自 `examples/tss_verify.log`）**

| 时刻 | 事件 |
|---|---|
| 09:36:48 | pipeline 启动：`model=deepseek-v4-flash`，`evaluator=.../Qwen3.5-0.8B` |
| 09:39:18 | TSS 自举 1 个种子 API |
| 09:42:28 | **TSS 合成 4/4 APIs** |
| 09:42:30 | 加载本地评测器 𝓜（Qwen3.5-0.8B，CPU） |
| 10:02:32 | **生成 3/3 候选对话**（SDG + Alg-3 打分 + Alg-4 自引导，~20 min，CPU 前向是瓶颈） |
| 10:02:45 | **3/3 通过 DLV**（Alg-5 + Alg-6），落盘 |

总耗时 ≈ 26 分钟，exit code 0。

---

## 5. 验证结果详情

### 5.1 DLV 通过率（前后对比，同一 seed 0）

| | 修 bug 前 | 修 bug 后 |
|---|---|---|
| DLV 通过率 | **0 / 3** | **3 / 3** ✅ |
| 数据集 | 空 | **3 条已验证对话** |
| 退出码 | 0（空） | 0（非空） |

### 5.2 三条已验证对话（`examples/tss_verify.jsonl`）

| # | 类型 | 轮数 | 用户轮 | 工具调用 | 复杂度 loss | in_range | 验证的 Fix |
|---|---|---|---|---|---|---|---|
| 1 | `non_tool_use` | 8 | 4 | **0** | 1.79 | False | Fix #2 |
| 2 | `non_tool_use` | 8 | 4 | **0** | 1.68 | False | Fix #2 |
| 3 | `parallel` | 8 | 2 | 3 | 0.49 | **True** | Fix #1 |

- **#1 / #2（non_tool_use，Fix #2）**：用户问防暑建议、城市气候对比等**无需工具**的问题，助手直接作答，**零工具调用**——类型与行为一致，不再被一致性专家拒绝。
- **#3（parallel，Fix #1）**：多轮工具对话。
  - `[0] user`："给我 NY 和 London 的温度、湿度，以及 Chicago、Seattle 的 mph 风速"
  - `[1] asst`：**并行**调用 `get_current_weather({NY,London; 温度,湿度})` + `get_wind_speed({Chicago,Seattle; mph})`
  - `[4] user`："再给我 NY 和 London 的 mph 风速"
  - `[5] asst`：`get_wind_speed({NY,London; mph})` —— 参数取自**第 4 轮**用户发言
  
  这正是修前会被误拒的模式（参数来自后续用户轮）；现在幻觉专家能看到第 4 轮，正确判为 grounded，复杂度 `loss=0.49 in_range=True`。

---

## 6. 已知限制与后续

1. **评测器在 CPU 上运行**：`Qwen3.5-0.8B` 没走 MPS，前向较慢（约 6.5 min/条对话）。可加 `TOOLACE_DEVICE` 自动探测 MPS 提速（未实现，按需开启）。
2. **`non_tool_use` 对话 `in_range=False`**：loss≈1.7 偏高，因长篇自由文本比"工具校准的复杂度区间"更复杂。**不影响通过 DLV、也正常落盘**；`in_range` 仅是下游分层的元数据。
3. **规模**：当前为最小代价验证（4 API / 3 对话）。流水线已可用，放大 `--n-dialogs` 即可生成更大样本（成本 = API 调用 + CPU 时间）。
4. **人工复核**：按论文 Sec. 2.3 line 110，最终数据需人工专家复核（out of automation scope）。

---

## 7. 复现方法

```bash
cd papers/ToolACE   # 仓库根；若你把仓库放在别处，改为实际路径

# 端到端验证（DEBUG，HTTP 噪声已屏蔽；~26 min，CPU 评测器是瓶颈）
bash examples/run_tss_verify.sh

# 产物：
#   examples/tss_verify.jsonl            # 3 条已验证对话（DLV 之后）
#   examples/tss_verify_candidates.jsonl # 3 条候选对话（DLV 之前）
#   examples/tss_verify.log              # 完整 DEBUG 算法过程
```

单次最小跑（自定义）：

```bash
TOOLACE_MAX_TREE_DEPTH=2 \
TOOLACE_MAX_CHILDREN_PER_NODE=3 \
PYTHONPATH=src python -m toolace \
  --raw-docs examples/raw_docs_tss.json \
  --target-api-count 4 --n-dialogs 3 \
  --out examples/my_run.jsonl \
  --log-level INFO --seed 0
```

> API key **只**通过 `OPENAI_API_KEY` 环境变量（或 `--api-key`）配置——源码中不再内联任何密钥。本地评测器通过 `TOOLACE_EVALUATOR_MODEL` 覆盖（代码默认已改为可下载的 Hub id `Qwen/Qwen3-0.6B`；本次测试用 `models/Qwen3.5-0.8B` 本地权重覆盖）。

---

## 8. 发布前终审（pre-public code review，2026-07-29）

在公开发布前做了一轮终审，发现并修复了下列问题；修复后再次端到端复验 **3/3 通过、零 parse 失败**。

### 8.1 可发布性 blocker（均已修复）
- **API key 从源码清除**：`config.py` 原内联真实 DeepSeek key，已改为空串（仅 `OPENAI_API_KEY` env / `--api-key`）。全仓库 grep 确认零残留。
- **评测器默认路径可移植**：`EVALUATOR_MODEL` 原默认为本机绝对路径（他人 clone 即崩），已改为可下载的 Hub id `Qwen/Qwen3-0.6B`；本地权重经 `TOOLACE_EVALUATOR_MODEL` 覆盖。
- **新增 `.gitignore`**（排除 1.6GB 的 `models/`、`__pycache__/`、`.env`、`config.local.py` 等）、**`requirements.txt`**、**MIT `LICENSE`**。
- **`sdg/agents.py` empty-choices 守卫**：`summarize()` / `ToolAgent.execute()` 原直接 `[0].text`，端点偶发返回空 choices 时会 `IndexError` 拖垮整轮 25k 对话；现已与同模块的 `if results else ""` 守卫对齐。
- **README「Configure」段重写**：移除已不存在的 `config.local.py` 指引；修正"`deepseek-v4-flash` 不被官方端点服务"的错误表述（本复现正是跑在 `https://api.deepseek.com` 上）。

### 8.2 新增两个 DLV 正确性修复
- **Fix #3 — non_tool_use 硬约束（Alg-5）**：此前 non_tool_use 仅由 prompt 软约束（Fix #2），模型一旦违抗仍可能带 tool_call 通过。现于 `dlv/rules/consistency.py` 增加无条件结构不变式：`dialog_type == non_tool_use` 的对话若出现任何 `tool_calls` 即判 `R4.2.non_tool_use_type_consistency` 不通过。
- **Fix #4 — `_looks_truncated_json` 误判（Alg-5 R3.5）**：原 `rfind('{')`+`find('}')` 会把"以 `}` 结尾、但内含 `{x}` 片段的完整响应"误判为截断（真阴性漏判→误丢好样本）。改为带字符串感知的 brace-depth 反向扫描，定位与末尾 closer 配对的 opener 再解析。
- 两修复均通过单元自检 `$CLAUDE_JOB_DIR/tmp/check_dlv_fixes.py` → `ALL_DLV_FIX_CHECKS_PASSED`。

### 8.3 JSON Output 优化（按 DeepSeek `json_mode` 官方文档）
针对 Alg-6 偶发的"专家 JSON 不可解析"（见 §2、§4.2 的次要观察），按文档三点优化：
1. **`response_format={"type":"json_object"}`**：三个 Alg-6 专家（hallucination / consistency / tool_response）启用强制 JSON 输出；客户端 `_create` 在端点拒绝该参数时**自动回退**普通调用（best-effort，绝不拖垮运行）。各专家 prompt 已含 `json` 字样 + JSON 样例，满足文档前提。
2. **`max_tokens` 512 → 2048**：`deepseek-v4-flash` 是**推理模型**，reasoning 与最终 JSON 共享预算；512 会让 reasoning 耗尽预算→JSON 被截断或 content 为空（文档明确警示的两点），这正是 parse-flake 的根因。
3. **`VERIFIER_MAX_RETRIES` 2 → 3**（共 4 次尝试）。

### 8.4 最终复验（seed 0，caps 2/3，n_dialogs=3）
| | 上一轮（仅 Fix#1/#2） | 本轮（+Fix#3/#4 + JSON 优化） |
|---|---|---|
| DLV 通过率 | 2/3（parallel 被幻觉专家 JSON 不可解析误拒） | **3/3 ✅** |
| parse/empty-content 失败 | 1 | **0** |
| json_mode 回退触发 | — | 否（端点原生支持） |

类型分布：`non_tool_use ×2`（各 0 工具调用，验证 Fix#2 + Fix#3）、`parallel ×1`（2 工具调用，`loss=0.72 in_range=True`，验证 Fix#1 多轮 grounding）。退出码 0，数据集非空。
