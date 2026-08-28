<div align="center">

# toolsynth

**六个工具使用 / 函数调用数据合成论文方法，一个可复现框架**

[![CI](https://github.com/aaronlyt/toolsynth/actions/workflows/ci.yml/badge.svg)](https://github.com/aaronlyt/toolsynth/actions/workflows/ci.yml)
[![Coverage](https://raw.githubusercontent.com/aaronlyt/toolsynth/badges/coverage.svg)](https://github.com/aaronlyt/toolsynth/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/toolsynth)](https://pypi.org/project/toolsynth/)
[![Python](https://img.shields.io/pypi/pyversions/toolsynth)](https://pypi.org/project/toolsynth/)
![Methods](https://img.shields.io/badge/%E5%B7%B2%E5%A4%8D%E7%8E%B0%E6%96%B9%E6%B3%95-6-brightgreen)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

[English](README.md) | [简体中文](README.zh-CN.md)

<img src="docs/assets/demo.gif" alt="toolsynth 终端演示" width="100%">

```bash
pip install toolsynth
export OPENAI_API_KEY=sk-... OPENAI_BASE_URL=https://api.deepseek.com TOOLSYNTH_MODEL=deepseek-chat
python -m toolsynth run self-instruct --target 176
```

*独立的非官方研究复现：**Kimi K2 Agentic 数据流水线**、它构建于其上的
Self-Instruct、AgentInstruct、ACEBench、ToolACE 四个方法，以及 **Kimi K3
§4.2.2 知识图谱引导任务合成**。每篇论文是 `methods/` 下一个自包含的包，共享
LLM / schema / 生成 / 验证 / 评测 / 环境组件，行为由 golden tests 锁定。*

[方法一览](#方法一览) · [安装](#安装) · [快速开始](#快速开始) · [架构](#架构) · [数据格式](docs/data-formats.md)

</div>

---

## Highlights

- **6 篇论文、1 个框架** —— 每个方法位于 `toolsynth/methods/<paper>/`，自带 config、pipeline、prompts 与论文文档；算法机制共享实现，不再重复。
- **面向扩展** —— 新增一篇论文 = 一个 `MethodConfig` 子类 + 一个 `BasePipeline` 子类（及其 stages）+ 一个 `@register_method`，框架其余部分零改动。
- **全局唯一的 LLM client** —— 单一 OpenAI 兼容 client，内置重试退避、n-sampling 回退、JSON 自纠错与推理模型（`reasoning_content`）处理；脚本化的 `FakeLLMClient` 驱动全部离线测试。
- **统一的运行追踪与日志** —— 每次 run 将逐 stage 计时与 `Alg-X` 溯源标签写入 `debug/stages.jsonl`；控制台日志只有 `--log-level` 一个旋钮。
- **保真优先** —— prompts 与超参带来源标注（`[paper]`、`[INFERRED]`、`[UNRESOLVED]`）；论文沉默标量保持必填、绝不捏造默认值。

## 方法一览

| 方法 | 论文 | 流水线形态 |
|---|---|---|
| `self-instruct` | [Self-Instruct (arXiv 2212.10560)](https://arxiv.org/abs/2212.10560) | 非线性 bootstrap 循环，4 个 Alg 模块 |
| `agent-instruct` | [AgentInstruct (arXiv 2407.03502)](https://arxiv.org/abs/2407.03502) | SkillRegistry（17 技能，3 个已接线）+ 三条 flow |
| `acebench` | [ACEBench (arXiv 2501.12851)](https://arxiv.org/abs/2501.12851) | 单 pipeline 五模式（construct / special / agent / grade / overall） |
| `toolace` | [ToolACE (arXiv 2409.00920)](https://arxiv.org/abs/2409.00920) | TSS → SDG（G4 循环）→ DLV 级联 |
| `k2-agentic` | [Kimi K2 (arXiv 2507.20534)](https://arxiv.org/abs/2507.20534) | 4 stage 融合流水线，混合环境路由 |
| `k3-kg` | Kimi K3 §4.2.2（知识图谱引导任务合成） | Phase A 概念 DAG 构建（后台线程）+ Phase B–F 采样 → 检索 → 合成 → 闸门循环 |

每个方法的论文原文与实现笔记在 `toolsynth/methods/<method>/docs/`。
全部产物的确切数据格式说明（含跨方法的训练视角对照）见 [docs/data-formats.md](docs/data-formats.md)。

## 安装

从 PyPI 安装（推荐）：

```bash
pip install toolsynth
```

或从源码安装：

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e .        # 依赖：openai>=1.50、pydantic>=2.5、httpx>=0.27、numpy>=1.26
```

密钥从不硬编码，一律读环境变量：

```bash
export DEEPSEEK_API_KEY=sk-...        # 或 OPENAI_API_KEY（+ OPENAI_BASE_URL、TOOLSYNTH_MODEL）
```

生成端点默认 DeepSeek `deepseek-v4-flash`（推理模型，`reasoning_content` 由统一 client 处理）；本地 NLL 打分（ToolACE Eq. 1 / k2 student model）用 `ToolACE/models/` 下的 Qwen checkpoint 前向计算，不走 API。

## 快速开始

**CLI**

```bash
python -m toolsynth list                     # 已注册方法
python -m toolsynth config <method> --json   # 解析后的完整配置（检查优先级）
python -m toolsynth run <method> [flags]     # 端到端运行；各方法 flag 见 --help
python -m toolsynth run <method> --log-level DEBUG
```

**Python API**

```python
from toolsynth import AutoPipeline, list_methods
from toolsynth.cli import configure_logging

print(list_methods())      # ['acebench', 'agent-instruct', 'k2-agentic', ...]
configure_logging("INFO")  # 程序化调用需自行配置控制台日志

# self-instruct 全字段有默认值；overrides 是最高优先级的显式参数
pipe = AutoPipeline.create("self-instruct", overrides={"target": 181})
result = pipe.run()        # → RunResult
result.run_dir             # runs/<method>/<id>/（含 debug/stages.jsonl）
result.artifacts           # 落盘产物路径列表（如 machine_tasks.jsonl）
result.payload             # 方法定义的结构化结果
```

**各方法入口**

| 方法 | 命令 |
|---|---|
| self-instruct | `python -m toolsynth run self-instruct --target 176 --seed 0 --out runs/self-instruct/machine_tasks.jsonl`（`target` 为含 175 条种子在内的任务池总量；默认 176 即历史小规模 run） |
| agent-instruct | `python -m toolsynth run agent-instruct --skill "Tool Use" --kind code --strategy hypothesize ...`（`--list-skills` 列出 17 技能） |
| acebench | `python -m toolsynth run acebench --mode {construct\|special\|agent\|grade\|overall} ...` |
| toolace | `python -m toolsynth run toolace --raw-docs <json> --target-api-count N --n-dialogs K --out ...`，或 `--api-pool <json>` 注入预制 API 池直接跳过 TSS（支持 `TOOLACE_*` 环境覆盖） |
| k2-agentic | `python -m toolsynth run k2-agentic --seed <seed.json> --targets N --agents 1 --max-turns T ...`（smoke 开关：`--smoke-targets-real`、`--embed-backend`） |
| k3-kg | `python -m toolsynth run k3-kg --n-tasks N --sequential --store ./kg_store --out runs/k3-kg/tasks.jsonl`（需在 `config.local.py` 配 `EMBED_MODEL` + `SEARCH_BACKEND`；chat 端点走默认 `LLMSettings` 块） |

**各方法真实运行的配置项**

| 方法 | 需要配置 | 说明 |
|---|---|---|
| self-instruct / agent-instruct / acebench | 一个 OpenAI 兼容 chat 端点（`config.local.py` 的 `DEFAULT_API_KEY` / `DEFAULT_BASE_URL` / `DEFAULT_MODEL`，或 `OPENAI_API_KEY` + `OPENAI_BASE_URL` + `TOOLSYNTH_MODEL` 环境变量） | 全部 LLM 调用均为真实调用 |
| toolace | chat 端点 + 本地 Qwen checkpoint（`ToolACE/models/`） | Eq. 1 复杂度打分是**在你本机执行的前向计算——不发起任何 API 请求** |
| k2-agentic | chat 端点 + 必填 `[UNRESOLVED]` 超参 + `QWEN_STUDENT_PATH`（本地 checkpoint） | 注意 smoke 默认值——见[测试与范围](#测试与范围) |
| k3-kg | chat 端点 + `EMBED_MODEL`（chat 提供方无 embedding API 时另配 `EMBED_BASE_URL` / `EMBED_API_KEY`，如 DeepSeek + 本地 Ollama）+ `SEARCH_BACKEND`（JSON 网页搜索后端，如 SerpApi） | Jina-Reader 网页抓取是公开端点——无需 key、真实调用 |

CLI 运行**永远构造真实客户端**：`Fake*` 测试替身只存在于测试中、只能经构造器参数注入——CLI 路径绝不会用到它们。

## 配置

取值优先级：**CLI flag / `overrides` > 环境变量 > 根级 `config.local.py` > 方法默认**。

- 环境变量：`OPENAI_API_KEY` / `OPENAI_BASE_URL` / `TOOLSYNTH_MODEL`，以及按字段的 `TOOLSYNTH__<FIELD>`。
- `config.local.py`（gitignored）：`UPPERCASE = ...` 形式的键绑定同名字段（如 `QWEN_STUDENT_PATH`）。
- `python -m toolsynth config <method> --json` 打印完全解析后的配置。
- 注意：`k2-agentic` 有多个论文沉默超参为**必填、无默认值**——需经 CLI / overrides / `config.local.py` 提供。
- 注意：`k3-kg` 从真实网络检索——需在 `config.local.py` 配 `SEARCH_BACKEND`（JSON 网页搜索后端描述）与 `EMBED_MODEL`（embedding 独立端点可选配 `EMBED_BASE_URL` / `EMBED_API_KEY`）。

## 架构

```mermaid
flowchart TD
    CLI["python -m toolsynth — CLI"]
    CORE["core — AutoPipeline 注册表 · BasePipeline/BaseStage · MethodConfig · RunContext"]
    METHODS["methods/ — 每篇论文一个包：self_instruct · agent_instruct · acebench · toolace · k2_agentic · k3_kg"]
    SHARED["llm · schemas · generation · verification · evaluation · environment"]

    CLI --> CORE
    CORE -->|"create(name, overrides)"| METHODS
    METHODS -->|复用| SHARED
```

内核 `toolsynth/core` 定义四个抽象：

| 抽象 | 职责 |
|---|---|
| `core.MethodConfig` | 每方法一个配置子类；统一取值优先级 |
| `core.BasePipeline` / `BaseStage` | 抽象过程：`run()` 执行装配好的 stage 序列；非线性流程可 override `run()` |
| `toolsynth.AutoPipeline` | 方法注册表：`AutoPipeline.create("toolace", overrides={...})` |
| `core.RunContext` | 运行期上下文：stage 追踪（`debug/stages.jsonl`）、指标、产物登记、事件流（`ctx.append` / `ctx.metric`） |

```
toolsynth/
├── core/           # config（MethodConfig/LLMSettings）、registry（AutoPipeline）、
│                   #   RunContext、io、BasePipeline/BaseStage
├── llm/            # 唯一的 OpenAI 兼容 client（重试退避 + n-sampling 回退 +
│                   #   JSON 自纠错）、embeddings（OpenAICompatEmbedder，
│                   #   支持独立端点）、FakeLLMClient、本地 NLL 打分（Eq. 1 规范实现）
├── schemas/        # 规范 pydantic 契约（ToolSpec/State/Obs/Rubric/Trajectory/...）
│                   #   + ApiDef 格式适配器（ToolACE 双向 / ACEBench / AgentInstruct）
├── generation/     # 统一 tool-call 循环、用户模拟 finish-token 协议、
│                   #   上下文树、多样性算子
├── verification/   # DLV 规则层 R1–R4、级联短路 CompositeVerifier、
│                   #   n-judge 投票、ROUGE-L 过滤
├── evaluation/     # ACEBench 4 格式解析脊柱、EA/PA（LCS + 单调匹配双策略）、
│                   #   graders、√-加权 overall
├── environment/    # WorldModelSimulator（k2 六步复合）、ACEBench 沙盒（4 场景）、
│                   #   RealSandbox（K8s）、静态响应环境
└── methods/        # 每篇论文一个包：config.py + pipeline.py + 算法模块 + docs/
```

## 日志

两层设计、单一旋钮：

- **人读控制台日志**走 stdlib `logging`。`run` 子命令自带 `--log-level {DEBUG,INFO,WARNING,ERROR}`（默认取 `$TOOLSYNTH_LOG_LEVEL`，否则 INFO）——ToolACE 的流水线进度、ACEBench 的 `[construct]/[agent]/...` 阶段行（失败样本 WARNING + DEBUG 级 traceback）、AgentInstruct 的逐 seed 进度（默认 DEBUG，`AGENTINSTRUCT_VERBOSE` / `--verbose` 提升为 INFO）全部由这一个旋钮控制。程序化调用用 `toolsynth.cli.configure_logging("INFO")`。
- **机器可读运行日志**始终开启、不受 verbosity 控制：每次 run 将逐 stage 计时与 `Alg-X` 溯源标签写入 `runs/<method>/<id>/debug/stages.jsonl`，另有事件流（`ctx.append`，如 `rollouts.jsonl`）与指标（`ctx.metric`）。

## 测试与范围

**method-only 复现** —— 不含训练、不含 benchmark 数字；"跑通"指机制与接线正确，不承诺论文规模的数据或质量指标。

### 测试层次

- **golden tests** —— `tests/golden/` 以脚本化的 `FakeLLMClient` 驱动每个方法，与已提交的 fixture JSON（`tests/golden/*.json`）精确比对；跨进程不确定性字段（如 hash id）显式掩码，k2-agentic 的 rollouts 为零掩码精确相等。`k3-kg` 另有 FakeOps golden（`tests/k3_kg/fixtures/tasks.jsonl`，字节级相等）。
- **全套测试** —— `python -m pytest tests/ -q` = core 原语单测 + 各方法单测 + golden tests。

### 哪些方法测过完整流程

| 方法 | 离线测试 | 真实端点端到端 |
|---|---|---|
| self-instruct | golden | ✅ 真实 DeepSeek（`deepseek-v4-flash`，小预算，2026-08） |
| toolace | golden | ✅ 真实 DeepSeek |
| k2-agentic | golden（rollouts 零掩码） | ✅ 真实 DeepSeek |
| agent-instruct | golden | ⚠️ 部分：Text Modification ✅（`deepseek-v4-flash-0731`）、Tool Use ✅（`deepseek-v4-pro`，含配对 `tool_call_id` 的完整 OpenAI wire 对话，产物在 `runs/real/deepseek_pro_agent_instruct/`，2026-08）；17 个技能仍只接线 3 个 |
| acebench | 五模式 76 个 fake-client 单测 | ✅ 五模式全部真实运行（2026-08）：construct 跑过两次——有界驱动（`deepseek-v4-flash-0731`；en 过完整质量闸门，zh 一项规则未过）与 **CLI 默认无界树**（`deepseek-v4-pro-0813`，605 次 LLM 调用——默认参数就是这个量级的成本）；special 三种缺陷类型、grade + overall（真实模型输出，Table-2 报告 `Overall=0.387`，产物在 `runs/real/deepseek_acebench/`）；agent 模式任务引用仍为占位（Figure 28 未公开） |
| k3-kg | FakeOps golden——**仅覆盖 Knowledge-QA 路径** | ✅ Knowledge 路径真实端点端到端（2026-08）：Phase A 用 `kimi-k3` + 真实 `kinfra` embedding 建成 20 节点概念 DAG，随后 `glm-5.1` 跑一轮 B–F（12 次 LLM / 2 次搜索 / 16 次抓取 / 32 次摘要），采样节点、检索摘要素材、合成并**通过闸门接受 1 条 QATask**——按 WebSailor 策略混淆的多跳问题、4 篇证据文档、完整 `Alg-4..14` 事件链，产物在 `runs/real/k3_ext/`；stall 路径也单独真实触发过（5 次闸门拒绝 → `SynthesisStalled` 带调用指标）。保留：开放网络由本地语料服务器替代（本机到 DuckDuckGo/Jina 不通），且仅跑了 Knowledge 路径——Coding/Vision 仍只有离线覆盖 |

当前**没有任何测试覆盖**的部分：k3-kg 的 Coding / Vision 两个合成器、Alg-5 去重的四个挂接分支（EQUIVALENT / PARENT / CHILD / RELATED）、并发 Phase-A 模式（golden 用的是 `--sequential`）。这些缺口已列入下方规划一览。

### 配了 API 也不会真实——三个例外

1. **k2-agentic 的 smoke 默认值** —— `k8s_sandbox=False` 时构建惰性 `FakeK8sSandbox`（仅 coding/SWE 域会走到），`embed_backend="tfidf"` 用本地 TF-IDF；真实 K8s / sentence-transformers 需显式开启（`k8s_sandbox=True`、`embed_backend="sentence-transformers"`）。无论哪种，LLM 调用都是真实的。
2. **k3-kg 的 Vision 任务** —— code-exec verifier 是 callable，无法经配置/CLI 传入；只有 Python API 调用方能传 `code_exec_verifier=...`。CLI 下每个 Vision 候选都会在闸门被确定性拒绝（绝不产出不可验证的任务），因此 CLI 产物只含 Knowledge / Coding 两类。
3. **本地计算组件不是 mock** —— toolace / k2 的 Qwen NLL 打分、k2 的 TF-IDF、ACEBench 沙盒都是在你本机真实执行的计算；它们只是不发起网络/API 请求。

### 保真说明

- ToolACE / k2 / ACEBench 的 agent prompts 多为从论文 prose 重建（`[INFERRED]`），非逐字复原；论文沉默超参一律 `[UNRESOLVED]` 必填、无捏造默认。
- `requirements.txt` 是共享 venv 的冻结快照；依赖以 `pyproject.toml` 为准（可选组：`nll` / `rouge` / `embed` / `finetune` / `sandbox` / `test`）。
- 方法间已知的语义分歧显式参数化，绝不静默合并：
  - Process Accuracy：LCS（ACEBench 语义）vs 单调顺序子集（k2 拒绝采样）→ `MatchingStrategy`；
  - 多样性算子选择：均匀非空子集（ToolACE）vs 逐项 50%（k2）→ `strategy` 参数；
  - Eq. 1 无定义（响应零 token）：返回 `None` 跳过样本（ToolACE 规范）vs `0.0`（k2）；k2 路径取 `None`（文档记录）。

## 方法溯源

Kimi K2 流水线构建于上述四个方法之上——每个机制都可溯源
（详见 `toolsynth/methods/k2_agentic/docs/`）：

- Stage 1 工具生成 ← ToolACE TSS + Self-Instruct 去重
- Stage 2 智能体与任务 ← AgentInstruct 人格 + ToolACE H_M
- Stage 3 轨迹生成 ← ACEBench 状态模型 / user-sim + ToolACE 执行
- Stage 4 质量过滤 ← ToolACE DLV + Self-Instruct + ACEBench EA/PA

Kimi K3（§4.2.2）是另一条谱系：自演化的分层概念 DAG 引导检索落地的任务合成
（Knowledge QA / Coding / Vision），借鉴了 WebSailor / WebShaper 的机制——
带溯源标签的重构见 `toolsynth/methods/k3_kg/docs/`。

## 规划一览

- [x] **集成 Kimi K3** —— `methods/k3_kg/`（注册名 `k3-kg`）：Phase A 概念 DAG 构建 + Phase B–F 循环从独立复现版逐字迁移，新增共享 `llm/embedder.py` 原语（支持独立 embedding 端点）与加法式 trace hook；由 FakeOps golden 测试锁定。
- [ ] **补齐测试覆盖缺口** —— k3-kg 的 Coding / Vision 合成器真实端点运行与开放网络运行（已验证的那次用的是本地语料服务器）；k3-kg 的 Alg-5 去重挂接分支（EQUIVALENT / PARENT / CHILD / RELATED）与并发 Phase-A 模式的测试覆盖；agent-instruct 其余 14 个未接线技能的接线与真实运行；待真实 Figure-28 任务可得后的 ACEBench 端到端运行。
- [ ] **数据格式统一** —— 为全部方法的产物提供统一导出格式（以 OpenAI messages wire 形为基准：带 id 的 `tool_calls`、按 `tool_call_id` 配对的 `tool` 轮），并以加法旁路流补齐 k2 语料的工具调用序列化（历史记录形态由 golden tests 锁定、保持不变）。现状的格式族与缺口见 [docs/data-formats.md](docs/data-formats.md)。

## 参考文献

| 论文 | 链接 |
|---|---|
| Self-Instruct: Aligning Language Models with Self-Generated Instructions | [arXiv 2212.10560](https://arxiv.org/abs/2212.10560) |
| AgentInstruct: Toward Generative Data Augmentation with Different Levels of Complexity | [arXiv 2407.03502](https://arxiv.org/abs/2407.03502) |
| ACEBench: Who Wins the Match Point in Tool Usage? | [arXiv 2501.12851](https://arxiv.org/abs/2501.12851) |
| ToolACE: Winning the Points of LLM Function Calling | [arXiv 2409.00920](https://arxiv.org/abs/2409.00920) |
| Kimi K2: Open Agentic Intelligence | [arXiv 2507.20534](https://arxiv.org/abs/2507.20534) |
| Kimi K3 §4.2.2：知识图谱引导任务合成 | 重构笔记见 [`toolsynth/methods/k3_kg/docs/`](toolsynth/methods/k3_kg/docs/) |

## 免责声明

本项目**仅供学习与研究用途**。它是对上表所列论文的独立、非官方复现，与论文作者
及 Moonshot AI（Kimi）无任何关联，亦未获其认可。代码与合成数据按"现状"提供，
不附带任何形式的保证。可从 PyPI 安装（`pip install toolsynth`），开发用
`pip install -e .`。
