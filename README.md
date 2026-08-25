# toolsynth · 工具使用数据合成方法统一框架

> 本仓库复现 **Kimi K2 §3.1.1 的 Agentic 数据合成流水线**及其全部"祖先"论文方法，统一实现于 `toolsynth` 框架：core 提供统一抽象与过程模板，共享算法组件按职责分包，每篇论文算法是 `methods/` 下的一个具体 pipeline；行为由 golden fixture 守卫（§5）。

---

## 1. 架构

框架内核 `toolsynth/core` 提供四个核心抽象：

| 抽象 | 职责 |
|---|---|
| `core.MethodConfig` | 每方法一个配置子类；取值优先级 CLI > 环境变量 > 根级 `config.local.py` > 方法默认 |
| `core.BasePipeline` / `BaseStage` | 抽象过程模板：`run()` 依次执行 `build_stages()` 装配的阶段序列；非线性流程（如 bootstrap 循环）可 override `run()` |
| `toolsynth.AutoPipeline` | 方法注册表：`AutoPipeline.create("toolace", overrides={...})` 按名字实例化 pipeline |
| `core.RunContext` | 运行期上下文：逐 stage 追踪 `debug/stages.jsonl`、指标、产物登记与事件流（`ctx.append` / `ctx.metric`） |

**新增一篇论文 = 一个 `MethodConfig` 子类 + 一个 `BasePipeline` 子类（+ 所需 stages），挂上 `@register_method` 即可**——框架其余部分零改动。

```
toolsynth/
├── core/           # config（MethodConfig/LLMSettings）、registry（AutoPipeline）、
│                   #   RunContext、io、BasePipeline/BaseStage（抽象过程模板）
├── llm/            # 唯一的 OpenAI 兼容 client（重试退避 + n-sampling 回退 + JSON 自纠错）、
│                   #   FakeLLMClient（golden 测试）、本地 NLL 打分（Eq.1 规范实现）
├── schemas/        # 规范 pydantic 契约（ToolSpec/State/Obs/Rubric/Trajectory/...）
│                   #   + ApiDef 格式适配器（ToolACE 双向 / ACEBench / AgentInstruct）
├── generation/     # 统一 tool-call 循环（run_tool_segment / run_agentic_conversation）、
│                   #   用户模拟 finish-token 协议、上下文树、多样性算子
├── verification/   # DLV 规则层 R1–R4（中性输入：ToolSpec + OpenAI 形消息）、
│                   #   级联短路 CompositeVerifier、n-judge 投票、ROUGE-L 过滤
├── evaluation/     # ACEBench 4 格式解析脊柱、EA/PA（LCS + 单调匹配双策略）、
│                   #   graders、√-加权 overall
├── environment/    # WorldModelSimulator（k2 六步复合）、ACEBench 沙盒（4 场景）、
│                   #   RealSandbox（K8s）、静态响应环境
└── methods/        # 每篇论文一个包：config.py + pipeline.py + 算法模块 + docs/
    ├── self_instruct/    # arXiv 2212.10560
    ├── agent_instruct/   # arXiv 2407.03502
    ├── acebench/         # arXiv 2501.12851
    ├── toolace/          # ToolACE（K2 的"祖父"）
    └── k2_agentic/       # Kimi K2 §3.1.1（融合流水线，复用以上全部组件）
```

每篇论文的原文、阅读笔记、实现计划、静态审核报告与历史运行产物都在 `methods/<m>/docs/`（含 `.verify/`、`paper.md/pdf`、`refs/` 参考文献包）。

## 2. 快速开始

```bash
# 环境：共享 .venv（Python 3.12）
.venv/bin/python -m pip install -e .        # toolsynth 可编辑安装

# 配置：根级 config.local.py（gitignored；密钥从不硬编码，读 DEEPSEEK_API_KEY 环境变量）
export DEEPSEEK_API_KEY=sk-...              # 或 OPENAI_API_KEY

# 统一 CLI
python -m toolsynth list                    # 已注册方法
python -m toolsynth config <method> --json  # 查看解析后的配置（检查优先级）
python -m toolsynth run <method> [flags]    # 端到端运行；各方法 flag 见 --help
python -m toolsynth run <method> --log-level DEBUG   # 单一 verbosity 旋钮
```

### 代码调用（Python）

```python
from toolsynth import AutoPipeline, list_methods
from toolsynth.cli import configure_logging

print(list_methods())      # ['acebench', 'agent-instruct', 'k2-agentic', ...]
configure_logging("INFO")  # 程序化调用需自行配置控制台日志（CLI 路径已内置）

# 以全默认配置的 self-instruct 为例；overrides 显式覆盖单个字段
pipe = AutoPipeline.create("self-instruct", overrides={"target": 181})
result = pipe.run()        # → RunResult
result.run_dir             # runs/<method>/<id>/（含 debug/stages.jsonl 追踪）
result.artifacts           # 落盘产物路径列表（如 machine_tasks.jsonl）
result.payload             # 方法定义的结构化结果（如生成的语料对象）
```

`overrides` 是最高优先级的显式参数（与 CLI flag 等价）；不传时按 环境变量 > 根级 `config.local.py` > 方法默认 解析（注意：k2-agentic 有多个论文沉默超参为必填项、无默认值，程序化调用需在 overrides 或 config.local.py 中给全）。也可直接传完整配置：`AutoPipeline.create(name, config=<MethodConfig 实例>)`。离线测试用脚本化的 `toolsynth.llm.fake.FakeLLMClient`（golden 测试即由它驱动，见 §5）。

生成端点默认 DeepSeek `deepseek-v4-flash`（推理模型，`reasoning_content` 由统一 client 处理）；本地 NLL 打分（ToolACE Eq.1 / k2 H_M）用 `ToolACE/models/Qwen3.5-0.8B` 前向，不走 API。

### 日志（两层，单一旋钮）

- **人读控制台日志**：统一走 stdlib `logging`。`run` 子命令自带 `--log-level {DEBUG,INFO,WARNING,ERROR}`（默认取 `TOOLSYNTH_LOG_LEVEL` 环境变量，否则 INFO），由 CLI 做一次 `basicConfig`——ToolACE 的流水线进度、ACEBench 的 `[construct]/[agent]/...` 阶段行（失败样本 WARNING + DEBUG 级 traceback）、AgentInstruct 的逐 seed 进度（默认 DEBUG，`AGENTINSTRUCT_VERBOSE`/`--verbose` 提升为 INFO，即历史 opt-in 语义）全部经此一个旋钮控制。程序化调用请自行 `logging.basicConfig` 或用 `toolsynth.cli.configure_logging("INFO")`。
- **机器可读运行日志**：始终开启、不经 verbosity 控制——每次 run 在 `runs/<method>/<id>/debug/stages.jsonl` 记录逐 stage 计时与 `Alg-X` 溯源标签，另有 `ctx.append` 事件流（如 `rollouts.jsonl`）与 `ctx.metric` 指标。

## 3. 方法入口

| 方法 | 命令 |
|---|---|
| self-instruct | `python -m toolsynth run self-instruct --target 176 --seed 0 --out runs/self-instruct/machine_tasks.jsonl`（`target` 为含 175 条种子在内的任务池总量，默认 176 即历史小规模 run） |
| agent-instruct | `python -m toolsynth run agent-instruct --skill "Tool Use" --kind code --strategy hypothesize ...`（`--list-skills` 列出 17 技能） |
| acebench | `python -m toolsynth run acebench --mode {construct\|special\|agent\|grade\|overall} ...` |
| toolace | `python -m toolsynth run toolace --raw-docs <json> --target-api-count N --n-dialogs K --out ...`，或 `--api-pool <json>` 注入预制 API 池直接跳过 TSS（支持 `TOOLACE_*` 环境覆盖） |
| k2-agentic | `python -m toolsynth run k2-agentic --seed <seed.json> --targets N --agents 1 --max-turns T ...`（smoke 开关：`--smoke-targets-real` / `--embed-backend`） |

程序化调用：`AutoPipeline.create("k2-agentic", overrides={"targets": 5, ...})`。

## 4. 各方法要点（详见 `methods/<m>/docs/README.md`）

| 方法 | 形态 | 复用的共享组件 |
|---|---|---|
| self-instruct | 非线性 bootstrap 循环，4 个 Alg 模块 + Completions→Chat 适配 shim | llm、ROUGE-L 过滤 |
| agent-instruct | SkillRegistry（17 名单，3 个已接线）+ 三 flow | llm；tool_use 循环为方法内独立实现（语义与共享循环不同，已注记） |
| acebench | 单 pipeline 五模式分发 | evaluation 全套、environment/sandbox、async llm、n-judge；api_synthesis 为方法内独立实现（语义与共享 context_tree 不同） |
| toolace | TSS→SDG（G4 循环）→DLV 级联 | context_tree、diversity、chat_n 投票、local_nll、DLV 规则层（经中性桥接） |
| k2-agentic | 4 stage 融合 + 混合环境路由 | schemas（规范契约即 k2 版）、world_model、tool_loop 两层循环、规则桥、EA/PA |

## 5. 测试体系（golden fixture 守卫）

- **golden fixture 守卫**：`tests/golden/` 以脚本化的 FakeLLMClient 驱动每个方法，对拍已提交的 fixture JSON（`tests/golden/*.json`）；跨进程不确定性字段（如 hash id）显式掩码，k2-agentic 的 rollouts 为零掩码精确相等。
- **全套测试**：`python -m pytest tests/ -q` = core 原语单测 + 各方法单测 + golden。

**已知的语义分歧（显式参数化，绝不静默合并）**：
- Process Accuracy：LCS（ACEBench 语义）vs 单调顺序子集（k2 拒绝采样语义）→ `MatchingStrategy`；
- 多样性算子选择：均匀非空子集（ToolACE）vs 逐项 50%（k2）→ `strategy` 参数；
- Eq.1 无定义（响应零 token）：返回 None 跳过样本（ToolACE 规范）vs 0.0（k2）；k2 路径取 None（文档记录）。

## 6. K2 §3.1.1 机制溯源（详见 `methods/k2_agentic/docs/README.md`）

K2 §3.1.1 每个机制溯源：Stage1 工具生成 ← ToolACE TSS + SelfInstruct 去重；Stage2 智能体与任务 ← AgentInstruct 人格 + ToolACE H_M；Stage3 轨迹生成 ← ACEBench 状态模型/user-sim + ToolACE 执行；Stage4 质量过滤 ← ToolACE DLV + SelfInstruct + ACEBench EA/PA。ToolLLM / StableToolBench / ZeroSearch 为纯参考文献（`methods/k2_agentic/docs/refs/`）。

## 7. 诚实声明（沿袭原 README）

- 全部方法为 **method-only** 复现：不含训练、benchmark 数字；"跑通"指机制与接线正确，不保证论文规模或质量指标。
- 除 ACEBench（仅 fake-client 单测）外的 4 个方法均可在真实 DeepSeek 端点端到端运行；其中 self-instruct / toolace / k2-agentic 已于 2026-08 在本框架下用 `deepseek-v4-flash` 做过小预算真实运行校验（真实产物输出）。
- 所有 agent 提示词在 ToolACE/k2/ACEBench 中多为从 prose 重建（`[INFERRED]` 标签），措辞非逐字复原；论文沉默超参一律 `[UNRESOLVED]` 必填、无捏造默认。
- 根 `requirements.txt` 是共享 venv 的冻结快照；包依赖以 `pyproject.toml` 为准（可选组：nll/rouge/embed/finetune/sandbox/test）。
