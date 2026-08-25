# toolsynth · 工具使用数据合成方法统一框架

> 本仓库复现 **Kimi K2 §3.1.1 的 Agentic 数据合成流水线**及其全部"祖先"论文方法。
> 2026-08 重构：原先 5 个彼此独立、各自带一套垂直栈（schemas / LLM client / prompts / pipeline / IO）的子项目，重构为一个 **transformers 风格的统一框架 `toolsynth`**——统一的抽象类与抽象过程（core），每篇论文算法实现为 `methods/` 下的具体类。重构以 **golden 对拍**保证行为等价（详见 §5）。

---

## 1. 架构：transformers 类比

| transformers | toolsynth |
|---|---|
| `PretrainedConfig` | `toolsynth.core.MethodConfig`（每方法一个子类；优先级 CLI > 环境变量 > 根级 `config.local.py` > 方法默认） |
| `PreTrainedModel` / `ModelMixin` | `toolsynth.core.BasePipeline`（抽象过程模板 `run()`） |
| `AutoModel.from_pretrained("gpt2")` | `toolsynth.AutoPipeline.create("toolace", **overrides)` |
| `Trainer` + `TrainerState`/callbacks | `toolsynth.core.RunContext`（统一 stage 追踪 `debug/stages.jsonl`、指标、产物登记） |
| 共享骨干（modeling_utils 等） | `llm` / `schemas` / `generation` / `verification` / `evaluation` / `environment` |
| `models/<family>/modeling_*.py` | `methods/<paper>/pipeline.py` |

**新增一篇论文 = 一个 `MethodConfig` 子类 + 一个 `BasePipeline` 子类（+ 所需 stages），挂上 `@register_method` 即可**——框架其余部分零改动。

```
toolsynth/
├── core/           # config（MethodConfig/LLMSettings）、registry（AutoPipeline）、RunContext、io、
│                   #   BasePipeline/BaseStage（抽象过程；框架内核同一包，无循环导入）
├── llm/            # 唯一的 OpenAI 兼容 client（重试退避 + n-sampling 回退 + JSON 自纠错）、
│                   #   FakeLLMClient（golden 测试）、本地 NLL 打分（Eq.1 规范实现）
├── schemas/        # 规范 pydantic 契约（ToolSpec/State/Obs/Rubric/Trajectory/...）
│                   #   + 三个 legacy ApiDef 适配器（ToolACE 双向 / ACEBench / AgentInstruct）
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

生成端点默认 DeepSeek `deepseek-v4-flash`（推理模型，`reasoning_content` 由统一 client 处理）；本地 NLL 打分（ToolACE Eq.1 / k2 H_M）用 `ToolACE/models/Qwen3.5-0.8B` 前向，不走 API。

### 日志（两层，单一旋钮）

- **人读控制台日志**：统一走 stdlib `logging`。`run` 子命令自带 `--log-level {DEBUG,INFO,WARNING,ERROR}`（默认取 `TOOLSYNTH_LOG_LEVEL` 环境变量，否则 INFO），由 CLI 做一次 `basicConfig`——ToolACE 的流水线进度、ACEBench 的 `[construct]/[agent]/...` 阶段行（失败样本 WARNING + DEBUG 级 traceback）、AgentInstruct 的逐 seed 进度（默认 DEBUG，`AGENTINSTRUCT_VERBOSE`/`--verbose` 提升为 INFO，即历史 opt-in 语义）全部经此一个旋钮控制。程序化调用请自行 `logging.basicConfig` 或用 `toolsynth.cli.configure_logging("INFO")`。
- **机器可读运行日志**：始终开启、不经 verbosity 控制——每次 run 在 `runs/<method>/<id>/debug/stages.jsonl` 记录逐 stage 计时与 `Alg-X` 溯源标签，另有 `ctx.append` 事件流（如 `rollouts.jsonl`）与 `ctx.metric` 指标。

## 3. 方法入口与旧命令映射

| 方法 | 新命令 | 旧命令（已删，git 历史可查） |
|---|---|---|
| self-instruct | `python -m toolsynth run self-instruct --target 176 --seed 0 --out runs/self-instruct/machine_tasks.jsonl` | `cd 2212.10560_SelfInstruct && PYTHONPATH=src ../../.venv/bin/python -u run.py` |
| agent-instruct | `python -m toolsynth run agent-instruct --skill "Tool Use" --kind code --strategy hypothesize ...`（`--list-skills` 列出 17 技能） | `cd 2407.03502_AgentInstruct && python run.py --skill ...` |
| acebench | `python -m toolsynth run acebench --mode {construct\|special\|agent\|grade\|overall} ...` | `cd 2501.12851_ACEBench && python -m src.run --mode ...` |
| toolace | `python -m toolsynth run toolace --raw-docs <json> --target-api-count N --n-dialogs K --out ...`（`TOOLACE_*` 环境覆盖保留） | `cd ToolACE && PYTHONPATH=src python -m toolace ...` |
| k2-agentic | `python -m toolsynth run k2-agentic --seed <seed.json> --targets N --agents 1 --max-turns T ...`（smoke 开关：`--smoke-targets-real/--embed-backend`，取代旧 monkey-patch） | `cd k2-agentic && PYTHONPATH=src python -m k2_agentic.runner.run` |

程序化调用：`AutoPipeline.create("k2-agentic", {"targets": 5, ...})`。

## 4. 各方法要点（详见 `methods/<m>/docs/README.md`）

| 方法 | 形态 | 复用的 core 组件 | 退役的重复实现 |
|---|---|---|---|
| self-instruct | 非线性 bootstrap 循环（4 个 Alg 模块逐字移植 + Completions→Chat shim） | llm（shim 之下）、ROUGE 过滤 | lm_client、filtering、IO |
| agent-instruct | SkillRegistry（17 名单，3 个已接线）+ 三 flow | llm | Backend；tool_use 手写循环**保留原样**（语义与 core 循环不同，已注记） |
| acebench | 单 pipeline 五模式分发 | evaluation 全套、environment/sandbox、async llm、n-judge | llm.py、eval/、sandbox/；api_synthesis 保真保留（统一推迟） |
| toolace | TSS→SDG（G4 循环）→DLV 级联 | context_tree、diversity、chat_n 投票、local_nll、DLV 规则层（经中性桥接） | llm_client、tss 树、dlv 规则 |
| k2-agentic | 4 stage 融合 + 混合环境路由 | schemas（原样成为规范）、world_model、tool_loop 两层循环、规则桥、EA/PA | 10 Protocol、873 行 rule_layer、qwen_student |

## 5. 行为等价性（golden 对拍体系）

重构不改变任何方法的算法行为。`tests/golden/` 对每个方法维持两级保障：

1. **同进程新旧对拍**（legacy 目录删除前）：同一脚本化 fake client 驱动新旧实现，产物精确相等（k2-agentic 达到零掩码精确相等；self_instruct/agent_instruct/text-modification 逐字节相等）。legacy 删除后此测试自动 skip。
2. **fixture 守卫**（长期）：新实现对拍已提交的 fixture JSON（`tests/golden/*.json`），跨进程不确定性字段（如 hash id）显式掩码。

全套测试 `python -m pytest tests/ -q`：core 原语单测 + 各方法单测（ACEBench 的 76 个历史测试已迁移：56 保留 + 20 个与 core 测试精确重复的去重）+ golden。

**已知的语义分歧（显式参数化，绝不静默合并）**：
- Process Accuracy：LCS（ACEBench 规范）vs 单调顺序子集（k2 拒绝采样语义）→ `MatchingStrategy`；
- 多样性算子选择：均匀非空子集（ToolACE）vs 逐项 50%（k2）→ `strategy` 参数；
- Eq.1 无定义（响应零 token）：返回 None 跳过样本（ToolACE 规范）vs 0.0（旧 k2）；k2 移植按规范采用 None（文档记录）。

## 6. 祖先谱系（不变，详见 `methods/k2_agentic/docs/README.md`）

K2 §3.1.1 每个机制溯源：Stage1 工具生成 ← ToolACE TSS + SelfInstruct 去重；Stage2 智能体与任务 ← AgentInstruct 人格 + ToolACE H_M；Stage3 轨迹生成 ← ACEBench 状态模型/user-sim + ToolACE 执行；Stage4 质量过滤 ← ToolACE DLV + SelfInstruct + ACEBench EA/PA。ToolLLM / StableToolBench / ZeroSearch 为纯参考文献（`methods/k2_agentic/docs/refs/`）。

## 7. 诚实声明（沿袭原 README）

- 全部方法为 **method-only** 复现：不含训练、benchmark 数字；"跑通"指机制与接线正确，不保证论文规模或质量指标。
- ACEBench 除外的 4 个方法曾用真实 DeepSeek 样本端到端跑通（重构前）；ACEBench 一直只有 fake-client 单测。
- 所有 agent 提示词在 ToolACE/k2/ACEBench 中多为从 prose 重建（`[INFERRED]` 标签），措辞非逐字复原；论文沉默超参一律 `[UNRESOLVED]` 必填、无捏造默认。
- 根 `requirements.txt` 是共享 venv 的冻结快照；包依赖以 `pyproject.toml` 为准（可选组：nll/rouge/embed/finetune/sandbox/test）。

## 8. 旧架构文档

重构前的五目录架构与各子项目 README 保存在 git 历史（`95e39b5` 之前）及各 `methods/<m>/docs/README.md` 中。
