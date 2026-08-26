# Kimi K3 §4.2.2 —— 知识图谱引导的任务合成

> **集成说明**：本方法已并入 toolsynth 框架（注册名 `k3-kg`，包 `toolsynth/methods/k3_kg/`）。
> 新入口：`python -m toolsynth run k3-kg --n-tasks N --sequential --store ./kg_store --out runs/k3-kg/tasks.jsonl`，
> 或 `AutoPipeline.create("k3-kg", overrides={...})`。配置经框架统一解析（根级 `config.local.py`
> 的 UPPERCASE 键 → `TOOLSYNTH__<FIELD>` 环境变量 → CLI flag）；chat 端点走 `LLMSettings` 块
> （`DEFAULT_API_KEY`/`DEFAULT_BASE_URL`/`DEFAULT_MODEL`），embedding 与检索后端仍用
> `EMBED_MODEL`/`EMBED_BASE_URL`/`SEARCH_BACKEND` 键。下文中的 `python -m src.main ...` 与
> kimi-k3 本地 `config.local.py` 用法是**历史（独立仓库）形态**，算法描述与溯源仍然有效。

本项目用 Python 复现 Kimi K3 §4.2.2 提出的**信息驱动、以知识图谱为核心的任务合成流水线**：

> 维护一个自演化的**分层概念 DAG（有向无环图）** → 按目标分布采样节点（可选地联合采样相关节点）→ 用「节点关键词 + 祖先上下文」检索**真实网页素材** → 由智能体合成**多种任务类型**（知识 / 编程 / 视觉），每个实例只选一种类型 → 通过质量 / 可验证性闸门过滤。

本目录实现的是**方法本身**（算法、数据结构与编排逻辑），并**不**复现论文的实验、指标或基线对比。

## 这份复现是什么

真值来源是 [`4.2.2_KG_task_synthesis_reconstruction.md`](./4.2.2_KG_task_synthesis_reconstruction.md) —— 对 §4.2.2 的、伪代码粒度的独立重构。每个步骤都带有一个溯源标签，决定了应如何阅读对应代码：

| 标签 | 含义 | 在代码中的状态 |
|---|---|---|
| **【原文】** | Kimi K3 §4.2.2 / 图 9 明确陈述 | 硬性要求 —— 缺失或矛盾即为阻断项 |
| **【借鉴】** | 借鉴自 WebSailor（`SailorFog-QA`）/ WebShaper | 在范围内，已实现 |
| **【推断】** | 推断出的工程胶水（原文未提及） | 建议性 / 可替换 |

[`plan.md`](./plan.md) 是经过校验的实现计划（§1 依赖库 → §2 `Alg-1`…`Alg-14` → §5 文件），[`.verify/`](./.verify) 保存了 plan-verify 与 integration-review 日志（两者均为 `VERDICT: PASS`）。

## 环境要求

- Python ≥ 3.9（推荐 3.10+）
- `openai>=1.50,<2.0` · `httpx>=0.27,<1.0` · `pydantic>=2.0,<3.0` · `numpy>=1.26,<3.0`

```bash
pip install "openai>=1.50,<2.0" "httpx>=0.27,<1.0" "pydantic>=2.0,<3.0" "numpy>=1.26,<3.0"
```

> **仓库未提交任何依赖清单文件。** 装上以上四个固定版本即可，无需其他依赖。

## 配置

所有密钥 / URL 都从一个**被 gitignore 的 `config.local.py`** 读取（依次在论文文件夹、`src/`、当前工作目录中查找），并带有对应的 `UPPERCASE` 环境变量兜底，最后才是内置默认值。缺失的必填项会由需要它的算子抛出**有明确描述的错误** —— 流水线**响亮地降级**，绝不静默失败。

```python
# kimi-k3/config.local.py （被 gitignore —— 请自行创建）

# --- 必需的底座：一个 OpenAI 兼容的端点 ---
API_KEY    = "sk-..."                     # 或在环境中设置 OPENAI_API_KEY
BASE_URL   = "https://api.openai.com/v1"  # 任意 OpenAI 兼容的 base URL
LLM_MODEL  = "gpt-4o-mini"                # 对话 / 结构化输出模型
EMBED_MODEL = "text-embedding-3-small"    # 用于去重与相关召回的嵌入模型

# --- 可选：把 embedding 放到另一个端点（chat 提供方没有 embedding 时必填） ---
# EMBED_BASE_URL = "http://localhost:11434/v1"  # 非空时 embedder 单独建 client
# EMBED_API_KEY  = "ollama"                       # 本地服务器忽略它，占位即可

# --- 真实检索必需：一个 JSON 网页搜索后端 ---
SEARCH_BACKEND = {
    "endpoint":     "https://api.example.com/search",  # 必填
    "api_key":      "...",            # 作为 Authorization: Bearer <key> 发送
    "method":       "GET",            # "GET"（默认）或 "POST"
    "query_param":  "query",          # 查询串字段（GET）/ body 键（POST）
    "topk_param":   "num",            # 可选的 top-K 字段
    "extra_params": {},               # 额外的静态 query/body 字段
    "headers":      {},               # 额外的请求头
    "results_path": "results",        # 指向 JSON 结果列表的点分路径
    "url_field":    "url",
    "title_field":  "title",
    "snippet_field":"snippet",
}

# --- 可选旋钮（括号内为默认值） ---
# JINA_READER_BASE = "https://r.jina.ai/"   # WebFetcher 目标
# FETCH_TIMEOUT    = 30.0                    # 秒；httpx 客户端 + OpenAI 客户端
# SEED             = 0                       # Phase-B / Phase-E 采样的 RNG 种子
# SEED_CONCEPTS    = ("CS/AI","Coding","Math","Physics","Chemistry","Biomedicine","Humanities")
# P_JOINT          = 0.4                     # 联合（相关节点）采样的概率
# GRAPH_STORE_DIR  = "./kg_store"            # checkpoint 目录；跨运行续跑
# MAX_RESAMPLE     = None                    # Phase-B 过滤未命中时的重抽次数（None = 不重试）
# MIN_NODES_BEFORE_SAMPLING = None           # 以节点数计的预热阈值
# MAX_CONSECUTIVE_DROPS     = None           # Phase-F 连续丢弃上限（None = 无上限）
# BUDGET           = {"max_nodes": 200}      # Phase-A 扩展预算（可任取子集）
# TARGET_DIST      = {"domains": {"CS/AI": 2, "Math": 1}, "granularity_by_depth": {0: 1, 1: 2}}
# CODE_EXEC_VERIFIER = my_verifier_callable   # 视觉任务通过闸门所必需的验证器
```

**要产出真实任务，你需要：** 一个 LLM 端点（`LLM_MODEL` + key）**且**一个嵌入模型（`EMBED_MODEL`）**且**一个 `SEARCH_BACKEND`。`WebFetcher` 默认对接公开的 Jina Reader，开箱即用。只有当你希望 `VisualReasoningTask`（视觉推理任务）实例通过 Phase-F 闸门时，才需要提供 `CODE_EXEC_VERIFIER`。

**chat 与 embedding 可分属不同端点。** 默认 `build_ops` 用**同一个 client** 同时跑 chat 和 embedding。但当 chat 提供方没有 embedding API 时（例如 DeepSeek 官方），只要设置 `EMBED_BASE_URL`（可选带 `EMBED_API_KEY`），`build_ops` 就会为 embedder **单独建一个 client**，指向那个端点；`EMBED_BASE_URL` 为空则保持原来的单端点行为。

### 本仓库当前配置：DeepSeek 官方 + 本地 Ollama + SerpApi

仓库内已附带一份可直接使用的 [`config.local.py`](./config.local.py)（已在 `.gitignore` 中，填入 `<...>` 三处密钥即可）：

- **chat / 结构化输出** → DeepSeek 官方（`BASE_URL = https://api.deepseek.com`，`LLM_MODEL = deepseek-v4-flash`）。
- **embedding** → 本地 Ollama（`EMBED_BASE_URL = http://localhost:11434/v1`，`EMBED_MODEL = nomic-embed-text`，`EMBED_API_KEY = "ollama"`）。用前先 `ollama pull nomic-embed-text` 并保证 `ollama serve` 在跑。
- **网页搜索** → SerpApi（Google 引擎）。注意两处映射：SerpApi 的 key 走 **query 参数**（放进 `extra_params`，不是 `Authorization` 头），结果列表是 `organic_results`、链接字段是 `link`：

```python
SEARCH_BACKEND = {
    "endpoint":      "https://serpapi.com/search",
    "method":        "GET",
    "query_param":   "q",
    "extra_params":  {"engine": "google", "api_key": "<你的 SerpApi key>"},
    "results_path":  "organic_results",
    "url_field":     "link",
    "title_field":   "title",
    "snippet_field": "snippet",
}
```

## 运行

```bash
cd kimi-k3

# 最简：合成 10 个任务（使用 config.local.py），写出 JSONL
python -m src.main -n 10 --out tasks.jsonl

# 覆盖种子概念集 + RNG 种子（给定确定性 LLM 时可复现采样）
python -m src.main --seed-concepts "CS/AI,Math,Physics" --seed 42 --out tasks.jsonl

# 指定某个配置文件（覆盖磁盘上任何 config.local.py）
python -m src.main --config /path/to/my_config.py --out tasks.jsonl

# 单进程：先把 Phase A 跑到预算上限，再跑 B–F 循环（无后台线程）
python -m src.main --sequential --out tasks.jsonl

# 续跑 / 复用已持久化的概念图
python -m src.main --store ./kg_store --out tasks.jsonl
# 强制冷启动（忽略任何已有的 checkpoint）
python -m src.main --store "" --out tasks.jsonl
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `-n` / `--n-tasks` | `10` | 目标已接受任务数（循环终止条件）。 |
| `--config` | — | `config.local.py` 的路径；覆盖自动发现。 |
| `--store` | — | Checkpoint 目录（覆盖 `GRAPH_STORE_DIR`）；空串 = 冷启动。 |
| `--seed-concepts` | — | 逗号分隔的粗粒度种子概念（覆盖配置）。 |
| `--seed` | — | RNG 种子（覆盖 `SEED`）。 |
| `--sequential` | 关 | 先把 Phase A 跑到预算上限，再跑 B–F（无后台线程）。默认并发。 |
| `--out` | — | JSONL 输出路径。省略则只打印计数摘要。 |

退出码：`0` 成功，`2` 合成停滞（触发丢弃上限），`1` 其他任何错误（缺 key / 网络 / 无搜索后端）—— 均向上传播，不被隐藏。

### 输出

每行一个 JSON 对象，是一份 pydantic `model_dump()` 加上一个 `task_kind` 判别字段：

```json
{"task_kind": "QATask", "question": "...", "answer": "...", "evidence": [{"url": "...", "summary": "...", ...}]}
{"task_kind": "CodingTask", "spec": {"title": "...", "problem_statement": "...", ...}, "tests": [{"name": "...", "test_code": "...", "expected_output": "..."}], "sandbox": true}
{"task_kind": "VisualReasoningTask", "images": [{"url": "..."}], "question": "...", "verifier": "<callable name>"}
```

## 工作原理

**可插拔算子 + 默认客户端。** 每个 LLM / 网页工具都是一个 `Protocol` / `ABC`（`LLMClient`、`Embedder`、`WebSearcher`、`WebFetcher`、`MaterialSummarizer`），被打包进一个 `Ops` dataclass，并附带 OpenAI 兼容 / Jina-Reader / 可配置的默认实现。确定性的编排逻辑（图、去重、采样、查询构造、合成器、闸门）是真实代码。构造你自己的 `Ops` 即可替换任意算子。

### 整体架构

```
                         ┌──────────────────────────────────────┐
   种子概念              │   Phase A：智能体分层概念图构建（Alg-4）   │
  seed_concepts ───────▶ │   持久化、只增的 DAG（coarse → fine）      │
                         │   后台线程运行，逐节点 checkpoint          │
                         └───────────────┬──────────────────────┘
                                         │  snapshot()（一致快照，Alg-3）
                                         ▼
        ┌────────────────────────────────────────────────────────────┐
        │                    Phase B–F 循环（每轮一个候选任务）           │
        │                                                             │
        │  B 采样节点 ──▶ C 构造查询 ──▶ D 检索素材 ──▶ E 选类型+合成 ──▶ F 闸门  │
        │  Alg-6        Alg-7        Alg-8         Alg-9..12      Alg-13 │
        │                                                        │      │
        │        通过 → 收集；丢弃 → 计数（连续丢弃超阈 → 停滞报错）  ◀────┘      │
        └────────────────────────────────────────────────────────────┘
                                         │  达到 N_tasks 个已接受任务
                                         ▼
                                   tasks.jsonl
```

Phase A 与 B–F 循环通过**图快照解耦**：Phase A 默认在后台线程里持续扩展 / 演化图，B–F 循环每轮读取一份一致的快照。`--sequential` 则先把图跑到预算上限，再跑循环。

### 数据流水线（`Alg-14`）

- **Phase A** —— 智能体式、分层的概念图构建（`Alg-4` / `Alg-5`）。每个节点一个智能体：多次网页搜索 → 摘要 + 关键词 → 刷新嵌入 → 原子性检查 → 提出更细的子概念 → **复用优先去重**（EQUIVALENT > PARENT > CHILD > RELATED）→ 挂接（复用 / 挂到下面 / 挂到上面 / 新建）→ 入队。该图是一个**持久化、只增的 DAG**（`edges` 恒为 coarse → fine，并做环检测），每次扩展后都 checkpoint，因而能**跨运行续跑**并**自演化**。默认 Phase A 在**后台线程**运行，B–F 循环读取一致快照；`--sequential` 则先把它跑到预算上限。
- **Phase B** —— 按 `target_dist` 的 `domains` / `granularity_by_depth` 边缘分布采样一个节点（或以概率 `p_joint` 联合采样 ≤3 个相关节点）（`Alg-6`）。
- **Phase C** —— 由节点关键词联合祖先路径构造网页查询（`Alg-7`）。
- **Phase D** —— 搜索 → URL 去重 → Jina 抓取 → 目标导向摘要 → 类型分类 → 扫描图片 URL（`Alg-8`）。抓取 / 摘要 / 分类失败只跳过该条命中，绝不拖垮整批。
- **Phase E** —— 每个实例选定一种任务类型（`Alg-9`）并合成：带混淆的知识 QA（`Alg-10`）、带可执行测试的编程任务（`Alg-11`），或视觉任务（`Alg-12`）。
- **Phase F** —— 四谓词的质量 / 可验证性闸门（`Alg-13`）：`verifier_valid`（确定性，最先运行）→ `is_grounded` → `is_solvable` → `is_trivial_or_leaked`。

### 概念图（Phase A 的核心数据结构）

`ConceptNode` 携带节点名、gloss、关键词、嵌入向量与状态；状态在四值间流转：`UNEXPLORED → EXPLORING → EXPANDED / ATOMIC`。`ConceptGraph` 是持久化、只增的 DAG，由 `RLock` 守护所有变更与快照：`snapshot()` 返回浅拷贝的一致读视图（`GraphView`，Alg-3），`save()` / `load()` 落盘 `nodes.jsonl` / `edges.jsonl` / `related.jsonl` / `frontier.json` 以支持续跑，`push_frontier()` / `pop_frontier()` 驱动待扩展节点的 FIFO 前沿队列。

### 智能体算子（`Alg-2`，共 12 个）

Phase A 与 Phase E 全部走同一套结构化输出算子，集中在 `operators/agent_ops.py`：`agent_web_search`、`agent_summarize`、`agent_extract_keywords`、`agent_is_atomic`、`agent_propose_finer_concepts`、`agent_judge_relation`（Phase A 去重）、`agent_compose_cross_query`（Phase C 联合查询）、`agent_extract_facts`、`agent_write_qa`（Alg-10）、`agent_write_coding_problem`、`agent_generate_verifiable_tests`（Alg-11）、`agent_write_visual_q`（Alg-12）。

## 目录结构

```
kimi-k3/
├── 4.2.2_KG_task_synthesis_reconstruction.md   # 真值重构（带溯源标签）
├── plan.md                                       # 经校验的计划：§1 依赖 · §2 Alg-1..14 · §5 文件
├── README.md
├── src/
│   ├── config.py                # load_config() + Config / Budget / TargetDist
│   ├── tasks.py                 # Task 联合体 + 辅助模型（Candidate/Fact/CodingSpec/Test/Image/FactGraph）
│   ├── main.py                  # CLI 入口 + build_ops()
│   ├── operators/
│   │   ├── interfaces.py        # Protocol + DTO（SearchHit/FetchedDoc/Material）+ Ops 打包
│   │   ├── llm_client.py        # OpenAI 兼容 LLMClient（chat + .parse）+ Embedder
│   │   ├── web_searcher.py      # 可配置 JSON 搜索后端（Alg-1）
│   │   ├── web_fetcher.py       # Jina-Reader WebFetcher（Alg-1）
│   │   ├── summarizer.py        # LLM MaterialSummarizer（summarize_to_goal / classify）
│   │   ├── vector_recall.py     # 余弦 Top-k nn_by_embedding（返回下标）
│   │   └── agent_ops.py         # 12 个 agent_* 提示词算子（Alg-2）
│   ├── graph/
│   │   └── concept_graph.py     # ConceptNode + 持久化 DAG + GraphView 快照 + save/load
│   └── pipeline/
│       ├── phase_a_build.py     # Alg-4  智能体建图（预算 / stop_event / checkpoint）
│       ├── phase_a_dedup.py     # Alg-5  复用优先去重（AttachUnder/AttachOver/Verdicts）
│       ├── phase_b_sample.py    # Alg-6  目标分布 + 联合采样
│       ├── phase_c_query.py     # Alg-7  查询构造
│       ├── phase_d_retrieve.py  # Alg-8  网页素材检索
│       ├── phase_e_dispatch.py  # Alg-9  按实例选任务类型
│       ├── phase_e_knowledge.py # Alg-10 知识 QA 合成器（+ 混淆）
│       ├── phase_e_coding.py    # Alg-11 编程任务合成器
│       ├── phase_e_vision.py    # Alg-12 视觉任务合成器
│       ├── phase_f_gate.py      # Alg-13 质量 / 可验证性闸门
│       └── pipeline.py          # Alg-14 顶层编排（kg_guided_task_synthesis）
└── .verify/                     # plan-verify + integration-review 日志（VERDICT: PASS）
```

## 编程调用

```python
from src.config import load_config
from src.main import build_ops
from src.pipeline.pipeline import kg_guided_task_synthesis

config = load_config()
ops = build_ops(config)                      # 装配默认算子栈
tasks = kg_guided_task_synthesis(
    config.seed_concepts,
    config.target_dist,
    N_tasks=10,
    ops=ops,
    budget=config.budget,
    store=config.graph_store_dir,
    p_joint=config.p_joint,
    concurrent=True,                         # 后台 Phase A + B–F 循环
)
```

每个算法（`Alg-1`…`Alg-14`）都对应 `plan.md §2` 中命名的一个具体函数；确切的重构行号引用与溯源标签见各模块的 docstring。

## 说明与限制

- **受网络约束。** Phase A 与 D 每个任务会发起大量 LLM + 网页调用。默认并发模式让 Phase A 在后台线程运行；当限流使并发不可行、或需要确定性测试时，传 `--sequential`。
- **并发模式线程安全。** 靠锁守护的变更 + 浅拷贝快照（`ConceptGraph.snapshot()`）保证；图只增，读者永不会观测到删除。退出时协作式的 `stop_event` 会在下一个算子边界让 Phase A 平滑收尾。
- **可续跑。** `--store DIR` 持久化 `nodes.jsonl` / `edges.jsonl` / `related.jsonl` / `frontier.json`；下次运行会恢复图与待扩展前沿。
- **确定性。** 在 `--sequential` 且 LLM 确定性的前提下，同一 `--seed` 会给出相同的 Phase-B / Phase-E 采样。并发模式本质上依赖时序，不保证复现。
- **视觉任务**需要接好 `CODE_EXEC_VERIFIER` 才能通过 Phase-F 闸门；没有它时，视觉实例会被确定性地拒绝（绝不产出不可验证的任务）。
