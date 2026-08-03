# SELF-INSTRUCT — method implementation

A faithful implementation of the **method** of:

> **SELF-INSTRUCT: Aligning Language Models with Self-Generated Instructions**
> Yizhong Wang, Yeganeh Kordi, Swaroop Mishra, Alisa Liu, Noah A. Smith, Daniel Khashabi, Hannaneh Hajishirzi.
> *ACL 2023 · arXiv:[2212.10560](https://arxiv.org/abs/2212.10560)*

This package implements the paper's **§2 method**: the four-step
self-instruction data-generation pipeline (instruction generation →
classification identification → input-first / output-first instance generation →
filtering) and the supervised instruction-tuning procedure. It is a *method*
implementation — **evaluation, baselines, metrics and result tables are out of
scope** and intentionally absent.

The base language model is **pluggable**. The paper used OpenAI's closed
`davinci`; this package ships an OpenAI-compatible adapter backed by
**DeepSeek `deepseek-v4-flash`** (Chat Completions). Any client exposing
`completions.create(prompt=...) -> choices[0].text` can be injected instead.

---

## ⚙️ Base-model deviation (`davinci` → DeepSeek Flash)

| | Paper | This implementation |
|---|---|---|
| Data-generation LM (Alg 2-5) | OpenAI `davinci`, legacy Completions API | **DeepSeek `deepseek-v4-flash`**, Chat Completions API |
| Finetuning (Alg 8) | OpenAI hosted finetune of `davinci` | Local configurable HF causal LM via `trl` (`SFTTrainer`) |

This is a **backend swap, not a method change**: the same few-shot prompts
(Tables 5-8), the same decoding hyperparameters (Table 4), and the same pipeline
are used. DeepSeek exposes only Chat Completions (no legacy `/v1/completions`),
so [`DeepSeekLMClient`](src/self_instruct/lm_client.py) **adapts** the
Completions-style call the audited modules already make into a Chat Completions
call — the few-shot prompt is wrapped verbatim as a single `user` message. No
audited method module is modified.

---

## 📦 Installation

```bash
pip install -r requirements.txt
```

Or, with [`uv`](https://docs.astral.sh/uv/) (used to validate the data-generation
pipeline):

```bash
uv venv .venv
uv pip install openai rouge-score      # pipeline-only (Alg 1-6)
# uv pip install -r requirements.txt   # + finetune deps (Alg 8)
```

Key dependencies: `openai` (DeepSeek client), `rouge-score` (Alg-6 dedup),
`trl` / `transformers` / `datasets` / `torch` (Alg-8 finetuning).

Then put your DeepSeek connection details in a local `config.local.py` (see
[Configuration](#-configuration)) — or export them as env vars:

```bash
export DEEPSEEK_API_KEY="sk-..."
```

---

## 🔧 Configuration

Connection defaults are read from a **local config file**, `config.local.py` (at
the paper-directory root), with constructor args and environment variables as
overrides. Precedence: constructor arg > env var > `config.local.py` > built-in.

`config.local.py`:
```python
DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_API_KEY  = "sk-..."        # your key
DEFAULT_MODEL    = "deepseek-v4-flash"
```

| Setting | `config.local.py` key | Env var (override) | Built-in default |
|---|---|---|---|
| API key | `DEFAULT_API_KEY` | `DEEPSEEK_API_KEY` | *(required)* |
| Base URL | `DEFAULT_BASE_URL` | `DEEPSEEK_BASE_URL` | `https://api.deepseek.com` |
| Model | `DEFAULT_MODEL` | `DEEPSEEK_MODEL` | `deepseek-v4-flash` |

For a higher-quality backend, set `DEFAULT_MODEL = "deepseek-v4-pro"`.

---

## 🚀 Quickstart

The package lives under `src/`; put it on the path (e.g. `PYTHONPATH=src` or an
editable install).

```python
from self_instruct import DeepSeekLMClient
from self_instruct.pipeline import SelfInstructPipeline
from self_instruct.finetune import finetune_self_instruct, predict

# --- 1. Data generation (Alg 1-6) on DeepSeek flash ----------------------
client = DeepSeekLMClient()                       # reads DEEPSEEK_API_KEY
pipeline = SelfInstructPipeline(
    lm_client=client,
    seed_path="data/seed_tasks.jsonl",            # the 175 human-written seeds
    target_num_instructions=52_000,               # §1 line 21 / §3.1 line 57
    rng_seed=0,
)
seed_tasks, machine_tasks = pipeline.run()        # (175 seeds, model-gen survivors)

# --- 2. Finetune (Alg 8) on a local HF causal LM -------------------------
checkpoint = finetune_self_instruct(
    seed_tasks, machine_tasks,                    # union corpus (seeds INCLUDED)
    base_model="huggyllama/llama-7b",             # any HF causal LM
    output_dir="out/self_instruct_model",
    num_train_epochs=2,                           # §2.3 line 51
)
# completion_only_loss=True  <=>  the paper's prompt_loss_weight=0 (§2.3 line 51)

# --- 3. Inference (greedy decode of M(I_t, X)) ---------------------------
print(predict(checkpoint, instruction="Write a haiku about the sea.", instance_input=""))
```

> **Seed file.** `seed_tasks.jsonl` is the paper's released 175-task seed set
> (25 classification + 150 non-classification, §A.1). Point `seed_path` at your
> copy (see the [SELF-INSTRUCT release](https://github.com/yizhongw/self-instruct)).
> Each line is one task record; `seed.load_seed_tasks` parses it with the stdlib
> `json` (no extra dependency).

---

## ▶️ Running the pipeline

`run.py` executes `SelfInstructPipeline.run()` end-to-end on DeepSeek and writes the
generated tasks to `data/machine_tasks.jsonl`:

```bash
PYTHONPATH=src ../../.venv/bin/python -u run.py                 # one batch (default)
PYTHONPATH=src ../../.venv/bin/python -u run.py --target 1000   # a bigger run
```

By default `--target` is `176` (= 175 seeds + 1): the pool is pre-filled with the 175
seed tasks, so the loop runs exactly **one generation batch** and stops — the cheapest
run that exercises every stage. Raise `--target` toward `52000` for a paper-scale run.

---

## 🗺️ Module map (paper §2 → code)

| File | Realizes | What it does |
|---|---|---|
| [`data.py`](src/self_instruct/data.py) | Alg-7 | `Task` / `Instance` data model `M(I_t, X_{t,i}) = Y_{t,i}` (§2.1) |
| [`seed.py`](src/self_instruct/seed.py) | Alg-1/3 | seed loader, 8-seed in-context sampler, Table 6 exemplars |
| [`instruction_generation.py`](src/self_instruct/instruction_generation.py) | Alg-2 | Table 5 template + Table 4 "Generating instructions" params |
| [`classification_identification.py`](src/self_instruct/classification_identification.py) | Alg-3 | Table 6 few-shot Yes/No gate + Table 4 "Identifying clf. tasks" params |
| [`instance_generation.py`](src/self_instruct/instance_generation.py) | Alg-4/5 | input-first (Table 7) / output-first (Table 8) + Table 4 "Generating instances" params |
| [`filtering.py`](src/self_instruct/filtering.py) | Alg-6 | ROUGE-L < 0.7 incremental dedup, keyword/length/instance heuristics |
| [`pipeline.py`](src/self_instruct/pipeline.py) | Alg-1 | iterative bootstrapping controller |
| [`finetune.py`](src/self_instruct/finetune.py) | Alg-8 | `trl` SFTTrainer (completion-only loss, 2 epochs), greedy inference |
| [`lm_client.py`](src/self_instruct/lm_client.py) | *(infra)* | `DeepSeekLMClient` — OpenAI-compatible Chat-Completions adapter |

The four implementation **phases** (Phase 1: data model + seeds; Phase 2:
Alg 2/3/4/5 generation; Phase 3: Alg-6 filtering; Phase 4: Alg-8 finetune) are
documented in [`plan.md`](plan.md).

---

## 📝 Notes & caveats

- **Completion → Chat.** The paper's prompts are completion-style few-shot blocks.
  `DeepSeekLMClient` prepends a short `system` message directing verbatim
  continuation, then wraps the prompt as a single `user` message — the standard
  chat-model adaptation of a completion prompt (a bare `user` message alone lets a
  chat model add preamble / reformat). Stop sequences (`stop=[...]`) are forwarded
  and honored by DeepSeek.
- **Table 4 hyperparameters forwarded; three DeepSeek accommodations absorbed in the
  adapter.** The adapter sends the Table-4 params to DeepSeek and absorbs three
  provider behaviors so the method modules run unchanged: (1) a **continuation
  `system` message** directs the chat model to continue the prompt verbatim (a bare
  `user` message lets it add preamble/reformat — e.g. *"Here is a series of tasks…"*
  instead of the next `Task N:` line); (2) **thinking is disabled** —
  `deepseek-v4-flash` is a thinking model but the Table-4 `max_tokens` budgets
  (3/300/1024) assume direct prompt continuation (the davinci-equivalent inference
  mode); (3) a **degenerate `top_p=0` is clamped** to a tiny epsilon — DeepSeek
  requires `top_p in (0,1.0]`, and `temperature=0` already makes those decodes
  greedy. All three preserve the method's intent. Override with
  `DeepSeekLMClient(system_message=None, disable_thinking=False)`.
- **Paper-literal pipeline order.** Instance generation (Alg 4/5) runs *before*
  filtering (Alg 6), matching §2.2 / Figure 2 (the reference repo reorders these
  to save API calls; this implementation keeps the paper's order).
- **No live runs included.** Per the project rules, only static verification was
  performed here (the modules compile and were integration-audited; see
  [`.verify/`](.verify)). Bring your own API key and GPU to execute end-to-end.

---

## ✅ Verification

- **Plan audit:** `.verify/plan-verify-iter-1.md` → **PASS**
- **Integration audit:** `.verify/integration-review-iter-1.md` → **PASS** —
  *"no blockers found; the implemented method is faithful to the paper."*

---

## 📄 License & attribution

This is an independent method reproduction for research purposes. The SELF-INSTRUCT
method, prompt templates (Tables 5-8), and seed task set are due to Wang et al.
(2022). Please cite the original paper above.
