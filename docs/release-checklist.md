# Release checklist

Distribution-facing decisions are recorded here so they survive outside chat history.

## Naming

- Repo name: **`toolsynth`** — DONE 2026-08-26 (GitHub renamed, local directory renamed,
  local remote updated to `https://github.com/aaronlyt/toolsynth.git`).
  The name matches the Python package name, `TOOLSYNTH_*` env vars, and PyPI name
  (`toolsynth` on PyPI unclaimed as of 2026-08).
- Paper names (ToolACE, ACEBench, Kimi K2/K3, ...) belong in the **description and topics**, not the repo name — the framework reproduces six methods, and no name can carry them all.

## License — DONE

- MIT (chosen 2026-08-26); see `LICENSE` and the `license` field in `pyproject.toml`.

## GitHub (done 2026-08-26, topics partial)

1. Description — DONE, saved as the text below.

   > Unified framework for synthesizing tool-use / function-calling training data — faithful reproductions of ToolACE, ACEBench, AgentInstruct, Self-Instruct, Kimi K2 agentic & K3 KG-guided pipelines

2. Topics — PARTIAL: 6 of 13 saved (`acebench`, `data-synthesis`, `function-calling`,
   `kimi-k2`, `synthetic-data-generation`, `toolace`). Still missing (paste as one
   comma-separated line; if GitHub rejects one, add them one by one to find the
   reserved-word culprit — the error never names it):

   ```
   tool-use,llm-agents,agentic,agent-instruct,self-instruct,sft,post-training
   ```

   The saved 6 already cover the highest-volume search terms
   (function-calling / data-synthesis / synthetic-data-generation) and three paper
   names; `tool-use` and `self-instruct` / `agent-instruct` are the most valuable
   of the missing ones.

## Distribution model — local install only (decided 2026-08-26)

- **No PyPI publish.** The package is consumed from a local checkout:
  - development: `pip install -e .`
  - consumers: `pip install /path/to/toolsynth` (or `python -m build` once and
    `pip install dist/toolsynth-*.whl` — same mechanics, verified to build).
- `pyproject.toml` keeps its search-facing `description` / `keywords` /
  `classifiers` anyway — they cost nothing locally and leave the door open if
  publishing is ever reconsidered.
- Positioning: **learning & research only**. Both READMEs carry the disclaimer
  (header one-liner + bottom "Disclaimer / 免责声明" section); keep the two
  languages in sync when editing.

## README

- The tagline (both `README.md` and `README.zh-CN.md`) reads "tool-use / function-calling
  data-synthesis" (EN) and "工具使用 / 函数调用数据合成" (ZH) — keep the function-calling
  synonym in sync when editing either file.
