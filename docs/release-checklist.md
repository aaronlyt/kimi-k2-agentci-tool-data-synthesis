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

## GitHub (manual on the web UI — still pending)

1. Set the description (repo main page ⚙ / Edit description):

   > Unified framework for synthesizing tool-use / function-calling training data — faithful reproductions of ToolACE, ACEBench, AgentInstruct, Self-Instruct, Kimi K2 agentic & K3 KG-guided pipelines

2. Set topics (same ⚙ menu): `function-calling` `tool-use` `data-synthesis`
   `llm-agents` `agentic` `toolace` `acebench` `kimi-k2` `agent-instruct` `self-instruct`
   `sft` `post-training`

   `function-calling` is the highest-volume industry synonym (OpenAI's term) and must stay;
   the research-community equivalents are `tool-use` / `tool-calling`.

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
