#!/usr/bin/env python3
"""AgentInstruct end-to-end CLI runner.

Wires ``config.local.py`` -> a shared Chat-Completions backend
(:class:`src.llm_client.Backend`) -> 3-skill registry -> the Figure-2
orchestration loop (Alg-5), so a user can generate synthetic instruction data
for any wired skill by specifying a few arguments.

Run from the directory containing ``src/`` (i.e.
``papers/2407.03502_AgentInstruct/``), or put that directory on
``PYTHONPATH``::

    # Which skills exist, and which are runnable out of the box?
    python run.py --list-skills

    # Reading Comprehension over a text file (split into docs on blank lines)
    python run.py --skill "Reading Comprehension" --seed-file seeds.txt

    # Text Modification over inline text
    python run.py --skill "Text Modification" --seed "The quick brown fox."

    # Tool Use over a code-snippet seed, hypothesize strategy
    python run.py --skill "Tool Use" --kind code --seed-file snippet.py \\
        --strategy hypothesize

    # All 3 wired skills over the same seeds, written to a JSON file
    python run.py --skill all --seed-file seeds.txt --output dataset.json

The teacher LLM is configured from ``config.local.py`` (``DEFAULT_MODEL`` /
``DEFAULT_API_KEY`` / ``DEFAULT_BASE_URL``). Override with ``--model`` /
``--api-key`` / ``--base-url`` or the ``AGENTINSTRUCT_MODEL`` /
``AGENTINSTRUCT_API_KEY`` / ``AGENTINSTRUCT_BASE_URL`` env vars.
:func:`src.pipeline.configure_backend` builds one shared ``openai.OpenAI`` client
(Chat Completions API) reused by every agent.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Union

# These imports pull in the `openai` client transitively (src.orchestrator ->
# src.skills -> src.agent -> src.llm_client). If `openai` is not installed the
# user sees the ImportError here, before any argument parsing side effects.
from src.orchestrator import SkillRegistry
from src.pipeline import (
    WIRED_SKILLS,
    configure_backend,
    load_llm_config,
    read_seeds,
    run_skill,
)


def _build_parser() -> argparse.ArgumentParser:
    wired = ", ".join(WIRED_SKILLS)
    p = argparse.ArgumentParser(
        prog="run.py",
        description="Run an AgentInstruct skill end-to-end (Figure-2 loop).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Wired skills: " + wired + "\n\n"
            "LLM config is read from config.local.py; override via --model / "
            "--api-key / --base-url or the AGENTINSTRUCT_* env vars.\n"
            "Examples:\n"
            "  python run.py --list-skills\n"
            "  python run.py --skill 'Reading Comprehension' --seed-file seeds.txt\n"
            "  python run.py --skill 'Tool Use' --kind code --seed-file snippet.py \\\n"
            "      --strategy hypothesize\n"
        ),
    )
    p.add_argument(
        "--skill",
        help=(
            'Skill name (Table 1), or "all" to run the 3 wired skills over the '
            "same seeds. Required unless --list-skills is given."
        ),
    )
    p.add_argument(
        "--list-skills",
        action="store_true",
        help="Print the 17 skills (Table 1) with wired/[UNRESOLVED] status and exit.",
    )
    p.add_argument(
        "--seed",
        help="Inline seed text (becomes one seed).",
    )
    p.add_argument(
        "--seed-file",
        help=(
            'Path to a seed file ("-" = stdin). Text: split into seeds on blank '
            "lines; code: the whole file is one seed."
        ),
    )
    p.add_argument(
        "--kind",
        choices=["text", "code"],
        default="text",
        help="Seed kind (§1 line 25). Default: text.",
    )
    p.add_argument(
        "--strategy",
        choices=["retrieval", "hypothesize"],
        default="retrieval",
        help=(
            "Tool-Use API-expansion strategy (§2.3 line 193). Default: retrieval "
            "(auto-falls-back to hypothesize when no --search backend is wired)."
        ),
    )
    p.add_argument(
        "--max-turns",
        type=int,
        default=None,
        help=(
            "Tool-Use per-conversation turn cap (paper-silent; defaults to the "
            "skill's 10 when unset). Each generated/refined tool conversation "
            "costs ~2 calls/turn, so this is the biggest Tool-Use cost lever. "
            "Only affects Tool Use; RC / Text Modification ignore it."
        ),
    )
    p.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Cap the number of instructions serialized per skill (0 = all).",
    )
    p.add_argument(
        "--output",
        "-o",
        help="Write JSON to this file (default: print JSON to stdout).",
    )
    p.add_argument(
        "--indent",
        type=int,
        default=2,
        help="JSON indent (default 2; pass 0 for compact).",
    )
    p.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help=(
            "Emit per-seed / per-flow progress to stderr (which transformation "
            "agent was picked, which taxonomy engaged, each suggest→edit "
            "cycle). Equivalent to AGENTINSTRUCT_VERBOSE=1; stdout JSON stays "
            "clean either way."
        ),
    )
    p.add_argument("--model", help="Override config.local.py DEFAULT_MODEL.")
    p.add_argument("--api-key", help="Override config.local.py DEFAULT_API_KEY.")
    p.add_argument("--base-url", help="Override config.local.py DEFAULT_BASE_URL.")
    return p


def _list_skills(stream=sys.stdout) -> None:
    wired = set(WIRED_SKILLS)
    print(f"{'#':>2}  {'skill':<42} status", file=stream)
    print("-" * 80, file=stream)
    for idx, name in enumerate(SkillRegistry.SKILL_NAMES, 1):
        status = "wired (runnable)" if name in wired else "[UNRESOLVED] (register via SkillRegistry.register)"
        print(f"{idx:>2}  {name:<42} {status}", file=stream)


def _apply_limit(result: dict, limit: int) -> None:
    """Truncate the instruction list(s) in ``result`` in place (for --limit)."""
    runs = result.get("runs") if isinstance(result, dict) else None
    if runs is not None:
        for run in runs:
            run["instructions"] = run["instructions"][:limit]
            run["num_instructions"] = len(run["instructions"])
    elif isinstance(result, dict) and "instructions" in result:
        result["instructions"] = result["instructions"][:limit]
        result["num_instructions"] = len(result["instructions"])


def _print_summary(result: dict, *, output: Union[str, None], stream) -> None:
    """Print a short human-readable summary to ``stream`` (stderr when --output)."""
    runs = result.get("runs") if isinstance(result, dict) else None
    if runs is not None:
        for run in runs:
            print(
                f"  {run['skill']:<22} {run['num_instructions']:>4} instructions  "
                f"({run['num_seeds']} seeds)",
                file=stream,
            )
        target = f"{output}" if output else "stdout"
        print(f"wrote {len(runs)} skill run(s) -> {target}", file=stream)
    elif isinstance(result, dict) and "skill" in result:
        print(
            f"  {result['skill']:<22} {result['num_instructions']:>4} instructions  "
            f"({result['num_seeds']} seeds)",
            file=stream,
        )
        target = f"{output}" if output else "stdout"
        print(f"wrote -> {target}", file=stream)


def main(argv: Union[list[str], None] = None) -> int:
    args = _build_parser().parse_args(argv)

    if args.verbose:
        # progress.log() reads this at call time, so setting it post-import
        # still takes effect during the run. stdout JSON is never touched.
        os.environ["AGENTINSTRUCT_VERBOSE"] = "1"

    if args.list_skills:
        _list_skills()
        return 0

    if not args.skill:
        print(
            "error: --skill is required (or pass --list-skills to enumerate).",
            file=sys.stderr,
        )
        return 2

    # Seeds.
    seeds = read_seeds(text=args.seed, file_path=args.seed_file, kind=args.kind)
    if not seeds:
        print(
            "error: no seeds provided. Pass --seed TEXT and/or --seed-file PATH.",
            file=sys.stderr,
        )
        return 2

    # LLM config + SDK wiring (config.local.py -> env -> kwargs precedence).
    config = load_llm_config(
        model=args.model, api_key=args.api_key, base_url=args.base_url
    )
    model = configure_backend(config)

    # Run.
    try:
        result = run_skill(
            args.skill,
            seeds,
            model=model,
            strategy=args.strategy,
            max_turns=args.max_turns,
        )
    except KeyError as exc:
        # registry.get() raises KeyError for the 14 unwired skills.
        print(f"error: {exc}", file=sys.stderr)
        print("Wired skills: " + ", ".join(WIRED_SKILLS), file=sys.stderr)
        return 2

    if args.limit and args.limit > 0:
        _apply_limit(result, args.limit)

    indent = args.indent if args.indent and args.indent > 0 else None
    blob = json.dumps(result, indent=indent, ensure_ascii=False)

    if args.output:
        Path(args.output).write_text(blob + "\n", encoding="utf-8")
        # Keep stdout pure-JSON only when writing to stdout; summary -> stderr.
        _print_summary(result, output=args.output, stream=sys.stderr)
    else:
        print(blob)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
