"""Unified CLI: ``python -m toolsynth <command>``.

Commands:

* ``list`` — registered methods;
* ``config <method> [--json]`` — the resolved config (env / config.local.py
  / defaults), for checking precedence before a run;
* ``run <method> [flags]`` — execute one method end-to-end; method-specific
  flags are attached by each pipeline's ``add_cli_args``.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from toolsynth import __version__
from toolsynth.core.registry import get_method_cls, list_methods


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="toolsynth",
        description="Transformers-style framework for tool-use data-synthesis methods",
    )
    parser.add_argument("--version", action="version", version=f"toolsynth {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="list registered methods")

    p_config = sub.add_parser("config", help="show a method's resolved config")
    p_config.add_argument("method", help="method key")
    p_config.add_argument("--json", action="store_true", help="emit JSON")

    p_run = sub.add_parser("run", help="run one method end-to-end")
    p_run.add_argument("method", help="method key")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    args, _ = parser.parse_known_args(argv)

    if args.command == "list":
        for name in list_methods():
            print(name)
        return 0

    if args.command == "config":
        cls = get_method_cls(args.method)
        try:
            config = cls.config_cls.load()
        except Exception as exc:  # e.g. required [UNRESOLVED] scalars missing
            print(f"[toolsynth] {args.method}: config incomplete ({exc})")
            print(
                "[toolsynth] methods with paper-silent [UNRESOLVED] scalars require "
                "them explicitly (CLI flags / TOOLSYNTH__<FIELD> env / config.local.py) "
                "— no invented defaults."
            )
            return 1
        if args.json:
            print(json.dumps({"method": config.method, **config.model_dump(mode="json")}, indent=2))
        else:
            for key, value in config.model_dump().items():
                print(f"{key}: {value}")
        return 0

    if args.command == "run":
        cls = get_method_cls(args.method)
        run_parser = argparse.ArgumentParser(prog=f"toolsynth run {args.method}")
        cls.add_cli_args(run_parser)
        run_args = run_parser.parse_args(argv[1:])
        pipeline = cls(cls.config_cls.load(cls.overrides_from_args(run_args)))
        result = pipeline.run()
        print(f"[toolsynth] method={result.method} run_dir={result.run_dir}")
        for artifact in result.artifacts:
            print(f"[toolsynth] artifact: {artifact}")
        return 0

    parser.error(f"unknown command {args.command!r}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
