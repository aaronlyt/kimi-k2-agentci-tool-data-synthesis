"""Unified CLI: ``python -m toolsynth <command>``.

Commands:

* ``list`` — registered methods;
* ``config <method> [--json]`` — the resolved config (env / config.local.py
  / defaults), for checking precedence before a run;
* ``run <method> [flags]`` — execute one method end-to-end; method-specific
  flags are attached by each pipeline's ``add_cli_args``.

Logging: ``run`` accepts ``--log-level {DEBUG,INFO,WARNING,ERROR}`` (default
``$TOOLSYNTH_LOG_LEVEL`` or ``INFO``) and wires stdlib logging once — all
human-readable progress from method code (e.g. ToolACE's ported
``logger.info`` calls, ACEBench's ``[construct]/[agent]/...`` stage lines,
AgentInstruct's verbose per-seed lines) flows through this single knob.
Machine-readable traces are separate and always on: every run records
per-stage timing under ``runs/<method>/<id>/debug/stages.jsonl``.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from typing import Sequence

from toolsynth import __version__
from toolsynth.core.registry import get_method_cls, list_methods

_LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")
_LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def default_log_level() -> str:
    """The run log level: ``$TOOLSYNTH_LOG_LEVEL`` (uppercased) or ``INFO``."""
    level = os.environ.get("TOOLSYNTH_LOG_LEVEL", "INFO").strip().upper()
    return level if level in _LOG_LEVELS else "INFO"


def configure_logging(level: str) -> None:
    """Wire stdlib logging for CLI runs (handlers via ``basicConfig``).

    The root level is set explicitly as well so the choice takes effect even
    when a handler already exists (e.g. under a test runner); the format only
    applies to handlers this call installs.
    """
    logging.basicConfig(level=level.upper(), format=_LOG_FORMAT, datefmt="%H:%M:%S")
    logging.getLogger().setLevel(level.upper())


def _run_parser(cls: type) -> argparse.ArgumentParser:
    """The per-method ``run`` parser: the framework flag + the method's own."""
    parser = argparse.ArgumentParser(prog=f"toolsynth run {cls.name}")
    parser.add_argument(
        "--log-level",
        choices=list(_LOG_LEVELS),
        default=default_log_level(),
        help="console log level for this run (default: $TOOLSYNTH_LOG_LEVEL or INFO)",
    )
    cls.add_cli_args(parser)
    return parser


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
        # argv[0] is "run", argv[1] the method key — the per-method parser
        # takes only the flags that follow.
        run_args = _run_parser(cls).parse_args(argv[2:])
        configure_logging(run_args.log_level)
        special = getattr(cls, "handle_special_args", None)
        if special is not None:
            code = special(run_args)
            if code is not None:
                return code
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
