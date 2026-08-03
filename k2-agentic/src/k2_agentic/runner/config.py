"""Run configuration, resolved CLI > env > ``src/config.local.py`` > default.

``src/config.local.py`` is the local, non-committed source of runtime config
(it carries the DeepSeek key as ``DEFAULT_API_KEY``). Every field can also be
set from the command line (``python -m k2_agentic.runner.run --targets 5``) or
an environment variable; precedence is **CLI > env > config.local.py > default**,
so a CLI flag or env var always wins without editing the file.

The DeepSeek endpoint fields map to the names already used in
``config.local.py`` (``DEFAULT_BASE_URL`` / ``DEFAULT_API_KEY`` /
``DEFAULT_MODEL``); the run-scale and scalar fields are the ``K2_*`` names.
"""

from __future__ import annotations

import importlib.util
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def _config_local_path(explicit: Any = None) -> Path:
    """Return the path to the config file (default ``src/config.local.py``).

    An ``explicit`` path (e.g. from ``--config``) overrides the auto-discovered
    default next to the installed package.
    """
    if explicit:
        return Path(explicit).expanduser().resolve()
    import k2_agentic

    return Path(k2_agentic.__file__).resolve().parent.parent / "config.local.py"


def _load_local(config_path: Any = None) -> dict[str, Any]:
    """Exec the config file and return its UPPER-case assignments."""
    path = _config_local_path(config_path)
    if not path.exists():
        return {}
    spec = importlib.util.spec_from_file_location("_k2_config_local", path)
    if spec is None or spec.loader is None:
        return {}
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return {
        name: getattr(module, name)
        for name in dir(module)
        if name.isupper() and not name.startswith("_")
    }


def _resolve(
    cli_val: Any,
    env_name: str,
    local: dict[str, Any],
    local_name: str,
    default: Any,
    cast: type,
) -> Any:
    """Precedence: CLI (already typed by argparse) > env > config.local.py > default."""
    if cli_val is not None:
        return cli_val
    env_val = os.environ.get(env_name)
    if env_val and str(env_val).strip():
        return cast(env_val.strip())
    local_val = local.get(local_name or env_name)
    if local_val is not None and str(local_val).strip():
        return cast(str(local_val).strip())
    return default


@dataclass
class RunConfig:
    """Everything the runner needs, resolved CLI > env > config.local.py > default."""

    base_url: str
    api_key: str
    model: str
    qwen_path: str
    # scale
    targets: int
    n_agents: int
    n_tasks_per_agent: int
    n_traj_per_task: int
    max_turns: int
    max_tool_steps: int
    m: int
    # doc-UNRESOLVED scalars
    coverage_balance_ratio: float
    tau_process_accuracy: float
    loss_lower: float
    loss_upper: float
    # adapter knobs
    teacher_temperature: float
    device: str
    # output
    out_path: str
    debug_path: str
    log_path: str

    @classmethod
    def from_env(cls, args: Any = None) -> "RunConfig":
        """Resolve the config: CLI > env > config.local.py > default.

        ``args`` is an ``argparse.Namespace`` (``None`` for the env/local-only
        path, e.g. when :class:`RunConfig` is constructed without the CLI).
        ``--config`` selects the config file; every other field falls back
        through the precedence chain.
        """
        local = _load_local(getattr(args, "config", None))

        def g(cli_attr: str, env_name: str, local_name: str, default: Any, cast: type) -> Any:
            cli_val = getattr(args, cli_attr, None) if args is not None else None
            return _resolve(cli_val, env_name, local, local_name, default, cast)

        api_key = g("api_key", "OPENAI_API_KEY", "DEFAULT_API_KEY", "", str)
        if not api_key:
            raise SystemExit(
                "DeepSeek API key missing: pass --api-key, set DEFAULT_API_KEY "
                "in src/config.local.py, or export OPENAI_API_KEY."
            )
        qwen_path = g("qwen_path", "QWEN_STUDENT_PATH", "QWEN_STUDENT_PATH", "", str)
        if not qwen_path:
            raise SystemExit(
                "Qwen StudentModel path missing: pass --qwen-path, set "
                "QWEN_STUDENT_PATH in src/config.local.py, or export it."
            )

        return cls(
            base_url=g("base_url", "OPENAI_BASE_URL", "DEFAULT_BASE_URL", "https://api.deepseek.com", str),
            api_key=api_key,
            model=g("model", "DEEPSEEK_MODEL", "DEFAULT_MODEL", "deepseek-v4-flash", str),
            qwen_path=qwen_path,
            targets=g("targets", "K2_TARGETS", "K2_TARGETS", 20, int),
            n_agents=g("agents", "K2_N_AGENTS", "K2_N_AGENTS", 2, int),
            n_tasks_per_agent=g("tasks_per_agent", "K2_N_TASKS_PER_AGENT", "K2_N_TASKS_PER_AGENT", 1, int),
            n_traj_per_task=g("traj_per_task", "K2_N_TRAJ_PER_TASK", "K2_N_TRAJ_PER_TASK", 1, int),
            max_turns=g("max_turns", "K2_MAX_TURNS", "K2_MAX_TURNS", 3, int),
            max_tool_steps=g("max_tool_steps", "K2_MAX_TOOL_STEPS", "K2_MAX_TOOL_STEPS", 3, int),
            m=g("m", "K2_M", "K2_M", 200, int),
            coverage_balance_ratio=g("coverage_balance_ratio", "K2_COVERAGE_BALANCE_RATIO", "K2_COVERAGE_BALANCE_RATIO", 0.5, float),
            tau_process_accuracy=g("tau_process_accuracy", "K2_TAU_PROCESS_ACCURACY", "K2_TAU_PROCESS_ACCURACY", 0.5, float),
            loss_lower=g("loss_lower", "K2_LOSS_LOWER", "K2_LOSS_LOWER", 1.0, float),
            loss_upper=g("loss_upper", "K2_LOSS_UPPER", "K2_LOSS_UPPER", 3.0, float),
            teacher_temperature=g("teacher_temperature", "K2_TEACHER_TEMPERATURE", "K2_TEACHER_TEMPERATURE", 0.7, float),
            device=g("device", "K2_DEVICE", "K2_DEVICE", "cpu", str),
            out_path=g("out", "K2_OUT_PATH", "K2_OUT_PATH", "corpus.jsonl", str),
            debug_path=g("debug", "K2_DEBUG_PATH", "K2_DEBUG_PATH", "debug/rollouts.jsonl", str),
            log_path=g("log", "K2_LOG_PATH", "K2_LOG_PATH", "debug/stages.jsonl", str),
        )


__all__ = ["RunConfig"]
