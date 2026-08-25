"""MethodConfig — per-method configuration base (``PretrainedConfig`` analogue).

Resolution order (highest first):

1. explicit ``overrides`` (CLI flags);
2. environment variables — generic ``TOOLSYNTH__<FIELD>`` for any declared
   field, plus the historical endpoint names ``OPENAI_API_KEY`` /
   ``OPENAI_BASE_URL`` / ``TOOLSYNTH_MODEL`` for the LLM block;
3. the single root ``config.local.py`` (gitignored; replaces the four
   historical per-project copies) — an UPPERCASE key equal to a field's
   ``FIELD_NAME.upper()`` binds that field, e.g. ``QWEN_STUDENT_PATH``;
4. method-field defaults.

Repo-wide fidelity rule: scalars the papers leave unstated stay *required*
fields with **no invented default** (the ``[UNRESOLVED]`` convention), so a
run cannot start without an explicit value.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import Any, ClassVar, Mapping, Optional

from pydantic import BaseModel, ConfigDict, Field

#: Generic env prefix: ``TOOLSYNTH__SEED=0`` binds field ``seed``.
ENV_PREFIX = "TOOLSYNTH__"

_LOCAL_FILENAME = "config.local.py"


def find_local_config_file() -> Optional[Path]:
    """Search ``config.local.py`` in the cwd and its parents; None if absent."""
    cwd = Path.cwd()
    for base in (cwd, *cwd.parents):
        candidate = base / _LOCAL_FILENAME
        if candidate.is_file():
            return candidate
    return None


def load_local_settings() -> dict[str, Any]:
    """Load the root ``config.local.py`` into a flat ``{UPPER_NAME: value}`` dict.

    Unified replacement for the four historical loaders (SelfInstruct
    ``lm_client`` / AgentInstruct ``pipeline`` / ACEBench ``run`` /
    k2 ``runner.config``), all of which read per-project copies of the same
    boilerplate file. Returns ``{}`` when the file does not exist.
    """
    path = find_local_config_file()
    if path is None:
        return {}
    spec = importlib.util.spec_from_file_location("toolsynth_local_config", path)
    if spec is None or spec.loader is None:  # pragma: no cover - malformed file
        return {}
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return {name: getattr(module, name) for name in dir(module) if name.isupper()}


class LLMSettings(BaseModel):
    """Coordinates of one OpenAI-compatible endpoint (one role's client)."""

    model_config = ConfigDict(extra="forbid")

    api_key: str = ""
    base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-v4-flash"
    temperature: Optional[float] = None
    timeout: float = 180.0
    max_retries: int = 5

    @classmethod
    def resolve(
        cls,
        local: Optional[Mapping[str, Any]] = None,
        overrides: Optional[Mapping[str, Any]] = None,
    ) -> "LLMSettings":
        """Build endpoint settings with the documented precedence."""
        if local is None:
            local = load_local_settings()
        data: dict[str, Any] = {}
        for field, local_key in (
            ("api_key", "DEFAULT_API_KEY"),
            ("base_url", "DEFAULT_BASE_URL"),
            ("model", "DEFAULT_MODEL"),
        ):
            value = local.get(local_key)
            if value not in (None, ""):
                data[field] = value
        for field, env_key in (
            ("api_key", "OPENAI_API_KEY"),
            ("base_url", "OPENAI_BASE_URL"),
            ("model", "TOOLSYNTH_MODEL"),
        ):
            value = os.environ.get(env_key)
            if value not in (None, ""):
                data[field] = value
        if overrides:
            data.update(
                {k: v for k, v in overrides.items() if k in cls.model_fields and v is not None}
            )
        return cls(**data)


class MethodConfig(BaseModel):
    """Base class for every method's configuration.

    Subclasses declare their own fields; paper-silent ``[UNRESOLVED]``
    scalars are required fields (no default). ``method`` is a ClassVar
    ``"<key>"`` shared with the pipeline registered under the same name.
    """

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    method: ClassVar[str] = ""

    seed: Optional[int] = None
    output_dir: Optional[Path] = None
    debug: bool = False
    llm: LLMSettings = Field(default_factory=LLMSettings)

    @classmethod
    def load(
        cls,
        overrides: Optional[Mapping[str, Any]] = None,
        *,
        local: Optional[Mapping[str, Any]] = None,
    ) -> "MethodConfig":
        """Resolve this method's config: env > config.local.py > defaults, then CLI overrides."""
        local_settings = load_local_settings() if local is None else dict(local)
        data: dict[str, Any] = {}
        for fname in cls.model_fields:
            if fname == "llm":
                continue
            upper = fname.upper()
            value = local_settings.get(upper)
            if value is not None:
                data[fname] = value
            env_value = os.environ.get(f"{ENV_PREFIX}{upper}")
            if env_value not in (None, ""):
                data[fname] = env_value
        llm_overrides = overrides.get("llm") if overrides else None
        data["llm"] = LLMSettings.resolve(
            local_settings,
            llm_overrides if isinstance(llm_overrides, Mapping) else None,
        )
        for key, value in (overrides or {}).items():
            if key != "llm" and value is not None:
                data[key] = value
        return cls(**data)

    def resolved_output_dir(self) -> Path:
        """Run directory: explicit ``output_dir`` or ``runs/<method>``."""
        return self.output_dir if self.output_dir is not None else Path("runs") / self.method


__all__ = ["ENV_PREFIX", "LLMSettings", "MethodConfig", "find_local_config_file", "load_local_settings"]
