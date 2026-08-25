"""toolsynth.core — config, registry, run context, IO primitives."""

from toolsynth.core.config import LLMSettings, MethodConfig
from toolsynth.core.context import RunContext, RunResult
from toolsynth.core.io import append_jsonl, read_json, read_jsonl, write_json, write_jsonl
from toolsynth.core.registry import AutoPipeline, get_method_cls, list_methods, register_method

__all__ = [
    "AutoPipeline",
    "LLMSettings",
    "MethodConfig",
    "RunContext",
    "RunResult",
    "append_jsonl",
    "get_method_cls",
    "list_methods",
    "read_json",
    "read_jsonl",
    "register_method",
    "write_json",
    "write_jsonl",
]
