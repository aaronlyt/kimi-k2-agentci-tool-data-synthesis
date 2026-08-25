"""Environments: the unified tool-execution boundary.

Concrete environments:

* :class:`~toolsynth.environment.world_model.WorldModelSimulator` — the k2
  6-step composite world model (Alg-11) with the
  :class:`~toolsynth.environment.world_model.LLMOutcomeResponseEmitter`
  StableToolBench-style response binding.
* :class:`~toolsynth.environment.sandbox.adapter.SandboxEnvironment` — the
  BaseEnvironment adapter over the ported ACEBench three-component
  :class:`~toolsynth.environment.sandbox.base.Sandbox` (+ 4 scenarios).
* :class:`~toolsynth.environment.real_sandbox.RealSandbox` — the k2 hybrid
  real-execution wrapper (K8s, coding/SWE domains).
"""

from toolsynth.environment.base import BaseEnvironment, StaticResponseEnvironment
from toolsynth.environment.world_model import (
    LLMOutcomeResponseEmitter,
    WorldModelSimulator,
)
from toolsynth.environment.sandbox.adapter import SandboxEnvironment
from toolsynth.environment.real_sandbox import RealSandbox

__all__ = [
    "BaseEnvironment",
    "StaticResponseEnvironment",
    "WorldModelSimulator",
    "LLMOutcomeResponseEmitter",
    "SandboxEnvironment",
    "RealSandbox",
]
