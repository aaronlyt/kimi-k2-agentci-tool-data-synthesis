"""Sandbox environment for Agent evaluation (§2 / Alg-6 + Alg-8).

This package realizes the ACEBench Sandbox Environment Construction
(§3.1.1 lines 64-72): an isolated environment with three core components —
standardized functional interfaces (component a), a dynamic attribute
management system (component b), and an execution-monitoring module
(component c) — plus four concrete Agent scenarios (§A.1 lines 320-330).

Ported nearly verbatim from ``2501.12851_ACEBench/src/sandbox/`` (stdlib
only; import paths remapped to ``toolsynth.environment.sandbox``). The
:class:`toolsynth.environment.sandbox.adapter.SandboxEnvironment` adapter
wraps the orchestrator into the
:class:`toolsynth.environment.base.BaseEnvironment` contract.
"""
