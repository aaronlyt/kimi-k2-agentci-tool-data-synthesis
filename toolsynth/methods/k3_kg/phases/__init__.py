"""Phase 3 — the deterministic pipeline orchestration (plan §5 Phase 3).

This package realizes Alg-4 … Alg-14: the Phase A concept-graph build + dedup,
Phase B distribution sampling, Phase C query formulation, Phase D material
retrieval, Phase E task-type choice + the three synthesizers, the Phase F
quality/verifiability gate, and the top-level orchestration. Every module
imports only Phase 1/2 code (``operators`` / ``graph`` / ``tasks`` / ``config``)
plus stdlib; none imports the method ``pipeline.py`` wrapper, keeping the locked
pluggable-operator architecture intact.
"""
