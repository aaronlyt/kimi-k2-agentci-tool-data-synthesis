"""Kimi K3 §4.2.2 KG-guided task synthesis — method-only reproduction.

Registered as ``"k3-kg"``. Phase A builds a persistent hierarchical concept
DAG agentically; the Phase B–F loop samples nodes per ``target_dist``,
formulates queries, retrieves real web materials, synthesizes one task type
per instance (Knowledge QA / Coding / Visual Reasoning), and filters through
the four-predicate quality/verifiability gate. Migrated verbatim from the
standalone reproduction (``operators/`` + ``graph/`` + ``phases/`` +
``tasks.py``); the historical ``load_config`` / ``main.py`` wiring retired onto
the framework's ``MethodConfig`` / ``BasePipeline``. Source-paper documents
live under ``docs/``.
"""

from .config import K3KGConfig
from .pipeline import K3KGPipeline

__all__ = ["K3KGConfig", "K3KGPipeline"]
