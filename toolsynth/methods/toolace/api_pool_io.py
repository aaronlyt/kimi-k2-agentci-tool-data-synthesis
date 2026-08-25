"""Persistence helpers for the ToolACE API pool and context tree.

Verbatim port of the legacy ``ToolACE/src/toolace/api_pool_io.py`` (loads and
saves the two artifacts Alg-1 (TSS) produces for downstream consumption):

* the ``api_pool`` (``list[ApiDef]``) -- consumed by Alg-2's API sampler
  (Sec. 2.2.1 line 72: "API candidates are sampled from our curated API pool")
  and by every Alg-5 / Alg-6 check that reads an API definition; and
* the ``api_context_tree`` (``ContextTree``) -- the hierarchical domain ->
  functionality tree Alg-1's Speciation step builds (Sec. 2.1 line 52) and
  Alg-1's Adaptation step samples subtrees from (Sec. 2.1 line 56).

Both are stored as JSON so a run can resume SDG/DLV without re-running TSS.
UNIFICATION CHANGE: the :class:`ContextTree` now comes from
``toolsynth.generation.context_tree`` (the canonical port; the depth /
branching caps are constructor parameters, historically the module constants
``MAX_TREE_DEPTH`` / ``MAX_CHILDREN_PER_NODE`` kept in :mod:`.constants`). To
avoid a circular import, the tree class is imported lazily inside
:func:`load_context_tree`.

This module is shared infrastructure consumed by Alg-1 (writer) and Alg-2
(reader); it realizes no algorithm itself.
"""

from __future__ import annotations

import json
from typing import Any

from .constants import MAX_CHILDREN_PER_NODE, MAX_TREE_DEPTH
from .schemas import ApiDef


def load_api_pool(path) -> list[ApiDef]:
    """Load a JSON-saved API pool (``list[ApiDef]``) from ``path``.

    The file is expected to contain a JSON array of API-definition objects each
    shaped like :meth:`ApiDef.to_json`. Missing optional fields default
    permissively (empty parameters / required / returns).
    """
    with open(path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    if not isinstance(raw, list):
        raise ValueError(f"API pool file at {path!r} must contain a JSON list, got {type(raw).__name__}")
    return [ApiDef.from_json(entry) for entry in raw]


def save_api_pool(api_pool: list[ApiDef], path) -> None:
    """Persist ``api_pool`` to ``path`` as a JSON array of API definitions."""
    payload = [api.to_json() for api in api_pool]
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False)


def load_context_tree(path) -> "Any":
    """Load a JSON-saved :class:`~toolsynth.generation.context_tree.ContextTree`.

    The tree class is imported lazily here so this module does not import
    ``tss`` at module load time. The canonical ``ContextTree.from_json``
    takes the depth / branching caps explicitly (they are per-method config in
    the framework); the historical ToolACE defaults are applied here.
    """
    from toolsynth.generation.context_tree import ContextTree

    with open(path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    return ContextTree.from_json(
        raw, max_depth=MAX_TREE_DEPTH, max_children_per_node=MAX_CHILDREN_PER_NODE
    )


def save_context_tree(tree, path) -> None:
    """Persist ``tree`` to ``path`` as the tree's JSON serialization.

    Uses the tree instance's ``to_json`` method directly (no import of the
    ``ContextTree`` class is needed to serialize -- only the instance method),
    so this function does not introduce a circular import.
    """
    payload: Any = tree.to_json()
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False)


__all__ = ["load_api_pool", "save_api_pool", "load_context_tree", "save_context_tree"]
