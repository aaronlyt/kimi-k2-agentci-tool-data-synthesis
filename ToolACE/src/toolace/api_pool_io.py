"""Persistence helpers for the ToolACE API pool and context tree.

This module loads and saves the two artifacts Alg-1 (TSS) produces for
downstream consumption:

* the ``api_pool`` (``list[ApiDef]``) -- consumed by Alg-2's API sampler
  (Sec. 2.2.1 line 72: "API candidates are sampled from our curated API pool")
  and by every Alg-5 / Alg-6 check that reads an API definition; and
* the ``api_context_tree`` (``ContextTree``) -- the hierarchical domain ->
  functionality tree Alg-1's Speciation step builds (Sec. 2.1 line 52) and
  Alg-1's Adaptation step samples subtrees from (Sec. 2.1 line 56).

Both are stored as JSON so a run can resume SDG/DLV without re-running TSS.
The ``ContextTree`` class itself is defined in
``src/toolace/tss/api_context_tree.py`` (Phase 2); to avoid a circular import
(that module imports ``schemas`` and ``config``), the tree is imported lazily
inside :func:`load_context_tree` and :func:`save_context_tree` only use the
instance's ``to_json`` method -- so this module stays importable on its own.

This module is shared infrastructure consumed by Alg-1 (writer) and Alg-2
(reader); it realizes no algorithm itself.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from .schemas import ApiDef

if TYPE_CHECKING:
    # Static-only import for type hints; the real class is imported lazily at
    # runtime inside ``load_context_tree`` to break the circular dependency
    # (tss.api_context_tree imports schemas + config, which would otherwise
    # re-enter this module).
    from .tss.api_context_tree import ContextTree


def load_api_pool(path: str) -> list[ApiDef]:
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


def save_api_pool(api_pool: list[ApiDef], path: str) -> None:
    """Persist ``api_pool`` to ``path`` as a JSON array of API definitions."""
    payload = [api.to_json() for api in api_pool]
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False)


def load_context_tree(path: str) -> "ContextTree":
    """Load a JSON-saved :class:`ContextTree` from ``path``.

    The ``ContextTree`` class is imported lazily here so this module does not
    import ``tss`` at module load time (which would create a cycle, since the
    TSS modules import ``schemas`` and ``config``).
    """
    from .tss.api_context_tree import ContextTree

    with open(path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    return ContextTree.from_json(raw)


def save_context_tree(tree: "ContextTree", path: str) -> None:
    """Persist ``tree`` to ``path`` as the tree's JSON serialization.

    Uses the tree instance's ``to_json`` method directly (no import of the
    ``ContextTree`` class is needed to serialize -- only the instance method),
    so this function does not introduce a circular import.
    """
    payload: Any = tree.to_json()
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False)
