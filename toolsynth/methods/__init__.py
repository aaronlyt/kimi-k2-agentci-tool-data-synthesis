"""Concrete per-paper method implementations.

Each subpackage registers exactly one method (``@register_method`` on its
``BasePipeline`` subclass) and keeps its source-paper documents under
``docs/`` and reference-only papers under ``refs/``. Importing this
package triggers registration of every present method; new methods are
discovered automatically (drop a subpackage in, no list to edit).

Convention: method packages must keep heavy/optional dependencies
(``torch``, ``transformers``, ``rouge_score``, ``kubernetes``, ...) lazy —
imported inside the functions that need them — so importing this package
stays side-effect-free.
"""

from __future__ import annotations

import importlib
import pkgutil


def _import_all() -> None:
    for mod in pkgutil.iter_modules(__path__):
        if not mod.ispkg:
            continue
        importlib.import_module(f"{__name__}.{mod.name}")


_import_all()
