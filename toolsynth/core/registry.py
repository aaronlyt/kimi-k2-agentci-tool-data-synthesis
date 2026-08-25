"""Method registry + ``AutoPipeline`` (``AutoModel`` analogue).

A paper reproduction registers itself with ``@register_method`` on its
:class:`toolsynth.core.BasePipeline` subclass; ``AutoPipeline.create``
then instantiates it by key, e.g.::

    AutoPipeline.create("toolace", {"n_dialogs": 3})

Adding a new paper = one ``MethodConfig`` subclass + one ``BasePipeline``
subclass (plus its stages) under ``toolsynth/methods/<paper>/`` and the
decorator — nothing else in the framework changes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Mapping, Optional

if TYPE_CHECKING:  # annotation-only imports (kept lazy to avoid kernel import order churn)
    from toolsynth.core.config import MethodConfig
    from toolsynth.core.pipeline import BasePipeline

_METHOD_REGISTRY: dict[str, "type[BasePipeline]"] = {}


def _ensure_methods_imported() -> None:
    """Import ``toolsynth.methods`` once so every method self-registers."""
    if _METHOD_REGISTRY:
        return
    import toolsynth.methods  # noqa: F401  (side-effectful import)


def register_method(cls: "type[BasePipeline]") -> "type[BasePipeline]":
    """Class decorator: register a concrete pipeline under ``cls.name``."""
    name = getattr(cls, "name", None)
    if not isinstance(name, str) or not name:
        raise ValueError(f"{cls.__name__} must define a non-empty 'name' class attribute")
    if name in _METHOD_REGISTRY:
        raise ValueError(f"method '{name}' is already registered by {_METHOD_REGISTRY[name].__name__}")
    _METHOD_REGISTRY[name] = cls
    return cls


def list_methods() -> list[str]:
    """Sorted keys of all registered methods."""
    _ensure_methods_imported()
    return sorted(_METHOD_REGISTRY)


def get_method_cls(name: str) -> "type[BasePipeline]":
    _ensure_methods_imported()
    try:
        return _METHOD_REGISTRY[name]
    except KeyError:
        raise KeyError(
            f"unknown method '{name}'; registered methods: {sorted(_METHOD_REGISTRY)}"
        ) from None


class AutoPipeline:
    """Factory: create a registered pipeline from a method key (``AutoModel`` analogue)."""

    @staticmethod
    def create(
        name: str,
        config: Optional["MethodConfig"] = None,
        overrides: Optional[Mapping[str, Any]] = None,
    ) -> "BasePipeline":
        """Instantiate the pipeline registered under ``name``.

        ``config`` wins when given; otherwise the method's config class is
        resolved from env / ``config.local.py`` / defaults and then
        ``overrides`` (CLI) are applied.
        """
        cls = get_method_cls(name)
        if config is None:
            config = cls.config_cls.load(overrides)
        return cls(config)


__all__ = ["AutoPipeline", "get_method_cls", "list_methods", "register_method"]
