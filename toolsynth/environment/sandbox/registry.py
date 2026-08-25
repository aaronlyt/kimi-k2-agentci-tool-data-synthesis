"""Interface registry mapping interface names to :class:`FunctionalInterface`.

Realizes the registry sub-component referenced by §2 / Alg-6's orchestrator
(``Sandbox`` owns "a registry: dict[str, FunctionalInterface]" — Alg-6
pseudocode, plan §2/Alg-6 "Sandbox orchestrator"). The registry is the lookup
helper used by the sandbox execution path (``Sandbox.invoke``) and by
``Sandbox.tool_definitions`` (which iterates all registered interfaces).

Paper citation: §3.1.1 lines 64-72 (Sandbox Environment Construction);
plan §2 / Alg-6 (the orchestrator owns a registry of functional interfaces).

Ported nearly verbatim from ``2501.12851_ACEBench/src/sandbox/registry.py``
(import paths remapped to ``toolsynth.environment.sandbox``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - import-cycle guard at type-check time only
    from toolsynth.environment.sandbox.base import FunctionalInterface


class InterfaceRegistry:
    """Ordered name -> :class:`FunctionalInterface` map.

    Insertion order is preserved (Python ``dict`` semantics) so that
    ``all()`` returns interfaces in registration order; this keeps tool
    emission deterministic for the assistant Agent (§2 / Alg-7).
    """

    def __init__(self) -> None:
        self._interfaces: dict[str, "FunctionalInterface"] = {}

    def register(self, iface: "FunctionalInterface") -> "FunctionalInterface":
        """Register ``iface`` under ``iface.name``.

        Re-registering an existing name overwrites the prior entry (the
        sandbox is built fresh per dialogue, so collisions signal a scenario
        mis-configuration).
        """
        self._interfaces[iface.name] = iface
        return iface

    def get(self, name: str) -> "FunctionalInterface":
        """Look up an interface by name; raise :class:`KeyError` if unknown.

        Per Alg-6 boundary conditions, an unknown function name is surfaced
        as a :class:`KeyError` (which the sandbox records as a failed call —
        feeding the ``function_call_error`` diagnostic in §4.2 line 164).
        """
        return self._interfaces[name]

    def all(self) -> "list[FunctionalInterface]":
        """Return every registered interface in registration order."""
        return list(self._interfaces.values())

    def __contains__(self, name: object) -> bool:
        return name in self._interfaces

    def __len__(self) -> int:
        return len(self._interfaces)
