"""The three core sandbox components + the orchestrator (§2 / Alg-6).

Realizes §3.1.1 line 69 (verbatim), which defines the sandbox's three core
components::

    We constructed an isolated sandbox environment with three core components:
    standardized functional interfaces with well-defined input/output
    specifications and preconditions, a dynamic attribute management system for
    real-time state transition monitoring, and an execution monitoring module
    that logs invocation processes.

Mapping (Alg-6 component labels in parentheses):

    FunctionalInterface  — component (a): standardized functional interfaces
                           with input/output specs + preconditions.
    Instance             — component (b): dynamic attribute management system
                           for real-time state-transition monitoring.
    ExecutionMonitor     — component (c): execution-monitoring module that
                           logs the invocation process.
    Sandbox              — orchestrator owning one Instance + an
                           InterfaceRegistry + one ExecutionMonitor.

Interaction-rule failures raise :class:`PreconditionError`, which carries
user-guidance text (Appendix B.1 line 342 verbatim: "... providing user
guidance in exceptional cases").

``Sandbox.tool_definitions`` exposes each registered interface as a DeepSeek
tool-call definition (the ``tools`` parameter of the chat-completions API) so
the assistant (§2 / Alg-7) can call them via native function calling. The
shape is verified against the official DeepSeek docs
(https://api-docs.deepseek.com/zh-cn/guides/tool_calls)::

    [{"type": "function",
      "function": {"name": str, "description": str,
                   "parameters": {"type": "object", "properties": {...},
                                  "required": [...]}}}]

[CONSISTENCY] The data pipeline emits the SAME canonical DeepSeek tool shape
via :func:`src.data.api_synthesis._api_def_to_tool_def` (built from ToolACE
ApiDefs); :func:`Sandbox.tool_definitions` (here) builds it from
:attr:`FunctionalInterface.params_schema`. Both bridges are kept because they
serve different input domains (ApiDef vs FunctionalInterface) and agree on the
output shape, so the assistant sees identically-shaped tools whichever path
produced them.

``Sandbox.invoke`` is the executor the loop dispatches each parsed tool call
through (validate -> precondition -> handler -> mutate Instance -> log to the
ExecutionMonitor). No OpenAI Agents SDK is used — the package talks to
DeepSeek through :mod:`src.llm` only.

Ported nearly verbatim from ``2501.12851_ACEBench/src/sandbox/base.py``
(stdlib only). The one non-stdlib-relative change: the ``Call`` TypedDict
(previously imported from ``src.eval.ast_utils``) is defined here so the
module carries no legacy-package imports.
"""

from __future__ import annotations

from typing import Any
from typing import Callable
from typing import TypedDict

from toolsynth.environment.sandbox.registry import InterfaceRegistry


class Call(TypedDict):
    """A single normalized function call.

    Mirrors ``2501.12851_ACEBench/src/eval/ast_utils.Call`` (the shared
    call shape used by the Normal / Special graders and the Agent process
    logging) so :meth:`ExecutionMonitor.process` keeps returning the same
    type without importing the legacy evaluation package. The
    ``arguments`` dict is key-order-canonical.
    """

    name: str
    arguments: dict


# ----------------------------------------------------------------------------
# Exception
# ----------------------------------------------------------------------------
class PreconditionError(Exception):
    """Raised when an interface's precondition fails.

    Carries user-guidance text (Appendix B.1 line 342: "... providing user
    guidance in exceptional cases"). The ``guidance`` attribute holds the
    human-readable message the assistant should relay to the user; ``str(exc)``
    returns that same guidance so the Agents-SDK tool-call surface (which only
    sees ``str``) gets it directly.
    """

    def __init__(self, guidance: str) -> None:
        super().__init__(guidance)
        self.guidance = guidance


# ----------------------------------------------------------------------------
# Component (b) — Instance + dynamic attribute management
# ----------------------------------------------------------------------------
class Instance:
    """The dynamic attribute management system (component b).

    Holds the scenario's core state variables (§2 / Alg-8) and records every
    state transition in :attr:`transition_log` for real-time monitoring
    (§3.1.1 line 69 "real-time state transition monitoring"). The final
    snapshot is consumed by End-to-End Accuracy (§2 / Alg-4, §3.2.3 lines
    111-113).
    """

    def __init__(self, attributes: dict[str, Any] | None = None) -> None:
        # The attribute dict is the scenario's current state. A shallow copy
        # of the input decouples the instance from the scenario's template so
        # transitions do not leak across dialogues.
        self.attributes: dict[str, Any] = dict(attributes or {})
        # Each entry is (attr, old_value, new_value). The log is the
        # "state-transition monitoring" record (§3.1.1 line 69).
        self.transition_log: list[tuple[str, Any, Any]] = []

    def apply_transition(self, attr: str, value: Any) -> None:
        """Mutate ``attr`` to ``value`` and append the transition to the log.

        Real-time state-transition monitoring (§3.1.1 line 69). The previous
        value is captured BEFORE the mutation so the log records the true
        before/after pair; a previously-absent attribute has ``None`` as its
        old value.
        """
        old = self.attributes.get(attr)
        self.attributes[attr] = value
        self.transition_log.append((attr, old, value))

    def snapshot(self) -> dict[str, Any]:
        """Return the current attribute dict (consumed by Alg-4 EA).

        A shallow copy so callers cannot mutate the instance's state via the
        returned dict; nested containers are shared (Alg-4 compares attribute
        values, never mutates them).
        """
        return dict(self.attributes)


# ----------------------------------------------------------------------------
# Component (c) — ExecutionMonitor
# ----------------------------------------------------------------------------
class ExecutionMonitor:
    """The execution-monitoring module (component c).

    Logs the invocation process (§3.1.1 line 69 "logs ... the invocation
    process"). The ordered ``actual_process`` it returns is consumed by
    Process Accuracy (§2 / Alg-3, §3.2.3 line 113).
    """

    def __init__(self) -> None:
        # Each entry is a Call (``{"name", "arguments"}``) augmented with the
        # result / error captured at call time. The canonical process list
        # (name + arguments only) is built on demand by ``process()``.
        self._records: list[dict[str, Any]] = []

    def log_call(
        self,
        name: str,
        arguments: dict[str, Any],
        result: Any = None,
        error: str | None = None,
    ) -> None:
        """Append one invocation record (§3.1.1 line 69).

        ``error`` is the stringified exception when the call failed (precondition
        violation or unknown interface); ``result`` is the handler's return dict
        on success. The two are mutually exclusive — a failed call has
        ``result=None`` and ``error`` set, a successful one the reverse.
        """
        self._records.append({
            "name": name,
            "arguments": dict(arguments),
            "result": result,
            "error": error,
        })

    def process(self) -> list[Call]:
        """Return the ordered ``actual_process`` (§3.2.3 line 113).

        Each entry is a :class:`Call` (``{"name": str, "arguments": dict}``)
        in invocation order — the sequence consumed by Process Accuracy
        (Alg-3 / §3.2.3 line 113 "the actual function call process"). Failed
        calls are included: Alg-3's LCS match treats them as actual calls the
        assistant made, which is the faithful reading of "the actual function
        call process".
        """
        return [
            {"name": rec["name"], "arguments": rec["arguments"]}
            for rec in self._records
        ]


# ----------------------------------------------------------------------------
# Component (a) — FunctionalInterface
# ----------------------------------------------------------------------------
# Predicate / handler signatures used by FunctionalInterface below. The
# paper (Alg-6 component a) describes them as "input/output specifications
# and preconditions"; concrete scenario modules (Alg-8) supply the functions.
Precondition = Callable[[Instance, dict[str, Any]], bool]
Handler = Callable[[Instance, dict[str, Any]], dict[str, Any]]


# JSON-Schema type-name -> Python type, for param validation. ACEBench's
# Special-Error construction (Figures 11/19) exploits pattern/enum/type
# constraints on candidate APIs; the same constraints are enforced here so a
# tool call with a wrong-typed argument fails validation (feeding Alg-6's
# precondition step and the Normal/Special error taxonomies).
_JSON_TYPE_MAP: dict[str, tuple[type, ...]] = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "array": (list,),
    "object": (dict,),
    "null": (type(None),),
}


def _validate_arguments(arguments: dict[str, Any], params_schema: dict[str, Any]) -> None:
    """Validate ``arguments`` against a JSON-schema-like ``params_schema``.

    The schema shape (Alg-6 component a, matching the Special-Error-style
    constraints of Figures 11/19) is::

        {"<param_name>": {"type": "string"|"integer"|..., "required": bool,
                          "pattern": <regex>, "enum": [<values>]}}

    Raises :class:`ValueError` (with a user-facing message) on any violation.
    The paper does not give the exact validation predicate (Appendix B.1
    Figure 8 — `[UNRESOLVED]`); this enforces the four constraint kinds the
    paper's Special-Error construction depends on.
    """
    import re

    for param, spec in params_schema.items():
        spec = spec or {}
        required = bool(spec.get("required", False))
        if param not in arguments:
            if required:
                raise ValueError(f"missing required parameter: {param}")
            continue  # optional and absent — fine
        value = arguments[param]
        type_name = spec.get("type")
        if type_name is not None:
            allowed = _JSON_TYPE_MAP.get(type_name)
            # Booleans are a subclass of int in Python, so ``isinstance(True,
            # int)`` is True and ``isinstance(True, (int, float))`` is too. The
            # bool rejection therefore has to run BEFORE the membership test —
            # nested inside it (the previous shape) it was unreachable, and
            # true/false sailed through as 1/0 for every numeric parameter.
            if type_name in ("integer", "number") and isinstance(value, bool):
                raise ValueError(
                    f"parameter {param!r} must be {type_name}, got bool")
            if allowed is not None and not isinstance(value, allowed):
                raise ValueError(
                    f"parameter {param!r} must be {type_name}, "
                    f"got {type(value).__name__}")
        pattern = spec.get("pattern")
        if pattern is not None and isinstance(value, str):
            if re.fullmatch(pattern, value) is None:
                raise ValueError(
                    f"parameter {param!r} value {value!r} does not match "
                    f"pattern {pattern!r}")
        allowed_values = spec.get("enum")
        if allowed_values is not None and value not in allowed_values:
            raise ValueError(
                f"parameter {param!r} value {value!r} not in enum "
                f"{allowed_values!r}")


class FunctionalInterface:
    """A standardized functional interface (component a).

    §3.1.1 line 69 verbatim — "standardized functional interfaces with
    well-defined input/output specifications and preconditions". Each
    interface carries:

      - ``params_schema`` — the input/output specification (constraint dict,
        matching the Special-Error-style ``type``/``required``/``pattern``/
        ``enum`` constraints, Figures 11/19).
      - ``preconditions`` — a predicate encoding the scenario's interaction
        rules (Appendix B.1 line 342, e.g. verifying account / merchant /
        balance before a food-delivery order). Returning ``False`` raises
        :class:`PreconditionError` with the provided guidance.
      - ``handler`` — the postcondition function that mutates the
        :class:`Instance` (component b) and returns a result dict.
    """

    def __init__(
        self,
        name: str,
        params_schema: dict[str, dict[str, Any]],
        preconditions: Callable[[Instance, dict[str, Any]], bool]
        | tuple[Callable[[Instance, dict[str, Any]], bool], str]
        | None,
        handler: Callable[[Instance, dict[str, Any]], dict[str, Any]],
        *,
        description: str = "",
    ) -> None:
        self.name = name
        self.params_schema = params_schema
        self.handler = handler
        self.description = description or name

        # Preconditions may be supplied as (predicate, guidance_text) so a
        # failing predicate carries the exact user guidance the scenario
        # wants relayed (Appendix B.1 line 342). A bare predicate gets a
        # generic guidance string.
        if preconditions is None:
            self._precondition: Callable[[Instance, dict[str, Any]], bool] | None = None
            self._guidance: str = ""
        elif isinstance(preconditions, tuple):
            self._precondition, self._guidance = preconditions
        else:
            self._precondition = preconditions
            self._guidance = (
                f"precondition for {name!r} not satisfied; please check the "
                f"required state and try again")

    def invoke(self, instance: Instance, arguments: dict[str, Any]) -> dict[str, Any]:
        """Validate -> precondition -> execute (Alg-6 component a).

        Procedure (plan §2 / Alg-6 component a):
          1. Validate ``arguments`` against ``params_schema`` (a
             :class:`ValueError` surfaces a constraint violation).
          2. Check ``preconditions``; if it returns ``False`` raise
             :class:`PreconditionError` with the attached guidance (Appendix
             B.1 line 342).
          3. Run ``handler`` and return its result dict. The handler is
             responsible for mutating ``instance`` via
             :meth:`Instance.apply_transition`.
        """
        _validate_arguments(arguments, self.params_schema)
        if self._precondition is not None and not self._precondition(instance, arguments):
            raise PreconditionError(self._guidance)
        return self.handler(instance, arguments)


# ----------------------------------------------------------------------------
# Orchestrator — Sandbox
# ----------------------------------------------------------------------------
class Sandbox:
    """Owns one :class:`Instance`, one :class:`InterfaceRegistry`, one
    :class:`ExecutionMonitor`.

    §2 / Alg-6 orchestrator. Exposes ``invoke`` (validate -> precondition ->
    execute -> mutate via the matching FunctionalInterface + log to the
    monitor) and ``tool_definitions`` (exposes each registered interface as a
    DeepSeek tool-call definition for the assistant — feeds §2 / Alg-7).
    """

    def __init__(self, instance: Instance | None = None) -> None:
        self.instance: Instance = instance if instance is not None else Instance()
        self.registry: InterfaceRegistry = InterfaceRegistry()
        self.monitor: ExecutionMonitor = ExecutionMonitor()

    def register(self, iface: FunctionalInterface) -> FunctionalInterface:
        """Register a :class:`FunctionalInterface` (delegates to the registry)."""
        return self.registry.register(iface)

    def invoke(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Execute the interface ``name`` against the owned :class:`Instance`.

        Alg-6 execution path: resolve -> validate -> precondition -> execute
        -> mutate (handler) -> log. The return value is the handler's result
        dict on success, or ``{"error": <message>}`` on any failure
        (validation, unknown interface, precondition, or a handler-returned
        error dict); in all failure cases the call is still logged to the
        monitor as a FAILED call. Failures never raise out of this method —
        the caller (the agent loop, :func:`src.agent.loop.run_agent_dialogue`)
        feeds the ``{"error": ...}`` dict back to the model as the tool result
        so a hallucinated or invalid call is recovered in-dialogue instead of
        crashing the run (Alg-6 boundary conditions: unknown name -> recorded
        as a failed call feeding the ``function_call_error`` diagnostic of
        §4.2 line 164; precondition failure -> recorded, does NOT mutate
        state).

        A handler may also signal a precondition-style failure by RETURNING
        ``{"error": ...}``; such a return is logged with ``error`` (not
        ``result``) so Process Accuracy / the Agent error taxonomy classify it
        as a failure rather than a successful call.
        """
        try:
            iface = self.registry.get(name)
        except KeyError:
            message = f"unknown function: {name}"
            self.monitor.log_call(name, arguments, error=message)
            return {"error": message}
        try:
            result = iface.invoke(self.instance, arguments)
        except ValueError as exc:
            # Validation failure (missing/wrong-typed/pattern/enum argument).
            message = str(exc)
            self.monitor.log_call(name, arguments, error=message)
            return {"error": message}
        except PreconditionError as exc:
            message = exc.guidance
            self.monitor.log_call(name, arguments, error=message)
            return {"error": message}
        except Exception as exc:  # noqa: BLE001 — see the docstring's guarantee
            # "Failures never raise out of this method" has to hold for a
            # handler BUG too, not just the two anticipated failure types: an
            # unexpected exception escaping here would abort the whole dialogue
            # mid-run instead of feeding the model a recoverable tool error.
            message = f"{type(exc).__name__}: {exc}"
            self.monitor.log_call(name, arguments, error=message)
            return {"error": message}
        # A handler returning {"error": ...} signals a precondition-style
        # failure (e.g. food_delivery "a delivered order cannot be cancelled");
        # log it as a FAILED call so it is not counted as a successful
        # invocation by Process Accuracy / error_kind.
        if isinstance(result, dict) and result.get("error"):
            self.monitor.log_call(name, arguments, error=str(result["error"]))
            return result
        self.monitor.log_call(name, arguments, result=result)
        return result

    def tool_definitions(self) -> list[dict[str, Any]]:
        """Expose each registered interface as a DeepSeek tool-call definition.

        Returns the ``tools`` list for the DeepSeek chat-completions API
        (https://api-docs.deepseek.com/zh-cn/guides/tool_calls), one entry per
        registered :class:`FunctionalInterface`::

            [{"type": "function",
              "function": {"name": <iface.name>,
                           "description": <iface.description>,
                           "parameters": _schema_to_json_schema(iface.params_schema)}}]

        The agent loop (:func:`src.agent.loop.run_agent_dialogue`) passes this
        list as the ``tools`` argument and dispatches each parsed tool call back
        through :meth:`Sandbox.invoke`. Only the tool *declarations* are built
        here — execution stays in :meth:`invoke` (no SDK callback).
        """
        return [
            {
                "type": "function",
                "function": {
                    "name": iface.name,
                    "description": iface.description,
                    "parameters": _schema_to_json_schema(iface.params_schema),
                },
            }
            for iface in self.registry.all()
        ]


# ----------------------------------------------------------------------------
# Helpers — JSON-Schema conversion
# ----------------------------------------------------------------------------
def _schema_to_json_schema(params_schema: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Convert an interface's flat ``params_schema`` to a JSON-Schema object.

    Input shape (per Alg-6 component a, matching Figures 11/19)::

        {"<param>": {"type": "string", "required": bool,
                     "pattern": <regex>, "enum": [<values>]}}

    Output is a standard JSON-Schema ``object`` schema with ``properties`` +
    ``required`` — exactly the shape DeepSeek's ``function.parameters`` field
    expects (https://api-docs.deepseek.com/zh-cn/guides/tool_calls).
    """
    properties: dict[str, Any] = {}
    required: list[str] = []
    for param, spec in params_schema.items():
        spec = spec or {}
        prop: dict[str, Any] = {}
        if "type" in spec:
            prop["type"] = spec["type"]
        if "pattern" in spec:
            prop["pattern"] = spec["pattern"]
        if "enum" in spec:
            prop["enum"] = list(spec["enum"])
        if spec.get("description"):
            prop["description"] = spec["description"]
        properties[param] = prop
        if spec.get("required"):
            required.append(param)
    schema: dict[str, Any] = {
        "type": "object",
        "properties": properties,
    }
    if required:
        schema["required"] = required
    return schema
