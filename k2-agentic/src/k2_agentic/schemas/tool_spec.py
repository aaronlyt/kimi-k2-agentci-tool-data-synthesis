"""Canonical ``ToolSpec`` schema with operational semantics.

Realizes **Alg-1** of ``plan.md §2`` (the ``ToolSpec`` canonical schema data
structure), grounded in:

* ``kimi-k2.md §3.1.1`` (line 262): *"clear interfaces, descriptions, and
  operational semantics"* — ``[paper]``.
* ``pipeline_reconstruction.md §1.2`` (lines 135–147): the ``[inf:reason]``
  reconstruction that the ``preconditions`` / ``effect`` / ``failure_modes``
  fields are the load-bearing addition that lets a tool be *executed* by the
  simulator later (Alg-11). The doc states verbatim: *"the simulator cannot
  exist without them, and 'operational semantics' is exactly the slot they
  fill."*

The operational-semantics fields (``preconditions``, ``effect``,
``failure_modes``) are the declarative transition ``δ`` consumed by
``WorldModelSimulator.execute`` (Alg-11, steps 1 and 5) and the per-tool
failure spec that seeds the controlled stochasticity (Alg-7 / Alg-11 step 3).
The ``pattern`` field on :class:`ParamSpec` feeds the ToolACE DLV rule layer's
"parameter formats and patterns match" check (Alg-13 / Appendix B Table 4).
"""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

# The root-level seed domains K2 names verbatim
# (kimi-k2.md §3.1.1 line 262: "financial trading, software applications,
# robot control"). The reconstruction doc (§1.2 line 103) marks the list
# open-ended via ``...``; the three named values are the cited floor.
ROOT_CATEGORIES: tuple[str, ...] = (
    "financial_trading",
    "software_applications",
    "robot_control",
)


class ParamSpec(BaseModel):
    """One parameter of a :class:`ToolSpec`'s :class:`Interface`.

    Mirrors a single JSON-schema property. The ``pattern`` regex is consulted
    by the ToolACE DLV rule layer's "Function Calling Executability" aspect
    (ToolACE §2.3 / Appendix B Table 4: *"Check if all the parameter formats
    and patterns match the API definition"*).
    """

    model_config = ConfigDict(extra="forbid")

    type: str
    description: Optional[str] = None
    enum: Optional[list[str]] = None
    pattern: Optional[str] = None
    default: Any = None


class Interface(BaseModel):
    """The callable surface of a tool: parameters + required + returns.

    ``returns`` is a JSON-schema-shaped dict (e.g.
    ``{"type": "object", "properties": {...}}``) describing the success-shape
    of the tool's response payload, used by the StableToolBench-style
    response emitter (Alg-11 step 4) and the rule layer's consistency check.
    """

    model_config = ConfigDict(extra="forbid")

    parameters: dict[str, ParamSpec] = Field(default_factory=dict)
    required: list[str] = Field(default_factory=list)
    returns: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _required_subset_of_parameters(self) -> "Interface":
        unknown = [r for r in self.required if r not in self.parameters]
        if unknown:
            raise ValueError(
                f"Interface.required entries not in parameters: {unknown}"
            )
        return self


class StateMutation(BaseModel):
    """One row of a tool's declarative transition ``δ`` (Alg-11 ``apply_effect``).

    Each mutation says: *when* (``condition``, optional predicate over the
    execution namespace) to apply, *what* variable (``target_var``) to mutate
    *how* (``kind``), and the *value* (``value_expr``) to install — evaluated
    in the sandboxed namespace ``(state, args, obs, outcome)`` by
    :func:`k2_agentic.schemas.predicates.eval_value_expr`.
    """

    model_config = ConfigDict(extra="forbid")

    kind: str = Field(
        description=(
            "Mutation operator. Recognised by apply_effect: "
            "'set' | 'increment' | 'append' | 'delete'."
        )
    )
    target_var: str
    value_expr: str = Field(
        description=(
            "Expression evaluated over (state, args, obs, outcome); "
            "see predicates.eval_value_expr."
        )
    )
    condition: Optional[str] = Field(
        default=None,
        description=(
            "Optional predicate over (state, args, obs, outcome); "
            "see predicates.eval_predicate. When omitted the mutation "
            "applies unconditionally."
        ),
    )


class FailureMode(BaseModel):
    """A per-tool failure spec seeding the controlled stochasticity (Alg-1).

    ``outcome_tag`` is one of ``{"partial_failure", "edge_case"}`` — the
    non-success members of K2's verbatim trichotomy
    ``{success, partial_failure, edge_case}``
    (kimi-k2.md §3.1.1 line 272; pipeline_reconstruction.md §3.2 lines
    261–269). ``trigger_predicate`` gates when this mode fires; when it does,
    ``response_template`` supplies the outcome-conditioned directive
    (Alg-11 step 4).
    """

    model_config = ConfigDict(extra="forbid")

    outcome_tag: str = Field(
        description='"partial_failure" | "edge_case" (the non-success outcomes).'
    )
    trigger_predicate: str
    response_template: str

    @model_validator(mode="after")
    def _outcome_tag_in_non_success_set(self) -> "FailureMode":
        allowed = {"partial_failure", "edge_case"}
        if self.outcome_tag not in allowed:
            raise ValueError(
                f"FailureMode.outcome_tag must be in {sorted(allowed)}; "
                f"got {self.outcome_tag!r}"
            )
        return self


class ToolSpec(BaseModel):
    """The canonical tool specification a tool-augmented agent invokes.

    The first four fields (``name``, ``description``, ``interface`` +
    operational semantics) are exactly the ``[inf:reason]``-reconstructed
    canonical shape from ``pipeline_reconstruction.md §1.2`` lines 137–147.
    Boundary conditions (Alg-1 §Inference):

    * ``name`` MUST be a non-empty identifier — it is the cache-key component
      (Alg-11 step 2) and the rule-layer name check target (Alg-13).
    * ``interface.required`` MUST be a subset of ``interface.parameters``
      (enforced by :class:`Interface`).
    * Empty ``failure_modes`` ⇒ the tool is success-only
      (``outcome_dist`` still applies globally; per-tool ``failure_modes``
      only *refine* the directive).
    """

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    interface: Interface
    preconditions: list[str] = Field(
        default_factory=list,
        description=(
            "Predicate strings over (state, args); evaluated by "
            "predicates.eval_predicate. Alg-11 step 1 returns "
            "Obs(error='precondition_failed') with no transition if any "
            "fails."
        ),
    )
    effect: list[StateMutation] = Field(
        default_factory=list,
        description=(
            "Declarative transition δ; applied by apply_effect "
            "(Alg-11 step 5)."
        ),
    )
    failure_modes: list[FailureMode] = Field(
        default_factory=list,
        description=(
            "Per-tool failure specs. Each entry's outcome_tag is validated "
            "by FailureMode itself to be one of the non-success trichotomy "
            "members {partial_failure, edge_case}."
        ),
    )

    def to_openai_schema(self) -> dict[str, Any]:
        """Project this spec to the OpenAI function-call tool shape.

        Drops the operational-semantics fields (``preconditions`` /
        ``effect`` / ``failure_modes``) — they are executor-internal and must
        not leak into the tool description handed to the teacher model. This
        is the shape fed to ``teacher_model.generate(..., tools=[...])`` in
        Alg-12 (pipeline_reconstruction.md §3.4 line 354).

        Returns a dict of the OpenAI "function" tool form::

            {"type": "function",
             "function": {"name": ..., "description": ...,
                          "parameters": <JSON-schema>}}
        """
        properties: dict[str, Any] = {}
        for pname, pspec in self.interface.parameters.items():
            entry: dict[str, Any] = {"type": pspec.type}
            if pspec.description is not None:
                entry["description"] = pspec.description
            if pspec.enum is not None:
                entry["enum"] = pspec.enum
            if pspec.pattern is not None:
                entry["pattern"] = pspec.pattern
            if pspec.default is not None:
                entry["default"] = pspec.default
            properties[pname] = entry
        parameters_schema: dict[str, Any] = {
            "type": "object",
            "properties": properties,
            "required": list(self.interface.required),
        }
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": parameters_schema,
            },
        }
