"""Alg-13 (helper) — the rule-layer BRIDGE onto the core ToolACE-DLV rules.

The historical k2 ``stage4/rule_layer.py`` (873 lines) RETIRES onto
:class:`toolsynth.verification.rules.RuleLayer` — the canonical ToolACE-DLV
R1-R4 implementation with the NEUTRAL input contract
(:class:`toolsynth.verification.rules.RuleSample`: ``tools:
list[ToolSpec]`` + OpenAI-shaped ``messages`` + ``system_prompt``). This
module is the adapter that maps the method's own objects onto that contract:

* :func:`trajectory_to_rule_sample` — a :class:`Trajectory` (k2 ``Message``
  objects carrying typed ``ToolCall``s + ``Obs`` payloads) → the neutral
  sample: ``Message.tool_calls`` become OpenAI ``tool_calls`` entries
  (``arguments`` as a JSON string), ``tool``-role messages become
  ``{"role": "tool", "content": ..., "tool_call_id": ...}``, and the repo
  (``name → ToolSpec``) becomes the sample's tool list.
* :func:`rule_layer` — the DUAL-ARITY entry point the historical module
  exposed, serving BOTH callers:

  - **Alg-5 single-shot** (``synthesize_tools``'s ``rule_checker``
    callable): a bare :class:`ToolSpec` is gated on the SPEC-LEVEL aspects
    only — R1 (API Definition Clarity) + R2's self-consistency — exactly the
    historical split (aspects 3/4 are dialog-level and undefined without a
    dialog; the core ``RuleLayer.verify`` would additionally fail R4.3's
    "dialog is empty" check on a spec-only sample, so the spec form composes
    R1 + vacuous R2 directly instead of running the full four-aspect
    cascade).
  - **Alg-13 trajectory-level** (``rejection_sample``): the full core
    R1-R4 cascade over the bridged sample. NOTE the deliberate strictening
    vs the historical k2 rule layer: with the repo attached, core R2 runs
    the REAL required/pattern executability checks (the historical layer
    degraded to a name-in-tool-list check when no spec index was attached),
    and R1 runs over every repo tool referenced by the sample's tool list.

Mapping details (``Message`` → OpenAI dict):

* ``system`` / ``user`` turns → ``{"role", "content"}``.
* ``assistant`` turns → ``{"role", "content", "tool_calls": [{"id",
  "type": "function", "function": {"name", "arguments": <json str>}}]}``
  (the ``arguments`` JSON string is the OpenAI wire form; the core R2
  parses it back before the required/pattern checks).
* ``tool`` turns → ``{"role": "tool", "content": <rendered observation>,
  "tool_call_id": <originating ToolCall.id>}``. The rendered content is the
  same string the rollout stored (``Message.content`` — the
  ``_obs_to_tool_message`` rendering); the ``Obs`` payload itself has no
  neutral-slot equivalent and stays on the ``Message``.
"""

from __future__ import annotations

import json
from typing import Any, Mapping, Optional, Union

from toolsynth.schemas.tool_spec import ToolSpec
from toolsynth.schemas.trajectory import Trajectory
from toolsynth.verification.rules import RuleLayer, RuleSample
from toolsynth.verification.rules import api_definition, executability
from toolsynth.verification.verdicts import Verdict

#: The dual-arity input the historical ``rule_layer(obj)`` accepted.
RuleLayerInput = Union[ToolSpec, Trajectory]


def message_to_openai(message: Any) -> dict[str, Any]:
    """Map one k2 :class:`~toolsynth.schemas.trajectory.Message` to the
    neutral OpenAI-shaped dict the core rule layer consumes."""
    out: dict[str, Any] = {"role": message.role, "content": message.content}
    if message.tool_calls:
        out["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.tool,
                    "arguments": json.dumps(tc.args, default=str, sort_keys=True),
                },
            }
            for tc in message.tool_calls
        ]
    if message.tool_call_id is not None:
        out["tool_call_id"] = message.tool_call_id
    return out


def trajectory_to_rule_sample(
    traj: Trajectory,
    repo_indexed: Optional[Mapping[str, ToolSpec]] = None,
) -> RuleSample:
    """Map a :class:`Trajectory` (+ repo index) onto the neutral RuleSample."""
    messages = [message_to_openai(m) for m in traj.messages]
    system_prompt = ""
    for m in traj.messages:
        if m.role == "system":
            system_prompt = m.content
            break
    tools = list(repo_indexed.values()) if repo_indexed else []
    return RuleSample(tools=tools, messages=messages, system_prompt=system_prompt)


def verify_trajectory(
    traj: Trajectory,
    repo_indexed: Optional[Mapping[str, ToolSpec]] = None,
    **layer_kwargs: Any,
) -> Verdict:
    """Run the full core R1-R4 cascade over one bridged trajectory."""
    layer = RuleLayer(**layer_kwargs)
    return layer.verify(trajectory_to_rule_sample(traj, repo_indexed))


def verify_spec(spec: ToolSpec) -> Verdict:
    """Alg-5 single-shot form — spec-level aspects only (R1 + vacuous R2).

    Composes the core rule modules directly instead of ``RuleLayer.verify``
    because the full cascade's R4.3 ("dialog is empty") would fail a
    spec-only sample; the historical dual-arity split ran aspects 1-2 only
    on the single-shot form.
    """
    verdicts = [api_definition.check(spec)]
    # R2 over an empty dialog is vacuous per-call; the spec's own
    # self-consistency (required ⊆ parameters) is R1's JSON-Schema
    # compliance check above — kept as the single-shot executability gate,
    # exactly the historical ``check_executability(spec)`` reading.
    verdicts.extend(executability.check([spec], []))
    return Verdict(passed=all(v.passed for v in verdicts), rule_verdicts=verdicts, aspect_verdicts=[])


def rule_layer(
    obj: RuleLayerInput,
    repo_indexed: Optional[Mapping[str, ToolSpec]] = None,
    **layer_kwargs: Any,
) -> bool:
    """Return True iff ``obj`` passes the ToolACE-DLV rule layer.

    Dual arity (the historical contract): a :class:`ToolSpec` takes the
    single-shot (Alg-5) form; a :class:`Trajectory` takes the
    trajectory-level (Alg-13) form. ``repo_indexed`` (the Alg-14
    ``name → ToolSpec`` map) attaches the repo so the trajectory form runs
    the full required/pattern executability checks.
    """
    if isinstance(obj, ToolSpec):
        return verify_spec(obj).passed
    if isinstance(obj, Trajectory):
        return verify_trajectory(obj, repo_indexed, **layer_kwargs).passed
    raise TypeError(
        f"rule_layer: expected ToolSpec or Trajectory; got {type(obj).__name__}"
    )


__all__ = [
    "RuleLayerInput",
    "message_to_openai",
    "trajectory_to_rule_sample",
    "verify_spec",
    "verify_trajectory",
    "rule_layer",
]
