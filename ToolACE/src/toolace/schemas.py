"""Typed data containers shared across the ToolACE pipeline.

This module defines the in-memory representation of every artifact that flows
between the ``Alg-1`` (TSS), ``Alg-2``/``Alg-3``/``Alg-4`` (SDG), and
``Alg-5``/``Alg-6`` (DLV) algorithms:

* :class:`ApiDef` -- one synthesized or real API definition (Alg-1 output;
  consumed by Alg-2, Alg-5, Alg-6).
* :class:`ToolCall` -- one assistant-issued tool invocation (Alg-2; checked by
  Alg-5 R2 and Alg-6 M2/M4).
* :class:`Turn` -- one dialog turn (Alg-2; checked by Alg-5 R3/R4).
* :class:`DialogSample` -- one multi-turn dialog + its tool list + system
  prompt + the complexity guidance Alg-3 attaches (Alg-2 output; Alg-3 input;
  Alg-5/Alg-6 input).
* :class:`ComplexityGuidance` -- the loss/range guidance Alg-3 emits and Alg-4
  consumes.
* :class:`AssistantAction` -- the 4-action decision space of the Alg-2 assistant
  agent (union of :class:`CallAPI`, :class:`AskInfo`, :class:`Summarize`,
  :class:`NoToolAnswer`).
* :class:`Verdict`, :class:`AspectVerdict`, :class:`RuleVerdict` -- the outputs
  of the Alg-5 rule checker and the Alg-6 model verifier.

Each container is a ``dataclass`` with ``to_json``/``from_json`` round-tripping
through JSON-serializable dicts (the ``parameters``/``returns`` JSON Schemas
and the ``arguments`` parameter objects are passed through unchanged, since
they are already JSON). These types are pure data; they realize no algorithm.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Optional, Union


# ---------------------------------------------------------------------------
# API definition (Alg-1 output; consumed by Alg-2 / Alg-5 / Alg-6)
# ---------------------------------------------------------------------------


@dataclass
class ApiDef:
    """One API definition produced or collected by TSS (Alg-1).

    The five fields are exactly the ``NECESSARY_API_FIELDS`` the Alg-5 R1 rule
    checks ("contains all necessary fields", paper.md Sec. B line 296):
    ``name``, ``description``, ``parameters`` (a JSON Schema, possibly with
    nested ``type: array`` items that are themselves ``array``/``object`` --
    Sec. 2.1 line 60), ``required`` (the list of required parameter names), and
    ``returns`` (a JSON Schema describing the return value).
    """

    name: str
    description: str
    parameters: dict
    required: list[str]
    returns: dict
    # Optional metadata: diversity level recorded at synthesis time (number of
    # context-tree nodes this API covers, Sec. 2.1 line 56) so downstream
    # diversity stratification (Sec. 3.3.3) is possible. ``None`` for real APIs.
    diversity_level: Optional[int] = None

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, data: dict) -> "ApiDef":
        return cls(
            name=data["name"],
            description=data["description"],
            parameters=dict(data.get("parameters") or {}),
            required=list(data.get("required") or []),
            returns=dict(data.get("returns") or {}),
            diversity_level=data.get("diversity_level"),
        )


# ---------------------------------------------------------------------------
# Tool call + dialog turns (Alg-2; checked by Alg-5 R2/R3/R4, Alg-6 M2/M4)
# ---------------------------------------------------------------------------


@dataclass
class ToolCall:
    """One assistant-issued tool invocation.

    ``api_name`` must match a name in the dialog's ``api_pool_subset`` (Alg-5
    R2.1 -- "API name is in the tool list", Sec. B line 296). ``arguments`` is
    the parameter object the assistant bound; it is checked against the matched
    API's ``required`` (R2.2) and ``parameters`` schema (R2.3) including nested
    list-of-lists / list-of-dicts types (Sec. 2.1 line 60).
    """

    api_name: str
    arguments: dict

    def to_json(self) -> dict:
        return {"api_name": self.api_name, "arguments": self.arguments}

    @classmethod
    def from_json(cls, data: dict) -> "ToolCall":
        return cls(api_name=data["api_name"], arguments=dict(data.get("arguments") or {}))


@dataclass
class Turn:
    """One dialog turn (Alg-2 output).

    ``role`` is one of ``user`` / ``assistant`` / ``tool``. ``content`` carries
    the natural-language text of the turn. ``tool_calls`` is present on
    assistant turns that call APIs (the 4-action "call the APIs" branch, Sec.
    2.2.1 line 72); ``tool_responses`` is present on tool turns (the simulated
    execution results the tool agent emitted, Sec. 2.2.1 line 72). The Alg-5
    necessary-fields rule (R3.1) checks that ``role`` and ``content`` are always
    present and that the optional fields appear only on the right roles.
    """

    role: str
    content: str
    tool_calls: Optional[list[ToolCall]] = None
    tool_responses: Optional[list[dict]] = None

    def to_json(self) -> dict:
        out: dict = {"role": self.role, "content": self.content}
        if self.tool_calls is not None:
            out["tool_calls"] = [tc.to_json() for tc in self.tool_calls]
        if self.tool_responses is not None:
            out["tool_responses"] = self.tool_responses
        return out

    @classmethod
    def from_json(cls, data: dict) -> "Turn":
        tool_calls = None
        if data.get("tool_calls") is not None:
            tool_calls = [ToolCall.from_json(tc) for tc in data["tool_calls"]]
        tool_responses = None
        if data.get("tool_responses") is not None:
            tool_responses = list(data["tool_responses"])
        return cls(
            role=data["role"],
            content=data.get("content") or "",
            tool_calls=tool_calls,
            tool_responses=tool_responses,
        )


@dataclass
class DialogSample:
    """One multi-turn dialog plus its surrounding context.

    ``api_pool_subset`` is the per-dialog tool list ("one or more API candidates
    are sampled", Sec. 2.2.1 line 72). ``system_prompt`` is the constraint-
    declaring prompt the rule checker's R4.2 checks against (Sec. B line 296).
    ``dialog`` is the ordered list of :class:`Turn` objects. ``dialog_type`` is
    one of the four Sec. 2.2.1 line 70 types (``single`` / ``parallel`` /
    ``dependent`` / ``non_tool_use``). ``guidance`` carries the final Alg-3
    complexity result attached to this sample so downstream complexity
    stratification (Sec. 3.3.2 line 163) is possible.
    """

    api_pool_subset: list[ApiDef]
    system_prompt: str
    dialog: list[Turn]
    dialog_type: str
    guidance: Optional["ComplexityGuidance"] = None

    def to_json(self) -> dict:
        return {
            "api_pool_subset": [a.to_json() for a in self.api_pool_subset],
            "system_prompt": self.system_prompt,
            "dialog": [t.to_json() for t in self.dialog],
            "dialog_type": self.dialog_type,
            "guidance": self.guidance.to_json() if self.guidance is not None else None,
        }

    @classmethod
    def from_json(cls, data: dict) -> "DialogSample":
        guidance = None
        if data.get("guidance") is not None:
            guidance = ComplexityGuidance.from_json(data["guidance"])
        return cls(
            api_pool_subset=[ApiDef.from_json(a) for a in data.get("api_pool_subset") or []],
            system_prompt=data.get("system_prompt") or "",
            dialog=[Turn.from_json(t) for t in data.get("dialog") or []],
            dialog_type=data["dialog_type"],
            guidance=guidance,
        )


# ---------------------------------------------------------------------------
# Complexity guidance (Alg-3 output; Alg-4 input)
# ---------------------------------------------------------------------------


@dataclass
class ComplexityGuidance:
    """The guidance Alg-3 emits to Alg-4 / Alg-2 (paper.md Sec. 2.2.2 line 102).

    ``loss`` is the per-sample complexity ``H_M(x, y)`` from Eq. (1) (or ``None``
    when ``n_y == 0`` -- Eq. (1) is undefined there and the sample is skipped,
    Sec. 2.2.2 lines 82-84). ``range`` is the calibrated suitable complexity
    range ``(lower_bound, upper_bound)`` from Step C5. ``in_range`` /
    ``too_simple`` / ``too_complex`` flag the loss's position relative to the
    range and are exactly what Alg-4 reads to decide ``more_complex`` vs.
    ``simpler`` vs. ``hold`` (Sec. 2.2.3 line 106).
    """

    loss: Optional[float]
    in_range: bool
    too_simple: bool
    too_complex: bool
    range: tuple[float, float]

    def to_json(self) -> dict:
        return {
            "loss": self.loss,
            "in_range": self.in_range,
            "too_simple": self.too_simple,
            "too_complex": self.too_complex,
            "range": list(self.range),
        }

    @classmethod
    def from_json(cls, data: dict) -> "ComplexityGuidance":
        rng = data.get("range")
        range_tuple = (float(rng[0]), float(rng[1])) if isinstance(rng, (list, tuple)) else (0.0, 0.0)
        loss = data.get("loss")
        return cls(
            loss=float(loss) if loss is not None else None,
            in_range=bool(data.get("in_range", False)),
            too_simple=bool(data.get("too_simple", False)),
            too_complex=bool(data.get("too_complex", False)),
            range=range_tuple,
        )


# ---------------------------------------------------------------------------
# Assistant action space (Alg-2 assistant decision, Sec. 2.2.1 line 72)
# ---------------------------------------------------------------------------


@dataclass
class CallAPI:
    """Action: call the APIs (one or more :class:`ToolCall` objects)."""

    tool_calls: list[ToolCall]

    def to_json(self) -> dict:
        return {"action": "call_api", "tool_calls": [tc.to_json() for tc in self.tool_calls]}

    @classmethod
    def from_json(cls, data: dict) -> "CallAPI":
        return cls(tool_calls=[ToolCall.from_json(tc) for tc in data.get("tool_calls") or []])


@dataclass
class AskInfo:
    """Action: request further information (a user-facing clarifying question)."""

    question: str

    def to_json(self) -> dict:
        return {"action": "ask_info", "question": self.question}

    @classmethod
    def from_json(cls, data: dict) -> "AskInfo":
        return cls(question=data.get("question") or "")


@dataclass
class Summarize:
    """Action: summarize the tool feedback (a natural-language summary)."""

    summary: str

    def to_json(self) -> dict:
        return {"action": "summarize", "summary": self.summary}

    @classmethod
    def from_json(cls, data: dict) -> "Summarize":
        return cls(summary=data.get("summary") or "")


@dataclass
class NoToolAnswer:
    """Action: provide a non-tool-use answer (no tool call)."""

    answer: str

    def to_json(self) -> dict:
        return {"action": "no_tool_answer", "answer": self.answer}

    @classmethod
    def from_json(cls, data: dict) -> "NoToolAnswer":
        return cls(answer=data.get("answer") or "")


# The 4-action union of the Alg-2 assistant decision space (paper.md Sec. 2.2.1
# line 72: "calling the APIs, requesting further information, summarizing the
# tool feedback, and providing non-tool-use answers").
AssistantAction = Union[CallAPI, AskInfo, Summarize, NoToolAnswer]


def action_to_json(action: AssistantAction) -> dict:
    """Serialize any :data:`AssistantAction` variant to a JSON-safe dict."""
    return action.to_json()


def action_from_json(data: dict) -> AssistantAction:
    """Deserialize a JSON dict back to the matching :data:`AssistantAction` variant."""
    tag = data.get("action")
    if tag == "call_api":
        return CallAPI.from_json(data)
    if tag == "ask_info":
        return AskInfo.from_json(data)
    if tag == "summarize":
        return Summarize.from_json(data)
    if tag == "no_tool_answer":
        return NoToolAnswer.from_json(data)
    raise ValueError(f"Unknown AssistantAction tag: {tag!r}")


# ---------------------------------------------------------------------------
# Verification verdicts (Alg-5 / Alg-6 output)
# ---------------------------------------------------------------------------


@dataclass
class RuleVerdict:
    """Result of one Alg-5 rule (R1.x / R2.x / R3.x / R4.x) on one sample.

    ``passed`` is False when the rule fires. ``aspect`` is the rule aspect name
    (e.g. ``"api_definition_clarity"``). ``rule`` is the specific rule id (e.g.
    ``"R1.1"``). ``detail`` is a human-readable explanation of the violation
    (empty when the rule passed).
    """

    aspect: str
    rule: str
    passed: bool
    detail: str = ""

    def to_json(self) -> dict:
        return {
            "aspect": self.aspect,
            "rule": self.rule,
            "passed": self.passed,
            "detail": self.detail,
        }

    @classmethod
    def from_json(cls, data: dict) -> "RuleVerdict":
        return cls(
            aspect=data.get("aspect") or "",
            rule=data.get("rule") or "",
            passed=bool(data.get("passed", False)),
            detail=data.get("detail") or "",
        )


@dataclass
class AspectVerdict:
    """Result of one Alg-6 expert aspect (Hallucination / Consistency / Tool
    Response / Auxiliary) on one sample.

    ``passed`` is False when the aspect flags the sample. ``aspect`` is the
    aspect name (e.g. ``"hallucination"``). ``reason`` carries the expert
    agent's explanation (or a rule-based note for the auxiliary aspect).
    """

    aspect: str
    passed: bool
    reason: str = ""

    def to_json(self) -> dict:
        return {"aspect": self.aspect, "passed": self.passed, "reason": self.reason}

    @classmethod
    def from_json(cls, data: dict) -> "AspectVerdict":
        return cls(
            aspect=data.get("aspect") or "",
            passed=bool(data.get("passed", False)),
            reason=data.get("reason") or "",
        )


@dataclass
class Verdict:
    """Aggregate verification verdict for one :class:`DialogSample`.

    ``passed`` is the overall pass/fail -- conjunctive under the default Alg-6
    ``VERIFIER_AGGREGATION`` (all aspects must pass) and additionally requires
    every Alg-5 rule to have passed. ``rule_verdicts`` collects the Alg-5
    per-rule results; ``aspect_verdicts`` collects the Alg-6 per-aspect results.
    A sample with any violation is dropped from the dataset (Sec. 2.3 line 110).
    """

    passed: bool
    rule_verdicts: list[RuleVerdict] = field(default_factory=list)
    aspect_verdicts: list[AspectVerdict] = field(default_factory=list)

    def to_json(self) -> dict:
        return {
            "passed": self.passed,
            "rule_verdicts": [rv.to_json() for rv in self.rule_verdicts],
            "aspect_verdicts": [av.to_json() for av in self.aspect_verdicts],
        }

    @classmethod
    def from_json(cls, data: dict) -> "Verdict":
        return cls(
            passed=bool(data.get("passed", False)),
            rule_verdicts=[RuleVerdict.from_json(rv) for rv in data.get("rule_verdicts") or []],
            aspect_verdicts=[AspectVerdict.from_json(av) for av in data.get("aspect_verdicts") or []],
        )


# ---------------------------------------------------------------------------
# JSON-string helpers (write-through-disk convenience for api_pool_io)
# ---------------------------------------------------------------------------


def dumps_json(obj: Any) -> str:
    """Serialize a JSON-safe object (list/dict of :meth:`to_json` results)."""
    return json.dumps(obj, ensure_ascii=False)


def loads_json(text: str) -> Any:
    """Parse a JSON string produced by :func:`dumps_json`."""
    return json.loads(text)
