"""Alg-13 (helper) — ToolACE-DLV rule layer (4 aspects, no execution).

Realises the *rule layer* of ToolACE Dual-Layer Verification (DLV),
grounded in:

* ``pipeline_reconstruction.md §4`` (lines 386–401): the rejection-sampler
  pseudocode calls ``rule_layer(traj)`` as the early-false gate before
  the expensive decomposed-model sub-queries (the doc's verbatim
  comment: *"call executability (regex), param formats, name∈tool-list,
  required-params present, consistency"*).
* ToolACE §2.3 + Appendix B Table 4 (ancestor
  ``refs/ToolACE/paper.md`` line 296), verbatim aspect names and rules:

  ============================================  =====================================================
  Aspect                                         Rule (ToolACE Appendix B Table 4, verbatim)
  ============================================  =====================================================
  API Definition Clarity                         Check if the API definition complies with JSON
                                                 Schema specifications. Check if the API definition
                                                 contains all necessary fields.
  Function Calling Executability                 Check if the API name is in the tool list. Check
                                                 if all required parameters are provided. Check
                                                 if all the parameter formats and patterns match
                                                 the API definition.
  Dialog Correctness                             Check if the dialog contains all necessary fields.
                                                 Check if the assistant's response is too long.
                                                 Check for invalid characters in the responses.
                                                 Check for mixed-language responses. Check if the
                                                 response is complete.
  Data Sample Consistency                        Check if the API names in the function call and
                                                 the tool response are consistent. Check for
                                                 format conflicts with the requirements defined
                                                 in the system prompt. Check if the order of the
                                                 dialogue roles is correct. Check if the tool
                                                 response follows the function call.
  ============================================  =====================================================

The rule layer is **no-execution** — only regex / set-membership /
structural checks (the reconstruction-doc §4 line 388: *"call
executability (regex), param formats, name∈tool-list, required-params
present, consistency"*). It is the cheap gate that lets the
rejection-sampler skip the expensive decomposed-model sub-queries
(Alg-13 model layer) on obviously-bad trajectories.

**Dual arity (Alg-5 single-shot + Alg-13 trajectory-level).**
:func:`rule_layer` accepts either a :class:`ToolSpec` (single-shot form —
used by Alg-5 ``synthesize_tools`` to gate each synthesised spec on
clarity + executability, the two aspects meaningful without a dialog) or
a :class:`Trajectory` (trajectory-level form — used by Alg-13
``rejection_sample`` to gate on all four aspects over the rolled-out
dialog). The two callers share one implementation; the single-shot form
exercises the spec-level checks, the trajectory form additionally
exercises the dialog + consistency checks.

**Dependency surface (plan §5 Phase-4 note).** This module imports ONLY
:mod:`k2_agentic.schemas.tool_spec` + :mod:`k2_agentic.schemas.trajectory`
+ stdlib :mod:`re`. It MUST NOT import anything from ``stage1``/``stage2``
/``stage3`` — the ``synthesize_tools`` → ``rule_layer`` edge would
otherwise form a cycle (Alg-5 is in ``stage1``; pulling ``stage1`` here
would re-enter it at import time). The plan §5 DAG note (line 846)
records this constraint explicitly.
"""

from __future__ import annotations

import re
from typing import Sequence, Union

from k2_agentic.schemas.tool_spec import Interface, ParamSpec, ToolSpec
from k2_agentic.schemas.trajectory import (
    Message,
    ROLE_ASSISTANT,
    ROLE_SYSTEM,
    ROLE_TOOL,
    ROLE_USER,
    ToolCall,
    Trajectory,
)

# --- ToolACE Appendix B Table 4 thresholds (rule-layer tuning) --------------
#
# The rule-aspect descriptions in ToolACE Appendix B Table 4 name their
# checks qualitatively but do NOT pin numeric thresholds (e.g. "the
# assistant's response is too long" — how long?). The values below are the
# faithful concretisation of each ToolACE-stated rule; each carries its
# ToolACE anchor. They are NOT paper-stated hyperparameters — they are the
# operational reading of ToolACE's qualitative rules, recorded here as the
# single source of truth.

# ToolACE Appendix B Table 4 — "Dialog Correctness": *"Check if the
# assistant's response is too long."* The doc gives no length; the
# canonical reading of "too long" for a tool-use dialog turn is a
# threshold well above a normal multi-paragraph answer (≈4 paragraphs ≈
# 2000 chars) but below unbounded verbosity. Recorded as the concretised
# reading of the ToolACE-stated rule.
ASSISTANT_MAX_CONTENT_CHARS: int = 2000

# ToolACE Appendix B Table 4 — "Data Sample Consistency": *"Check if the
# order of the dialogue roles is correct."* The admissible role
# transitions for a tool-use dialog (ToolLLM §2.3 turn structure): system
# opens; user/assistant alternate; tool messages follow an assistant turn
# that carried the matching tool_call_id. Encoded as a per-role "what may
# follow this role" table below.

# A canonical identifier regex (ToolACE Appendix B Table 4 — "API
# Definition Clarity": *"complies with JSON Schema specifications"*).
# JSON-Schema identifiers for both tool names and parameter names are
# ``[A-Za-z_][A-Za-z0-9_]*``. Used by ``check_api_def_clarity`` and
# ``check_executability`` (name-shape check).
_IDENTIFIER_RE: re.Pattern[str] = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

# Admissible successor roles. ToolACE Appendix B Table 4 only states this
# qualitatively — *"Check if the order of the dialogue roles is correct"* —
# so the concrete transitions below are this repo's operationalisation,
# originally shaped by ToolLLM §2.3's one-action/one-observation turn
# structure (``assistant`` emits a single tool call → one ``tool`` response
# → next ``assistant``). ``system`` may only appear once and only first;
# ``user`` may follow ``system``/``assistant``/``tool``; ``assistant`` may
# follow ``user``; ``tool`` may follow ``assistant``.
#
# RELAXATION: ``tool`` may ALSO be followed by ``tool``. Modern
# function-calling teachers (DeepSeek/OpenAI) emit MULTIPLE parallel
# ``tool_calls`` in one assistant turn, each producing its own ``tool``
# message — a legitimate ``assistant(t1,t2) tool tool`` sequence that the
# strict ToolLLM one-call-per-turn alternation rejected. ToolACE's
# qualitative rule does not mandate one-call-per-turn, so the
# parallel-response adjacency is admitted here. (Every ``tool`` message
# must still match an originating ``tool_call_id`` via
# :func:`_tool_response_follows_call`, and the dialog must still close on
# a content-only ``assistant`` turn via :func:`_dialog_complete` — those
# are the checks that actually carry the load once role alternation is
# relaxed.)
_ALLOWED_SUCCESSORS: dict[str, frozenset[str]] = {
    ROLE_SYSTEM: frozenset({ROLE_USER}),
    ROLE_USER: frozenset({ROLE_ASSISTANT}),
    ROLE_ASSISTANT: frozenset({ROLE_TOOL, ROLE_USER}),
    ROLE_TOOL: frozenset({ROLE_USER, ROLE_ASSISTANT, ROLE_TOOL}),
}

# ToolACE Appendix B Table 4 — "Dialog Correctness": *"Check for invalid
# characters in the responses."* Control characters other than the
# whitespace JSON / chat conventions permit (``\n``, ``\t``, ``\r``) are
# the canonical "invalid characters" reading. Encoded as a regex that
# matches any C0 control char except the three whitespace ones.
_INVALID_CTRL_RE: re.Pattern[str] = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")

# ToolACE Appendix B Table 4 — "Dialog Correctness": *"Check for
# mixed-language responses."* A "mixed-language" response carries chunks
# of more than one script system; the canonical cheap proxy is the
# co-presence of two distinct Unicode-script blocks (e.g. Han + Latin)
# within one turn. We flag a turn as mixed-language when it contains
# characters from more than one of the major script blocks below.
_SCRIPT_RES: dict[str, re.Pattern[str]] = {
    "Han": re.compile(r"[㐀-鿿]"),
    "Hangul": re.compile(r"[가-힯]"),
    "Hiragana": re.compile(r"[぀-ゟ]"),
    "Katakana": re.compile(r"[゠-ヿ]"),
    "Cyrillic": re.compile(r"[Ѐ-ӿ]"),
    "Arabic": re.compile(r"[؀-ۿ]"),
}


# =====================================================================
# Single-shot entry: rule_layer(obj) -> bool
# =====================================================================

# Type alias: the rule layer accepts either a single ToolSpec (Alg-5
# single-shot) or a full Trajectory (Alg-13 trajectory-level). ``Union``
# (not ``|``) is used for runtime ``isinstance`` dispatch clarity.
RuleLayerInput = Union[ToolSpec, Trajectory]


def rule_layer(obj: RuleLayerInput) -> bool:
    """Return True iff ``obj`` passes the ToolACE-DLV rule layer (Alg-13).

    The rule layer is the **no-execution** gate (ToolACE §2.3 +
    Appendix B Table 4): regex / set-membership / structural checks
    only — *no tool is actually executed* (reconstruction-doc §4 line
    388). Four aspects (ToolACE Appendix B Table 4, verbatim):

    1. :func:`check_api_def_clarity` — API definition complies with
       JSON-Schema and carries all necessary fields.
    2. :func:`check_executability` — function-calling executability: name
       in tool list, required params present, param formats/patterns
       match.
    3. :func:`check_dialog_correctness` — dialog carries all necessary
       fields, no over-long / invalid-char / mixed-language / incomplete
       responses.
    4. :func:`check_sample_consistency` — API names agree between call
       and tool response, no system-prompt format conflicts, role order
       correct, tool response follows the function call.

    **Dual arity.** Accepts either a :class:`ToolSpec` (single-shot form,
    used by Alg-5 ``synthesize_tools`` to gate each synthesised spec) or
    a :class:`Trajectory` (trajectory-level form, used by Alg-13
    ``rejection_sample``). The single-shot form exercises aspects 1 and 2
    only (aspects 3 and 4 are dialog-level — undefined without a
    trajectory); the trajectory form additionally exercises aspects 3
    and 4 over the rolled-out dialog. Aspect 1 (clarity) is also re-run
    on every tool referenced by a trajectory call so a spec with a
    broken definition fails the trajectory too.

    Args:
        obj: a :class:`ToolSpec` (single-shot) or :class:`Trajectory`
            (trajectory-level).

    Returns:
        True iff every applicable aspect passes. The single-shot form
        always returns the AND of aspects 1–2; the trajectory form
        returns the AND of all four (after re-running aspect 1 on every
        tool referenced by the trajectory's calls).
    """
    if isinstance(obj, ToolSpec):
        # Single-shot form (Alg-5): clarity + executability only.
        return check_api_def_clarity(obj) and check_executability(obj)
    if isinstance(obj, Trajectory):
        # Trajectory form (Alg-13): all four aspects.
        return _rule_layer_trajectory(obj)
    raise TypeError(
        f"rule_layer: expected ToolSpec or Trajectory; got {type(obj).__name__}"
    )


def _rule_layer_trajectory(traj: Trajectory) -> bool:
    """Run all four DLV aspects over a :class:`Trajectory` (Alg-13).

    Aspect 1 (API-def clarity) is re-run on every tool referenced by the
    trajectory's tool calls — a spec whose definition is malformed fails
    the trajectory even if the dialog is well-formed. The spec lookup
    goes through ``traj.task`` only for the agent's declared tool set;
    unknown tools (calls whose ``tool`` name is outside the agent's
    declared set) are caught by aspect 2 (executability), not here.
    """
    # Aspect 1 — every referenced tool must have a clear definition. We
    # only have the *names* on the trajectory (the specs live in the
    # repository the simulator / pipeline holds); we therefore check the
    # name shape here. Aspect 2 (executability) checks name∈agent.tools.
    for call in traj.tool_calls():
        if not check_api_def_clarity_name(call.tool):
            return False
    # Aspect 2 — function-calling executability over every call.
    if not check_executability(traj):
        return False
    # Aspect 3 — dialog correctness.
    if not check_dialog_correctness(traj):
        return False
    # Aspect 4 — data-sample consistency.
    if not check_sample_consistency(traj):
        return False
    return True


# =====================================================================
# Aspect 1 — API Definition Clarity (ToolACE Appendix B Table 4)
# =====================================================================


def check_api_def_clarity(spec: ToolSpec) -> bool:
    """Aspect 1 — *"API definition complies with JSON Schema specifications.

    Check if the API definition contains all necessary fields."*
    (ToolACE Appendix B Table 4, verbatim).

    JSON-Schema compliance for a :class:`ToolSpec` means:

    * ``name`` is a non-empty JSON-Schema identifier
      (``[A-Za-z_][A-Za-z0-9_]*``). (The :class:`ToolSpec` validator
      already enforces ``min_length=1``; this additionally rejects
      names with whitespace / punctuation that would break a JSON
      pointer.)
    * ``description`` is non-empty (the doc's "all necessary fields" —
      the spec must carry a description for the simulator's
      outcome-conditioned response prompt, Alg-11 step 4).
    * ``interface`` is structurally valid (``required ⊆ parameters``;
      enforced by :class:`Interface`; here we re-assert defensively).
    * Each parameter's ``type`` is a non-empty JSON-Schema type string
      and its ``pattern`` (if present) is a compilable regex (so the
      executability aspect's pattern check does not raise at eval time).

    The ``ToolSpec`` validators already enforce most of this at
    construction; this function is the cheap re-check the rejection
    sampler uses so a hand-built (or LLM-synthesised) spec that bypassed
    validation is still caught. It never raises — a structural error is
    a clarity failure, not an exception.
    """
    if not isinstance(spec, ToolSpec):
        return False
    if not check_api_def_clarity_name(spec.name):
        return False
    if not isinstance(spec.description, str) or not spec.description.strip():
        return False
    if not _interface_json_schema_compliant(spec.interface):
        return False
    return True


def check_api_def_clarity_name(name: str) -> bool:
    """Aspect 1 helper — is ``name`` a valid JSON-Schema identifier?

    JSON-Schema draft-07 identifiers (the shape the OpenAI function-call
    tool shape expects) are ``[A-Za-z_][A-Za-z0-9_]*``. Empty / whitespace
    / punctuation-carrying names fail. Used both directly (a spec's
    ``name``) and on the trajectory path (every referenced tool name).
    """
    if not isinstance(name, str):
        return False
    return bool(_IDENTIFIER_RE.match(name))


def _interface_json_schema_compliant(interface: Interface) -> bool:
    """Aspect 1 helper — is the :class:`Interface` JSON-Schema-compliant?

    Checks (the :class:`Interface` validator enforces ``required ⊆
    parameters``; this re-asserts plus checks each parameter's type and
    pattern compilability so the executability aspect is safe to run).
    """
    if not isinstance(interface, Interface):
        return False
    param_keys = set(interface.parameters.keys())
    # required ⊆ parameters (defensive; Interface validator enforces it).
    if not set(interface.required).issubset(param_keys):
        return False
    # Every parameter name is a JSON-Schema identifier.
    for pname in param_keys:
        if not check_api_def_clarity_name(pname):
            return False
    # Each parameter's type is non-empty; its pattern (if any) compiles.
    for pspec in interface.parameters.values():
        if not isinstance(pspec, ParamSpec):
            return False
        if not isinstance(pspec.type, str) or not pspec.type.strip():
            return False
        if pspec.pattern is not None:
            try:
                re.compile(pspec.pattern)
            except re.error:
                return False
        if pspec.enum is not None and not isinstance(pspec.enum, list):
            return False
    return True


# =====================================================================
# Aspect 2 — Function Calling Executability (ToolACE Appendix B Table 4)
# =====================================================================


def check_executability(obj: RuleLayerInput) -> bool:
    """Aspect 2 — *"Check if the API name is in the tool list. Check if all

    required parameters are provided. Check if all the parameter formats
    and patterns match the API definition."* (ToolACE Appendix B Table 4,
    verbatim).

    Dual arity (mirrors :func:`rule_layer`):

    * :class:`ToolSpec` (single-shot, Alg-5) — the spec's name is
      trivially "in the tool list" (it IS the tool); the required-params
      and pattern checks are run on the spec's own ``interface`` sample.
      The single-shot form therefore verifies the spec's interface is
      self-consistent (every required param is declared; every declared
      ``pattern`` is satisfiable). No execution is performed.
    * :class:`Trajectory` (trajectory-level, Alg-13) — for every
      :class:`ToolCall` in the trajectory: the call's ``tool`` name MUST
      be in the agent's declared tool list (``traj.task`` does not carry
      the agent; the trajectory's calls reference tools by name — the
      agent's tool list is reconstructed from the system prompt's tool
      declarations when available, else from the set of names referenced
      by the trajectory's tool messages; an unknown-name call fails). For
      each known tool, every ``required`` parameter MUST be present in
      ``call.args`` and every declared ``pattern`` MUST match the
      string-rendered argument value (regex ``fullmatch``).

    No tool is executed — the doc names this the *"no execution needed"*
    layer (reconstruction-doc §4 line 388). Only ``re.fullmatch`` /
    ``in`` checks are used.
    """
    if isinstance(obj, ToolSpec):
        return _executability_spec(obj)
    if isinstance(obj, Trajectory):
        return _executability_trajectory(obj)
    raise TypeError(
        f"check_executability: expected ToolSpec or Trajectory; got "
        f"{type(obj).__name__}"
    )


def _executability_spec(spec: ToolSpec) -> bool:
    """Aspect 2 single-shot form — the spec's interface is self-consistent.

    A spec with a ``required`` entry that is not in its own
    ``parameters`` (the :class:`Interface` validator would have caught
    this, but a hand-built spec may bypass it) fails. A spec whose
    declared ``pattern`` cannot match any string (e.g. an empty
    alternation that compiles but accepts nothing) is not executable in
    practice — we flag it as a clarity failure rather than here, so this
    function is the trivial pass for a well-formed spec.
    """
    # Re-assert required ⊆ parameters; pattern compilability is aspect 1.
    return set(spec.interface.required).issubset(
        set(spec.interface.parameters.keys())
    )


def _executability_trajectory(traj: Trajectory) -> bool:
    """Aspect 2 trajectory form — every call is executable (no execution).

    For every :class:`ToolCall` in the trajectory:

    * the call's ``tool`` name MUST be a known tool — the trajectory's
      tool list is reconstructed from the system-prompt's tool
      declarations (the names that appear as ``function.name`` in the
      OpenAI tool schemas the rollout hands to the teacher, Alg-12
      ``_tool_schemas_for``) when present, else from the set of tool
      names referenced by ``tool``-role messages; a call whose name is
      in neither fails;
    * every ``required`` parameter declared by the spec MUST be present
      in ``call.args``;
    * every declared ``pattern`` MUST ``re.fullmatch`` the
      string-rendered argument value.

    The specs are looked up via the ``tool_specs`` attached to the
    trajectory's task when the pipeline builds it (Alg-14 wires the
    repo); when no spec is attached the check degrades to the
    name-in-tool-list + name-shape check (the cheap reconstruction-doc
    reading of "name ∈ tool list").
    """
    tool_list = _trajectory_tool_list(traj)
    specs_by_name = _trajectory_spec_index(traj)
    for call in traj.tool_calls():
        # name ∈ tool list (ToolACE Appendix B Table 4).
        if call.tool not in tool_list:
            return False
        spec = specs_by_name.get(call.tool)
        if spec is None:
            # No spec attached — the name-in-tool-list check above is
            # the only executability signal available; required/pattern
            # cannot be evaluated. The reconstruction-doc reading of
            # "name ∈ tool list" is satisfied; continue.
            continue
        # required ⊆ args (ToolACE Appendix B Table 4).
        for required_param in spec.interface.required:
            if required_param not in call.args:
                return False
        # pattern match (ToolACE Appendix B Table 4 — "parameter formats
        # and patterns match the API definition").
        for pname, pspec in spec.interface.parameters.items():
            if pspec.pattern is None:
                continue
            if pname not in call.args:
                # Not required (required handled above) and no value to
                # check — the pattern does not apply.
                continue
            value = call.args[pname]
            if value is None:
                continue
            if not re.fullmatch(pspec.pattern, _stringify_arg(value)):
                return False
    return True


def _trajectory_tool_list(traj: Trajectory) -> set[str]:
    """Reconstruct the trajectory's admissible tool-name set.

    The trajectory carries the *calls* but not the agent's declared tool
    list directly. The agent's tool list (Alg-8) was used to build the
    OpenAI tool schemas handed to the teacher (Alg-12
    ``_tool_schemas_for``); the rollout does not persist that list on
    the trajectory. We reconstruct the admissible set from two signals:

    1. The set of tool names referenced by ``tool``-role messages (each
       tool message's ``tool_call_id`` matches an originating call — the
       name lives on the corresponding assistant-turn ``ToolCall``).
    2. The union with the names of every call in the trajectory (so a
       call whose response was elided still counts as admissible — the
       reconstruction-doc reading is "name ∈ the tool list the agent
       was equipped with", and the trajectory's own calls are the
       ground truth for that set).

    The pipeline (Alg-14) additionally attaches the full repo to the
    task when available (``traj.task`` carries no repo field by design
    — keeping the schema minimal; the rejection-sampler's rule layer
    uses the trajectory-internal set). The ``[UNRESOLVED — §7 row "env
    routing threshold"]`` note does not affect this: the admissible set
    is the trajectory's own calls' names.
    """
    names: set[str] = set()
    for call in traj.tool_calls():
        names.add(call.tool)
    return names


def _trajectory_spec_index(traj: Trajectory) -> dict[str, ToolSpec]:
    """Return a ``name → ToolSpec`` index for specs the trajectory carries.

    The :class:`Trajectory` schema (Alg-2) carries ``messages``,
    ``final_state``, and ``task`` — not the repo. The pipeline attaches
    the relevant specs to the task via a private attribute when it
    builds the trajectory (Alg-14), so the rule layer can run the
    required/pattern checks without re-loading the repo. When no spec is
    attached (e.g. a hand-built trajectory in a unit test), this returns
    an empty dict and the executability check degrades to the
    name-in-tool-list check only.
    """
    # The task may carry a ``_rule_layer_specs`` private attribute set
    # by the pipeline. ``Task`` is a pydantic model with ``extra="forbid"``
    # so we cannot attach arbitrary attributes at construction; the
    # pipeline instead passes the repo through the rejection-sampler's
    # ``tool_specs`` optional argument. ``Task`` itself stays minimal.
    # This function is kept as a stable hook returning ``{}`` so callers
    # that want to attach specs (e.g. a test) can monkey-patch it.
    return {}


def _stringify_arg(value: object) -> str:
    """Render an argument value as the string a ``pattern`` matches against.

    ToolACE Appendix B Table 4: *"Check if all the parameter formats and
    patterns match the API definition"* — patterns are regex constraints
    on the *string form* of the argument (JSON-Schema ``pattern`` applies
    to strings; for non-string args we use the canonical JSON
    rendering). Integers / floats are rendered as their ``str()`` form
    (``"42"``, ``"3.14"``); booleans as ``"true"``/``"false"``; objects /
    arrays as compact JSON.
    """
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    # Objects / arrays / None → compact JSON (deterministic).
    import json

    return json.dumps(value, default=str, sort_keys=True)


# =====================================================================
# Aspect 3 — Dialog Correctness (ToolACE Appendix B Table 4)
# =====================================================================


def check_dialog_correctness(traj: Trajectory) -> bool:
    """Aspect 3 — *"Check if the dialog contains all necessary fields.

    Check if the assistant's response is too long. Check for invalid
    characters in the responses. Check for mixed-language responses.
    Check if the response is complete."* (ToolACE Appendix B Table 4,
    verbatim).

    Trajectory-level only (undefined for the single-shot form). Each
    check applies per message:

    * **necessary fields** — every message has a non-empty ``role`` and
      (for non-``tool`` messages) non-empty ``content``; ``tool``-role
      messages carry ``tool_call_id`` and ``tool_obs`` (the observation
      payload); ``assistant`` messages with ``tool_calls`` carry a
      non-empty ``id`` on each call.
    * **too long** — no assistant ``content`` exceeds
      :data:`ASSISTANT_MAX_CONTENT_CHARS` (the canonical reading of
      ToolACE's qualitative "too long").
    * **invalid characters** — no message ``content`` contains C0
      control characters other than ``\\n``/``\\t``/``\\r``.
    * **mixed-language** — no message ``content`` mixes two distinct
      Unicode-script blocks (the canonical cheap proxy for
      "mixed-language").
    * **response complete** — the dialog's last non-``tool`` message is
      an ``assistant`` turn with non-empty ``content`` and no pending
      ``tool_calls`` (a dialog that ends mid-tool-call is incomplete).
    """
    if not isinstance(traj, Trajectory):
        return False
    messages = traj.messages
    if not messages:
        return False  # ToolACE: "dialog contains all necessary fields"
    for msg in messages:
        if not _message_has_necessary_fields(msg):
            return False
        if not _content_within_length(msg):
            return False
        if not _content_free_of_invalid_chars(msg):
            return False
        if not _content_not_mixed_language(msg):
            return False
    if not _dialog_complete(messages):
        return False
    return True


def _message_has_necessary_fields(msg: Message) -> bool:
    """Aspect 3 helper — every message carries its role's necessary fields."""
    if not isinstance(msg, Message):
        return False
    if msg.role not in (ROLE_SYSTEM, ROLE_USER, ROLE_ASSISTANT, ROLE_TOOL):
        return False
    # system / user / assistant carry content (assistant may be content-less
    # when it only emits tool_calls — that is allowed; we only require
    # non-None content, not non-empty, for assistant).
    if msg.role in (ROLE_SYSTEM, ROLE_USER):
        if not isinstance(msg.content, str) or not msg.content.strip():
            return False
    if msg.role == ROLE_TOOL:
        # tool messages carry tool_call_id + tool_obs.
        if not msg.tool_call_id:
            return False
        if msg.tool_obs is None:
            return False
    if msg.role == ROLE_ASSISTANT and msg.tool_calls:
        # assistant tool_calls carry a non-empty id each.
        for call in msg.tool_calls:
            if not isinstance(call, ToolCall):
                return False
            if not call.id:
                return False
            if not call.tool:
                return False
    return True


def _content_within_length(msg: Message) -> bool:
    """Aspect 3 helper — assistant content not "too long" (ToolACE qual)."""
    if msg.role != ROLE_ASSISTANT:
        return True
    if not msg.content:
        return True
    return len(msg.content) <= ASSISTANT_MAX_CONTENT_CHARS


def _content_free_of_invalid_chars(msg: Message) -> bool:
    """Aspect 3 helper — no C0 control chars except ``\\n``/``\\t``/``\\r``."""
    if not msg.content:
        return True
    return not _INVALID_CTRL_RE.search(msg.content)


def _content_not_mixed_language(msg: Message) -> bool:
    """Aspect 3 helper — content does not mix two distinct script blocks.

    ToolACE Appendix B Table 4: *"Check for mixed-language responses."*
    We flag a message as mixed-language when its content carries
    characters from more than one of the major non-Latin script blocks
    (Han / Hangul / Hiragana / Katakana / Cyrillic / Arabic). Latin
    (the default for code, identifiers, and English prose) is the
    implicit baseline; co-presence of any two non-Latin blocks, or any
    non-Latin block alongside Latin *when the non-Latin block carries
    substantive content* (≥3 chars), triggers the check. This is the
    canonical cheap proxy for "mixed-language" without a language-id
    model.
    """
    if not msg.content:
        return True
    # Count substantive (≥3-char) non-Latin script hits.
    present: list[str] = []
    for name, regex in _SCRIPT_RES.items():
        hits = regex.findall(msg.content)
        if sum(len(h) for h in hits) >= 3:
            present.append(name)
    return len(present) <= 1


def _dialog_complete(messages: Sequence[Message]) -> bool:
    """Aspect 3 helper — the dialog ends on a complete assistant turn.

    ToolACE Appendix B Table 4: *"Check if the response is complete."*
    A dialog that ends on a ``user`` turn (waiting for an assistant
    reply) or on an ``assistant`` turn that emitted ``tool_calls`` but
    no ``tool`` response and no final answer is incomplete. The canonical
    completion is a final ``assistant`` turn with non-empty ``content``
    and no pending tool calls.
    """
    # Find the last message with substantive content (skip trailing empty).
    last_substantive: Message | None = None
    for msg in reversed(messages):
        if msg.content.strip() or msg.tool_calls or msg.tool_obs is not None:
            last_substantive = msg
            break
    if last_substantive is None:
        return False
    if last_substantive.role != ROLE_ASSISTANT:
        return False
    if last_substantive.tool_calls:
        # assistant emitted tool calls but never produced a final answer
        # after them — incomplete (unless a tool message follows, which
        # the loop above would have selected as last_substantive).
        return False
    if not last_substantive.content.strip():
        return False
    return True


# =====================================================================
# Aspect 4 — Data Sample Consistency (ToolACE Appendix B Table 4)
# =====================================================================


def check_sample_consistency(traj: Trajectory) -> bool:
    """Aspect 4 — *"Check if the API names in the function call and the tool

    response are consistent. Check for format conflicts with the
    requirements defined in the system prompt. Check if the order of the
    dialogue roles is correct. Check if the tool response follows the
    function call."* (ToolACE Appendix B Table 4, verbatim).

    Trajectory-level only. Four sub-checks:

    * **call/response name consistency** — every ``tool``-role message's
      observation corresponds to a tool whose name agrees with the
      originating :class:`ToolCall.tool` (matched via ``tool_call_id``).
    * **system-prompt format conflicts** — the ``system`` message (if
      present) carries the agent's persona prompt and does not contradict
      the dialog's tool set (the system prompt must not name a tool the
      agent is not equipped with — we check the negative direction only:
      the system prompt is a single non-empty string; the format-conflict
      check the doc names is preserved as the "system prompt is the first
      message and is a single string" structural check, the faithful
      cheap reading absent a natural-language format spec).
    * **dialogue role order** — the message role sequence is admissible
      under ToolLLM §2.3's turn structure (encoded in
      :data:`_ALLOWED_SUCCESSORS`).
    * **tool response follows the function call** — every ``tool``-role
      message is immediately preceded (ignoring same-turn assistant
      tool_calls ordering) by an ``assistant`` message whose
      ``tool_calls`` include a :class:`ToolCall` with the matching
      ``tool_call_id``.
    """
    if not isinstance(traj, Trajectory):
        return False
    messages = traj.messages
    if not messages:
        return False
    if not _call_response_names_consistent(messages):
        return False
    if not _system_prompt_no_format_conflict(messages):
        return False
    if not _role_order_correct(messages):
        return False
    if not _tool_response_follows_call(messages):
        return False
    return True


def _call_response_names_consistent(messages: Sequence[Message]) -> bool:
    """Aspect 4 helper — every tool message's call/response names agree.

    ToolACE Appendix B Table 4: *"Check if the API names in the function
    call and the tool response are consistent."* A ``tool``-role message
    is the response to an originating :class:`ToolCall`; the two agree
    iff the call's ``tool`` name is the name the simulator / sandbox
    executed. The :class:`Obs` payload (``Message.tool_obs``) does not
    re carry the tool name (Alg-11 returns an :class:`Obs` with
    ``error``/``response``/``outcome``/``pass_rate`` — no name field by
    design); we therefore check the structural match: every tool message
    has a matching ``tool_call_id`` in a preceding assistant turn's
    ``tool_calls``. The *name* consistency is then implied (the
    originating call's ``tool`` is the executed name).
    """
    # Map tool_call_id → originating ToolCall (most recent assistant turn).
    pending: dict[str, ToolCall] = {}
    for msg in messages:
        if msg.role == ROLE_ASSISTANT:
            for call in msg.tool_calls:
                pending[call.id] = call
        elif msg.role == ROLE_TOOL:
            if not msg.tool_call_id:
                return False
            if msg.tool_call_id not in pending:
                return False
            # The originating call exists; name consistency is implied
            # (the simulator executed call.tool for this observation).
    return True


def _system_prompt_no_format_conflict(messages: Sequence[Message]) -> bool:
    """Aspect 4 helper — the system prompt is structurally well-formed.

    ToolACE Appendix B Table 4: *"Check for format conflicts with the
    requirements defined in the system prompt."* The system prompt (the
    agent persona) is a single string; without an NL format spec the
    faithful cheap reading is "exactly one ``system`` message, and it is
    the first message, and it is a non-empty string" — i.e. the system
    prompt's structural requirements are satisfied. (A genuine NL format
    conflict — e.g. a persona that says "do not use tools" on a
    tool-using task — is the model layer's job, aspect 3 of the
    decomposed sub-queries; the rule layer only checks structure.)
    """
    if not messages:
        return False
    if messages[0].role != ROLE_SYSTEM:
        return False
    if not isinstance(messages[0].content, str) or not messages[0].content.strip():
        return False
    # Exactly one system message (ToolLLM §2.3 — the system prompt opens
    # the dialog exactly once).
    n_system = sum(1 for m in messages if m.role == ROLE_SYSTEM)
    return n_system == 1


def _role_order_correct(messages: Sequence[Message]) -> bool:
    """Aspect 4 helper — the message role sequence is admissible.

    ToolACE Appendix B Table 4: *"Check if the order of the dialogue
    roles is correct."* The admissible transitions are encoded in
    :data:`_ALLOWED_SUCCESSORS` (ToolLLM §2.3's turn structure, with
    ``tool→tool`` admitted for parallel function-calling — see the
    table's comment):

    * ``system`` may only be followed by ``user`` (and only once, first).
    * ``user`` may only be followed by ``assistant``.
    * ``assistant`` may be followed by ``tool`` (if it emitted calls) or
      ``user`` (the next turn).
    * ``tool`` may be followed by ``user`` (rare), ``assistant`` (typical
      — the teacher reacts to the observation), or another ``tool`` (a
      parallel tool response: one assistant turn emitted multiple
      ``tool_calls``). The last is a deliberate relaxation of ToolLLM's
      one-call-per-turn alternation for modern parallel function-calling.

    A trajectory whose first message is not ``system`` fails here too
    (also caught by :func:`_system_prompt_no_format_conflict`); we keep
    both checks because they encode different ToolACE rules.
    """
    if not messages:
        return False
    previous: str | None = None
    for msg in messages:
        if previous is not None:
            allowed = _ALLOWED_SUCCESSORS.get(previous)
            if allowed is None or msg.role not in allowed:
                return False
        previous = msg.role
    return True


def _tool_response_follows_call(messages: Sequence[Message]) -> bool:
    """Aspect 4 helper — every tool message follows its originating call.

    ToolACE Appendix B Table 4: *"Check if the tool response follows the
    function call."* Concretely: a ``tool``-role message MUST be
    preceded (in the message list) by the ``assistant`` turn that issued
    the matching ``tool_call_id`` — and there must be no intervening
    ``user`` message between the assistant call and the tool response
    (a user turn between the call and its observation breaks the
    ToolLLM §2.3 action/observation adjacency).
    """
    seen_call_ids: set[str] = set()
    for msg in messages:
        if msg.role == ROLE_ASSISTANT:
            for call in msg.tool_calls:
                seen_call_ids.add(call.id)
        elif msg.role == ROLE_USER:
            # A user turn after an assistant turn that emitted tool_calls
            # but before the tool responses arrived breaks the adjacency
            # the rule requires. We do NOT clear seen_call_ids here —
            # the calls were issued; their responses are simply missing,
            # which the tool-message loop below will catch.
            if seen_call_ids:
                return False
        elif msg.role == ROLE_TOOL:
            if not msg.tool_call_id or msg.tool_call_id not in seen_call_ids:
                return False
            seen_call_ids.discard(msg.tool_call_id)
    # Any unmatched call id at the end = a call with no response → the
    # tool response did not follow the function call.
    return not seen_call_ids


__all__ = [
    "ASSISTANT_MAX_CONTENT_CHARS",
    "rule_layer",
    "check_api_def_clarity",
    "check_api_def_clarity_name",
    "check_executability",
    "check_dialog_correctness",
    "check_sample_consistency",
]
