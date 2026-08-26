"""DeepSeek-backed role adapters for the k2-agentic chat-style LLM roles.

Ported from ``k2-agentic/src/k2_agentic/adapters/deepseek.py`` with the
prompt construction and parsing preserved VERBATIM; the historical
``adapters/_base.py`` (``DeepSeekBase`` text/json_object/json_model +
``strip_unknown``) RETIRES onto :class:`~toolsynth.llm.BaseLLMClient`:

* ``DeepSeekBase.text`` → :meth:`BaseLLMClient.text` (same system+user pair);
* ``DeepSeekBase.json_object`` → :meth:`BaseLLMClient.json_object` (same
  ``response_format={"type": "json_object"}`` + fence-stripping parse +
  self-correction retries). NOTE (rebase): the historical retry fed the
  correction nudge back appended to the *user prompt text*; the core helper
  appends it as an extra ``user`` message — the same self-correction
  protocol, one wire-shape difference;
* ``DeepSeekBase.json_model`` → :meth:`BaseLLMClient.json_model` (same
  call → parse → strip unknown keys → pydantic validate loop). The
  historical ``ValueError`` on exhaustion is now the core ``LLMCallError``
  (every adapter that caught ``Exception`` still does).

Role bindings (the historical 8), all over one shared
:class:`~toolsynth.llm.BaseLLMClient`:

* :class:`DeepSeekContextTreeExtractor` — Alg-4 (``stage1`` build tree);
* :class:`DeepSeekToolSpecSynthesizer` — Alg-5 / Alg-3-complete;
* :class:`DeepSeekSystemPromptSynthesizer` — Alg-8;
* :class:`DeepSeekTaskGenerator` — Alg-9;
* :class:`DeepSeekUserSimulator` — Alg-10;
* :class:`DeepSeekTeacher` — Alg-12 (a ``BaseLLMClient`` so the core
  rollout loop drives it directly; ``generate`` kept for the historical
  call shape);
* :class:`DeepSeekJudge` — Alg-13;
* the Alg-11 ``OutcomeResponseEmitter`` rides the core
  :class:`~toolsynth.environment.world_model.LLMOutcomeResponseEmitter`
  (the verbatim port of the historical ``DeepSeekOutcomeEmitter`` — same
  prompt construction, JSON→``Obs`` parse via ``json_model``); it is
  re-exported here as ``DeepSeekOutcomeEmitter`` for call-site continuity.

The historical ``adapters/qwen_student.py`` (``QwenStudentModel``) RETIRES
onto :class:`~toolsynth.llm.LocalCausalLMNLLScorer`.
"""

from __future__ import annotations

import json
from typing import Any, Optional, Sequence, Type, TypeVar

from pydantic import BaseModel

from toolsynth.llm.base import BaseLLMClient, ChatCompletion, ChatMessage
from toolsynth.schemas.observation import Obs
from toolsynth.schemas.rubric import Rubric
from toolsynth.schemas.tool_spec import ToolSpec
from toolsynth.schemas.trajectory import Message
from toolsynth.environment.world_model import LLMOutcomeResponseEmitter

# The Alg-11 emitter is the core port of the historical DeepSeekOutcomeEmitter.
DeepSeekOutcomeEmitter = LLMOutcomeResponseEmitter

T = TypeVar("T", bound=BaseModel)

# --- schema hints (conveyed in-prompt; validated downstream by pydantic) ----

_TOOLSPEC_SCHEMA = """Return a JSON object with EXACTLY these keys:
{
  "name": "<snake_case identifier, e.g. get_weather>",
  "description": "<one concise sentence>",
  "interface": {
    "parameters": {"<param>": {"type": "string|integer|number|boolean|array|object", "description": "...", "enum": ["..."] (optional)}},
    "required": ["<param>", "..."],
    "returns": {"type": "object", "properties": {}}
  },
  "preconditions": ["<python bool expr, e.g. \"'city' in args\">"],
  "effect": [{"kind": "set", "target_var": "<state var name>", "value_expr": "<ONE simple value: a literal, args['x'], or short arithmetic/string expr>", "condition": "<optional python bool expr>"}],
  "failure_modes": [{"outcome_tag": "partial_failure|edge_case", "trigger_predicate": "<python bool expr>", "response_template": "<message>"}]
}
Expression rules (apply to preconditions, effect[].value_expr, effect[].condition, failure_modes[].trigger_predicate):
- Use ONLY: literals (str/int/float/bool/None), args['x'], state.vars['x'], state.instances, arithmetic (+ - * / // %), comparisons (== != < <= > >= in 'not in'), and/or/not, 'a if cond else b', and len/abs/min/max/sum/round.
- FORBIDDEN: dict/list/set literals ({...} or [...]), tuple literals, comprehensions, lambdas, imports, 'def', chained attributes beyond state.vars/state.instances/state.clock.
- value_expr must be a SINGLE value (e.g. args['city'], 42, args['a'] + args['b']); never a dict or object.
Other rules: 'interface.required' must be a subset of 'parameters' keys. 'effect'/'failure_modes'/'preconditions' may be []."""

_RUBRIC_SCHEMA = """Return a JSON object with EXACTLY these keys:
{
  "success_criteria": [{"instance_id": "<id or null>", "attribute": "<state var or instance attr>", "expected_value": <any json value>}],
  "expected_tool_use": [{"tool_name": "<tool name>", "arg_match": {"<param>": <value>}, "order": <1-indexed int>}],
  "checkpoints": [],
  "difficulty": "simple|complex"
}
Rules: success_criteria and expected_tool_use MUST each have >= 1 entry. tool_name must be one of the available tools. Targets must be reachable by those tools' effects (e.g. a state var the tool sets)."""


# --- transcript helper (judge / user-sim read the trajectory) ---------------


def _list_field(obj: Any, key: str) -> list[Any]:
    """Return a list from JSON that may be a bare list or ``{key: [...]}``."""
    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict):
        val = obj.get(key)
        if isinstance(val, list):
            return val
        for v in obj.values():  # fall back to the first list value present
            if isinstance(v, list):
                return v
    return []


def _truthy(v: Any) -> bool:
    """Coerce a JSON value (bool/str/int) to a boolean 'pass' vote."""
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    if isinstance(v, str):
        return v.strip().lower() in {"true", "yes", "1", "pass", "acceptable"}
    return False


def _transcript(messages: Sequence[Message]) -> str:
    """Render a trajectory's messages as a compact role: body transcript."""
    out: list[str] = []
    for m in messages:
        if m.role == "system":
            continue
        parts: list[str] = [m.content] if m.content else []
        for tc in getattr(m, "tool_calls", []) or []:
            parts.append(f"[call {tc.tool}({json.dumps(tc.args, default=str)})]")
        obs = getattr(m, "tool_obs", None)
        if obs is not None:
            parts.append(f"[obs error={obs.error!r} response={obs.response!r}]")
        body = " ".join(p for p in parts if p).strip()
        if body:
            out.append(f"{m.role}: {body}")
    return "\n".join(out)


# =====================================================================
# Shared base (the historical adapters/_base.DeepSeekBase, rebased)
# =====================================================================


class DeepSeekBase:
    """One :class:`BaseLLMClient` + the role temperature.

    The historical ``text`` / ``json_object`` / ``json_model`` helpers retire
    onto the core client's concrete methods (see the module docstring); this
    class keeps only the role-temperature binding and the system+user
    message-pair construction the prompts build on.
    """

    def __init__(self, client: BaseLLMClient, *, temperature: float = 0.2) -> None:
        self.client = client
        self.temperature = temperature

    # --- low-level chat ----------------------------------------------------

    def chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        tools: Optional[Sequence[dict[str, Any]]] = None,
        tool_choice: Optional[str] = None,
        temperature: Optional[float] = None,
        response_format: Optional[dict[str, Any]] = None,
    ) -> ChatCompletion:
        return self.client.chat(
            list(messages),
            tools=tools,
            tool_choice=tool_choice,
            temperature=self.temperature if temperature is None else temperature,
            response_format=response_format,
        )

    def text(
        self,
        system: str,
        user: str,
        *,
        temperature: Optional[float] = None,
        tools: Optional[Sequence[dict[str, Any]]] = None,
        tool_choice: Optional[str] = None,
    ) -> ChatCompletion:
        """One plain chat-completion call with a system + user turn."""
        return self.client.text(
            system,
            user,
            tools=tools,
            tool_choice=tool_choice,
            temperature=self.temperature if temperature is None else temperature,
        )

    def json_object(
        self,
        system: str,
        user: str,
        *,
        temperature: Optional[float] = None,
        retries: int = 2,
    ) -> Any:
        """One ``json_object``-mode call; return the parsed JSON value."""
        messages = [
            ChatMessage(role="system", content=system),
            ChatMessage(role="user", content=user),
        ]
        return self.client.json_object(
            messages,
            retries=retries,
            temperature=self.temperature if temperature is None else temperature,
        )

    def json_model(
        self,
        system: str,
        user: str,
        model_cls: Type[T],
        *,
        temperature: Optional[float] = None,
        retries: int = 2,
    ) -> T:
        """Call → parse JSON → strip unknown keys → validate to ``model_cls``."""
        messages = [
            ChatMessage(role="system", content=system),
            ChatMessage(role="user", content=user),
        ]
        return self.client.json_model(
            messages,
            model_cls,
            retries=retries,
            temperature=self.temperature if temperature is None else temperature,
        )


# =====================================================================
# Stage 1
# =====================================================================


class DeepSeekContextTreeExtractor(DeepSeekBase):
    """Alg-4 — ToolACE Speciation agent over DeepSeek."""

    # Bound on total expand_children calls so a reasoning model that keeps
    # inventing sub-functionalities cannot recurse the tree without limit.
    # Kept modest: the reasoning model is ~seconds/call, so a large budget
    # makes Stage 1 slow without adding much for a smoke.
    EXPAND_BUDGET: int = 15

    def __init__(
        self,
        client: BaseLLMClient,
        *,
        temperature: float = 0.2,
        expand_budget: Optional[int] = None,
    ) -> None:
        super().__init__(client, temperature=temperature)
        self._expand_count = 0
        self._expand_budget = expand_budget if expand_budget is not None else self.EXPAND_BUDGET

    def extract_domain_and_funcs(self, document: str) -> tuple[str, list[str]]:
        system = (
            "You extract a (domain, functionalities) tree from an API-related "
            "document. domain is a single snake_case category. functionalities "
            "are 2-5 concrete capabilities the API exposes. Reply JSON."
        )
        user = (
            f"Document:\n{document}\n\nReturn JSON "
            '{"domain": "<snake_case>", "functionalities": ["...", "..."]}.'
        )
        obj = self.json_object(system, user)
        domain = "software_applications"
        if isinstance(obj, dict):
            d = obj.get("domain")
            if isinstance(d, str) and d.strip():
                domain = d.strip()
        funcs = [str(f) for f in _list_field(obj, "functionalities") if str(f).strip()]
        return domain, funcs

    def expand_children(self, node: str, document: str) -> list[str]:
        self._expand_count += 1
        if self._expand_count > self._expand_budget:
            return []
        system = (
            "You expand one functionality into more specific sub-functionalities "
            "conditioned on an API document. Return at most 3 children, or [] if "
            "the node is already a leaf. Reply JSON."
        )
        user = (
            f"Document:\n{document}\n\nNode: {node}\n\nReturn JSON "
            '{"children": ["...", "..."]} (empty list if leaf).'
        )
        try:
            obj = self.json_object(system, user)
        except Exception:
            return []  # a failed/unparseable expansion is treated as a leaf
        return [str(c) for c in _list_field(obj, "children") if str(c).strip()]


class DeepSeekToolSpecSynthesizer(DeepSeekBase):
    """Alg-5 — ToolACE Adaptation + Evolution over DeepSeek."""

    def synthesize(self, subtree: dict[str, Any], example: Optional[ToolSpec] = None) -> ToolSpec:
        system = (
            "You synthesize ONE synthetic API tool specification (a plausible, "
            "self-consistent tool that does not duplicate an existing one). "
            + _TOOLSPEC_SCHEMA
        )
        ctx = f"Context path: {subtree.get('path', [])}\n"
        if example is not None:
            ctx += f"Existing example (do NOT duplicate): {example.name} — {example.description}\n"
        user = f"{ctx}Return the JSON for one NEW tool."
        return self.json_model(system, user, ToolSpec)

    def mutate(self, spec: ToolSpec, op: str) -> ToolSpec:
        system = (
            f"You apply the diversity mutation '{op}' "
            "(ADD_FUNCTIONALITY_OR_PARAM | ADD_CONSTRAINT | MUTATE_PARAM_TYPE | "
            "UPDATE_RETURN) to a tool spec, keeping it valid. " + _TOOLSPEC_SCHEMA
        )
        user = (
            f"Current spec (JSON):\n{spec.model_dump_json()}\n\n"
            f"Apply '{op}' and return the mutated JSON."
        )
        return self.json_model(system, user, ToolSpec)

    def complete(self, spec_partial: ToolSpec) -> ToolSpec:
        system = (
            "You backfill the operational-semantics fields (preconditions, "
            "effect, failure_modes) of a tool spec whose semantics are empty, "
            "keeping name/description/interface unchanged. " + _TOOLSPEC_SCHEMA
        )
        user = (
            f"Partial spec (JSON):\n{spec_partial.model_dump_json()}\n\n"
            "Return the FULL spec with operational semantics filled in."
        )
        return self.json_model(system, user, ToolSpec)


# =====================================================================
# Stage 2
# =====================================================================


class DeepSeekSystemPromptSynthesizer(DeepSeekBase):
    """Alg-8 — persona + expertise system-prompt generator."""

    def synthesize(self, tools: Sequence[ToolSpec]) -> str:
        system = (
            "You write a concise agent system prompt: a persona, its expertise, "
            "and behaviour guidance, tailored to the given tool set."
        )
        tool_list = "\n".join(f"- {t.name}: {t.description}" for t in tools) or "(no tools)"
        user = f"Tools:\n{tool_list}\n\nWrite the system prompt (plain text, no JSON)."
        return self.text(system, user).content.strip()


class DeepSeekTaskGenerator(DeepSeekBase):
    """Alg-9 — seed / complicate / simplify / build_rubric."""

    def seed_instructions(self, tools: Sequence[str], n: int) -> list[str]:
        system = (
            "You generate diverse, tool-using task instructions that a user would "
            "ask an agent equipped with the given tools. Reply JSON."
        )
        user = (
            f"Tools: {', '.join(tools)}\n\nGenerate {n} distinct instructions.\n"
            'Return JSON {"instructions": ["...", "..."]}.'
        )
        obj = self.json_object(system, user)
        return [str(i) for i in _list_field(obj, "instructions") if str(i).strip()][:n]

    def complicate(self, instruction: str) -> str:
        system = "You rewrite a task instruction to be HARDER (require more tools, constraints, or steps)."
        return self.text(system, f"Instruction: {instruction}\nReturn only the harder instruction.").content.strip()

    def simplify(self, instruction: str) -> str:
        system = "You rewrite a task instruction to be EASIER (fewer tools / constraints / steps)."
        return self.text(system, f"Instruction: {instruction}\nReturn only the simpler instruction.").content.strip()

    def build_rubric(self, instruction: str, tools: Sequence[str]) -> Rubric:
        system = (
            "You build a task rubric: success criteria (final-state targets), "
            "expected tool-use (the ideal ordered tool-call sequence), and "
            "difficulty. Ground every target/tool in the available tools. "
            + _RUBRIC_SCHEMA
        )
        user = (
            f"Available tools: {', '.join(tools)}\n\n"
            f"Task instruction: {instruction}\n\nReturn the rubric JSON."
        )
        return self.json_model(system, user, Rubric)


# =====================================================================
# Stage 3
# =====================================================================


class DeepSeekUserSimulator(DeepSeekBase):
    """Alg-10 — persona-driven user simulator with multi-turn + finish token."""

    _SYSTEM = (
        "You role-play a user with the given persona talking to a tool-using "
        "agent. Ask ONE focused thing per turn. When the task is fully resolved, "
        "reply with exactly: finish conversation"
    )

    def generate(self, persona_prompt: str, task_instruction: str) -> ChatMessage:
        user = (
            f"Persona: {persona_prompt}\n"
            f"The agent's task (your goal): {task_instruction}\n\n"
            "Write your opening message (or 'finish conversation' if trivial)."
        )
        content = self.text(self._SYSTEM, user).content.strip()
        return ChatMessage(role="user", content=content)

    def react(self, persona_prompt: str, trajectory_so_far: Sequence[ChatMessage]) -> ChatMessage:
        transcript = _transcript_chat(trajectory_so_far)
        user = (
            f"Persona: {persona_prompt}\n\nConversation so far:\n{transcript}\n\n"
            "Write your next message, or 'finish conversation' if the task is done."
        )
        content = self.text(self._SYSTEM, user).content.strip()
        return ChatMessage(role="user", content=content)


class DeepSeekTeacher(BaseLLMClient):
    """Alg-12 — the rollout's tool-calling generator (native function-calling).

    Rebased from the historical ``DeepSeekTeacher(DeepSeekBase)``: it IS a
    :class:`BaseLLMClient` now, so the core rollout loop
    (:func:`toolsynth.generation.run_agentic_conversation`) drives it
    directly. The role temperature (historical default ``0.7``) becomes the
    client's ``default_temperature``, and ``chat`` keeps the verbatim
    dedupe-by-name of the tool schemas (at scale DeepSeek occasionally
    synthesises two tools with the same name, and the API rejects duplicates).
    ``generate`` keeps the historical ``TeacherModel`` call shape.
    """

    def __init__(
        self,
        client: BaseLLMClient,
        *,
        temperature: float = 0.7,
    ) -> None:
        self.client = client
        self.temperature = temperature
        self.default_temperature = temperature

    def chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        tools: Optional[Sequence[dict[str, Any]]] = None,
        tool_choice: Optional[str] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        stop: Optional[Sequence[str]] = None,
        frequency_penalty: Optional[float] = None,
        presence_penalty: Optional[float] = None,
        response_format: Optional[dict[str, Any]] = None,
        max_tokens: Optional[int] = None,
        extra_body: Optional[dict[str, Any]] = None,
    ) -> ChatCompletion:
        # The trajectory already carries the system prompt + full multi-turn
        # history; forward it to DeepSeek with the tool schemas so native
        # function-calling drives tool_calls in the returned ChatCompletion.
        # Dedupe by function name — at scale DeepSeek occasionally synthesises
        # two tools with the same name, and the API rejects duplicate names.
        deduped: Optional[list[dict[str, Any]]] = None
        if tools:
            seen: set[str] = set()
            deduped = []
            for t in tools:
                name = ""
                if isinstance(t, dict):
                    fn = t.get("function")
                    if isinstance(fn, dict):
                        name = str(fn.get("name", ""))
                if name and name in seen:
                    continue
                if name:
                    seen.add(name)
                deduped.append(t)
        return self.client.chat(
            list(messages),
            tools=deduped,
            tool_choice=tool_choice,
            temperature=self.temperature if temperature is None else temperature,
            top_p=top_p,
            stop=stop,
            frequency_penalty=frequency_penalty,
            presence_penalty=presence_penalty,
            response_format=response_format,
            max_tokens=max_tokens,
            extra_body=extra_body,
        )

    # Historical TeacherModel.generate shape (kept for call-site continuity).
    def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        tools: Optional[Sequence[dict[str, Any]]] = None,
    ) -> ChatCompletion:
        return self.chat(list(messages), tools=tools)


# =====================================================================
# Stage 4
# =====================================================================


_JUDGE_QUESTIONS = {
    "hallucination_detection": (
        "Did the assistant FABRICATE any tool name, argument value, or "
        "observation that is not supported by the available tools / results?"
    ),
    "consistency_validation": (
        "Does the assistant's behaviour actually complete the user's task "
        "under the stated constraints?"
    ),
    "tool_response_check": (
        "Do the tool results the assistant relies on match what the tools "
        "would plausibly return (no invented or contradictory observations)?"
    ),
}


class DeepSeekJudge(DeepSeekBase):
    """Alg-13 — one boolean vote on one decomposed sub-query."""

    def sub_query(self, traj: Any, query: str) -> bool:
        question = _JUDGE_QUESTIONS.get(query, query.replace("_", " "))
        system = (
            "You are a strict judge scoring one agent trajectory. 'pass'=true "
            'means the trajectory is acceptable. Reply JSON {"pass": true|false}.'
        )
        user = (
            f"Task: {traj.task.instruction}\n\n"
            f"Trajectory:\n{_transcript(traj.messages)}\n\n"
            f"Final state: {json.dumps(traj.final_state.vars, default=str)}\n\n"
            f"Consider: {question}\nReturn JSON."
        )
        try:
            obj = self.json_object(system, user)
        except Exception:
            return False  # conservative: a failed vote counts as FAIL
        if isinstance(obj, dict):
            v = obj.get("pass", obj.get("acceptable", obj.get("result")))
            return _truthy(v)
        return _truthy(obj)


# =====================================================================
# Factory
# =====================================================================


def build_deepseek_adapters(
    client: BaseLLMClient,
    *,
    teacher_temperature: float = 0.7,
    role_temperature: Optional[float] = None,
) -> dict[str, Any]:
    """Wire the chat-style DeepSeek adapters to one shared client.

    Returns the 7 chat-role adapters (the 8th role, the Alg-11
    ``response_emitter``, is the core :class:`LLMOutcomeResponseEmitter` —
    re-exported here as :class:`DeepSeekOutcomeEmitter`). The keys match the
    :class:`~toolsynth.methods.k2_agentic.pipeline.PipelineDeps` field names
    so the caller can splat them in.
    """
    def _role(adapter_cls: Any) -> Any:
        # ``role_temperature`` overrides the historical 0.2 default for every
        # non-teacher chat role (endpoints that pin one temperature).
        if role_temperature is None:
            return adapter_cls(client)
        return adapter_cls(client, temperature=role_temperature)

    return {
        "context_tree_extractor": _role(DeepSeekContextTreeExtractor),
        "tool_spec_synthesizer": _role(DeepSeekToolSpecSynthesizer),
        "prompt_synthesizer": _role(DeepSeekSystemPromptSynthesizer),
        "task_generator": _role(DeepSeekTaskGenerator),
        "user_model": _role(DeepSeekUserSimulator),
        "teacher_model": DeepSeekTeacher(client, temperature=teacher_temperature),
        "judge": _role(DeepSeekJudge),
    }


# --- helpers ---------------------------------------------------------------


def _transcript_chat(messages: Sequence[ChatMessage]) -> str:
    """Render a Sequence[ChatMessage] (the user-sim protocol's history type)."""
    out: list[str] = []
    for m in messages:
        body = m.content
        if getattr(m, "tool_calls", None):
            body += " " + json.dumps(list(m.tool_calls), default=str)
        if body and body.strip():
            out.append(f"{m.role}: {body.strip()}")
    return "\n".join(out)


__all__ = [
    "DeepSeekBase",
    "DeepSeekContextTreeExtractor",
    "DeepSeekToolSpecSynthesizer",
    "DeepSeekSystemPromptSynthesizer",
    "DeepSeekTaskGenerator",
    "DeepSeekUserSimulator",
    "DeepSeekTeacher",
    "DeepSeekOutcomeEmitter",
    "DeepSeekJudge",
    "build_deepseek_adapters",
]
