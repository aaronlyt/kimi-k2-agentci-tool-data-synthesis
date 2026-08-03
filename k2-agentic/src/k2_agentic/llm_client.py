"""Abstract LLM-callable protocols bounding the external-LLM boundary.

Infrastructure module — every Stage-1/2/3/4 algorithm depends on at least
one of these protocols. The protocols sit on the dependency chains of
Alg-4 (``ContextTreeExtractor``), Alg-5 (``ToolSpecSynthesizer``),
Alg-8 (``SystemPromptSynthesizer``), Alg-9 (``StudentModel``,
``TaskGenerator``), Alg-10 (``UserSimulatorModel``), Alg-11
(``OutcomeResponseEmitter``), Alg-12 (``TeacherModel``), and Alg-13
(``Judge``). They translate the doc's pseudocode (e.g.
``LLM_synthesize_tool``, ``LLM_build_rubric``, ``LLM_generate`` in
``pipeline_reconstruction.md`` §1.2 / §2.2 / §3.2) into typed Python
contracts.

Design notes
------------
* Each protocol is a ``typing.Protocol`` marked ``@runtime_checkable`` so
  concrete adapters can be duck-typed at injection time. Protocol method
  bodies are docstrings only — the body *is* the contract; concrete adapters
  supply the implementation.
* Two concrete adapters ship here so the method has runnable bindings:
  :class:`OpenAICompatibleLLMClient` (an OpenAI-style chat-completion
  client; no network call at import time — the HTTP session is created
  lazily inside :meth:`chat`) and :class:`FakeLLMClient` (deterministic
  scripted responses for tests).
* Message/tool shapes mirror the OpenAI chat-completion schema so a real
  OpenAI-compatible endpoint can serve every protocol via thin wrappers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Protocol, Sequence, runtime_checkable

from k2_agentic.schemas.observation import Obs
from k2_agentic.schemas.tool_spec import ToolSpec


# --- shared chat-completion shapes ------------------------------------------

@dataclass(frozen=True)
class ChatMessage:
    """A single chat-completion message (OpenAI shape)."""

    role: str
    content: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    tool_call_id: Optional[str] = None


@dataclass(frozen=True)
class ChatCompletion:
    """The return value of :meth:`LLMClient.chat`.

    ``content`` and ``tool_calls`` mirror the OpenAI response: a non-tool
    response populates ``content`` and leaves ``tool_calls`` empty; a
    tool-calling response populates ``tool_calls`` (each
    ``{"id": ..., "type": "function", "function": {"name": ..., "arguments":
    <json-str>}}``) and may leave ``content`` empty. ``raw`` carries the
    provider's full payload for protocols that need extra fields.
    """

    content: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def is_final_answer(self) -> bool:
        """Heuristic: a non-empty ``content`` with no tool calls = final turn.

        Used by the rollout loop (Alg-12) to break on a final answer.
        """
        return bool(self.content) and not self.tool_calls


# --- base chat-completion protocol ------------------------------------------

@runtime_checkable
class LLMClient(Protocol):
    """Base chat-completion client (OpenAI-compatible shape).

    Every specialised protocol below is satisfiable by an :class:`LLMClient`
    wrapper that adds the structured-output / retry logic its contract
    needs. The minimal contract: given a list of :class:`ChatMessage` and an
    optional list of OpenAI-style ``tools`` (each the output of
    :meth:`ToolSpec.to_openai_schema`), return a :class:`ChatCompletion`.
    """

    def chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        tools: Optional[Sequence[dict[str, Any]]] = None,
        tool_choice: Optional[str] = None,
        temperature: float = 0.0,
        response_format: Optional[dict[str, Any]] = None,
        max_tokens: Optional[int] = None,
    ) -> ChatCompletion:
        """Return one chat completion. Body supplied by concrete adapters."""


# --- Stage-1 protocols -------------------------------------------------------

@runtime_checkable
class ContextTreeExtractor(Protocol):
    """Alg-4 — ToolACE Speciation agent.

    A frontier-LLM agent that, given one API-related document, extracts a
    ``(domain, [functionalities])`` tuple, and recursively expands a node's
    children (``pipeline_reconstruction.md §1.2`` lines 105–114; ToolACE
    §2.1 Speciation).
    """

    def extract_domain_and_funcs(
        self,
        document: str,
    ) -> tuple[str, list[str]]:
        """Return ``(domain, [functionality, ...])`` for one document."""


    def expand_children(
        self,
        node: str,
        document: str,
    ) -> list[str]:
        """Return the child functionalities of ``node`` conditioned on ``document``.

        An empty list terminates the recursion (ToolACE §2.1 Speciation).
        """



@runtime_checkable
class ToolSpecSynthesizer(Protocol):
    """Alg-5 — ToolACE Adaptation + Evolution LLM-in-the-loop.

    Three operations:
    * :meth:`synthesize` — EVOLUTION step 1: synthesize a candidate spec
      from a sampled subtree + an example (ToolACE §2.1 Evolution).
    * :meth:`mutate` — EVOLUTION step 2: apply one of the four diversity
      indicators (``ADD_FUNCTIONALITY_OR_PARAM`` / ``ADD_CONSTRAINT`` /
      ``MUTATE_PARAM_TYPE`` / ``UPDATE_RETURN``; ToolACE §2.1 verbatim).
    * :meth:`complete` — single-shot backfill of operational-semantics
      fields for a real-MCP spec missing them (Alg-3 boundary condition).
    """

    def synthesize(
        self,
        subtree: dict[str, Any],
        example: Optional[ToolSpec] = None,
    ) -> ToolSpec:
        """Return a validated ``ToolSpec`` synthesised from the subtree."""


    def mutate(self, spec: ToolSpec, op: str) -> ToolSpec:
        """Apply diversity indicator ``op`` and return the re-validated spec."""


    def complete(self, spec_partial: ToolSpec) -> ToolSpec:
        """Backfill ``preconditions``/``effect``/``failure_modes`` if empty."""



# --- Stage-2 protocols -------------------------------------------------------

@runtime_checkable
class SystemPromptSynthesizer(Protocol):
    """Alg-8 — persona + expertise + behaviour-pattern system-prompt LLM.

    kimi-k2.md §3.1.1 (line 264): agents are made of *"various system
    prompts … equipped them with different combinations of tools."*
    """

    def synthesize(self, tools: Sequence[ToolSpec]) -> str:
        """Return a system-prompt string for the given tool subset."""



@runtime_checkable
class StudentModel(Protocol):
    """Alg-9 — the model-to-be-tuned, used as its own difficulty evaluator.

    Implements ToolACE §2.2.2 Eq.(1): the per-token mean negative
    log-likelihood of the response under the student. Higher loss ⇒ harder
    (ToolACE §2.2.2 lines 80–86).
    """

    def loss(self, prompt: str, response: str) -> float:
        """Return ``H_M(x, y)`` (Eq.1) for the (prompt, response) pair."""



@runtime_checkable
class TaskGenerator(Protocol):
    """Alg-9 — seed / complicate / simplify / build_rubric LLM.

    Realises ToolACE §2.2.3 self-guided complication
    (``pipeline_reconstruction.md §2.2`` lines 198–214) plus the
    ToolLLM §2.2 three-seed boot and the hallucination-checked
    rubric-building LLM call.
    """

    def seed_instructions(self, tools: Sequence[str], n: int) -> list[str]:
        """Return ``n`` seed instructions (ToolLLM §2.2: 3 seeds)."""


    def complicate(self, instruction: str) -> str:
        """Rewrite ``instruction`` to require additional APIs / diverge from descriptions."""


    def simplify(self, instruction: str) -> str:
        """Rewrite ``instruction`` to be easier (reverse of complicate)."""


    def build_rubric(self, instruction: str, tools: Sequence[str]) -> Any:
        """Return a validated ``Rubric`` for the instruction.

        Carries ``success_criteria`` (EA targets), ``expected_tool_use``
        (PA ideal sequence), ``checkpoints`` (mid-trajectory gates) — the
        ``[paper]`` triplet (kimi-k2.md §3.1.1 line 266).
        """



# --- Stage-3 protocols -------------------------------------------------------

@runtime_checkable
class UserSimulatorModel(Protocol):
    """Alg-10 — gpt-4o-class user simulator with persona-driven multi-turn.

    Anchored in ACEBench §3.2.3 / Appendix D.4 Figure 29 (the
    "break down inquiries / one question per exchange / finish-conversation"
    rules) and kimi-k2.md §3.1.1 (line 270) personas with styles and
    preferences.
    """

    def generate(
        self,
        persona_prompt: str,
        task_instruction: str,
    ) -> ChatMessage:
        """Return the opening user turn grounded in the task."""


    def react(
        self,
        persona_prompt: str,
        trajectory_so_far: Sequence[ChatMessage],
    ) -> ChatMessage:
        """Return the next user turn given the trajectory so far (multi-turn)."""



@runtime_checkable
class TeacherModel(Protocol):
    """Alg-12 — the rollout's tool-calling generator (K1.5/expert teacher).

    ``pipeline_reconstruction.md §3.4`` line 354:
    ``teacher_model.generate(traj, tools=agent.tools)``.
    """

    def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        tools: Optional[Sequence[dict[str, Any]]] = None,
    ) -> ChatCompletion:
        """Return the teacher's turn (content and/or tool_calls)."""



@runtime_checkable
class OutcomeResponseEmitter(Protocol):
    """Alg-11 step 4 — the StableToolBench-style API simulator response.

    Realises ``pipeline_reconstruction.md §3.2`` lines 303–311: an LLM
    prompted with (API doc + ≤5 cached few-shot pairs + state summary +
    outcome directive) → JSON ``{"error": "", "response": "..."}``
    (StableToolBench Table 13 verbatim contract). K2's generalisation adds
    the state conditioning and the outcome directive.
    """

    def generate(
        self,
        *,
        system: str,
        context: Sequence[str],
        user: str,
        schema: dict[str, Any],
        temperature: float,
    ) -> Obs:
        """Return an :class:`Obs` parsed from the JSON-shaped response."""



# --- Stage-4 protocol --------------------------------------------------------

@runtime_checkable
class Judge(Protocol):
    """Alg-13 — the LLM judge casting one vote on one decomposed sub-query.

    Realises the ToolACE-DLV model layer (§2.3): three sub-queries —
    ``"hallucination_detection"``, ``"consistency_validation"``,
    ``"tool_response_check"`` — each evaluated ``n_votes`` times with a
    ToolEval-style ≥4/8 majority (``pipeline_reconstruction.md §4`` lines
    386–401). Each call returns ``True`` (PASS) or ``False`` (FAIL).
    """

    def sub_query(self, traj: Any, query: str) -> bool:
        """Return one boolean vote for ``query`` on ``traj``."""



# --- concrete adapter: OpenAI-compatible HTTP client ------------------------

class OpenAICompatibleLLMClient:
    """A concrete :class:`LLMClient` over an OpenAI-compatible HTTP endpoint.

    Constructor takes the endpoint coordinates only — **no network call at
    import or construction time**. The HTTP session is created lazily on the
    first :meth:`chat` call so importing this module is side-effect-free
    (the boundary the plan §1 ``pydantic`` note and the reconstruction
    doc's external-LLM-boundary paragraph require).

    The HTTP library is imported lazily inside :meth:`_post` so the package
    is importable in environments without ``openai`` installed (tests use
    :class:`FakeLLMClient`); a real deployment installs the SDK and points
    ``base_url`` at its endpoint.
    """

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model_id: str,
        *,
        timeout: float = 180.0,
        max_retries: int = 5,
        extra_headers: Optional[dict[str, str]] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model_id = model_id
        self.timeout = timeout
        self.max_retries = max_retries
        self.extra_headers = dict(extra_headers) if extra_headers else {}
        self._client: Any = None  # lazily constructed openai.OpenAI client

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Send one chat-completion request and return the JSON response."""
        if self._client is None:
            # Lazy import: the openai SDK is a runtime dependency of the
            # concrete adapter only, not of the protocol or the method.
            try:
                from openai import OpenAI  # type: ignore[import-not-found]
            except ImportError as exc:  # pragma: no cover - env-dependent
                raise RuntimeError(
                    "OpenAICompatibleLLMClient requires the 'openai' package; "
                    "install it or inject a FakeLLMClient for tests."
                ) from exc
            self._client = OpenAI(
                base_url=self.base_url,
                api_key=self.api_key,
                timeout=self.timeout,
                max_retries=self.max_retries,
                default_headers=self.extra_headers or None,
            )
        response = self._client.chat.completions.create(
            model=self.model_id,
            messages=[self._encode_message(m) for m in payload["messages"]],
            tools=payload.get("tools"),
            tool_choice=payload.get("tool_choice"),
            temperature=payload.get("temperature", 0.0),
            max_tokens=payload.get("max_tokens"),
            response_format=payload.get("response_format"),
        )
        # The SDK returns a pydantic-like object; serialise the choice.
        choice = response.choices[0].message
        return {
            "content": choice.content or "",
            "tool_calls": [self._encode_tool_call(tc) for tc in (choice.tool_calls or [])],
            "raw": response.model_dump() if hasattr(response, "model_dump") else {},
        }

    @staticmethod
    def _encode_message(msg: ChatMessage) -> dict[str, Any]:
        out: dict[str, Any] = {"role": msg.role, "content": msg.content}
        if msg.tool_calls:
            out["tool_calls"] = list(msg.tool_calls)
        if msg.tool_call_id is not None:
            out["tool_call_id"] = msg.tool_call_id
        return out

    @staticmethod
    def _encode_tool_call(tc: Any) -> dict[str, Any]:
        # ``tc`` is an SDK object with .id and .function (.name, .arguments).
        if isinstance(tc, dict):
            return tc
        fn = tc.function
        return {
            "id": tc.id,
            "type": "function",
            "function": {"name": fn.name, "arguments": fn.arguments},
        }

    def chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        tools: Optional[Sequence[dict[str, Any]]] = None,
        tool_choice: Optional[str] = None,
        temperature: float = 0.0,
        response_format: Optional[dict[str, Any]] = None,
        max_tokens: Optional[int] = None,
    ) -> ChatCompletion:
        """Return one chat completion from the endpoint."""
        payload: dict[str, Any] = {
            "messages": list(messages),
            "temperature": temperature,
        }
        if tools is not None:
            payload["tools"] = list(tools)
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
        if response_format is not None:
            payload["response_format"] = response_format
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        result = self._post(payload)
        return ChatCompletion(
            content=result["content"],
            tool_calls=result["tool_calls"],
            raw=result["raw"],
        )


# --- concrete adapter: deterministic test double -----------------------------

class FakeLLMClient:
    """A deterministic :class:`LLMClient` for tests.

    Matches a chat request against a list of scripted responses and returns
    the first whose ``matcher`` (a substring of the last user message's
    content, or ``None`` to match any) applies. Raises if no scripted
    response matches, so a test fails loudly rather than silently mocking.

    Construction does no I/O — the scripts are pure data.
    """

    def __init__(self, script: Sequence[dict[str, Any]]) -> None:
        # Each script entry: {"match": str|None, "content": str,
        # "tool_calls": [...], "raw": {...}}. ``match`` is matched as a
        # substring of the last user message content; None = default.
        self._script: list[dict[str, Any]] = list(script)
        self.calls: list[dict[str, Any]] = []

    def chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        tools: Optional[Sequence[dict[str, Any]]] = None,
        tool_choice: Optional[str] = None,
        temperature: float = 0.0,
        response_format: Optional[dict[str, Any]] = None,
        max_tokens: Optional[int] = None,
    ) -> ChatCompletion:
        last_user_content = ""
        for msg in reversed(messages):
            if msg.role == "user":
                last_user_content = msg.content
                break
        chosen: Optional[dict[str, Any]] = None
        default: Optional[dict[str, Any]] = None
        for entry in self._script:
            match = entry.get("match")
            if match is None:
                default = entry
                continue
            if match in last_user_content:
                chosen = entry
                break
        if chosen is None:
            chosen = default
        if chosen is None:
            raise LookupError(
                f"FakeLLMClient has no scripted response matching {last_user_content!r}"
            )
        self.calls.append(
            {
                "messages": list(messages),
                "tools": list(tools) if tools else None,
                "temperature": temperature,
            }
        )
        return ChatCompletion(
            content=chosen.get("content", ""),
            tool_calls=list(chosen.get("tool_calls", [])),
            raw=dict(chosen.get("raw", {})),
        )


__all__ = [
    "ChatMessage",
    "ChatCompletion",
    "LLMClient",
    "ContextTreeExtractor",
    "ToolSpecSynthesizer",
    "SystemPromptSynthesizer",
    "StudentModel",
    "TaskGenerator",
    "UserSimulatorModel",
    "TeacherModel",
    "OutcomeResponseEmitter",
    "Judge",
    "OpenAICompatibleLLMClient",
    "FakeLLMClient",
]
