"""OpenAI-compatible default ``LLMClient`` (Alg-1).

Realizes plan §2 / Alg-1 step 2. The client wraps an ``openai.OpenAI``
substrate built from :class:`~config.Config` (the locked architecture
decision: "an OpenAI-compatible LLMClient ... and embeddings via one shared
client"). The substrate is the plain ``openai`` Chat-Completions API —
deliberately NOT the OpenAI Agents SDK — matching
``2407.03502_AgentInstruct/src/llm_client.py``.

  - ``OpenAILLMClient.chat``: text via ``client.chat.completions.create``;
    structured output via ``client.chat.completions.parse(response_format=<Pydantic
    BaseModel>)``. On ``message.refusal`` (truthy) it raises
    :class:`StructuredOutputRefusal` — never a silent fallback.

The historical ``OpenAIEmbedder`` / ``build_embedding_client`` RETIRED onto
the shared :class:`~toolsynth.llm.embedder.OpenAICompatEmbedder` (same
``embeddings.create`` semantics, separate-endpoint support folded in); the
method pipeline constructs it directly.

API signatures verified via context7 ``/openai/openai-python`` (``.parse()``
Pydantic example; refusal truthiness semantics).
"""

from __future__ import annotations

from typing import Any, Optional, Union

from openai import OpenAI
from pydantic import BaseModel

from ..config import Config
from .interfaces import LLMClient


class StructuredOutputRefusal(RuntimeError):
    """Raised when the LLM refuses a structured-output request (Alg-1/Alg-2).

    Carries the refusal text so the failing operator is identifiable from the
    error message; never silently returns a fallback (plan §2 / Alg-2 boundary
    conditions).
    """


def _is_structured_response_format(response_format: Any) -> bool:
    """``True`` when ``response_format`` is a Pydantic model CLASS (structured)."""
    return isinstance(response_format, type) and issubclass(response_format, BaseModel)


def build_openai_client(config: Config) -> OpenAI:
    """Build the ONE shared ``openai.OpenAI`` client from config.

    An empty ``api_key`` falls through to ``None`` so the SDK reads
    ``OPENAI_API_KEY`` from the environment (AgentInstruct convention); if
    neither config nor env supplies a key, the SDK raises ``OpenAIError`` at
    construction — which we do NOT catch-and-hide (plan §2 / Alg-1 boundary
    conditions).

    ``timeout`` forwards ``config.fetch_timeout`` when set, else ``60.0``
    (【推断 robustness — the SDK default of ~600s holds each call for ten
    minutes before retrying, which stalls the pipeline on an unresponsive
    OpenAI-compatible endpoint】). ``max_retries=2`` bounds retry fan-out
    (【推断 — SDK default of 2 is retained explicitly】).
    """
    timeout = config.fetch_timeout if config.fetch_timeout is not None else 60.0
    return OpenAI(
        api_key=config.api_key or None,
        base_url=config.base_url or None,
        timeout=timeout,
        max_retries=2,
    )


class OpenAILLMClient(LLMClient):
    """Default :class:`LLMClient` over the OpenAI Chat-Completions API.

    Constructed with a :class:`Config` and an optional shared ``OpenAI`` client
    (when ``client`` is ``None`` one is built via :func:`build_openai_client`).
    Raises :class:`ValueError` at construction when ``config.llm_model`` is
    empty so a missing model id fails fast and descriptively.
    """

    def __init__(self, config: Config, client: Optional[OpenAI] = None) -> None:
        if not config.llm_model:
            raise ValueError(
                "config.llm_model is empty; set LLM_MODEL (or DEFAULT_MODEL) in "
                "config.local.py so the LLM client knows which model to call."
            )
        self._config = config
        self._client = client if client is not None else build_openai_client(config)

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: Optional[str] = None,
        response_format: Union[type[BaseModel], dict, None] = None,
        temperature: Optional[float] = None,
        tools: Optional[list[Any]] = None,
    ) -> Union[str, BaseModel]:
        """Chat completion — text or structured (Pydantic) output.

        - ``response_format`` is a ``BaseModel`` subclass -> structured output
          via ``chat.completions.parse``; returns the parsed model instance.
        - ``response_format`` is a dict (JSON mode) or ``None`` -> plain
          ``chat.completions.create``; returns the assistant message text.
        """
        model_id = model or self._config.llm_model
        if _is_structured_response_format(response_format):
            return self._structured_chat(
                model_id, messages, response_format, temperature, tools
            )
        return self._text_chat(
            model_id, messages, response_format, temperature, tools
        )

    def _text_chat(
        self,
        model_id: str,
        messages: list[dict[str, Any]],
        response_format: Union[dict, None],
        temperature: Optional[float],
        tools: Optional[list[Any]],
    ) -> str:
        completion = self._client.chat.completions.create(
            model=model_id,
            messages=messages,
            response_format=response_format,
            temperature=temperature,
            tools=tools,
        )
        msg = completion.choices[0].message
        # Refusal parity with _structured_chat (openai sets ``refusal`` on the
        # message regardless of structured vs plain-text mode). A truthy refusal
        # means ``content`` is None — surfacing it as "" would silently drop
        # agent_summarize / summarize_to_goal refusals (Alg-1/Alg-2 boundary).
        if getattr(msg, "refusal", None):
            raise StructuredOutputRefusal(f"LLM refused: {msg.refusal}")
        return msg.content or ""

    def _structured_chat(
        self,
        model_id: str,
        messages: list[dict[str, Any]],
        response_format: type[BaseModel],
        temperature: Optional[float],
        tools: Optional[list[Any]],
    ) -> BaseModel:
        import openai

        # parse() client-validates ``tools`` and raises TypeError on None
        # (unlike create(), which accepts Optional) — omit unset kwargs.
        kwargs: dict[str, Any] = {}
        if temperature is not None:
            kwargs["temperature"] = temperature
        if tools is not None:
            kwargs["tools"] = tools
        try:
            completion = self._client.chat.completions.parse(
                model=model_id,
                messages=messages,
                response_format=response_format,
                **kwargs,
            )
        except openai.BadRequestError:
            # Some OpenAI-compatible gateways reject ``json_schema``
            # (tokenhub deepseek-v4-pro: "Supported formats: json_object") —
            # mirror the shared client's response_format fallback (ToolACE
            # precedent): degrade to json_object (schema in the prompt), then
            # bare JSON, and validate client-side against the Pydantic model.
            # The fallback returns the already-validated model instance.
            return self._json_mode_fallback(
                model_id, messages, response_format, kwargs
            )
        message = completion.choices[0].message
        # Refusal is checked by truthiness (openai maybe_parse_content semantics,
        # verified via context7): a truthy refusal -> parsed is None.
        if getattr(message, "refusal", None):
            raise StructuredOutputRefusal(
                f"LLM refused structured output for {response_format.__name__}: "
                f"{message.refusal}"
            )
        parsed = getattr(message, "parsed", None)
        if parsed is None:
            raise StructuredOutputRefusal(
                f"LLM returned no parsed structured output for "
                f"{response_format.__name__}"
            )
        return parsed

    def _json_mode_fallback(
        self,
        model_id: str,
        messages: list[dict[str, Any]],
        response_format: type[BaseModel],
        kwargs: dict[str, Any],
    ) -> Any:
        """Retry a structured request with weaker response_format modes.

        Tries ``{"type": "json_object"}`` with the Pydantic JSON Schema
        appended to the messages, then a bare retry; validates the reply with
        ``model_validate_json`` (after markdown-fence stripping). Raises
        :class:`StructuredOutputRefusal` when every mode is rejected or the
        reply does not validate — never a silent fallback.
        """
        import json

        import openai
        from pydantic import ValidationError

        schema = json.dumps(
            response_format.model_json_schema(), ensure_ascii=False
        )
        schema_messages = list(messages) + [
            {
                "role": "system",
                "content": (
                    "Respond with ONLY a JSON object that validates against "
                    "this JSON Schema — no markdown fences, no extra text:\n"
                    f"{schema}"
                ),
            }
        ]
        completion = None
        last_error: Optional[BaseException] = None
        for response_format_dict in ({"type": "json_object"}, None):
            call_kwargs = dict(kwargs)
            if response_format_dict is not None:
                call_kwargs["response_format"] = response_format_dict
            try:
                completion = self._client.chat.completions.create(
                    model=model_id,
                    messages=schema_messages,
                    **call_kwargs,
                )
                break
            except openai.BadRequestError as exc:
                last_error = exc
        content = ""
        if completion is not None:
            content = (completion.choices[0].message.content or "").strip()
            if content.startswith("```"):
                content = content.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
        if not content:
            raise StructuredOutputRefusal(
                f"endpoint rejected every structured-output mode for "
                f"{response_format.__name__}: {last_error}"
            )
        try:
            return response_format.model_validate_json(content)
        except ValidationError as exc:
            raise StructuredOutputRefusal(
                f"json-mode reply failed {response_format.__name__} "
                f"validation: {exc}"
            ) from exc
