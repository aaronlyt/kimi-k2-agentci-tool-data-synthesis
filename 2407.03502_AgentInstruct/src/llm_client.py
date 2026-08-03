"""Model/provider backend, injectable tool definitions, and the Tool-Use
``ApiSpec`` schema for AgentInstruct.

This module realizes the LLM/tool substrate of the generic Agent abstraction
(§2 / Alg-1, line 76: "an agent is powered by an LLM and can optionally have
the ability to use tools such as search APIs, code interpreter or a
calculator") and provides the API-description schema the Tool-Use Content
Transformation Flow synthesizes and parses (§2 / Alg-11; §2.3 lines 193,
203-298).

Substrate: raw OpenAI-compatible Chat Completions
-------------------------------------------------
The whole framework runs on the plain ``openai`` client's
``chat.completions.create`` API — the same call DeepSeek documents for tool
use (https://api-docs.deepseek.com/guides/tool_calls/). There is **no**
dependency on the OpenAI Agents SDK: multi-turn tool-calling is driven
explicitly (``messages`` + ``tools`` + ``tool_calls`` + ``role:"tool"``
results), which is what :func:`src.skills.tool_use.run_tool_conversation`
implements.

Three concerns:

1. :class:`Backend` / :func:`resolve_backend` — a ``Backend`` bundles ONE
   ``openai.OpenAI`` client with a model id (default ``"gpt-4"``, §1 line 27
   names GPT-4 as the teacher). ``resolve_backend`` accepts an already-built
   ``Backend`` (the "configure once, thread one handle" path from
   :func:`src.pipeline.configure_backend`) and returns it unchanged, or builds a
   client from an optional ``api_key`` / ``base_url`` (custom OpenAI-compatible
   provider such as DeepSeek).
2. :class:`ToolDef` + :func:`make_search_tool` / :func:`make_code_interpreter_tool`
   / :func:`make_calculator_tool` — a ``ToolDef`` pairs a Chat-Completions tool
   *schema* (``{"type":"function","function":{...}}``) with an ``execute(args)``
   callable. The paper names no concrete provider (§2 line 76; §1 lines 27-31),
   so each tool body is *injectable*: the factory wraps a caller-supplied
   ``impl``; if none is supplied ``execute`` raises a descriptive
   ``RuntimeError`` *when called* (not at import).
3. :class:`ApiParameter` / :class:`ApiSpec` — pydantic v2 models for the
   Tool-Use API-description JSON structure ``{name, description, parameters:
   {type, properties}, required}`` (§2.3 lines 203-298), plus
   :func:`apispec_to_tool_schema` which converts one ``ApiSpec`` into a
   Chat-Completions tool schema (slugifying the display name, which may contain
   spaces, into a valid ``function.name``).
"""

import json
import re
from dataclasses import dataclass
from typing import Any, Callable, Union

from openai import OpenAI
from pydantic import BaseModel, Field, model_validator

DEFAULT_MODEL = "gpt-4"


# --------------------------------------------------------------------------- #
# 1. Backend: one OpenAI client + model id                                    #
# --------------------------------------------------------------------------- #


@dataclass
class Backend:
    """One OpenAI-compatible Chat-Completions backend.

    Bundles a single :class:`openai.OpenAI` client with the teacher model id so
    the whole framework threads ONE handle (built once by
    :func:`src.pipeline.configure_backend`) rather than rebuilding a client per
    agent. Every :class:`src.agent.Agent` and
    :func:`src.skills.tool_use.run_tool_conversation` issues
    ``client.chat.completions.create(model=model_id, ...)`` against it.

    Attributes:
        client: The shared ``openai.OpenAI`` client (points at the configured
            provider, e.g. DeepSeek via ``base_url``).
        model_id: The teacher model id (§1 line 27 names GPT-4; the DeepSeek
            default in ``config.local.py`` is ``"deepseek-v4-flash"``).
    """

    client: OpenAI
    model_id: str


def resolve_backend(
    model: Union[str, "Backend", None] = None,
    *,
    api_key: Union[str, None] = None,
    base_url: Union[str, None] = None,
) -> "Backend":
    """Resolve ``model`` (+ optional provider overrides) into a :class:`Backend`.

    Three inputs are accepted so every existing call site keeps working:

    * ``model`` is already a :class:`Backend` (the value
      :func:`src.pipeline.configure_backend` threads everywhere) — returned
      unchanged, so a single shared client is reused and ``api_key`` /
      ``base_url`` are ignored (they are already baked into the client).
    * ``model`` is a model-id string (or ``None``) — a fresh ``openai.OpenAI``
      client is built from ``api_key`` / ``base_url``. When ``api_key`` is
      ``None`` the client reads ``OPENAI_API_KEY`` from the environment (no key
      is hard-wired); a custom ``base_url`` targets an OpenAI-compatible
      provider (§1 line 27 names GPT-4 as the teacher, default model id
      ``"gpt-4"``).

    Args:
        model: A :class:`Backend`, a model-id string, or ``None``
            (defaults to ``"gpt-4"``, §1 line 27).
        api_key: Optional API key for a custom OpenAI-compatible provider
            (ignored when ``model`` is already a :class:`Backend`).
        base_url: Optional base URL for a custom OpenAI-compatible provider
            (ignored when ``model`` is already a :class:`Backend`).

    Returns:
        A :class:`Backend` carrying one ``openai.OpenAI`` client + model id.
    """
    if isinstance(model, Backend):
        return model
    model_id = model if isinstance(model, str) and model else DEFAULT_MODEL
    client = OpenAI(api_key=api_key, base_url=base_url)
    return Backend(client=client, model_id=model_id)


# --------------------------------------------------------------------------- #
# 2. Tool definitions (schema + executor), injectable                         #
# --------------------------------------------------------------------------- #


def _tool_result_to_str(result) -> str:
    """Normalize a tool ``impl`` return value into a string for the ``"tool"``
    message ``content`` (Chat-Completions requires a string; DeepSeek tool_calls
    guide feeds the result back as ``{"role":"tool", "content": <str>}``)."""
    if isinstance(result, str):
        return result
    try:
        return json.dumps(result, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(result)


@dataclass
class ToolDef:
    """A Chat-Completions tool: its JSON schema paired with an executor.

    ``schema`` is the object placed in the ``tools=[...]`` argument of
    ``chat.completions.create`` (``{"type":"function","function":{name,
    description, parameters}}``); ``execute`` is the local callable the manual
    tool-call loop invokes when the model emits a ``tool_call`` for this tool,
    taking the parsed-JSON arguments dict and returning a string result (the
    ``role:"tool"`` message content — DeepSeek tool_calls guide).

    Attributes:
        schema: The Chat-Completions function-tool schema dict.
        execute: ``(arguments: dict) -> str`` — runs the tool and returns its
            result as a string.
    """

    schema: dict
    execute: Callable[[dict], str]

    @property
    def name(self) -> str:
        """The tool's ``function.name`` (dispatch key in the tool-call loop)."""
        return self.schema["function"]["name"]


def _function_tool(name: str, description: str, parameters: dict, impl, arg_key: str):
    """Build a single-parameter :class:`ToolDef` wrapping an injectable ``impl``.

    Shared body for the search / code-interpreter / calculator factories: the
    tool takes one string argument (``arg_key``) and calls ``impl(value)``. If
    ``impl`` is ``None`` the executor raises a descriptive ``RuntimeError`` when
    invoked (not at construction) — the paper names no concrete provider
    (§2 line 76; §1 lines 27-31).
    """

    schema = {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": parameters,
        },
    }

    def execute(arguments: dict) -> str:
        if impl is None:
            raise RuntimeError(
                f"{name} tool invoked but no provider is configured; pass an "
                f"`impl` callable to make_{name}_tool()."
            )
        return _tool_result_to_str(impl(arguments.get(arg_key, "")))

    return ToolDef(schema=schema, execute=execute)


def make_search_tool(impl: Union[Callable[[str], list], None] = None) -> ToolDef:
    """Build the search-API :class:`ToolDef` (§2 line 76; §1 lines 27-31).

    The paper names no concrete search provider, so the body is *injectable*:
    pass ``impl``, a callable taking a query string and returning a list of
    retrieved results. If ``impl`` is ``None`` the executor raises a descriptive
    ``RuntimeError`` only when the tool is actually invoked.
    """
    return _function_tool(
        name="search_api",
        description="Search for code/documents relevant to the query.",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "The search query."}
            },
            "required": ["query"],
        },
        impl=impl,
        arg_key="query",
    )


def make_code_interpreter_tool(
    impl: Union[Callable[[str], str], None] = None,
) -> ToolDef:
    """Build the code-interpreter :class:`ToolDef` (§2 line 76; §1 lines 27-31).

    Injectable ``impl`` takes a code string and returns its execution output;
    ``None`` yields an executor that raises a descriptive ``RuntimeError`` when
    invoked.
    """
    return _function_tool(
        name="code_interpreter",
        description="Execute the given code and return its output.",
        parameters={
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "The code to execute."}
            },
            "required": ["code"],
        },
        impl=impl,
        arg_key="code",
    )


def make_calculator_tool(
    impl: Union[Callable[[str], str], None] = None,
) -> ToolDef:
    """Build the calculator :class:`ToolDef` (§2 line 76; §1 lines 27-31).

    Injectable ``impl`` takes an arithmetic expression string and returns its
    evaluated result; ``None`` yields an executor that raises a descriptive
    ``RuntimeError`` when invoked.
    """
    return _function_tool(
        name="calculator",
        description="Evaluate the arithmetic expression and return the result.",
        parameters={
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "The arithmetic expression to evaluate.",
                }
            },
            "required": ["expression"],
        },
        impl=impl,
        arg_key="expression",
    )


# --------------------------------------------------------------------------- #
# 3. Tool-Use ApiSpec schema + ApiSpec -> Chat-Completions tool schema        #
# --------------------------------------------------------------------------- #


def slugify_tool_name(name: str) -> str:
    """Convert an API display name into a valid Chat-Completions ``function.name``.

    Tool-calling requires ``function.name`` to match ``^[A-Za-z0-9_-]+$``, but
    the paper's API names contain spaces (e.g. ``"Search Food Items"``, §2.3
    line 219). This replaces every run of disallowed characters with ``_`` and
    trims leading/trailing ``_``; an empty result falls back to ``"api"``. The
    caller is responsible for de-duplicating collisions (see
    :func:`src.skills.tool_use` where the slug->display map is built).
    """
    slug = re.sub(r"[^0-9A-Za-z_-]+", "_", name.strip()).strip("_")
    return slug or "api"


def apispec_to_tool_schema(spec: "ApiSpec", *, strict: bool = False) -> tuple[dict, str]:
    """Convert one :class:`ApiSpec` into a Chat-Completions function-tool schema.

    Returns ``(schema, slug)`` where ``slug`` is the slugified
    ``function.name`` (dispatch key) and ``schema`` is the object placed in
    ``tools=[...]``. The ``ApiSpec.parameters`` JSON object is used directly as
    the function ``parameters`` schema (its shape ``{type, properties}`` already
    matches, §2.3 lines 204-211), with ``required`` filled from
    :attr:`ApiSpec.required`.

    Args:
        spec: The API description.
        strict: When ``True``, set ``function.strict = True`` and add
            ``additionalProperties: false`` (DeepSeek strict mode
            requirements; note strict mode also requires *all* properties to be
            ``required``, so it is only appropriate for APIs with no optional
            parameters). Default ``False`` — portable across OpenAI/DeepSeek.

    Returns:
        ``(schema_dict, slug)``.
    """
    slug = slugify_tool_name(spec.name)
    parameters = dict(spec.parameters)
    parameters.setdefault("type", "object")
    parameters.setdefault("properties", {})
    parameters["required"] = list(spec.required)
    function: dict = {
        "name": slug,
        "description": spec.description,
        "parameters": parameters,
    }
    if strict:
        parameters["additionalProperties"] = False
        function["strict"] = True
    return {"type": "function", "function": function}, slug


class ApiParameter(BaseModel):
    """A single parameter of a Tool-Use API.

    Models the leaf parameter objects inside an ``ApiSpec.parameters.properties``
    block (§2.3 lines 207-211, 223-231): each has a ``type`` and a
    ``description``.

    Attributes:
        name: The parameter name (the property key, e.g. ``"limit"``,
            ``"query"``).
        type: The JSON-ish type string (e.g. ``"number"``, ``"string"``; §2.3
            lines 208, 225).
        description: Human-readable description of the parameter (§2.3 lines
            209, 226).
    """

    name: str
    type: str
    description: str


class ApiSpec(BaseModel):
    """A single Tool-Use API synthesized/parsed by the Tool-Use Content
    Transformation Flow (§2 / Alg-11; §2.3 lines 201-298).

    Verbatim structure from the paper's "Reconstructed Remaining APIs from the
    Library" example::

        {
          "name": "Search Food Items",
          "description": "...",
          "parameters": {"type": "object", "properties": {...}},
          "required": ["query"]
        }

    Use :meth:`model_validate_json` to parse an LLM-emitted API description.

    Attributes:
        name: The API name (§2.3 line 202, 219).
        description: The API description (§2.3 line 203, 220).
        parameters: The ``parameters`` object with its ``type`` and
            ``properties`` (§2.3 lines 204-211, 221-232).
        required: The list of required parameter names (§2.3 line 212, 233-235).
    """

    name: str
    description: str
    parameters: dict
    required: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _normalize_required(cls, data: Any) -> Any:
        """Tolerate ``required`` nested under ``parameters`` (the dominant
        OpenAI/JSON-Schema function-calling convention) when it is absent or
        null at the top level.

        The paper's verbatim ApiSpec shape (§2.3 lines 201-235) places
        ``required`` as a sibling of ``parameters``, and the
        synthesis/hypothesize/retrieval prompts all instruct that shape. In
        practice the teacher LLM frequently nests ``required`` *inside*
        ``parameters`` instead. Without this normalization that drift raises
        ValidationError at the (strict) synthesizer parse
        (:func:`src.skills.tool_use.ToolUseContentTransformationFlow._synthesize_from_code`)
        and silently drops APIs at the (lenient) hypothesize/retrieval parse
        (:func:`src.skills.tool_use._parse_api_list`). Here both placements are
        accepted; when neither is present, ``required`` defaults to ``[]``.
        """
        if isinstance(data, dict):
            if data.get("required") is None:
                params = data.get("parameters")
                nested = (
                    params.get("required") if isinstance(params, dict) else None
                )
                data["required"] = list(nested) if nested else []
        return data
