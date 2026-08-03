"""OpenAI-compatible LM-client adapters for SELF-INSTRUCT.

The paper queried OpenAI's closed ``davinci`` through the **legacy Completions**
surface (``client.completions.create(prompt=...) -> response.choices[0].text``;
§3 line 53 / §A.2 line 305). The three data-generation method modules
(``instruction_generation`` Alg-2, ``classification_identification`` Alg-3,
``instance_generation`` Alg-4/5) all call that exact surface -- they pass the
Table 4 sampling parameters and read ``response.choices[0].text``.

Modern OpenAI-compatible providers -- **including DeepSeek** -- expose ONLY the
**Chat Completions** surface; the legacy ``/v1/completions`` endpoint is not
served (verified against the official DeepSeek API docs,
https://api-docs.deepseek.com/). This module therefore provides an **adapter** --
:class:`DeepSeekLMClient` -- that exposes the SAME ``.completions.create(prompt=...,
**table4_params) -> choices[0].text`` surface the audited modules already call,
but routes the request through Chat Completions. Because the surface matches, no
audited method module is changed: the METHOD (few-shot prompt + Table 4
hyperparameters + Tables 5-8 templates) is byte-for-byte intact; only the
inference backend swaps.

**Completion -> Chat adaptation.** The paper's prompts (Tables 5-8) are
completion-style few-shot prompts -- a block of demonstrations that the model
*continues*. The adapter places the entire prompt verbatim as a single ``user``
message and prepends a short ``system`` message that directs the model to continue
it verbatim (see :data:`DEFAULT_CONTINUATION_SYSTEM_MESSAGE` and accommodation 3
below) -- the standard adaptation of a completion prompt to a chat model::

    messages = [{"role": "system", "content": <continue-verbatim instruction>},
                {"role": "user", "content": prompt}]

The Table 4 sampling parameters (``temperature`` / ``top_p`` /
``frequency_penalty`` / ``presence_penalty`` / ``max_tokens`` / ``stop``) are all
valid Chat Completions parameters for DeepSeek and are forwarded (with the
backend accommodations below applied).

[NOTE -- base-model deviation] The paper's closed ``davinci`` is replaced by
DeepSeek's ``deepseek-v4-flash`` (the Flash model; the ``deepseek-chat`` alias
retires 2026/07/24 per the DeepSeek docs, so the bare flash id is the
future-proof default). This is a base-model swap, not a method change: the same
prompts, the same decoding hyperparameters, the same pipeline. ``finetune.py``
(Alg-8) is unaffected -- it trains a local configurable causal LM via ``trl``,
not this client.

**DeepSeek backend accommodations (infra, not method).** Three provider
constraints/behaviors are absorbed in the adapter so the audited method modules
run unchanged; all preserve the method's intent:

1. **Continuation system message.** A chat model given a completion-style prompt
   as a bare ``user`` message tends to add conversational preamble and reformat
   (markdown, headings) instead of *continuing* the prompt -- e.g. it emits
   "Here is a series of tasks..." rather than the next ``Task N:`` line. A short
   ``system`` message directs it to continue verbatim, the inference mode the
   paper's ``davinci`` assumed. Disable with
   ``DeepSeekLMClient(system_message=None)``.
2. **Thinking disabled.** ``deepseek-v4-flash`` is a *thinking* model: it emits
   ``reasoning_content`` tokens before the answer. The Table-4 ``max_tokens``
   budgets (3 / 300 / 1024) are far too small to also host reasoning. The adapter
   sends ``thinking={"type": "disabled"}`` (via ``extra_body``) so the model
   continues directly. Disable with ``DeepSeekLMClient(disable_thinking=False)``
   (then raise the Table-4 budgets yourself).
3. **Degenerate ``top_p`` clamped.** DeepSeek requires ``top_p in (0, 1.0]``; the
   Table-4 classification/instance stages pass ``top_p=0``. The adapter clamps a
   non-positive ``top_p`` to a tiny epsilon. ``temperature=0`` already makes those
   decodes greedy, so the clamp preserves the deterministic-decode intent.

DeepSeek connection defaults are sourced -- in this precedence order -- from: a
constructor argument; an environment variable (``DEEPSEEK_API_KEY`` /
``DEEPSEEK_BASE_URL`` / ``DEEPSEEK_MODEL``); a local ``config.local.py`` file (see
:func:`_load_local_config`); and finally the built-in constants below.

================  =====================================================
base_url          ``https://api.deepseek.com`` (official OpenAI-compat endpoint)
model             ``deepseek-v4-flash``
api_key           ``config.local.py::DEFAULT_API_KEY`` (sent as ``Bearer ...``)
================  =====================================================
"""

from __future__ import annotations

import os
from types import SimpleNamespace
from typing import Any, Protocol, runtime_checkable

# Official DeepSeek OpenAI-compatible endpoint (api-docs.deepseek.com: "base_url
# (OpenAI) = https://api.deepseek.com"). The ``/v1`` suffix is optional; the bare host
# is used so the SDK posts to ``https://api.deepseek.com/chat/completions``.
DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com"
# The Flash model. ``deepseek-chat`` is a legacy alias that retires 2026/07/24
# (api-docs.deepseek.com), so the bare flash id is the future-proof default.
DEFAULT_DEEPSEEK_MODEL = "deepseek-v4-flash"

# Filename of the optional local config file (see :func:`_load_local_config`).
_LOCAL_CONFIG_FILENAME = "config.local.py"

# Accommodation 1: a completion-style few-shot prompt, wrapped as a chat ``user``
# message, makes a chat model add preamble / reformat instead of continuing. This
# system message directs verbatim continuation -- the inference mode the paper's
# davinci assumed. It is adapter infra (backend behavior); the method's prompts and
# Table-4 params are unaltered. Pass ``system_message=None`` to disable.
DEFAULT_CONTINUATION_SYSTEM_MESSAGE: str = (
    "Continue the user's message verbatim from the exact point it ends. "
    "Output ONLY the continuation. Do NOT add any preamble, introductory sentence, "
    "greeting, heading, acknowledgement, or markdown formatting (no **bold**, no "
    "headers). Reproduce the format of the examples above exactly -- the same "
    "numbering style and field labels -- and keep going in the same list."
)


@runtime_checkable
class LMClient(Protocol):
    """Structural type for the injected LM client.

    Any object whose ``completions.create(prompt=..., **table4_params)`` returns a
    response with ``.choices[0].text`` satisfies this -- the legacy OpenAI
    Completions client, :class:`DeepSeekLMClient`, or a test mock.
    """

    completions: Any

    def create(self, *args: Any, **kwargs: Any) -> Any: ...  # pragma: no cover


def _local_config_paths() -> list[str]:
    """Candidate filesystem paths for the optional local config file.

    Searched in order: the ``SELF_INSTRUCT_CONFIG`` env var; ``config.local.py`` in the
    current working directory; and ``config.local.py`` at the paper-directory root
    (two levels above this module: ``src/self_instruct/lm_client.py`` -> paper dir).
    """
    here = os.path.dirname(os.path.abspath(__file__))
    paper_dir = os.path.normpath(os.path.join(here, "..", ".."))
    candidates: list[str] = []
    env_path = os.environ.get("SELF_INSTRUCT_CONFIG")
    if env_path:
        candidates.append(env_path)
    candidates.append(os.path.join(os.getcwd(), _LOCAL_CONFIG_FILENAME))
    candidates.append(os.path.join(paper_dir, _LOCAL_CONFIG_FILENAME))
    return candidates


def _load_local_config() -> Any:
    """Load the optional local config file (``config.local.py``) if present.

    The file is plain Python defining module-level constants
    (``DEFAULT_BASE_URL`` / ``DEFAULT_API_KEY`` / ``DEFAULT_MODEL``). It is the primary
    source of the DeepSeek connection defaults, taking precedence over the built-in
    constants in this module (constructor args and env vars still override it).
    Returns ``None`` when no candidate file exists.

    This is how the backend is configured "from a local configure file" rather than
    purely from environment variables: put your key/URL/model in ``config.local.py``
    and ``DeepSeekLMClient()`` picks them up with no env plumbing.
    """
    import importlib.util

    for path in _local_config_paths():
        if path and os.path.isfile(path):
            spec = importlib.util.spec_from_file_location(
                "self_instruct._local_config", path
            )
            module = importlib.util.module_from_spec(spec)
            assert spec.loader is not None  # for type checkers; path is a real file
            spec.loader.exec_module(module)
            return module
    return None


def _adapt_chat_response(chat_response: Any) -> Any:
    """Re-expose a Chat Completions response as a Completions-style object.

    The method modules read ``response.choices[0].text``. A Chat Completions
    response carries the text under ``choices[i].message.content``; this helper
    wraps each choice so ``.text`` returns that content (``""`` when the model
    returned no content, e.g. a pure tool-call message). Only ``.choices`` /
    ``.text`` are accessed by the audited modules, so only those are re-exposed.
    """
    adapted_choices = []
    for choice in chat_response.choices:
        message = getattr(choice, "message", None)
        content = getattr(message, "content", None) if message is not None else None
        adapted_choices.append(SimpleNamespace(text=content if content is not None else ""))
    return SimpleNamespace(choices=adapted_choices)


class _CompletionsShim:
    """Exposes ``.create(prompt=..., **params)`` over a Chat-Completions-only client.

    This is the object bound to ``DeepSeekLMClient.completions``. It translates the
    Completions-style call the audited modules make into a Chat Completions call:

    * ``prompt`` (str) -> ``messages=[{system, continue-verbatim}, {user, prompt}]``
      (the system message is accommodation 1; pass ``system_message=None`` to drop
      it);
    * the ``model`` argument the modules pass (the paper's ``"davinci"``) is
      overridden with the configured backend model;
    * every other Table 4 parameter (``temperature`` / ``top_p`` /
      ``frequency_penalty`` / ``presence_penalty`` / ``max_tokens`` / ``stop``) is
      forwarded (with the DeepSeek accommodations applied -- see the module
      docstring);
    * the reply is re-exposed so ``response.choices[0].text`` holds the continuation.
    """

    # DeepSeek accepts top_p in (0, 1.0] only; the method's Table-4
    # classification/instance stages pass top_p=0. Clamp a non-positive top_p to this
    # epsilon -- temperature=0 already makes the decode greedy, so the clamp preserves
    # the method's deterministic-decode intent.
    DEGENERATE_TOP_P_FALLBACK: float = 1e-6

    def __init__(
        self,
        chat_completions: Any,
        model: str,
        disable_thinking: bool = True,
        system_message: str | None = DEFAULT_CONTINUATION_SYSTEM_MESSAGE,
    ) -> None:
        self._chat = chat_completions
        self._model = model
        # Accommodation 2: DeepSeek's flash model is a *thinking* model; disabling
        # thinking makes it continue the prompt directly (davinci-equivalent), which
        # is what the Table-4 max_tokens budgets assume.
        self._disable_thinking = disable_thinking
        # Accommodation 1: direct the chat model to continue the prompt verbatim
        # (no preamble / reformatting), as a completion model would.
        self._system_message = system_message

    def create(self, prompt: Any = None, model: Any = None, **kwargs: Any) -> Any:
        # Completion prompts are completion-style few-shot blocks; wrap the whole
        # prompt verbatim as a single user message. Tolerate a list-of-strings
        # prompt (the legacy Completions API allowed it) by joining.
        if isinstance(prompt, list):
            content = "\n".join(str(p) for p in prompt)
        else:
            content = prompt if prompt is not None else ""
        messages: list[dict[str, str]] = []
        if self._system_message:
            messages.append({"role": "system", "content": self._system_message})
        messages.append({"role": "user", "content": content})
        # Forward every Table 4 parameter; override the model with the configured
        # backend (the modules pass the paper's closed "davinci").
        chat_kwargs = dict(kwargs)
        chat_kwargs["model"] = self._model
        # Accommodation 3: clamp a degenerate top_p (<=0) into DeepSeek's (0, 1.0]
        # range. temperature=0 already makes the decode greedy, so this preserves
        # the method's intent.
        top_p = chat_kwargs.get("top_p", None)
        if top_p is not None and top_p <= 0:
            chat_kwargs["top_p"] = self.DEGENERATE_TOP_P_FALLBACK
        # Accommodation 2: disable the flash model's thinking mode so it continues
        # the prompt directly. Passed via extra_body (non-OpenAI-standard field).
        if self._disable_thinking:
            extra_body = chat_kwargs.get("extra_body")
            if not isinstance(extra_body, dict):
                extra_body = {}
            extra_body.setdefault("thinking", {"type": "disabled"})
            chat_kwargs["extra_body"] = extra_body
        chat_response = self._chat.create(messages=messages, **chat_kwargs)
        return _adapt_chat_response(chat_response)


class DeepSeekLMClient:
    """LM client backed by DeepSeek's OpenAI-compatible Chat Completions API.

    Exposes ``client.completions.create(prompt=..., **table4_params)`` returning an
    object whose ``.choices[0].text`` holds the model's continuation -- the exact
    surface the audited SELF-INSTRUCT modules call -- while internally routing to
    Chat Completions on the ``deepseek-v4-flash`` model (with a continuation system
    message, thinking disabled, and degenerate ``top_p`` clamped; see the module
    docstring).

    Connection defaults are resolved per setting with the precedence: constructor
    arg > environment variable > ``config.local.py`` > built-in constant. So a bare
    ``DeepSeekLMClient()`` works as soon as ``config.local.py`` is present.

    Args:
        api_key: DeepSeek API key. Precedence: this arg > ``DEEPSEEK_API_KEY`` env var
            > ``config.local.py::DEFAULT_API_KEY``. Required if none are set.
        base_url: OpenAI-compatible base URL. Precedence: this arg >
            ``DEEPSEEK_BASE_URL`` env var > ``config.local.py::DEFAULT_BASE_URL`` >
            the official DeepSeek endpoint.
        model: Model id. Precedence: this arg > ``DEEPSEEK_MODEL`` env var >
            ``config.local.py::DEFAULT_MODEL`` > ``deepseek-v4-flash``.
        disable_thinking: DeepSeek's flash model is a *thinking* model. The method's
            Table-4 token budgets assume direct prompt continuation, so thinking is
            DISABLED by default (the davinci-equivalent inference mode). Set
            ``False`` to keep thinking (then raise the Table-4 ``max_tokens``
            yourself, or the small budgets yield empty content).
        system_message: A ``system`` message directing the chat model to continue the
            prompt verbatim (accommodation 1). Defaults to
            :data:`DEFAULT_CONTINUATION_SYSTEM_MESSAGE`. Pass ``None`` to wrap the
            prompt as a bare ``user`` message (original behavior -- chat models then
            add preamble/reformatting).

    Raises:
        ImportError: if the ``openai`` package is not installed.
        ValueError: if no API key is available.
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        disable_thinking: bool = True,
        system_message: str | None = DEFAULT_CONTINUATION_SYSTEM_MESSAGE,
    ) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover - exercised at runtime only
            raise ImportError(
                "DeepSeekLMClient requires the `openai` package: pip install openai"
            ) from exc

        # The optional local config file (config.local.py) is the primary default
        # source; constructor args and env vars override it, the built-in constants
        # are the final fallback.
        local = _load_local_config()
        cfg_key = getattr(local, "DEFAULT_API_KEY", None)
        cfg_base = getattr(local, "DEFAULT_BASE_URL", DEFAULT_DEEPSEEK_BASE_URL)
        cfg_model = getattr(local, "DEFAULT_MODEL", DEFAULT_DEEPSEEK_MODEL)

        resolved_key = api_key or os.environ.get("DEEPSEEK_API_KEY") or cfg_key
        if not resolved_key:
            raise ValueError(
                "No DeepSeek API key found. Put DEFAULT_API_KEY in config.local.py, "
                "pass api_key=, or set the DEEPSEEK_API_KEY environment variable."
            )
        resolved_base_url = (
            base_url or os.environ.get("DEEPSEEK_BASE_URL") or cfg_base
        )
        self.model = model or os.environ.get("DEEPSEEK_MODEL") or cfg_model
        self.disable_thinking = disable_thinking
        self.system_message = system_message

        self._client = OpenAI(api_key=resolved_key, base_url=resolved_base_url)
        # The Completions surface the audited modules call, routed to Chat.
        self.completions = _CompletionsShim(
            self._client.chat.completions,
            self.model,
            disable_thinking=disable_thinking,
            system_message=system_message,
        )
