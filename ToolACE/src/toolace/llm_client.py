"""OpenAI-compatible LLM client for the ToolACE pipeline.

This module wraps the ``openai`` Python SDK (``openai>=1.x``) so every
generation / verification LLM call in the pipeline -- Alg-1 speciation &
evolution agents (Sec. 2.1 lines 54/58), Alg-2 user / assistant / tool agents
(Sec. 2.2.1 line 72), the Alg-4 directive surface (Sec. 2.2.3 line 106), and
Alg-6's three verifier experts + auxiliary checks (Sec. 2.3 line 124) -- goes
through ONE uniform interface. The default model is ``deepseek-v4-flash``
(addendum D1 line 26); ``base_url`` and ``api_key`` are configurable so any
OpenAI-compatible endpoint can serve it.

This client does NOT compute Eq. (1). Eq. (1) is the per-token mean NLL of the
response under the LOCAL evaluator ``M`` and lives in
``src/toolace/sdg/complexity.py`` (loaded via ``transformers``, addendum D1.1).
Log-probs exposed here are an optional diagnostic surface only -- no algorithm
step in the current plan reads them (Alg-6 experts return parsed JSON
verdicts, not confidence scores).

API shape (confirmed against the ``openai`` SDK at ``openai>=1.x``): on the
*chat*-completions endpoint ``logprobs`` is a **boolean** and the count of
returned alternatives is ``top_logprobs: int`` (0-20); the ``logprobs: int``
form belongs to the legacy *completions* endpoint. ``chat.completions.create``
returns a ``ChatCompletion`` whose ``choices[i].message.content`` is
``Optional[str]`` (it may be ``None`` or empty when the model refuses or
returns no content), so the wrapper normalizes both to an empty string.

``n>1`` fallback (REQUIRED). Many OpenAI-compatible endpoints -- DeepSeek-
compatible ones included -- reject or silently ignore server-side ``n``.
Alg-2's consistency vote (Sec. 2.2.1 line 72) depends on getting ``k``
independent samples, so when ``supports_n`` is False, or a first ``n=k``
request errors or returns fewer than ``k`` choices, ``generate`` falls back to
``k`` sequential single-sample calls at the same temperature and caches the
result in ``supports_n``.

JSON mode (``response_format``). Callers that need a strict JSON reply -- the
Alg-6 verifier experts, whose un-parseable output is the one transient drop
path in the pipeline -- pass ``response_format={"type": "json_object"}``. It is
BEST-EFFORT: some OpenAI-compatible models (notably reasoning models) reject
``response_format``, so :meth:`_create` retries once WITHOUT it on any error,
letting the caller's existing parse + retry absorb a non-conformant reply. Deep-
Seek's JSON mode also requires the literal token ``json`` somewhere in the
prompt; every expert prompt already contains ``"JSON object"``, so that rule is
satisfied.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import openai

from .config import DEFAULT_MODEL, LLM_SUPPORTS_N

logger = logging.getLogger(__name__)


@dataclass
class GenerationResult:
    """One generated sample returned by :meth:`LLMClient.generate`.

    ``text`` is the assistant message content (normalized to ``""`` when the
    endpoint returned ``None``). ``sampled_logprobs`` carries the per-token
    log-probabilities of the generated content when ``logprobs=True`` was
    requested (one ``float`` per generated token, in order); it is ``None``
    when log-probs were not requested or the endpoint omitted them.
    """

    text: str
    sampled_logprobs: Optional[list[float]] = field(default=None)


class LLMClient:
    """Thin wrapper over ``openai.OpenAI`` exposing a uniform ``generate``.

    Constructed once per pipeline run and shared by every generation /
    verification agent (Alg-1, Alg-2, Alg-4 surface, Alg-6). The wrapped
    ``openai.OpenAI`` client is constructed with the supplied ``base_url`` and
    ``api_key`` so any OpenAI-compatible endpoint can serve ``deepseek-v4-flash``
    or any other configured model id.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        supports_n: Optional[bool] = LLM_SUPPORTS_N,
    ) -> None:
        self.model = model
        self.base_url = base_url
        self.api_key = api_key
        # ``supports_n`` is probed lazily on the first ``n>1`` request when it
        # starts as ``None`` (addendum D1 lines 24-25); once probed it is
        # cached so later ``n>1`` calls skip the probe.
        self.supports_n = supports_n
        self._client = openai.OpenAI(base_url=base_url, api_key=api_key)

    # -- public API ---------------------------------------------------------

    def generate(
        self,
        prompt: str,
        *,
        temperature: float,
        max_tokens: int,
        n: int = 1,
        logprobs: bool = False,
        top_logprobs: Optional[int] = None,
        response_format: Optional[dict] = None,
    ) -> list[GenerationResult]:
        """Generate ``n`` samples for ``prompt`` via chat-completions.

        Maps to ``client.chat.completions.create(model=..., messages=[{"role":
        "user", "content": prompt}], temperature=..., max_tokens=..., n=...,
        logprobs=..., top_logprobs=...)`` and returns one
        :class:`GenerationResult` per requested sample.

        ``n>1`` is used by Alg-2's consistency vote (Sec. 2.2.1 line 72). When
        the endpoint does not honour server-side ``n`` -- ``supports_n is
        False``, or the ``n=k`` request errors, or it returns ``< k`` choices --
        this method falls back to ``k`` sequential single-sample calls at the
        same temperature and caches the outcome in ``supports_n``.

        ``response_format`` (e.g. ``{"type": "json_object"}``) opts a call into
        JSON mode; it is honored on every path but only the Alg-6 verifier
        experts use it. See the module docstring for the best-effort fallback.
        """
        if n <= 1:
            return self._generate_one(
                prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                logprobs=logprobs,
                top_logprobs=top_logprobs,
                response_format=response_format,
            )

        # ``n > 1`` path: try server-side ``n`` once unless we already know the
        # endpoint rejects it.
        if self.supports_n is not False:
            try:
                results = self._generate_n(
                    prompt,
                    n=n,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    logprobs=logprobs,
                    top_logprobs=top_logprobs,
                    response_format=response_format,
                )
                if len(results) == n:
                    # The endpoint honoured server-side ``n`` for this call.
                    if self.supports_n is None:
                        self.supports_n = True
                    return results
                # Short return: the endpoint silently ignored part of ``n`` --
                # fall through to the sequential path and record the inability.
            except Exception:
                # Endpoint rejected server-side ``n`` (e.g. 400 Bad Request on
                # the ``n`` parameter). Fall through to the sequential path.
                pass
            self.supports_n = False

        # Sequential fallback: ``k`` independent single-sample calls at the same
        # temperature. This realizes the ``k`` independent samples Alg-2 needs
        # regardless of the endpoint's ``n`` support.
        return self._generate_sequential(
            prompt,
            n=n,
            temperature=temperature,
            max_tokens=max_tokens,
            logprobs=logprobs,
            top_logprobs=top_logprobs,
            response_format=response_format,
        )

    # -- internals ----------------------------------------------------------

    def _create(
        self,
        prompt: str,
        *,
        n: int,
        temperature: float,
        max_tokens: int,
        logprobs: bool,
        top_logprobs: Optional[int],
        response_format: Optional[dict] = None,
    ) -> Any:
        """Issue a single ``chat.completions.create`` request.

        When ``response_format`` is set and the endpoint rejects it (some
        OpenAI-compatible models -- notably reasoning models -- do not support
        JSON mode), the request is retried ONCE without ``response_format`` so a
        run never breaks on the unsupported parameter; the caller's parse +
        retry still handle a non-conformant reply.
        """
        kwargs: dict = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "n": n,
            "logprobs": logprobs,
        }
        # ``top_logprobs`` is only meaningful when ``logprobs`` is True, and the
        # SDK rejects sending it alone. Pass it only alongside ``logprobs=True``
        # and only when the caller asked for it.
        if logprobs and top_logprobs is not None:
            kwargs["top_logprobs"] = top_logprobs
        if response_format is not None:
            kwargs["response_format"] = response_format
        try:
            return self._client.chat.completions.create(**kwargs)
        except Exception:
            # JSON mode is best-effort: if the call failed while
            # ``response_format`` was set, retry once without it (covers models
            # / endpoints that reject the parameter). Genuine non-response_format
            # failures (auth, network) re-raise on the second attempt.
            if response_format is None:
                raise
            logger.debug(
                "chat.completions.create with response_format=%s failed; "
                "retrying without JSON mode (model may not support it).",
                response_format,
            )
            kwargs.pop("response_format", None)
            return self._client.chat.completions.create(**kwargs)

    def _generate_n(
        self,
        prompt: str,
        *,
        n: int,
        temperature: float,
        max_tokens: int,
        logprobs: bool,
        top_logprobs: Optional[int],
        response_format: Optional[dict] = None,
    ) -> list[GenerationResult]:
        """Request ``n`` choices in one server-side call and map them.

        Assumes the caller has already decided server-side ``n`` is worth
        trying; the caller handles short returns and exceptions.
        """
        completion = self._create(
            prompt,
            n=n,
            temperature=temperature,
            max_tokens=max_tokens,
            logprobs=logprobs,
            top_logprobs=top_logprobs,
            response_format=response_format,
        )
        return [self._choice_to_result(ch) for ch in completion.choices]

    def _generate_sequential(
        self,
        prompt: str,
        *,
        n: int,
        temperature: float,
        max_tokens: int,
        logprobs: bool,
        top_logprobs: Optional[int],
        response_format: Optional[dict] = None,
    ) -> list[GenerationResult]:
        """Issue ``n`` independent single-sample requests sequentially."""
        results: list[GenerationResult] = []
        for _ in range(n):
            results.append(
                self._generate_one(
                    prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    logprobs=logprobs,
                    top_logprobs=top_logprobs,
                    response_format=response_format,
                )[0]
            )
        return results

    def _generate_one(
        self,
        prompt: str,
        *,
        temperature: float,
        max_tokens: int,
        logprobs: bool,
        top_logprobs: Optional[int],
        response_format: Optional[dict] = None,
    ) -> list[GenerationResult]:
        """Issue a single-sample request and return a one-element list."""
        completion = self._create(
            prompt,
            n=1,
            temperature=temperature,
            max_tokens=max_tokens,
            logprobs=logprobs,
            top_logprobs=top_logprobs,
            response_format=response_format,
        )
        return [self._choice_to_result(ch) for ch in completion.choices]

    @staticmethod
    def _choice_to_result(choice: Any) -> GenerationResult:
        """Map one ``ChatCompletion.choice`` to a :class:`GenerationResult`.

        ``choice.message.content`` is ``Optional[str]`` on the chat endpoint --
        it may be ``None`` or empty when the model refuses or returns no content
        -- so both are normalized to ``""``.
        """
        message = getattr(choice, "message", None)
        text = getattr(message, "content", None) if message is not None else None
        if text is None:
            text = ""
        sampled_logprobs = LLMClient._extract_sampled_logprobs(choice)
        return GenerationResult(text=text, sampled_logprobs=sampled_logprobs)

    @staticmethod
    def _extract_sampled_logprobs(choice: Any) -> Optional[list[float]]:
        """Extract the per-token log-probs of a generated choice, if present.

        The chat-completions response exposes them as
        ``choice.logprobs.content`` -- a list of ``ChatCompletionTokenLogprob``
        objects, each carrying ``token`` (str) and ``logprob`` (float). Returns
        ``None`` when the endpoint omitted log-probs (i.e. the caller did not
        request ``logprobs=True`` or the endpoint does not support them).
        """
        logprobs_obj = getattr(choice, "logprobs", None)
        if logprobs_obj is None:
            return None
        content = getattr(logprobs_obj, "content", None)
        if not content:
            return None
        out: list[float] = []
        for tok in content:
            logprob = getattr(tok, "logprob", None)
            if logprob is None:
                continue
            out.append(float(logprob))
        return out if out else None
