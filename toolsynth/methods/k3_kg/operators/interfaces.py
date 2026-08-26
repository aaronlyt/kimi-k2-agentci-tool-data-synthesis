"""Pluggable operator interfaces, shared DTOs, and the ``Ops`` bundle.

Realizes plan §2 / Alg-1 step 1: the Protocol contracts for the five operator
roles (``LLMClient`` / ``Embedder`` / ``WebSearcher`` / ``WebFetcher`` /
``MaterialSummarizer``), the shared data containers that flow between them
(``SearchHit`` / ``FetchedDoc`` / ``Material``), and the single ``Ops`` bundle
threaded through every ``agent_*`` operator (Alg-2) and every pipeline phase
(Alg-4 … Alg-14).

This module is dependency-free (pure typing + stdlib dataclasses). ``Ops`` is
DECLARED here — not in ``main.py`` — so no downstream module has to import the
entrypoint. Concrete default clients live in the sibling modules
(``llm_client.py``, ``web_fetcher.py``, ``web_searcher.py``, ``summarizer.py``)
and are merely *constructed* by ``main.py:build_ops``.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Literal, Optional, Protocol, Union

if TYPE_CHECKING:  # avoid a runtime pydantic dependency in this typing module
    from pydantic import BaseModel


# --------------------------------------------------------------------------- #
# Shared data containers (stdlib dataclasses — no validation needed)          #
# --------------------------------------------------------------------------- #


@dataclass
class SearchHit:
    """A single web-search result (plan §2 / Alg-1, ``WebSearcher.search``).

    Attributes:
        url: Canonical result URL (dedup key in Alg-8 ``dedup_by_url``).
        title: Result title from the search backend.
        snippet: Short excerpt returned by the backend.
        query: The originating query string (Alg-8 attaches the hit's query).
    """

    url: str
    title: str = ""
    snippet: str = ""
    query: str = ""


@dataclass
class FetchedDoc:
    """Full fetched page content (plan §2 / Alg-1, ``WebFetcher.fetch``).

    Attributes:
        url: The URL that was fetched.
        markdown: Page content as markdown (Jina-Reader output).
        status: HTTP status code returned by the fetcher.
    """

    url: str
    markdown: str = ""
    status: int = 0


@dataclass
class Material:
    """A retrieved, goal-summarized piece of training material.

    Realizes the Alg-1 ``Material`` contract. ``image_urls`` is populated
    deterministically in Phase D (Alg-8 ``scan_image_urls``) by scanning the
    fetched markdown and is read directly by the Alg-9 feasibility check
    (``phase_e_dispatch.py``) and the Alg-12 image/chart extractor
    (``phase_e_vision.py``) (plan §2 / Alg-1 【推断 — Fig.9's Vision task type
    and §7.3 line 289 require an image field the reconstruction does not
    name】).

    Attributes:
        url: Source URL.
        markdown: The fetched full markdown (kept for evidence / image scan).
        summary: Goal-directed summary scoped to ``query`` (Alg-8).
        type: One of ``{"academic","blog","code_repo"}`` (Fig.9); filled by
            ``MaterialSummarizer.classify`` in Alg-8.
        query: The originating query.
        image_urls: Image/chart URLs scanned from ``markdown`` (Alg-8); read
            directly (``bool(material.image_urls)``) by Alg-9 feasibility and
            Alg-12 extraction.
    """

    url: str
    markdown: str = ""
    summary: str = ""
    type: Optional[str] = None
    query: str = ""
    image_urls: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Operator Protocols                                                          #
# --------------------------------------------------------------------------- #


class LLMClient(Protocol):
    """OpenAI-compatible chat + structured-output client (Alg-1, Alg-2)."""

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: Optional[str] = None,
        response_format: Union[type["BaseModel"], dict, None] = None,
        temperature: Optional[float] = None,
        tools: Optional[list[Any]] = None,
    ) -> Union[str, "BaseModel"]:
        """Return assistant text, or a parsed Pydantic instance when
        ``response_format`` is a ``BaseModel`` subclass (structured output).

        Implementations MUST raise a descriptive error on structured-output
        refusal (``message.refusal``) — never silently return a fallback
        (Alg-1/Alg-2 boundary conditions).
        """


class Embedder(Protocol):
    """Embedding client producing the concept vectors for dedup/related recall."""

    def embed(self, text: Union[str, list[str]]) -> Union[list[float], list[list[float]]]:
        """Embed a single string (-> one vector) or a batch (-> list of vectors).

        Used for the concept-node vectors of Alg-3/Alg-4/Alg-5 and the
        related-node recall of Alg-3 (reconstruction §1 line 49; §3 line 153).
        """


class WebSearcher(Protocol):
    """Multi-query web search returning ranked :class:`SearchHit` lists."""

    def search(
        self,
        queries: Union[list[str], str],
        topk: int = 10,
    ) -> list[SearchHit]:
        """Return up to ``topk`` hits per query (``topk=10`` per Alg-1/Alg-8).

        When no backend is configured, the default implementation raises a
        descriptive ``RuntimeError`` at call time (Alg-1 injectable convention).
        """


class WebFetcher(Protocol):
    """Full-content fetcher (Jina-Reader-style: URL -> markdown)."""

    def fetch(self, url: str) -> FetchedDoc:
        """Fetch ``url`` and return its content as a :class:`FetchedDoc`.

        Non-2xx responses raise a descriptive error carrying status + url
        (Alg-1 boundary conditions).
        """


class MaterialSummarizer(Protocol):
    """Goal-directed summarizer + Fig.9 material-type classifier."""

    def summarize_to_goal(self, doc: FetchedDoc, goal: str) -> Material:
        """Produce a concise :class:`Material` whose summary is scoped to ``goal``.

        Realizes Alg-8 ``summarize_to_goal`` (reconstruction §6 line 224).
        ``Material.type`` is left for the caller to fill via :meth:`classify`.
        """

    def classify(
        self, url: str, markdown: str
    ) -> Literal["academic", "blog", "code_repo"]:
        """Classify a fetched doc into one of the Fig.9 material types.

        Always an LLM structured-output call given the URL + whatever markdown
        exists (Alg-1 / Alg-8 — no separate URL-heuristic path).
        """


# --------------------------------------------------------------------------- #
# The Ops bundle — threaded through every operator and phase                  #
# --------------------------------------------------------------------------- #


@dataclass
class Ops:
    """The single operator bundle threaded through every agent operator and
    phase algorithm (Alg-2 … Alg-14).

    Declared here (dependency-free) so no downstream module imports the
    entrypoint. Constructed once by ``main.py:build_ops``. Every operator /
    phase signature takes ``ops`` as its last positional argument (plan §2 /
    Alg-1 【推断 wiring; locked architecture decision】).

    Attributes:
        llm: The shared :class:`LLMClient` driving every ``agent_*`` call.
        embedder: The :class:`Embedder` producing concept/material vectors.
        searcher: The :class:`WebSearcher` for Phase D retrieval and
            ``agent_web_search``.
        fetcher: The :class:`WebFetcher` for Phase D full-content fetch.
        summarizer: The :class:`MaterialSummarizer` for Phase D.
        code_exec_verifier: Optional callable injected for Vision-task code-exec
            verification (Alg-12); ``None`` fails Vision tasks at the gate
            (Alg-13) rather than emitting an unverifiable task.
        rng: Seeded ``random.Random`` for deterministic sampling (Alg-6/Alg-14).
    """

    llm: LLMClient
    embedder: Embedder
    searcher: WebSearcher
    fetcher: WebFetcher
    summarizer: MaterialSummarizer
    code_exec_verifier: Optional[Callable[..., Any]] = None
    rng: random.Random = field(default_factory=random.Random)

    def embed(self, text: str) -> list[float]:
        """Convenience delegate: single-text embed -> one vector (Alg-1).

        Forwards to ``ops.embedder.embed``; the single-string contract returns a
        ``list[float]`` (one vector), used by Alg-3/Alg-4/Alg-5 for node
        embeddings and by Alg-3 ``related`` cosine recall.
        """
        return self.embedder.embed(text)  # type: ignore[return-value]
