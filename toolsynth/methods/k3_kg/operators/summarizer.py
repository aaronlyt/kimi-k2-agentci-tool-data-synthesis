"""LLM-driven default ``MaterialSummarizer`` (Alg-1).

Realizes plan §2 / Alg-1 step 5. ``LLMMaterialSummarizer`` wraps an
:class:`LLMClient`:

  - :meth:`summarize_to_goal` — a goal-directed chat call producing a concise
    :class:`Material` whose summary is scoped to the originating query (Alg-8;
    reconstruction §6 line 224). ``Material.type`` is left for the caller to
    fill via :meth:`classify`.
  - :meth:`classify` — always an LLM structured-output call returning one of the
    Fig.9 material types ``{academic, blog, code_repo}`` (Alg-1 / Alg-8 — no
    separate URL-heuristic path; reconstruction §6 line 227).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from .interfaces import FetchedDoc, LLMClient, Material, MaterialSummarizer

#: The Fig.9 material-type label set (reconstruction §6 line 227 【原文】).
MATERIAL_TYPES = ("academic", "blog", "code_repo")


class MaterialClassification(BaseModel):
    """Structured-output schema for :meth:`classify` (Alg-1)."""

    type: Literal["academic", "blog", "code_repo"]


_SUMMARIZE_SYSTEM = (
    "You are a research assistant helping build training data for an AI agent. "
    "Read the fetched web page and produce a concise summary scoped to the "
    "given goal: include only information relevant to the goal, preserve "
    "factual detail (entities, relations, numbers, code identifiers), and "
    "avoid fabrication. If the page has no goal-relevant content, return an "
    "empty summary."
)

_CLASSIFY_SYSTEM = (
    "You classify a fetched web page into exactly one material type:\n"
    "- 'academic': papers, arXiv, conference/journal articles, scholarly docs;\n"
    "- 'blog': tutorials, blog posts, documentation pages, articles;\n"
    "- 'code_repo': source-code repositories, package pages, gists, code files.\n"
    "Base the decision on the URL and page content. Pick the single best fit."
)


class LLMMaterialSummarizer(MaterialSummarizer):
    """Goal-directed summarizer + Fig.9 classifier over an :class:`LLMClient`."""

    def __init__(self, llm: LLMClient) -> None:
        self._llm = llm

    def summarize_to_goal(self, doc: FetchedDoc, goal: str) -> Material:
        """Produce a :class:`Material` with a goal-scoped summary (Alg-8).

        The returned ``Material`` carries the source ``url`` and ``markdown``
        (kept for evidence and the Phase-D image scan) and the goal-directed
        ``summary``. ``type`` is intentionally left ``None`` for the caller to
        fill via :meth:`classify` (matching Alg-8's separate ``classify`` call).
        """
        messages = [
            {"role": "system", "content": _SUMMARIZE_SYSTEM},
            {
                "role": "user",
                "content": (
                    f"Goal (originating query):\n{goal}\n\n"
                    f"URL:\n{doc.url}\n\n"
                    f"Fetched page content (markdown):\n{doc.markdown}"
                ),
            },
        ]
        summary = self._llm.chat(messages)
        if not isinstance(summary, str):
            # Defensive: summarize_to_goal is a plain chat call; a non-string
            # result means the client was misconfigured with a structured
            # response_format. Surface it loudly rather than coercing.
            raise TypeError(
                f"summarize_to_goal expected a plain-text summary, got "
                f"{type(summary).__name__}"
            )
        return Material(
            url=doc.url,
            markdown=doc.markdown,
            summary=summary,
            type=None,
            query=goal,
        )

    def classify(self, url: str, markdown: str) -> Literal["academic", "blog", "code_repo"]:
        """Classify a fetched doc into a Fig.9 material type (Alg-1 / Alg-8).

        Always a structured-output LLM call given the URL + whatever markdown
        exists. The structured ``MaterialClassification`` schema forces one of
        the three labels; a refusal propagates as
        :class:`~operators.llm_client.StructuredOutputRefusal`.
        """
        messages = [
            {"role": "system", "content": _CLASSIFY_SYSTEM},
            {
                "role": "user",
                "content": f"URL:\n{url}\n\nPage content (markdown):\n{markdown}",
            },
        ]
        result = self._llm.chat(messages, response_format=MaterialClassification)
        if not isinstance(result, MaterialClassification):
            raise TypeError(
                f"classify expected a MaterialClassification, got "
                f"{type(result).__name__}"
            )
        return result.type
