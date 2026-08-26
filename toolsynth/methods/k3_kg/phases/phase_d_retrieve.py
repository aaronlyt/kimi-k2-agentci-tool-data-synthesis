"""Phase D: real-web material retrieval (Alg-8).

Realizes plan §2 / Alg-8 (reconstruction §6 lines 215–229; §0 line 16). The
retrieval step behind Fig.9's ``Material Retrieval`` stage:

  1. ``ops.searcher.search(queries, topk=10)`` — multi-query web search, up to
     ``topk=10`` hits per query (§6 line 221 【借鉴】);
  2. ``dedup_by_url`` — deterministic URL-dedup, first occurrence wins;
  3. ``ops.fetcher.fetch(url)`` per hit — Jina-Reader-style full content (§6 line
     223 【借鉴】); non-2xx / failed fetches are skipped (logged), not fatal;
  4. ``ops.summarizer.summarize_to_goal(full, goal=h.query)`` — goal-directed
     summary scoped to the originating query (§6 line 224);
  5. ``ops.summarizer.classify(h.url, full.markdown)`` — Fig.9 material type
     ``academic | blog | code_repo`` (§6 line 227);
  6. ``scan_image_urls(full.markdown)`` — deterministic markdown scan into
     ``Material.image_urls`` (Alg-9 feasibility + Alg-12 read this field) 【推断】.

Boundary: a failed/non-2xx fetch OR a failed summarize/classify skips that hit
and continues; all hits failing returns ``[]`` (Alg-9's ``feasible_types`` then
falls back to ``Knowledge``, whose synthesizer returns a ``RejectedTask`` that
Phase F drops).
"""

from __future__ import annotations

import logging
import re

from ..operators.interfaces import Material, Ops, SearchHit

_logger = logging.getLogger(__name__)

#: Per-query web-search budget — reconstruction §6 line 221 【借鉴】 (``topk=10``);
#: plan §2 / Alg-1 / Alg-8.
WEB_SEARCH_TOPK = 10


# --------------------------------------------------------------------------- #
# Deterministic utilities                                                     #
# --------------------------------------------------------------------------- #

# Markdown image: ![alt](url) with an optional title "...".
_MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\((?P<url>[^\s)]+)(?:\s+\"[^\"]*\")?\)")
# HTML <img ... src="url" ...> (single or double quotes, any attr order/case).
_HTML_IMG_RE = re.compile(
    r"<img\b[^>]*?\bsrc\s*=\s*[\"'](?P<url>[^\"']+)[\"']",
    re.IGNORECASE,
)


def scan_image_urls(markdown: str) -> list[str]:
    """Deterministically extract image/chart URLs from ``markdown`` (Alg-8 【推断】).

    Captures ``![alt](url)`` markdown images and ``<img src="url">`` HTML images,
    in document order, de-duplicated by URL (first occurrence wins). Populates
    :attr:`Material.image_urls`, read by ``feasible_types`` (Alg-9) and
    ``extract_images_charts`` (Alg-12) — so Phase D -> Phase E is the only
    dependency direction (never the reverse).
    """
    if not markdown:
        return []
    seen: set[str] = set()
    out: list[str] = []
    for rx in (_MD_IMAGE_RE, _HTML_IMG_RE):
        for m in rx.finditer(markdown):
            url = m.group("url").strip()
            if url and url not in seen:
                seen.add(url)
                out.append(url)
    return out


def dedup_by_url(hits: list[SearchHit]) -> list[SearchHit]:
    """De-duplicate search hits by URL, keeping the first occurrence (Alg-8).

    Deterministic — the recall order from ``ops.searcher.search`` is preserved.
    """
    seen: set[str] = set()
    out: list[SearchHit] = []
    for h in hits:
        if h.url in seen:
            continue
        seen.add(h.url)
        out.append(h)
    return out


# --------------------------------------------------------------------------- #
# retrieve_materials (Alg-8)                                                  #
# --------------------------------------------------------------------------- #


def retrieve_materials(queries: list[str], ops: Ops) -> list[Material]:
    """Retrieve, fetch, summarize, and classify materials for ``queries`` (Alg-8).

    Returns a list of :class:`Material` with ``summary`` / ``type`` / ``query`` /
    ``image_urls`` populated. Empty / all-failed -> ``[]``.
    """
    if not queries:
        return []

    hits = ops.searcher.search(queries, topk=WEB_SEARCH_TOPK)
    materials: list[Material] = []
    for h in dedup_by_url(hits):
        try:
            full = ops.fetcher.fetch(h.url)
        except Exception as exc:  # non-2xx / network failure — skip, don't crash.
            _logger.warning("fetch failed for %s: %s", h.url, exc)
            continue
        if full.status and not (200 <= full.status < 300):
            _logger.info("skipping non-2xx fetch (%s): %s", full.status, h.url)
            continue

        try:
            doc = ops.summarizer.summarize_to_goal(full, goal=h.query)
            # ensure the Material carries its origin (summarizer may already
            # set url).
            if not getattr(doc, "url", ""):
                doc.url = h.url
            if not getattr(doc, "markdown", ""):
                doc.markdown = full.markdown
            doc.type = ops.summarizer.classify(h.url, full.markdown)
            doc.query = h.query
            doc.image_urls = scan_image_urls(full.markdown)
            materials.append(doc)
        except Exception as exc:  # summarize / classify failure — skip, don't
            # discard the whole accumulated batch (e.g. a per-hit model refusal
            # raising StructuredOutputRefusal must not throw away prior hits).
            _logger.warning(
                "material processing failed for %s: %s", h.url, exc
            )
            continue
    return materials
