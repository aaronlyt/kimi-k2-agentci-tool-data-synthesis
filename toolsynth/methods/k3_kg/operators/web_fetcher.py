"""Jina-Reader-style default ``WebFetcher`` (Alg-1).

Realizes plan §2 / Alg-1 step 3. ``JinaReaderWebFetcher`` holds an
``httpx.Client`` and GETs ``JINA_READER_BASE + url`` (default
``https://r.jina.ai/<url>`` per the locked architecture decision), returning the
page content as markdown. Non-2xx responses raise a descriptive error carrying
status + url (Alg-1 boundary conditions). API signatures verified via context7
``/encode/httpx`` (``Client(timeout=, headers=)``, ``get``, ``status_code``,
``text``).
"""

from __future__ import annotations

from typing import Optional

import httpx

from ..config import Config
from .interfaces import FetchedDoc, WebFetcher


class JinaReaderWebFetcher(WebFetcher):
    """Fetch a URL to markdown via the Jina Reader proxy (Alg-1).

    The Jina Reader endpoint returns a clean markdown rendering of any page,
    which is what Phase D (Alg-8) consumes. ``fetch_timeout`` is forwarded to
    ``httpx.Client``; when it is ``None`` an explicit 30-second timeout is used
    instead — in httpx ``timeout=None`` DISABLES timeouts, so a numeric
    fallback is required to keep the pipeline from hanging forever on a stuck
    peer (context7 ``/encode/httpx``). Redirects are followed
    (``follow_redirects=True``) so a 301/302/307 reaches the final page rather
    than surfacing as a hard ``RuntimeError``.
    """

    def __init__(
        self,
        config: Config,
        client: Optional[httpx.Client] = None,
    ) -> None:
        self._base = config.jina_reader_base
        timeout = config.fetch_timeout if config.fetch_timeout is not None else 30.0
        self._client = client if client is not None else httpx.Client(
            timeout=timeout,
            follow_redirects=True,
            headers={"Accept": "text/markdown"},
        )

    def fetch(self, url: str) -> FetchedDoc:
        """GET ``JINA_READER_BASE + url`` and return a :class:`FetchedDoc`.

        Non-2xx responses raise a ``RuntimeError`` carrying the status code and
        the URL (Alg-1 boundary: "Jina non-2xx -> raise with status + url").
        """
        target = f"{self._base}{url}"
        response = self._client.get(target)
        if not (200 <= response.status_code < 300):
            raise RuntimeError(
                f"Jina Reader fetch failed: HTTP {response.status_code} for {url}"
            )
        return FetchedDoc(
            url=url,
            markdown=response.text,
            status=response.status_code,
        )
