"""Pluggable default ``WebSearcher`` (Alg-1).

Realizes plan §2 / Alg-1 step 4. The default ``DefaultWebSearcher`` issues
``httpx`` calls against a configurable search backend described by
``config.search_backend`` and maps the JSON results to :class:`SearchHit`
lists. When no backend is configured, ``search()`` raises a descriptive
``RuntimeError`` at call time (clear error, not a silent stub) — matching the
repo's injectable-tool convention (``AgentInstruct/src/llm_client.py:
make_search_tool``).

The backend dict shape (all fields optional except ``endpoint``)::

    {
        "endpoint":     "https://api.example.com/search",  # required URL
        "api_key":      "...",            # sent as ``Authorization: Bearer <key>``
        "method":       "GET",            # "GET" (default) or "POST"
        "query_param":  "query",          # query string field (GET) / body key (POST)
        "topk_param":   "num",            # optional top-K field name
        "extra_params": {"...": "..."},   # extra static query/body fields
        "headers":      {"...": "..."},   # extra request headers
        "results_path": "results",        # dotted path to the JSON list
        "url_field":    "url",
        "title_field":  "title",
        "snippet_field":"snippet",
    }

The defaults match the common JSON-search-API shape; override any field in
``config.local.py`` to point at Tavily / Serper / Google CSE / a self-hosted
endpoint. API signatures verified via context7 ``/encode/httpx``.
"""

from __future__ import annotations

from typing import Any, Optional, Union

import httpx

from ..config import Config
from .interfaces import SearchHit, WebSearcher


def _dotted_get(obj: Any, path: str) -> Any:
    """Fetch a nested attribute/key by dotted ``path`` from dict-like objects."""
    cur: Any = obj
    for part in path.split("."):
        if part == "":
            continue
        if isinstance(cur, dict):
            cur = cur.get(part)
        else:
            cur = getattr(cur, part, None)
    if cur is None:
        cur = []
    return cur


class DefaultWebSearcher(WebSearcher):
    """Configurable JSON HTTP search backend (Alg-1).

    Raises ``RuntimeError`` from :meth:`search` when ``config.search_backend``
    is missing or has no ``endpoint`` (injection-time loud failure, never a
    silent empty result).
    """

    def __init__(
        self,
        config: Config,
        client: Optional[httpx.Client] = None,
    ) -> None:
        self._backend: dict[str, Any] = dict(config.search_backend or {})
        timeout = config.fetch_timeout if config.fetch_timeout is not None else 30.0
        self._client = client if client is not None else httpx.Client(
            timeout=timeout,
            follow_redirects=True,
        )

    def search(
        self,
        queries: Union[list[str], str],
        topk: int = 10,
    ) -> list[SearchHit]:
        """Run ``topk``-limited search for each query and union the hits.

        ``topk=10`` is the Alg-1/Alg-8 web-search budget (reconstruction §6
        line 221 【借鉴】 ``topk=10``). Hits carry their originating query.
        """
        backend = self._backend
        endpoint = backend.get("endpoint")
        if not endpoint:
            raise RuntimeError(
                "DefaultWebSearcher invoked but no search backend is configured; "
                "set SEARCH_BACKEND = {'endpoint': ..., ...} in config.local.py "
                "(Alg-1 injectable convention)."
            )

        method = str(backend.get("method", "GET")).upper()
        query_param = backend.get("query_param", "query")
        topk_param = backend.get("topk_param")
        extra_params: dict[str, Any] = dict(backend.get("extra_params", {}))
        extra_headers: dict[str, str] = dict(backend.get("headers", {}))
        api_key = backend.get("api_key")
        if api_key:
            extra_headers["Authorization"] = f"Bearer {api_key}"

        results_path = backend.get("results_path", "results")
        url_field = backend.get("url_field", "url")
        title_field = backend.get("title_field", "title")
        snippet_field = backend.get("snippet_field", "snippet")

        query_list = [queries] if isinstance(queries, str) else list(queries)
        hits: list[SearchHit] = []
        for query in query_list:
            params: dict[str, Any] = dict(extra_params)
            params[query_param] = query
            if topk_param:
                params[topk_param] = topk

            if method == "POST":
                response = self._client.post(
                    endpoint, json=params, headers=extra_headers or None
                )
            else:
                response = self._client.get(
                    endpoint, params=params, headers=extra_headers or None
                )
            if not (200 <= response.status_code < 300):
                raise RuntimeError(
                    f"Web search backend returned HTTP {response.status_code} "
                    f"for query {query!r}"
                )
            try:
                payload = response.json()
            except ValueError as err:
                raise RuntimeError(
                    f"Web search backend returned non-JSON response for query "
                    f"{query!r}: {err}"
                ) from err

            for index, item in enumerate(_dotted_get(payload, results_path)):
                if index >= topk:
                    break
                if not isinstance(item, dict):
                    continue
                url = str(item.get(url_field, "")).strip()
                if not url:
                    continue
                hits.append(
                    SearchHit(
                        url=url,
                        title=str(item.get(title_field, "") or ""),
                        snippet=str(item.get(snippet_field, "") or ""),
                        query=query,
                    )
                )
        return hits
