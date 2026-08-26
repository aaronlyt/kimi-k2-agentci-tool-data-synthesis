"""Embedding boundary primitive: the ``Embedder`` protocol + OpenAI-compatible default.

Ported from the Kimi K3 §4.2.2 reproduction's ``OpenAIEmbedder`` +
``build_embedding_client`` (``src/operators/llm_client.py``) and promoted to a
shared primitive: k2-agentic's ``embed_backend`` and ACEBench's Encoder
Protocol face the same boundary. Semantics are the K3 source's — single string
embeds to one vector, a batch to a list of vectors, batch results ordered by
the API's ``index`` field regardless of response order.

Supports a SEPARATE embedding endpoint: pass the embedding endpoint's
``base_url``/``api_key`` (not the chat endpoint's) when the chat provider has
no embedding API — e.g. DeepSeek official chat + a local Ollama
``nomic-embed-text`` server.
"""

from __future__ import annotations

from typing import Optional, Protocol, Union

from openai import OpenAI


class Embedder(Protocol):
    """Embedding client producing vectors for dedup / related recall."""

    def embed(self, text: Union[str, list[str]]) -> Union[list[float], list[list[float]]]:
        """Embed a single string (-> one vector) or a batch (-> list of vectors)."""
        ...


class OpenAICompatEmbedder:
    """Default :class:`Embedder` over ``client.embeddings.create``.

    Raises :class:`ValueError` at construction when ``model`` is empty (the
    embedding model id is a deployment knob — fail fast and descriptively,
    never at first call). When ``client`` is ``None`` one is built from
    ``api_key``/``base_url``/``timeout``: an empty ``api_key`` falls through to
    ``None`` so the SDK reads ``OPENAI_API_KEY`` from the environment;
    ``max_retries=2`` bounds retry fan-out (the K3 source's explicit policy).
    """

    def __init__(
        self,
        model: str,
        client: Optional[OpenAI] = None,
        *,
        api_key: str = "",
        base_url: str = "",
        timeout: Optional[float] = None,
    ) -> None:
        if not model:
            raise ValueError(
                "embedding model id is empty; set the embedding model (e.g. "
                "EMBED_MODEL in config.local.py) so the embedder knows which "
                "model to call."
            )
        self._model = model
        self._client = client if client is not None else OpenAI(
            api_key=api_key or None,
            base_url=base_url or None,
            timeout=timeout if timeout is not None else 60.0,
            max_retries=2,
        )

    def embed(self, text: Union[str, list[str]]) -> Union[list[float], list[list[float]]]:
        """Embed a single string -> one vector, or a batch -> list of vectors.

        Batch results are sorted by their ``index`` field so order matches the
        input regardless of how the API returns them. ``encoding_format`` is
        pinned to ``"float"``: the openai SDK silently sends ``base64`` when
        unset, which strict OpenAI-compatible gateways reject (tokenhub:
        "encoding_format only supports float") — and float is the API default.
        """
        if isinstance(text, str):
            response = self._client.embeddings.create(
                model=self._model, input=text, encoding_format="float")
            return list(response.data[0].embedding)
        inputs = list(text)
        response = self._client.embeddings.create(
            model=self._model, input=inputs, encoding_format="float")
        ordered = sorted(response.data, key=lambda item: item.index)
        return [list(item.embedding) for item in ordered]


__all__ = ["Embedder", "OpenAICompatEmbedder"]
