"""Numpy-based vector recall utilities (Alg-1).

Realizes plan §2 / Alg-1 step 6. Two free functions:

  - :func:`embed` — delegate a single-text embed through an :class:`Embedder`
    (the single-vector contract used by Alg-3/Alg-4/Alg-5 for node embeddings).
  - :func:`nn_by_embedding` — cosine Top-k over an in-memory embedding matrix,
    with zero-norm rows guarded to similarity 0 (never NaN). This single
    function answers every cosine-Top-k need: dedup recall (Alg-5) and
    related-node recall (Alg-3 ``related``) (reconstruction §3 lines 152–153;
    §11 line 354).

API usage verified via context7 numpy reference (``numpy.linalg.norm`` over an
axis, ``argsort`` descending).
"""

from __future__ import annotations

from typing import Union

import numpy as np

from .interfaces import Embedder


def embed(text: str, embedder: Embedder) -> list[float]:
    """Embed a single string to one vector via ``embedder`` (Alg-1).

    The :class:`Embedder` single-string contract returns ``list[float]`` (one
    vector). Used to compute candidate / node embeddings in Alg-3/Alg-4/Alg-5.
    """
    vec = embedder.embed(text)
    # The single-string contract is one vector (list[float]); guard against an
    # accidental batched return without inventing behaviour.
    if vec and isinstance(vec[0], list):
        raise TypeError(
            "embed() received a batched embedding for a single string; pass one "
            "string at a time."
        )
    return list(vec)  # type: ignore[arg-type]


def nn_by_embedding(
    matrix: np.ndarray,
    query_vec: Union[list[float], np.ndarray],
    k: int,
) -> list[int]:
    """Return the Top-k row INDICES of ``matrix`` by cosine similarity to
    ``query_vec``, descending (Alg-1 / Alg-3 / Alg-5).

    Both the matrix rows and the query are L2-normalized internally; rows with
    zero norm are assigned similarity ``0`` (never NaN). An empty matrix returns
    ``[]``. ``k`` larger than the matrix is clamped to the row count. Callers
    (Alg-3 ``ConceptGraph.nn_by_embedding``) map these indices back to
    ``ConceptNode`` objects.
    """
    if matrix.size == 0 or matrix.ndim != 2 or matrix.shape[0] == 0:
        return []

    mat = np.asarray(matrix, dtype=np.float32)
    query = np.asarray(query_vec, dtype=np.float32)
    n_rows = mat.shape[0]

    row_norms = np.linalg.norm(mat, axis=1)
    query_norm = float(np.linalg.norm(query))

    # Cosine similarities, zero-init so zero-norm rows are 0 (never NaN).
    sims = np.zeros(n_rows, dtype=np.float32)
    nonzero_rows = row_norms > 0
    if query_norm > 0 and np.any(nonzero_rows):
        denom = row_norms[nonzero_rows] * query_norm
        sims[nonzero_rows] = (mat[nonzero_rows] @ query) / denom

    limit = max(0, min(int(k), n_rows))
    if limit == 0:
        return []

    # Top-k by descending similarity (argsort on the negated array).
    order = np.argsort(-sims, kind="stable")[:limit]
    return [int(idx) for idx in order]
