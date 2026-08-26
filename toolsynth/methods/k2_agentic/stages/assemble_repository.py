"""Alg-6 — repository assembly + coverage filter.

Ported from ``k2-agentic/src/k2_agentic/stage1/assemble_repository.py``
(dedup / t-SNE / KMeans / balance-band logic verbatim) with the embedding
backbone switch made native: the historical runner monkey-patched
``_embed_specs`` with a local TF-IDF embedding (scikit-learn, no
HuggingFace download); the method now takes ``embed_backend`` —
``"tfidf"`` (that historical patch body, verbatim) or
``"sentence-transformers"`` (the ``all-mpnet-base-v2`` backbone the paper
side names, imported lazily). ``numpy`` / ``scikit-learn`` are imported
inside the functions that need them so importing this module (and hence
``toolsynth.methods``) stays side-effect-free without the embedding
extras installed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, NamedTuple, Sequence

from toolsynth.schemas.tool_spec import ToolSpec

if TYPE_CHECKING:  # pragma: no cover - heavy deps stay lazy (see below)
    import numpy as np

EmbedBackend = Literal["tfidf", "sentence-transformers"]

# ``[inf:SelfInstruct §2.2, lines 44–45]`` ("ROUGE-L similarity … less
# than 0.7"). The reconstruction doc annotates dedup_by_embedding as an
# "embedding-ROUGE analog" (§1.3 line 155) — recorded as an
# ancestor-cited value, retargeted from ROUGE-L to cosine-on-embeddings.
DEDUP_SIMILARITY_THRESHOLD: float = 0.7

# ``[inf:StableToolBench §E, Appendix "Configurations of API Diversity
# Analysis"]`` — the concrete backbone the ancestor uses for the same
# embedding role.
EMBEDDING_MODEL_NAME: str = "all-mpnet-base-v2"

# Default n_clusters for the coverage check. ToolACE §3.3.3 (ancestor
# paper.md line 181) clusters APIs into 30 groups for its diversity
# ablation — we adopt 30 as the cluster count for the Fig 9 coverage
# check. Tagged as an ancestor-cited value, NOT paper-stated for K2.
DEFAULT_N_CLUSTERS: int = 30


class CoverageImbalanceError(RuntimeError):
    """Raised when one source dominates a t-SNE cluster beyond the band.

    The doc says *"reject if one source dominates a region"*
    (``pipeline_reconstruction.md §1.3`` line 157, ``[paper, Fig 9]``).
    Concretely raise rather than silently drop — the caller may
    regenerate synth tools for the under-covered clusters (plan §2 line
    295).
    """


class CoverageReport(NamedTuple):
    """Outcome of :func:`tsne_coverage_check` (Alg-6 §Inference step 4).

    ``balanced`` is the doc's ``coverage.balanced`` verdict
    (``pipeline_reconstruction.md §1.3`` line 157): True iff every
    cluster's real/synth ratio falls within
    ``[0.5 - epsilon, 0.5 + epsilon]`` (the ``[UNRESOLVED]``
    reconstruction-doc default balance band, plan §2 line 282).
    """

    balanced: bool
    per_cluster_ratios: list[float]
    n_clusters: int
    embedding_2d: np.ndarray  # (N, 2) t-SNE projection (Fig 9)


def assemble_repository(
    real: Sequence[ToolSpec],
    synth: Sequence[ToolSpec],
    *,
    dedup_similarity_threshold: float = DEDUP_SIMILARITY_THRESHOLD,
    coverage_balance_ratio: float,
    n_clusters: int = DEFAULT_N_CLUSTERS,
    embedding_model_name: str = EMBEDDING_MODEL_NAME,
    embed_backend: EmbedBackend = "tfidf",
) -> list[ToolSpec]:
    """Return the deduplicated, coverage-balanced tool repository (Alg-6).

    Implements ``pipeline_reconstruction.md §1.3`` lines 153–158
    verbatim shape. ``coverage_balance_ratio`` is the ``[UNRESOLVED —
    pipeline_reconstruction.md §1.3 line 157``: the doc asserts
    ``coverage.balanced`` but does not give the numeric ratio] parameter;
    it is required (no invented default) — each cluster's real-fraction
    must lie in ``[0.5 - r, 0.5 + r]`` for ``balanced`` to hold.

    ``embed_backend`` selects the embedding backbone: ``"tfidf"`` (the
    historical runner's smoke monkey-patch, now native — scikit-learn
    TF-IDF over ``name + " " + description``, L2-normalised) or
    ``"sentence-transformers"`` (the StableToolBench §E backbone).

    Raises :class:`CoverageImbalanceError` if any cluster is dominated by
    one source (the doc's "reject if one source dominates a region",
    ``[paper, Fig 9]``).
    """
    real_specs = list(real)
    synth_specs = list(synth)
    # Tag each spec with its source so we can compute per-cluster ratios
    # after dedup (a dedup survivor keeps its original source).
    tagged: list[tuple[str, ToolSpec]] = (
        [("real", s) for s in real_specs] + [("synth", s) for s in synth_specs]
    )
    deduped = _dedup_by_embedding(
        tagged, threshold=dedup_similarity_threshold,
        embedding_model_name=embedding_model_name,
        embed_backend=embed_backend,
    )
    report = tsne_coverage_check(
        deduped,
        coverage_balance_ratio=coverage_balance_ratio,
        n_clusters=n_clusters,
        embedding_model_name=embedding_model_name,
        embed_backend=embed_backend,
    )
    if not report.balanced:
        raise CoverageImbalanceError(
            "real/synth coverage imbalance across t-SNE clusters "
            f"(n_clusters={report.n_clusters}, "
            f"per_cluster_real_fractions={report.per_cluster_ratios}); "
            f"required band [0.5 - {coverage_balance_ratio}, "
            f"0.5 + {coverage_balance_ratio}] (Fig 9 complementary-region "
            "check). Regenerate synth tools for under-covered clusters."
        )
    return [spec for _source, spec in deduped]


def _dedup_by_embedding(
    tagged: Sequence[tuple[str, ToolSpec]],
    *,
    threshold: float,
    embedding_model_name: str,
    embed_backend: EmbedBackend,
) -> list[tuple[str, ToolSpec]]:
    """Greedy dedup by embedding-cosine (SelfInstruct §2.2 analog).

    SelfInstruct §2.2 lines 44–45 (the reconstruction-doc §1.3 line 155
    analog): *"a new instruction is added to the task pool only when its
    ROUGE-L similarity with any existing instruction is less than 0.7"*.
    Retargeted to embedding cosine: embed ``name + " " + description``,
    greedily drop the shorter-description member of any pair with
    cosine-similarity ≥ ``threshold`` (plan §2 line 293).
    """
    if not tagged:
        return []
    specs = [spec for _src, spec in tagged]
    embeddings = _embed_specs(specs, model_name=embedding_model_name,
                              backend=embed_backend)
    # cosine_similarity returns (N, N); we walk the upper triangle.
    from sklearn.metrics.pairwise import cosine_similarity  # lazy (numpy/scipy)

    sim = cosine_similarity(embeddings)
    n = len(specs)
    dropped = set()
    for i in range(n):
        if i in dropped:
            continue
        for j in range(i + 1, n):
            if j in dropped:
                continue
            if sim[i, j] >= threshold:
                # Drop the shorter-description member (plan §2 line 293).
                if len(specs[i].description) <= len(specs[j].description):
                    dropped.add(i)
                    break  # i is gone — move to next i
                dropped.add(j)
    return [
        (tagged[k][0], tagged[k][1]) for k in range(n) if k not in dropped
    ]


def tsne_coverage_check(
    tagged: Sequence[tuple[str, ToolSpec]],
    *,
    coverage_balance_ratio: float,
    n_clusters: int,
    embedding_model_name: str,
    embed_backend: EmbedBackend = "tfidf",
) -> CoverageReport:
    """t-SNE + cluster + per-cluster balance check (Fig 9).

    Procedure (plan §2 lines 294, 298–301):
    1. Embed each spec (``name + " " + description``).
    2. t-SNE to 2-D (``metric="cosine"``, ``init="pca"``,
       ``learning_rate="auto"`` — the plan §1 scikit-learn note).
    3. KMeans cluster the 2-D projection into ``n_clusters`` (the doc's
       "complementary regions" check; ToolACE §3.3.3 uses 30 clusters
       for its analogous diversity analysis — plan §2 Alg-6 §Inference).
    4. Per cluster, compute the real-fraction; ``balanced`` iff every
       cluster's real-fraction lies in
       ``[0.5 - r, 0.5 + r]`` (the ``[UNRESOLVED]`` default band,
       plan §2 line 282).
    """
    if not tagged:
        raise ValueError("tsne_coverage_check: empty tagged spec list")
    if not 0.0 < coverage_balance_ratio <= 0.5:
        raise ValueError(
            "coverage_balance_ratio must be in (0, 0.5]; got "
            f"{coverage_balance_ratio}"
        )
    import numpy as np  # lazy (heavy dep convention)
    from sklearn.cluster import KMeans
    from sklearn.manifold import TSNE

    specs = [spec for _src, spec in tagged]
    sources = np.array(
        [1 if src == "real" else 0 for src, _spec in tagged],
        dtype=np.int64,
    )
    embeddings = _embed_specs(specs, model_name=embedding_model_name,
                              backend=embed_backend)
    # t-SNE to 2-D (Fig 9 visualisation). Per the plan §1 scikit-learn
    # usage summary: cosine metric, PCA init, auto learning rate.
    n = len(specs)
    if n == 1:
        # t-SNE requires perplexity < n_samples, unsatisfiable for one spec.
        # Degenerate to a single cluster at the origin: KMeans with k=1 puts
        # the lone spec there and the balance band [0.5-r, 0.5+r] covers its
        # real fraction (0.0 or 1.0) whenever r >= 0.5 — same outcome the
        # 2-D projection would produce, without the sklearn hard error.
        embedding_2d = np.zeros((1, 2), dtype=np.float64)
    else:
        tsne = TSNE(
            n_components=2,
            metric="cosine",
            init="pca" if n >= 2 else "random",
            learning_rate="auto",
            perplexity=min(30.0, max(1.0, (n - 1) / 3.0)),
        )
        embedding_2d = tsne.fit_transform(embeddings)
    # KMeans cluster count cannot exceed the sample count.
    k = max(1, min(n_clusters, n))
    kmeans = KMeans(n_clusters=k, n_init=10, random_state=0)
    cluster_ids = kmeans.fit_predict(embedding_2d)
    per_cluster_ratios: list[float] = []
    lower = 0.5 - coverage_balance_ratio
    upper = 0.5 + coverage_balance_ratio
    balanced = True
    for cid in range(k):
        members = sources[cluster_ids == cid]
        if members.size == 0:
            continue
        real_fraction = float(members.mean())
        per_cluster_ratios.append(real_fraction)
        if not (lower <= real_fraction <= upper):
            balanced = False
    return CoverageReport(
        balanced=balanced,
        per_cluster_ratios=per_cluster_ratios,
        n_clusters=k,
        embedding_2d=embedding_2d,
    )


def _embed_specs(
    specs: Sequence[ToolSpec], *, model_name: str, backend: EmbedBackend = "tfidf"
) -> np.ndarray:
    """Embed each spec's ``name + " " + description``.

    ``backend="tfidf"`` (the default; the historical runner's smoke
    monkey-patch, now the method's native fallback): scikit-learn TF-IDF,
    L2-normalised so ``cosine_similarity`` is a dot product. Same
    dedup/coverage role as the sentence-transformers backbone, no
    HuggingFace download.

    ``backend="sentence-transformers"`` (StableToolBench §E): the
    ``all-mpnet-base-v2`` backbone the ancestor uses for the same
    embedding role, imported lazily so this module is importable in
    environments without it.
    """
    if backend == "tfidf":
        return _tfidf_embed_specs(specs)
    return _st_embed_specs(specs, model_name=model_name)


def _tfidf_embed_specs(specs: Sequence[ToolSpec]) -> "np.ndarray":
    """The historical runner's TF-IDF embedding patch, verbatim."""
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer

    texts = [f"{s.name} {s.description}" for s in specs]
    if not texts:
        return np.zeros((0, 1), dtype=np.float64)
    mat = (
        TfidfVectorizer(token_pattern=r"(?u)\b\w+\b")
        .fit_transform(texts)
        .toarray()
        .astype(np.float64)
    )
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return mat / norms  # L2-normalised -> cosine_similarity is a dot product


def _st_embed_specs(specs: Sequence[ToolSpec], *, model_name: str) -> "np.ndarray":
    """The sentence-transformers backbone (StableToolBench §E)."""
    import numpy as np  # lazy (heavy dep convention)

    try:
        from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - env-dependent
        raise RuntimeError(
            "assemble_repository requires the 'sentence-transformers' package "
            "(plan §1 pin >=2.7) for embed_backend='sentence-transformers'; "
            "install it or use embed_backend='tfidf'."
        ) from exc
    texts = [f"{spec.name} {spec.description}" for spec in specs]
    model = SentenceTransformer(model_name)
    # normalize_embeddings=True so cosine_similarity is a dot product
    # (plan §1 sentence-transformers usage summary).
    embeddings = model.encode(
        texts, normalize_embeddings=True, convert_to_numpy=True
    )
    return np.asarray(embeddings, dtype=np.float64)


__all__ = [
    "DEDUP_SIMILARITY_THRESHOLD",
    "EMBEDDING_MODEL_NAME",
    "DEFAULT_N_CLUSTERS",
    "CoverageImbalanceError",
    "CoverageReport",
    "assemble_repository",
    "tsne_coverage_check",
]
