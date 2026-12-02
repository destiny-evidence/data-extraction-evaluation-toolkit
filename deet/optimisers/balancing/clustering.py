"""
Cluster the exclude embeddings into a few groups, and describe the groups.

Pure functions: no file or network access. Documents are always sorted by ID first,
so the result does not depend on the order of the input.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.cluster import KMeans  # type:ignore[import-untyped]
from sklearn.decomposition import PCA  # type:ignore[import-untyped]
from sklearn.feature_extraction.text import (  # type:ignore[import-untyped]
    TfidfVectorizer,
)
from sklearn.metrics import silhouette_score  # type:ignore[import-untyped]

from deet.optimisers.balancing.configs import ClusteringConfig

NEAREST_DOCS = 3
# Silhouette and merging need at least two clusters and two documents.
MIN_CLUSTERS = 2


@dataclass(frozen=True)
class ClusterResult:
    """The cluster of each document, and how the clustering came out."""

    # doc_id -> cluster 0..k_effective-1, ordered by size (largest first).
    assignment: dict[int, int]
    k_requested: int
    k_effective: int
    # {"from": ..., "into": ..., "size": ...} in the order the merges happened, using
    # the original KMeans labels.
    merges: list[dict[str, int]]
    # None when there are fewer than two clusters, or too few documents to score.
    silhouette: float | None


def _normalise(matrix: np.ndarray) -> np.ndarray:
    """Scale every row to unit length. Zero rows stay zero."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.where(norms > 0, norms, 1.0)


def _sorted_rows(
    ids: Sequence[int], vectors: np.ndarray
) -> tuple[list[int], np.ndarray]:
    """Return the IDs in ascending order and the matching rows."""
    order = sorted(range(len(ids)), key=lambda i: ids[i])
    matrix = np.asarray(vectors, dtype=np.float64).reshape(len(ids), -1)[order]
    return [ids[i] for i in order], matrix


def _merge_small_clusters(
    members: dict[int, list[int]],
    normalised: np.ndarray,
    min_cluster_size: int,
) -> list[dict[str, int]]:
    """
    Merge clusters smaller than ``min_cluster_size`` into the nearest other cluster.

    ``members`` maps a label to row positions and is changed in place. The distance
    is between the means of the normalised vectors. Ties go to the lower label.
    """
    merges: list[dict[str, int]] = []
    while len(members) > 1:
        smallest = min(members, key=lambda label: (len(members[label]), label))
        if len(members[smallest]) >= min_cluster_size:
            break
        mean_small = normalised[members[smallest]].mean(axis=0)
        candidates = [
            (
                float(
                    np.linalg.norm(mean_small - normalised[members[label]].mean(axis=0))
                ),
                label,
            )
            for label in members
            if label != smallest
        ]
        _, target = min(candidates)
        merges.append(
            {
                "from": smallest,
                "into": target,
                "size": len(members[smallest]),
            }
        )
        members[target] = sorted(members[target] + members.pop(smallest))
    return merges


def cluster_embeddings(
    ids: Sequence[int],
    vectors: np.ndarray,
    cfg: ClusteringConfig,
    seed: int,
) -> ClusterResult:
    """
    Cluster the vectors (row ``i`` belongs to ``ids[i]``) into a few groups.

    Rows are L2-normalised, optionally reduced by PCA, then grouped by KMeans into
    ``min(n_clusters, n_documents)`` clusters. Clusters below ``min_cluster_size``
    are merged into the nearest one, then the clusters are numbered by size.
    """
    if len(ids) == 0:
        msg = "Cannot cluster zero documents."
        raise ValueError(msg)
    sorted_ids, matrix = _sorted_rows(ids, vectors)
    n_docs = len(sorted_ids)
    normalised = _normalise(matrix)

    if n_docs < MIN_CLUSTERS:
        return ClusterResult(
            assignment={sorted_ids[0]: 0},
            k_requested=cfg.n_clusters,
            k_effective=1,
            merges=[],
            silhouette=None,
        )

    features = normalised
    if cfg.pca_components is not None:
        n_components = min(cfg.pca_components, n_docs - 1, features.shape[1])
        features = PCA(n_components=n_components, random_state=seed).fit_transform(
            features
        )

    k = min(cfg.n_clusters, n_docs)
    labels = KMeans(
        n_clusters=k,
        n_init=cfg.kmeans_n_init,
        random_state=seed,
    ).fit_predict(features)

    members: dict[int, list[int]] = {}
    for position, label in enumerate(labels):
        members.setdefault(int(label), []).append(position)
    merges = _merge_small_clusters(members, normalised, cfg.min_cluster_size)

    # Number the clusters by size (largest first); ties go to the smallest member ID.
    ordered = sorted(members.values(), key=lambda rows: (-len(rows), rows[0]))
    assignment: dict[int, int] = {}
    for cluster, rows in enumerate(ordered):
        for position in rows:
            assignment[sorted_ids[position]] = cluster
    k_effective = len(ordered)

    silhouette: float | None = None
    if MIN_CLUSTERS <= k_effective < n_docs:
        final_labels = np.array([assignment[doc_id] for doc_id in sorted_ids])
        silhouette = float(silhouette_score(features, final_labels))

    return ClusterResult(
        assignment=assignment,
        k_requested=cfg.n_clusters,
        k_effective=k_effective,
        merges=merges,
        silhouette=silhouette,
    )


def _tfidf_terms(corpus: Sequence[str]) -> tuple[Any, Any] | None:
    """
    Return the fitted vectoriser and the tf-idf matrix, or None if no vocabulary.

    The vocabulary is built with ``min_df=2``; if that leaves nothing (for example
    a very small corpus) it is built again with ``min_df=1``.
    """
    for min_df in (2, 1):
        try:
            vectorizer = TfidfVectorizer(max_df=0.5, min_df=min_df, sublinear_tf=True)
            return vectorizer, vectorizer.fit_transform(corpus)
        except ValueError:
            continue
    return None


def summarise_clusters(
    result: ClusterResult,
    ids: Sequence[int],
    vectors: np.ndarray,
    texts: Mapping[int, str],
    top_terms: int,
) -> list[dict[str, Any]]:
    """
    Describe each cluster: its size, its most distinctive terms and its nearest docs.

    Terms are ranked by the mean tf-idf of the cluster, over all excludes, without
    stop words (some abstracts are not English). The nearest documents are the ones
    closest to the cluster mean by cosine similarity. No network or LLM call.
    """
    sorted_ids, matrix = _sorted_rows(ids, vectors)
    normalised = _normalise(matrix)
    clusters = np.array([result.assignment[doc_id] for doc_id in sorted_ids])
    tfidf = _tfidf_terms([texts[doc_id] for doc_id in sorted_ids])
    feature_names = tfidf[0].get_feature_names_out() if tfidf is not None else []

    summaries: list[dict[str, Any]] = []
    for cluster in range(result.k_effective):
        rows = np.flatnonzero(clusters == cluster)
        terms: list[str] = []
        if tfidf is not None and len(rows) > 0:
            mean_tfidf = np.asarray(tfidf[1][rows].mean(axis=0)).ravel()
            ranked = sorted(
                (j for j in range(len(feature_names)) if mean_tfidf[j] > 0),
                key=lambda j: (-mean_tfidf[j], feature_names[j]),
            )
            terms = [str(feature_names[j]) for j in ranked[:top_terms]]

        nearest: list[int] = []
        if len(rows) > 0:
            centre = normalised[rows].mean(axis=0)
            norm = np.linalg.norm(centre)
            if norm > 0:
                similarity = normalised[rows] @ (centre / norm)
                order = sorted(
                    range(len(rows)),
                    key=lambda i: (-similarity[i], sorted_ids[rows[i]]),
                )
                nearest = [sorted_ids[rows[i]] for i in order[:NEAREST_DOCS]]
            else:
                nearest = [sorted_ids[rows[0]]]

        summaries.append(
            {
                "cluster": cluster,
                "size": len(rows),
                "top_terms": terms,
                "nearest_doc_ids": nearest,
            }
        )
    return summaries
