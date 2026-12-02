"""Clustering of the exclude embeddings, and the per-cluster summaries."""

from collections import Counter

import numpy as np

from deet.optimisers.balancing.clustering import cluster_embeddings, summarise_clusters
from deet.optimisers.balancing.configs import ClusteringConfig


def _cfg(**overrides) -> ClusteringConfig:
    data = {
        "embedding_model": "fake-model",
        "n_clusters": 6,
        "min_cluster_size": 5,
        "min_val_per_cluster": 2,
    }
    data.update(overrides)
    return ClusteringConfig.model_validate(data)


def _blobs(sizes=(35, 35, 35, 35, 35, 35), dim=20, seed=0):
    """Well separated blobs, blob i on basis vector i. Return ids, rows, labels."""
    rng = np.random.default_rng(seed)
    ids, rows, labels = [], [], []
    next_id = 1
    for label, size in enumerate(sizes):
        centre = np.eye(dim)[label] * 10
        for _ in range(size):
            ids.append(next_id)
            rows.append(centre + rng.normal(scale=0.1, size=dim))
            labels.append(label)
            next_id += 1
    return ids, np.vstack(rows), labels


def _assert_recovers(assignment, ids, labels):
    """Each true blob sits in exactly one cluster, and no two blobs share one."""
    clusters_of_blob = {}
    for doc_id, label in zip(ids, labels, strict=True):
        clusters_of_blob.setdefault(label, set()).add(assignment[doc_id])
    assert all(len(found) == 1 for found in clusters_of_blob.values()), clusters_of_blob
    found = [next(iter(c)) for c in clusters_of_blob.values()]
    assert len(set(found)) == len(found)


def test_well_separated_blobs_are_recovered():
    """Six clear blobs with six clusters give back the six blobs."""
    ids, matrix, labels = _blobs()
    result = cluster_embeddings(ids, matrix, _cfg(), seed=1)
    _assert_recovers(result.assignment, ids, labels)
    assert result.k_requested == 6
    assert result.k_effective == 6
    assert result.merges == []
    assert result.silhouette is not None
    assert result.silhouette > 0.5


def test_same_seed_gives_the_same_result_and_input_order_does_not_matter():
    """Sorting by ID first makes the result independent of the input order."""
    ids, matrix, _ = _blobs()
    first = cluster_embeddings(ids, matrix, _cfg(), seed=3)
    again = cluster_embeddings(ids, matrix, _cfg(), seed=3)
    assert first == again

    order = np.random.default_rng(9).permutation(len(ids))
    shuffled_ids = [ids[i] for i in order]
    shuffled = cluster_embeddings(shuffled_ids, matrix[order], _cfg(), seed=3)
    assert shuffled.assignment == first.assignment


def test_effective_clusters_never_exceed_nine():
    """Even with nine requested clusters the count stays at nine or below."""
    ids, matrix, _ = _blobs(sizes=(20,) * 9, dim=12)
    result = cluster_embeddings(ids, matrix, _cfg(n_clusters=9), seed=0)
    assert result.k_effective <= 9
    assert result.k_requested == 9


def test_tiny_blob_is_merged_and_recorded():
    """A cluster below min_cluster_size is merged into another and listed."""
    ids, matrix, _ = _blobs(sizes=(35, 35, 35, 35, 35, 2))
    result = cluster_embeddings(ids, matrix, _cfg(min_cluster_size=5), seed=1)
    assert result.k_effective == 5
    assert len(result.merges) == 1
    merge = result.merges[0]
    assert merge["size"] == 2
    assert merge["from"] != merge["into"]
    assert len(result.assignment) == len(ids)


def test_fewer_documents_than_clusters_still_works():
    """Four documents with six requested clusters give at most four clusters."""
    ids = [10, 11, 12, 13]
    matrix = np.eye(4, 8)
    result = cluster_embeddings(ids, matrix, _cfg(min_cluster_size=2), seed=0)
    assert set(result.assignment) == set(ids)
    assert result.k_effective <= 4
    sizes = Counter(result.assignment.values())
    assert all(size >= 2 for size in sizes.values()) or result.k_effective == 1


def test_one_document_is_one_cluster():
    """A single document gives one cluster and no silhouette."""
    result = cluster_embeddings([7], np.ones((1, 4)), _cfg(), seed=0)
    assert result.assignment == {7: 0}
    assert result.k_effective == 1
    assert result.silhouette is None


def test_clusters_are_numbered_by_size():
    """Cluster 0 is the largest, and sizes do not go up from one cluster to the next."""
    ids, matrix, _ = _blobs(sizes=(40, 10, 30, 25, 20, 12))
    result = cluster_embeddings(ids, matrix, _cfg(min_cluster_size=5), seed=2)
    counts = Counter(result.assignment.values())
    sizes = [counts[c] for c in range(result.k_effective)]
    assert sizes == sorted(sizes, reverse=True)


def test_zero_vector_does_not_crash():
    """A zero embedding is left as a zero row and still gets a cluster."""
    ids, matrix, _ = _blobs(sizes=(10, 10))
    matrix[0] = 0.0
    result = cluster_embeddings(
        ids, matrix, _cfg(n_clusters=2, min_cluster_size=2), seed=0
    )
    assert set(result.assignment) == set(ids)


def test_summaries_have_expected_keys_and_nearest_ids():
    """Each summary has size, top terms and three nearest documents of its cluster."""
    ids, matrix, labels = _blobs(sizes=(20, 20, 20, 20, 20, 20))
    texts = {
        doc_id: f"word{label} shared sample text"
        for doc_id, label in zip(ids, labels, strict=True)
    }
    result = cluster_embeddings(ids, matrix, _cfg(), seed=4)
    summaries = summarise_clusters(result, ids, matrix, texts, top_terms=3)

    assert len(summaries) == result.k_effective
    for summary in summaries:
        assert set(summary) == {"cluster", "size", "top_terms", "nearest_doc_ids"}
        assert summary["size"] == 20
        assert len(summary["nearest_doc_ids"]) == 3
        assert all(
            result.assignment[d] == summary["cluster"]
            for d in summary["nearest_doc_ids"]
        )
        assert 1 <= len(summary["top_terms"]) <= 3

    # The distinctive word of each blob is its top term; "shared" is too common.
    for summary in summaries:
        members = [d for d, c in result.assignment.items() if c == summary["cluster"]]
        label = labels[ids.index(members[0])]
        assert summary["top_terms"][0] == f"word{label}"
        assert "shared" not in summary["top_terms"]


def test_summaries_work_when_texts_have_no_vocabulary():
    """Empty abstracts give empty term lists instead of an error."""
    ids, matrix, _ = _blobs(sizes=(10, 10))
    texts = dict.fromkeys(ids, "")
    result = cluster_embeddings(
        ids, matrix, _cfg(n_clusters=2, min_cluster_size=2), seed=0
    )
    summaries = summarise_clusters(result, ids, matrix, texts, top_terms=5)
    assert all(summary["top_terms"] == [] for summary in summaries)
