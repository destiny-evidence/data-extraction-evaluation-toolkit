"""The drop_excludes_clustered balancer: repair, equal draws per cluster, artefacts."""

import csv
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from loguru import logger

from deet.exceptions import SplitsValidationError
from deet.optimisers.balancing import drop_excludes_clustered
from deet.optimisers.balancing.base import BalancingContext
from deet.optimisers.balancing.configs import ClusteringConfig
from deet.optimisers.balancing.drop_excludes_clustered import (
    balance_drop_excludes_clustered,
    draw_quotas,
    repair_val_coverage,
)

# Includes are 1..20. Excludes: cluster 0 = 21..50 (30), cluster 1 = 51..70 (20),
# cluster 2 = 71..80 (10). The fake embedder puts each cluster on its own axis.
ALL_IDS = list(range(1, 81))
INCLUDES = set(range(1, 21))
ASSIGNMENT = {
    **dict.fromkeys(range(21, 51), 0),
    **dict.fromkeys(range(51, 71), 1),
    **dict.fromkeys(range(71, 81), 2),
}
IS_INCLUDE = {d: d in INCLUDES for d in ALL_IDS}
TEXTS = {
    d: ("included abstract" if d in INCLUDES else f"topic{ASSIGNMENT[d]} abstract")
    for d in ALL_IDS
}
CALLS: list[dict] = []


def _fake_embed(texts, *, model_name, batch_size, cache_dir):
    CALLS.append({"ids": sorted(texts), "model": model_name, "cache_dir": cache_dir})
    vectors = {}
    for doc_id in texts:
        vec = np.zeros(8)
        vec[ASSIGNMENT[doc_id]] = 1.0
        vec[7] = 0.01 * (doc_id % 5)
        vectors[doc_id] = vec
    return vectors


@pytest.fixture(autouse=True)
def fake_embedder(monkeypatch):
    CALLS.clear()
    monkeypatch.setattr(drop_excludes_clustered, "embed_texts", _fake_embed)


def _cfg(**overrides) -> ClusteringConfig:
    data = {
        "embedding_model": "fake-model",
        "n_clusters": 3,
        "min_cluster_size": 2,
        "min_val_per_cluster": 1,
        "pca_components": None,
        "kmeans_n_init": 4,
    }
    data.update(overrides)
    return ClusteringConfig.model_validate(data)


def _balance(
    train,
    val,
    *,
    seed=0,
    min_val=1,
    is_include=None,
    texts=None,
    cache_dir=None,
    include_ratio=0.5,
):
    cfg = _cfg(min_val_per_cluster=min_val)
    context = BalancingContext(
        texts=TEXTS if texts is None else texts,
        config=cfg,
        workdir=Path("unused"),
        seed=seed,
        cache_dir=cache_dir,
        include_ratio=include_ratio,
    )
    return balance_drop_excludes_clustered(
        list(train),
        list(val),
        IS_INCLUDE if is_include is None else is_include,
        random.Random(seed),  # noqa: S311
        context,
    )


# Default split: IDs with d % 4 == 0 go to val, the rest to train.
TRAIN = [d for d in ALL_IDS if d % 4 != 0]
VAL = [d for d in ALL_IDS if d % 4 == 0]


def _counts(ids, is_include=IS_INCLUDE):
    return Counter(is_include[d] for d in ids)


def _captured(fn):
    """Run fn and return (result, warning messages)."""
    messages: list[str] = []
    handle = logger.add(lambda m: messages.append(m.record["message"]), level="WARNING")
    try:
        result = fn()
    finally:
        logger.remove(handle)
    return result, messages


def test_every_include_is_kept_and_sides_have_equal_counts():
    """Both sides keep all includes and get as many excludes as includes."""
    result = _balance(TRAIN, VAL)
    train_counts = _counts(result.train_ids)
    val_counts = _counts(result.val_ids)
    assert train_counts[True] == len([d for d in TRAIN if d in INCLUDES]) == 15
    assert val_counts[True] == len([d for d in VAL if d in INCLUDES]) == 5
    assert train_counts[False] == train_counts[True]
    assert val_counts[False] == val_counts[True]


def test_train_and_val_stay_disjoint_and_inside_their_side():
    """Dropping and repairing never moves an ID between the sides it was given."""
    result = _balance(TRAIN, VAL)
    assert set(result.train_ids).isdisjoint(result.val_ids)
    assert set(result.train_ids) <= set(TRAIN)
    assert set(result.val_ids) <= set(VAL)


def test_equal_draw_per_cluster_in_train():
    """Train has 23, 15 and 7 excludes per cluster, so 15 draws give 5 from each."""
    result = _balance(TRAIN, VAL)
    report = json.loads(result.artefacts["balancing_report.json"])
    assert report["train"]["quota"] == {"0": 5, "1": 5, "2": 5}
    assert report["train"]["drawn"] == {"0": 5, "1": 5, "2": 5}
    assert report["train"]["underrepresented"] == []


def test_water_filling_when_a_cluster_is_short_and_warns():
    """A short cluster gives all it has; the rest goes to the other clusters."""
    val = [d for d in ALL_IDS if d % 4 == 0 or d >= 75]
    train = [d for d in ALL_IDS if d not in set(val)]
    assert sum(1 for d in train if ASSIGNMENT.get(d) == 2) == 3  # 71, 73, 74

    result, messages = _captured(lambda: _balance(train, val))

    report = json.loads(result.artefacts["balancing_report.json"])
    assert report["train"]["quota"] == {"0": 6, "1": 6, "2": 3}
    assert sum(report["train"]["quota"].values()) == 15
    assert report["train"]["underrepresented"] == [2]
    assert any("cluster 2 is under-represented" in m for m in messages), messages
    assert any("cluster 2 is under-represented" in w for w in report["warnings"])


def test_fewer_includes_than_clusters_warns_and_names_the_empty_clusters():
    """Two includes for three clusters: one cluster gets no excludes, named."""
    train = [1, 2, 21, 51, 71]
    val = [d for d in ALL_IDS if d not in set(train)]

    result, messages = _captured(lambda: _balance(train, val))

    assert _counts(result.train_ids) == Counter({True: 2, False: 2})
    assert any("get no excludes" in m for m in messages), messages
    report = json.loads(result.artefacts["balancing_report.json"])
    assert sum(report["train"]["drawn"].values()) == 2


def test_repair_moves_excludes_into_val_when_a_cluster_is_missing():
    """Cluster 2 has no excludes in val, so two are moved from train and recorded."""
    val = [d for d in VAL if ASSIGNMENT.get(d) != 2]
    train = [d for d in ALL_IDS if d not in set(val)]

    result, messages = _captured(lambda: _balance(train, val, min_val=2))

    report = json.loads(result.artefacts["balancing_report.json"])
    moves = report["repair_moves"]
    assert len(moves) == 2
    assert all(
        m["cluster"] == 2 and m["from"] == "train" and m["to"] == "val" for m in moves
    )
    assert any("Val had too few excludes from cluster 2" in m for m in messages), (
        messages
    )
    assert any("Cluster 2 had too few excludes in val" in w for w in report["warnings"])

    clusters = list(csv.DictReader(result.artefacts["clusters.csv"].splitlines()))
    by_doc = {int(r["doc_id"]): r for r in clusters}
    for move in moves:
        assert by_doc[move["doc_id"]]["original_side"] == "train"


def test_same_seed_gives_identical_output():
    """The same inputs and seed give the same IDs and the same artefact text."""
    first = _balance(TRAIN, VAL, seed=7)
    second = _balance(TRAIN, VAL, seed=7)
    assert first.train_ids == second.train_ids
    assert first.val_ids == second.val_ids
    assert first.artefacts == second.artefacts


def test_artefacts_are_present_parse_and_agree_with_the_ids():
    """clusters.csv, cluster_summary.csv and the report match the returned sets."""
    result = _balance(TRAIN, VAL)
    assert set(result.artefacts) == {
        "clusters.csv",
        "cluster_summary.csv",
        "balancing_report.json",
    }

    rows = list(csv.DictReader(result.artefacts["clusters.csv"].splitlines()))
    assert list(rows[0]) == ["doc_id", "cluster", "original_side", "final_side"]
    assert [int(r["doc_id"]) for r in rows] == sorted(ASSIGNMENT)
    for row in rows:
        doc_id = int(row["doc_id"])
        expected = (
            "train"
            if doc_id in result.train_ids
            else "val"
            if doc_id in result.val_ids
            else "dropped"
        )
        assert row["final_side"] == expected
    # Cluster numbers are renumbered by size, but each true group maps to one cluster.
    by_group: dict[int, set[str]] = {}
    for row in rows:
        by_group.setdefault(ASSIGNMENT[int(row["doc_id"])], set()).add(row["cluster"])
    assert all(len(found) == 1 for found in by_group.values()), by_group
    assert len({next(iter(f)) for f in by_group.values()}) == 3

    summary = list(csv.DictReader(result.artefacts["cluster_summary.csv"].splitlines()))
    assert list(summary[0]) == [
        "cluster",
        "size",
        "train_available",
        "val_available",
        "train_drawn",
        "val_drawn",
        "top_terms",
        "nearest_doc_ids",
    ]
    assert len(summary) == 3
    assert sum(int(r["train_drawn"]) for r in summary) == sum(
        1 for d in result.train_ids if not IS_INCLUDE[d]
    )
    assert sum(int(r["val_drawn"]) for r in summary) == sum(
        1 for d in result.val_ids if not IS_INCLUDE[d]
    )

    report = json.loads(result.artefacts["balancing_report.json"])
    assert {
        "k_requested",
        "k_effective",
        "silhouette",
        "merges",
        "repair_moves",
        "train",
        "val",
        "warnings",
    } <= set(report)
    assert report["k_requested"] == 3
    assert report["train"]["target"] == 15
    assert set(report["train"]) == {
        "target",
        "target_excludes",
        "excludes_available",
        "quota",
        "drawn",
        "underrepresented",
    }


def test_side_without_includes_raises():
    """A side with only excludes cannot be balanced, and the error names the side."""
    train = list(range(21, 31))
    val = [1, 2, 3, 4]
    with pytest.raises(SplitsValidationError, match="train"):
        _balance(train, val)


def test_no_excludes_at_all_raises():
    """Both sides holding only includes leaves nothing to draw from."""
    with pytest.raises(SplitsValidationError, match="no excludes"):
        _balance([1, 2], [3, 4])


def test_missing_text_raises_with_ids_named():
    """Every exclude needs its abstract to be embedded."""
    texts = {d: t for d, t in TEXTS.items() if d != 25}
    with pytest.raises(SplitsValidationError, match="No abstract text for 1 excludes"):
        _balance(TRAIN, VAL, texts=texts)


def test_config_must_be_a_clustering_config():
    """Without the clustering settings the balancer cannot run."""
    context = BalancingContext(texts=TEXTS, config=None, workdir=Path("unused"), seed=0)
    with pytest.raises(TypeError, match="ClusteringConfig"):
        balance_drop_excludes_clustered(
            list(TRAIN),
            list(VAL),
            IS_INCLUDE,
            random.Random(0),  # noqa: S311
            context,
        )


def test_cache_dir_and_model_reach_the_embedder(tmp_path):
    """The balancer passes the context's cache folder and the model name through."""
    _balance(TRAIN, VAL, cache_dir=tmp_path)
    assert CALLS[0]["cache_dir"] == tmp_path
    assert CALLS[0]["model"] == "fake-model"
    assert CALLS[0]["ids"] == sorted(ASSIGNMENT)


# draw_quotas and repair_val_coverage, directly.


@pytest.mark.parametrize("seed", range(5))
def test_draw_quotas_sums_to_the_smaller_of_target_and_capacity(seed):
    """The quotas never exceed a cluster's capacity and sum to min(target, total)."""
    rng = random.Random(seed)  # noqa: S311
    available = {0: 3, 1: 10, 2: 0, 3: 7}
    for target in (0, 1, 5, 19, 20, 50):
        quota = draw_quotas(available, target, rng)
        assert sum(quota.values()) == min(target, 20)
        assert all(quota[c] <= available[c] for c in available)


def test_draw_quotas_gives_equal_shares_and_spreads_the_remainder():
    """Nine draws over three equal clusters give three each."""
    quota = draw_quotas({0: 10, 1: 10, 2: 10}, 9, random.Random(0))  # noqa: S311
    assert quota == {0: 3, 1: 3, 2: 3}


def test_draw_quotas_caps_a_short_cluster_and_shares_the_rest():
    """A cluster with one document gives one; the others share the remaining 11."""
    quota = draw_quotas({0: 1, 1: 10, 2: 10}, 12, random.Random(1))  # noqa: S311
    assert quota[0] == 1
    assert quota[1] + quota[2] == 11
    assert abs(quota[1] - quota[2]) <= 1


def test_draw_quotas_takes_everything_when_target_exceeds_capacity():
    """If the target is above the total, every excludes is drawn."""
    assert draw_quotas({0: 2, 1: 3}, 100, random.Random(0)) == {0: 2, 1: 3}  # noqa: S311


def test_draw_quotas_with_zero_target_draws_nothing():
    """A zero target gives zero for every cluster."""
    assert draw_quotas({0: 2, 1: 3}, 0, random.Random(0)) == {0: 0, 1: 0}  # noqa: S311


def test_repair_leaves_clusters_already_covered_alone():
    """No moves when every cluster already has enough in val."""
    train, val, moves = repair_val_coverage(
        [1, 2, 3],
        [4, 5],
        {1: 0, 2: 0, 3: 1, 4: 0, 5: 1},
        1,
        random.Random(0),  # noqa: S311
    )
    assert moves == []
    assert train == [1, 2, 3]
    assert val == [4, 5]


def test_repair_never_takes_the_last_train_exclude_of_a_cluster():
    """A cluster of two documents keeps one in train after the repair."""
    train, val, moves = repair_val_coverage(
        [1, 2],
        [],
        {1: 0, 2: 0},
        2,
        random.Random(0),  # noqa: S311
    )
    assert len(moves) == 1
    assert len(train) == 1
    assert len(val) == 1
    assert moves[0]["cluster"] == 0
    assert (moves[0]["from"], moves[0]["to"]) == ("train", "val")


def test_repair_may_move_a_single_document_cluster():
    """A cluster with one document is moved to val, since nothing is left behind."""
    train, val, moves = repair_val_coverage(
        [5],
        [6],
        {5: 1, 6: 0},
        2,
        random.Random(0),  # noqa: S311
    )
    assert moves == [{"doc_id": 5, "cluster": 1, "from": "train", "to": "val"}]
    assert train == []
    assert val == [5, 6]


def test_repair_is_deterministic_and_keeps_sides_disjoint():
    """The same seed gives the same moves, and the sides never share an ID."""
    assignment = {d: d % 3 for d in range(1, 31)}
    train_excl = [d for d in range(1, 31) if d % 2 == 0]
    val_excl = [d for d in range(1, 31) if d % 2 == 1 and d % 3 == 0]
    first = repair_val_coverage(train_excl, val_excl, assignment, 3, random.Random(4))  # noqa: S311
    second = repair_val_coverage(train_excl, val_excl, assignment, 3, random.Random(4))  # noqa: S311
    assert first == second
    assert set(first[0]).isdisjoint(first[1])


@pytest.mark.parametrize(
    ("include_ratio", "train_excludes", "val_excludes"),
    [(0.3, 35, 12), (0.7, 6, 2)],
)
def test_ratio_sets_the_excludes_drawn_per_side(
    include_ratio, train_excludes, val_excludes
):
    """Each side keeps the excludes that make its includes the ratio share."""
    result = _balance(TRAIN, VAL, include_ratio=include_ratio)
    assert _counts(result.train_ids)[True] == 15
    assert _counts(result.val_ids)[True] == 5
    assert _counts(result.train_ids)[False] == train_excludes
    assert _counts(result.val_ids)[False] == val_excludes
    report = json.loads(result.artefacts["balancing_report.json"])
    assert report["train"]["target"] == 15
    assert report["train"]["target_excludes"] == train_excludes
    assert report["val"]["target_excludes"] == val_excludes


def test_ratio_draws_are_spread_over_the_clusters():
    """At a lower ratio the draw is water-filled: a short cluster gives all it has."""
    result = _balance(TRAIN, VAL, include_ratio=0.3)
    report = json.loads(result.artefacts["balancing_report.json"])
    summary = list(csv.DictReader(result.artefacts["cluster_summary.csv"].splitlines()))
    available = {row["cluster"]: int(row["train_available"]) for row in summary}
    drawn = report["train"]["drawn"]
    assert sum(drawn.values()) == 35
    capped = [c for c in drawn if drawn[c] == available[c]]
    uncapped = [drawn[c] for c in drawn if c not in capped]
    assert max(uncapped) - min(uncapped) <= 1


def test_side_short_of_excludes_for_the_ratio_raises():
    """
    Too few excludes for the ratio is an error, not a warning.

    Val has one exclude from each cluster, so repair moves nothing into val. Its 5
    includes need 5 excludes at 0.5, and it has 3.
    """
    val = [4, 8, 12, 16, 20, 21, 51, 71]
    with pytest.raises(SplitsValidationError, match=r"include_ratio 0\.50 needs 5"):
        _balance(TRAIN, val)
