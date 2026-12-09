"""
The `drop_excludes_clustered` strategy: drop excludes evenly across clusters.

The exclude abstracts of both sides are embedded and clustered together, so a cluster
means the same topic in train and in val. Then:

1. Repair: every cluster gets at least ``min_val_per_cluster`` excludes in val, by
   moving a few random excludes from train (the stratified split is not changed).
2. Per side, every include is kept with the number of excludes that makes includes
   ``include_ratio`` of the side (equal numbers at 0.5). The excludes are drawn from
   the clusters with the same share each (water-filling when a cluster is short).

Every include is kept. Artefacts: ``clusters.csv``, ``cluster_summary.csv`` and
``balancing_report.json``, written next to the sets.
"""

import csv
import io
import json
import random
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from loguru import logger

from deet.exceptions import SplitsValidationError
from deet.optimisers.balancing.base import BalancedSets, BalancingContext
from deet.optimisers.balancing.clustering import (
    ClusterResult,
    cluster_embeddings,
    summarise_clusters,
)
from deet.optimisers.balancing.configs import ClusteringConfig
from deet.optimisers.balancing.embeddings import embed_texts
from deet.optimisers.balancing.lexicon import (
    anchor_scores,
    combine_features,
    lexicon_terms,
)
from deet.optimisers.balancing.ratio import target_excludes

CLUSTERS_ARTEFACT = "clusters.csv"
SUMMARY_ARTEFACT = "cluster_summary.csv"
REPORT_ARTEFACT = "balancing_report.json"
CLUSTER_COLUMNS = ["doc_id", "cluster", "original_side", "final_side"]
SUMMARY_COLUMNS = [
    "cluster",
    "size",
    "train_available",
    "val_available",
    "train_drawn",
    "val_drawn",
    "top_terms",
    "nearest_doc_ids",
]
# Extra columns, written after top_terms, when the config has a lexicon.
GUIDED_COLUMNS = ["top_categories", "other_terms"]


@dataclass
class _SideDraw:
    """What one side ends up with, per cluster."""

    ids: list[int]
    available: dict[int, int]
    quota: dict[int, int]
    drawn: dict[int, int]
    underrepresented: list[int]
    warnings: list[str] = field(default_factory=list)


def _split_side(
    side: str,
    ids: Sequence[int],
    is_include: Mapping[int, bool],
) -> tuple[list[int], list[int]]:
    """Return the sorted includes and excludes of one side. Needs includes."""
    includes = sorted(doc_id for doc_id in ids if is_include[doc_id])
    excludes = sorted(doc_id for doc_id in ids if not is_include[doc_id])
    if not includes:
        no_includes = (
            f"Cannot balance optimiser {side} set by drawing excludes per cluster: it"
            " has no includes. Use a larger development set or a smaller val_fraction."
        )
        raise SplitsValidationError(no_includes)
    return includes, excludes


def _check_texts(exclude_ids: Sequence[int], texts: Mapping[int, str]) -> None:
    """Every exclude needs its abstract to be embedded."""
    missing = [doc_id for doc_id in exclude_ids if doc_id not in texts]
    if missing:
        no_text = (
            f"No abstract text for {len(missing)} excludes, e.g. {missing[:5]}. Every"
            " exclude needs its text to be clustered."
        )
        raise SplitsValidationError(no_text)


def _clustering_features(embeddings: np.ndarray, cfg: ClusteringConfig) -> np.ndarray:
    """
    Return the matrix to cluster: the embeddings, anchor scores, or both.

    The anchors are the lexicon terms embedded with the same model. They are few and
    short, so they are not cached.
    """
    if cfg.feature_mode == "embedding" or cfg.lexicon is None:
        return embeddings
    flat = lexicon_terms(cfg.lexicon)
    term_vectors = embed_texts(
        dict(enumerate(flat.terms)),
        model_name=cfg.embedding_model,
        batch_size=cfg.embedding_batch_size,
        cache_dir=None,
    )
    anchors = anchor_scores(
        embeddings, np.vstack([term_vectors[i] for i in range(len(flat.terms))]), flat
    )
    return combine_features(embeddings, anchors, cfg.feature_mode, cfg.anchor_weight)


def _cluster_excludes(
    exclude_ids: Sequence[int],
    context: BalancingContext,
    cfg: ClusteringConfig,
) -> tuple[np.ndarray, ClusterResult]:
    """Embed and cluster the excludes; return the vectors and the result."""
    vectors = embed_texts(
        {doc_id: context.texts[doc_id] for doc_id in exclude_ids},
        model_name=cfg.embedding_model,
        batch_size=cfg.embedding_batch_size,
        cache_dir=context.cache_dir,
    )
    matrix = np.vstack([vectors[doc_id] for doc_id in exclude_ids])
    features = _clustering_features(matrix, cfg)
    result = cluster_embeddings(exclude_ids, features, cfg, context.seed)
    logger.info(
        "Clustered {} excludes on {} features: {} clusters (asked {}), {} merges,"
        " silhouette {}",
        len(exclude_ids),
        cfg.feature_mode,
        result.k_effective,
        result.k_requested,
        len(result.merges),
        result.silhouette,
    )
    return matrix, result


def repair_val_coverage(
    train_excl: Sequence[int],
    val_excl: Sequence[int],
    assignment: Mapping[int, int],
    min_val_per_cluster: int,
    rng: random.Random,
) -> tuple[list[int], list[int], list[dict[str, Any]]]:
    """
    Move excludes from train to val until each cluster has enough of them in val.

    A cluster needs ``min(min_val_per_cluster, its size)`` excludes in val. Clusters
    are visited in ascending order. The last train exclude of a cluster with at least
    two documents never moves, so the cluster stays in train. Returns the new train
    and val lists (sorted) and the moves.
    """
    train = sorted(train_excl)
    val = sorted(val_excl)
    totals = Counter(assignment[doc_id] for doc_id in [*train, *val])
    moves: list[dict[str, Any]] = []

    for cluster in sorted(totals):
        cluster_total = totals[cluster]
        wanted = min(min_val_per_cluster, cluster_total)
        need = wanted - sum(1 for d in val if assignment[d] == cluster)
        if need <= 0:
            continue
        candidates = [d for d in train if assignment[d] == cluster]
        keep_one = 1 if cluster_total >= 2 else 0  # noqa: PLR2004
        take = min(need, max(len(candidates) - keep_one, 0))
        if take == 0:
            logger.warning(
                "Cluster {} has {} excludes and none can move from train to val, so"
                " val gets none from it.",
                cluster,
                cluster_total,
            )
            continue
        chosen = sorted(rng.sample(candidates, take))
        chosen_set = set(chosen)
        train = [d for d in train if d not in chosen_set]
        val = sorted([*val, *chosen])
        moves.extend(
            {"doc_id": doc_id, "cluster": cluster, "from": "train", "to": "val"}
            for doc_id in chosen
        )
        shortfall = f", still {need - take} short" if take < need else ""
        logger.warning(
            "Val had too few excludes from cluster {}: moved {} from train to val{}.",
            cluster,
            take,
            shortfall,
        )
    return train, val, moves


def draw_quotas(
    available: Mapping[int, int],
    target: int,
    rng: random.Random,
) -> dict[int, int]:
    """
    Split ``target`` draws over the clusters as evenly as their capacity allows.

    Water-filling: each round gives every cluster with capacity left an equal share
    (capped at its capacity); the leftover units go to clusters chosen at random.
    The quotas sum to ``min(target, sum(available))``.
    """
    clusters = sorted(available)
    quota = dict.fromkeys(clusters, 0)
    remaining = target
    while remaining > 0:
        active = [c for c in clusters if available[c] - quota[c] > 0]
        if not active:
            break
        share, extra = divmod(remaining, len(active))
        for cluster in active:
            give = min(available[cluster] - quota[cluster], share)
            quota[cluster] += give
            remaining -= give
        if extra:
            still = [c for c in active if available[c] - quota[c] > 0]
            for cluster in rng.sample(still, min(extra, len(still))):
                quota[cluster] += 1
                remaining -= 1
    return quota


def _draw_side(  # noqa: PLR0913, PLR0917
    side: str,
    includes: Sequence[int],
    excludes: Sequence[int],
    assignment: Mapping[int, int],
    k_effective: int,
    rng: random.Random,
    include_ratio: float,
) -> _SideDraw:
    """Keep every include and draw an equal share of excludes per cluster."""
    n_inc = len(includes)
    target = target_excludes(n_inc, include_ratio)
    pools: dict[int, list[int]] = {c: [] for c in range(k_effective)}
    for doc_id in excludes:  # already sorted, so the pools are sorted
        pools[assignment[doc_id]].append(doc_id)
    available = {c: len(pools[c]) for c in range(k_effective)}
    warnings: list[str] = []

    def warn(text: str) -> None:
        logger.warning(text)
        warnings.append(text)

    if len(excludes) < target:
        too_few = (
            f"Cannot balance optimiser {side} set by drawing excludes per cluster: it"
            f" has {n_inc} includes and {len(excludes)} excludes, but include_ratio"
            f" {include_ratio:.2f} needs {target} excludes. Lower include_ratio, use a"
            " larger development set, or use resample_includes or synthesize_includes."
        )
        raise SplitsValidationError(too_few)

    quota = draw_quotas(available, target, rng)
    drawn: dict[int, int] = {}
    chosen: list[int] = []
    for cluster in range(k_effective):
        picked = rng.sample(pools[cluster], quota[cluster]) if quota[cluster] else []
        drawn[cluster] = len(picked)
        chosen.extend(picked)

    threshold = target // k_effective
    underrepresented = [
        c for c in range(k_effective) if drawn[c] < threshold or drawn[c] == 0
    ]
    for cluster in underrepresented:
        warn(
            f"Optimiser {side} set: cluster {cluster} is under-represented, with"
            f" {drawn[cluster]} excludes drawn of {available[cluster]} available"
            f" (an equal share is {threshold} or more)."
        )
    if target < k_effective:
        empty = [c for c in range(k_effective) if drawn[c] == 0]
        if empty:
            warn(
                f"Optimiser {side} set has {target} target excludes for"
                f" {k_effective} clusters, so clusters {empty} get no excludes."
            )

    return _SideDraw(
        ids=sorted([*includes, *chosen]),
        available=available,
        quota=quota,
        drawn=drawn,
        underrepresented=underrepresented,
        warnings=warnings,
    )


def _csv_text(columns: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    """Return csv text with a header row and LF line ends."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(columns)
    writer.writerows(rows)
    return buffer.getvalue()


def _cluster_csv(
    exclude_ids: Sequence[int],
    assignment: Mapping[int, int],
    original_side: Mapping[int, str],
    final_ids: Mapping[str, set[int]],
) -> str:
    """One row per exclude: its cluster, the side before repair and the final side."""
    rows = []
    for doc_id in exclude_ids:
        if doc_id in final_ids["train"]:
            final = "train"
        elif doc_id in final_ids["val"]:
            final = "val"
        else:
            final = "dropped"
        rows.append([doc_id, assignment[doc_id], original_side[doc_id], final])
    return _csv_text(CLUSTER_COLUMNS, rows)


def _summary_csv(
    summaries: Sequence[Mapping[str, Any]],
    train: _SideDraw,
    val: _SideDraw,
) -> str:
    """
    One row per cluster: sizes, draws and the terms and nearest documents.

    With a lexicon the summaries also carry ``top_categories`` and ``other_terms``,
    which get their own columns after ``top_terms``.
    """
    guided = any("top_categories" in summary for summary in summaries)
    columns = list(SUMMARY_COLUMNS)
    if guided:
        at = columns.index("top_terms") + 1
        columns[at:at] = GUIDED_COLUMNS
    rows = []
    for summary in summaries:
        cluster = summary["cluster"]
        row: list[Any] = [
            cluster,
            summary["size"],
            train.available[cluster],
            val.available[cluster],
            train.drawn[cluster],
            val.drawn[cluster],
            "; ".join(summary["top_terms"]),
            ";".join(str(doc_id) for doc_id in summary["nearest_doc_ids"]),
        ]
        if guided:
            at = SUMMARY_COLUMNS.index("top_terms") + 1
            row[at:at] = ["; ".join(summary[name]) for name in GUIDED_COLUMNS]
        rows.append(row)
    return _csv_text(columns, rows)


def _side_report(side: _SideDraw, n_inc: int, target: int) -> dict[str, Any]:
    """
    Return the per-side part of the balancing report.

    ``target`` is the number of includes (kept as before); ``target_excludes`` is the
    number of excludes drawn for the include ratio.
    """
    return {
        "target": n_inc,
        "target_excludes": target,
        "excludes_available": sum(side.available.values()),
        "quota": side.quota,
        "drawn": side.drawn,
        "underrepresented": side.underrepresented,
    }


def balance_drop_excludes_clustered(
    train_ids: list[int],
    val_ids: list[int],
    is_include: Mapping[int, bool],
    rng: random.Random,
    context: BalancingContext,
) -> BalancedSets:
    """
    Cluster the excludes, repair val coverage, then draw an even share per cluster.

    The number of excludes drawn per side is the one that makes its includes
    ``include_ratio`` of it (equal counts at 0.5).

    Train is balanced first, then val, both from the same ``rng``. Repair happens
    before both. ``context.config`` must be a ``ClusteringConfig``.
    """
    cfg = context.config
    if not isinstance(cfg, ClusteringConfig):
        msg = (
            "drop_excludes_clustered needs a ClusteringConfig, got"
            f" {type(cfg).__name__}."
        )
        raise TypeError(msg)

    train_inc, train_exc = _split_side("train", train_ids, is_include)
    val_inc, val_exc = _split_side("val", val_ids, is_include)
    all_excludes = sorted([*train_exc, *val_exc])
    if not all_excludes:
        no_excludes = (
            "Cannot balance the optimiser sets by drawing excludes per cluster: there"
            " are no excludes in either set."
        )
        raise SplitsValidationError(no_excludes)
    _check_texts(all_excludes, context.texts)

    matrix, result = _cluster_excludes(all_excludes, context, cfg)
    assignment = result.assignment
    original_side = dict.fromkeys(train_exc, "train") | dict.fromkeys(val_exc, "val")

    train_exc, val_exc, moves = repair_val_coverage(
        train_exc, val_exc, assignment, cfg.min_val_per_cluster, rng
    )
    repair_warnings = [
        f"Cluster {cluster} had too few excludes in val, so {count} moved from train"
        " to val."
        for cluster, count in sorted(Counter(m["cluster"] for m in moves).items())
    ]

    ratio = context.include_ratio
    train_side = _draw_side(
        "train", train_inc, train_exc, assignment, result.k_effective, rng, ratio
    )
    val_side = _draw_side(
        "val", val_inc, val_exc, assignment, result.k_effective, rng, ratio
    )

    final = {"train": set(train_side.ids), "val": set(val_side.ids)}
    summaries = summarise_clusters(
        result, all_excludes, matrix, context.texts, cfg.top_terms, cfg.lexicon
    )
    report = {
        "k_requested": result.k_requested,
        "k_effective": result.k_effective,
        "silhouette": result.silhouette,
        "merges": result.merges,
        "repair_moves": moves,
        "train": _side_report(
            train_side, len(train_inc), target_excludes(len(train_inc), ratio)
        ),
        "val": _side_report(
            val_side, len(val_inc), target_excludes(len(val_inc), ratio)
        ),
        "warnings": [*repair_warnings, *train_side.warnings, *val_side.warnings],
    }
    artefacts = {
        CLUSTERS_ARTEFACT: _cluster_csv(all_excludes, assignment, original_side, final),
        SUMMARY_ARTEFACT: _summary_csv(summaries, train_side, val_side),
        REPORT_ARTEFACT: json.dumps(report, indent=2, sort_keys=True) + "\n",
    }
    return BalancedSets(
        train_ids=train_side.ids,
        val_ids=val_side.ids,
        artefacts=artefacts,
    )
