"""The `resampling_includes` strategy: repeat IDs of the smaller label."""

import random
from collections import defaultdict
from collections.abc import Mapping

from deet.exceptions import SplitsValidationError
from deet.optimisers.balancing.base import BalancedSets, BalancingContext


def _resample(
    ids: list[int],
    is_include: Mapping[int, bool],
    labels: set[bool],
    rng: random.Random,
    *,
    side: str,
) -> list[int]:
    """
    Pad every label in ``ids`` up to the size of the largest label group.

    Each short group gets extra IDs from a shuffled copy of itself, cycling
    through that copy as needed. Every label in ``labels`` must appear in ``ids``.
    """
    groups: dict[bool, list[int]] = defaultdict(list)
    for doc_id in ids:
        groups[is_include[doc_id]].append(doc_id)

    missing = labels - set(groups)
    if missing:
        empty = (
            f"Cannot balance optimiser {side} set: no documents for strata"
            f" {sorted(map(str, missing))}. Use a larger development set or a"
            " smaller val_fraction."
        )
        raise SplitsValidationError(empty)

    n_max = max(len(group) for group in groups.values())
    balanced: list[int] = []
    for key in sorted(groups, key=str):
        group = groups[key]
        cycle = list(group)
        rng.shuffle(cycle)
        extra = [cycle[i % len(cycle)] for i in range(n_max - len(group))]
        balanced.extend(group + extra)
    return balanced


def balance_resampling_includes(
    train_ids: list[int],
    val_ids: list[int],
    is_include: Mapping[int, bool],
    rng: random.Random,
    context: BalancingContext,
) -> BalancedSets:
    """
    Repeat IDs so that includes and excludes have equal counts in train and in val.

    Train is resampled first, then val, both from the same ``rng``.
    """
    labels = {is_include[doc_id] for doc_id in [*train_ids, *val_ids]}
    del context  # resampling needs only the labels
    train = _resample(train_ids, is_include, labels, rng, side="train")
    val = _resample(val_ids, is_include, labels, rng, side="val")
    return BalancedSets(train_ids=sorted(train), val_ids=sorted(val))
