"""The `resample_includes` strategy: repeat IDs until includes reach the ratio."""

import random
from collections import defaultdict
from collections.abc import Mapping

from deet.exceptions import SplitsValidationError
from deet.optimisers.balancing.base import BalancedSets, BalancingContext
from deet.optimisers.balancing.ratio import (
    ceil_excludes,
    ceil_includes,
    percent,
)


def _group_targets(n_inc: int, n_exc: int, include_ratio: float) -> dict[bool, int]:
    """
    Return the size each label group should reach, to meet ``include_ratio``.

    If the side has fewer includes than the ratio asks for, the includes grow to the
    fewest that reach it and the excludes stay. Otherwise the excludes grow to the
    fewest that keep the share at or below the ratio and the includes stay. At 0.5
    both targets are the larger of the two counts.
    """
    p = percent(include_ratio)
    if n_inc * (100 - p) < p * n_exc:
        return {True: ceil_includes(n_exc, include_ratio), False: n_exc}
    return {True: n_inc, False: ceil_excludes(n_inc, include_ratio)}


def _resample(  # noqa: PLR0913
    ids: list[int],
    is_include: Mapping[int, bool],
    labels: set[bool],
    rng: random.Random,
    *,
    side: str,
    include_ratio: float,
) -> list[int]:
    """
    Pad the label groups in ``ids`` up to their targets for ``include_ratio``.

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

    targets = _group_targets(
        len(groups.get(True, [])), len(groups.get(False, [])), include_ratio
    )
    balanced: list[int] = []
    for key in sorted(groups, key=str):
        group = groups[key]
        cycle = list(group)
        rng.shuffle(cycle)
        extra = [cycle[i % len(cycle)] for i in range(targets[key] - len(group))]
        balanced.extend(group + extra)
    return balanced


def balance_resample_includes(
    train_ids: list[int],
    val_ids: list[int],
    is_include: Mapping[int, bool],
    rng: random.Random,
    context: BalancingContext,
) -> BalancedSets:
    """
    Repeat IDs so that includes are ``include_ratio`` of train and of val.

    At the default 0.5 includes and excludes end with equal counts. Train is
    resampled first, then val, both from the same ``rng``.
    """
    labels = {is_include[doc_id] for doc_id in [*train_ids, *val_ids]}
    ratio = context.include_ratio
    train = _resample(
        train_ids, is_include, labels, rng, side="train", include_ratio=ratio
    )
    val = _resample(val_ids, is_include, labels, rng, side="val", include_ratio=ratio)
    return BalancedSets(train_ids=sorted(train), val_ids=sorted(val))
