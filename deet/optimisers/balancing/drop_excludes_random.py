"""The `drop_excludes_random` strategy: drop random excludes until counts match."""

import random
from collections.abc import Mapping

from loguru import logger

from deet.exceptions import SplitsValidationError
from deet.optimisers.balancing.base import BalancedSets, BalancingContext


def _drop_excludes(
    ids: list[int],
    is_include: Mapping[int, bool],
    rng: random.Random,
    *,
    side: str,
) -> list[int]:
    """Keep every include and as many randomly chosen excludes as there are includes."""
    includes = [doc_id for doc_id in ids if is_include[doc_id]]
    excludes = sorted(doc_id for doc_id in ids if not is_include[doc_id])
    n_inc = len(includes)
    if n_inc == 0:
        no_includes = (
            f"Cannot balance optimiser {side} set by dropping excludes: it has no"
            " includes. Use a larger development set or a smaller val_fraction."
        )
        raise SplitsValidationError(no_includes)

    if len(excludes) < n_inc:
        logger.warning(
            "Optimiser {} set has {} excludes but {} includes, so dropping excludes"
            " cannot balance it. All excludes are kept and the set stays imbalanced.",
            side,
            len(excludes),
            n_inc,
        )
    elif len(excludes) > n_inc:
        rng.shuffle(excludes)
        excludes = excludes[:n_inc]
    return sorted([*includes, *excludes])


def balance_drop_excludes_random(
    train_ids: list[int],
    val_ids: list[int],
    is_include: Mapping[int, bool],
    rng: random.Random,
    context: BalancingContext,
) -> BalancedSets:
    """
    Drop random excludes so that includes and excludes are equal in train and in val.

    Train is balanced first, then val, both from the same ``rng``.
    Every include is kept.
    """
    del context  # dropping excludes needs only the labels
    train = _drop_excludes(train_ids, is_include, rng, side="train")
    val = _drop_excludes(val_ids, is_include, rng, side="val")
    return BalancedSets(train_ids=train, val_ids=val)
