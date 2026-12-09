"""The `drop_excludes_random` strategy: drop random excludes until the ratio matches."""

import random
from collections.abc import Mapping

from deet.exceptions import SplitsValidationError
from deet.optimisers.balancing.base import BalancedSets, BalancingContext
from deet.optimisers.balancing.ratio import target_excludes


def _drop_excludes(
    ids: list[int],
    is_include: Mapping[int, bool],
    rng: random.Random,
    *,
    side: str,
    include_ratio: float,
) -> list[int]:
    """Keep every include and as many random excludes as the ratio allows."""
    includes = [doc_id for doc_id in ids if is_include[doc_id]]
    excludes = sorted(doc_id for doc_id in ids if not is_include[doc_id])
    n_inc = len(includes)
    if n_inc == 0:
        no_includes = (
            f"Cannot balance optimiser {side} set by dropping excludes: it has no"
            " includes. Use a larger development set or a smaller val_fraction."
        )
        raise SplitsValidationError(no_includes)

    target = target_excludes(n_inc, include_ratio)
    if len(excludes) < target:
        too_few = (
            f"Cannot balance optimiser {side} set by dropping excludes: it has"
            f" {n_inc} includes and {len(excludes)} excludes, but include_ratio"
            f" {include_ratio:.2f} needs {target} excludes. Lower include_ratio, use a"
            " larger development set, or use resample_includes or synthesize_includes."
        )
        raise SplitsValidationError(too_few)
    if len(excludes) > target:
        rng.shuffle(excludes)
        excludes = excludes[:target]
    return sorted([*includes, *excludes])


def balance_drop_excludes_random(
    train_ids: list[int],
    val_ids: list[int],
    is_include: Mapping[int, bool],
    rng: random.Random,
    context: BalancingContext,
) -> BalancedSets:
    """
    Drop random excludes so that includes are ``include_ratio`` of train and of val.

    At the default 0.5 includes and excludes are equal. Train is balanced first, then
    val, both from the same ``rng``. Every include is kept. A side with too few
    excludes for the ratio raises ``SplitsValidationError``.
    """
    ratio = context.include_ratio
    train = _drop_excludes(
        train_ids, is_include, rng, side="train", include_ratio=ratio
    )
    val = _drop_excludes(val_ids, is_include, rng, side="val", include_ratio=ratio)
    return BalancedSets(train_ids=train, val_ids=val)
