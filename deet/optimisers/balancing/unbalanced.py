"""The `none` strategy: keep the stratified split as it is."""

import random
from collections.abc import Mapping

from deet.optimisers.balancing.base import BalancedSets, BalancingContext


def balance_none(
    train_ids: list[int],
    val_ids: list[int],
    is_include: Mapping[int, bool],
    rng: random.Random,
    context: BalancingContext,
) -> BalancedSets:
    """Return both sets sorted and unchanged. Uses no random values."""
    del is_include, rng, context  # not needed: nothing is changed
    return BalancedSets(train_ids=sorted(train_ids), val_ids=sorted(val_ids))
