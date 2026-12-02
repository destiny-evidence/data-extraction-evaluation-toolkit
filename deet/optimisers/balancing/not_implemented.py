"""Placeholders for strategies that are registered but not implemented yet."""

import random
from collections.abc import Mapping

from deet.data_models.enums import BalancingStrategy
from deet.optimisers.balancing.base import BalancedSets, Balancer, BalancingContext


def not_implemented(strategy: BalancingStrategy) -> Balancer:
    """Return a balancer that raises ``NotImplementedError`` for ``strategy``."""

    def balance(
        train_ids: list[int],
        val_ids: list[int],
        is_include: Mapping[int, bool],
        rng: random.Random,
        context: BalancingContext,
    ) -> BalancedSets:
        msg = f"balancing_strategy {strategy.value} is not implemented yet"
        raise NotImplementedError(msg)

    return balance
