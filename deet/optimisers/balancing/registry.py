"""Map each balancing strategy to its balancer."""

from deet.data_models.enums import BalancingStrategy
from deet.optimisers.balancing.base import Balancer
from deet.optimisers.balancing.drop_excludes_random import (
    balance_drop_excludes_random,
)
from deet.optimisers.balancing.not_implemented import not_implemented
from deet.optimisers.balancing.resampling_includes import (
    balance_resampling_includes,
)
from deet.optimisers.balancing.synthesize_includes import (
    balance_synthesize_includes,
)
from deet.optimisers.balancing.unbalanced import balance_none

BALANCERS: dict[BalancingStrategy, Balancer] = {
    BalancingStrategy.NONE: balance_none,
    BalancingStrategy.RESAMPLING_INCLUDES: balance_resampling_includes,
    BalancingStrategy.DROP_EXCLUDES_RANDOM: balance_drop_excludes_random,
    BalancingStrategy.DROP_EXCLUDES_CLUSTERED: not_implemented(
        BalancingStrategy.DROP_EXCLUDES_CLUSTERED
    ),
    BalancingStrategy.SYNTHESIZE_INCLUDES: balance_synthesize_includes,
}


def get_balancer(strategy: BalancingStrategy) -> Balancer:
    """Return the balancer for ``strategy``, or raise ``ValueError`` if unknown."""
    try:
        return BALANCERS[BalancingStrategy(strategy)]
    except (KeyError, ValueError) as e:
        msg = f"Unknown balancing_strategy: {strategy!r}"
        raise ValueError(msg) from e
