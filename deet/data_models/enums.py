"""
A store for plain enums, so they can quickly be imported in the CLI.
We can use these to set argument types and defaults, without needing
large imports, that would slow the CLI down during autocomplete, or when
asking for --help.
"""

from enum import StrEnum, auto


class CustomPromptPopulationMethod(StrEnum):
    """Methods of populating prompts."""

    FILE = auto()
    CLI = auto()


class EvaluationStrategyName(StrEnum):
    """
    A list of allowable names for evaluation strategies.

    Note: make sure that each of these is in the strategy registry in
    deet.data_models.evaluation_strategies.__init__.py.
    """

    NONE = auto()
    DEV_VAL_TEST = auto()


class BalancingStrategy(StrEnum):
    """How the optimiser train and val sets are balanced after the stratified split."""

    NONE = "none"
    RESAMPLING_INCLUDES = "resampling_includes"
    DROP_EXCLUDES_RANDOM = "drop_excludes_random"
    DROP_EXCLUDES_CLUSTERED = "drop_excludes_clustered"
    SYNTHESIZE_INCLUDES = "synthesize_includes"

    @property
    def folder_name(self) -> str:
        """Name used for the strategy folder: `none` is stored as `unbalanced`."""
        return "unbalanced" if self is BalancingStrategy.NONE else self.value


# Strategies whose settings live in a balancing config file (balancing_config_path).
BALANCING_STRATEGIES_WITH_CONFIG = frozenset(
    {
        BalancingStrategy.DROP_EXCLUDES_CLUSTERED,
        BalancingStrategy.SYNTHESIZE_INCLUDES,
    }
)


class OptimiserName(StrEnum):
    """
    Supported automated prompt optimisers.

    Note: make sure that each of these is in the optimiser registry in
    deet.optimisers.__init__.py.
    """

    GEPA = auto()
