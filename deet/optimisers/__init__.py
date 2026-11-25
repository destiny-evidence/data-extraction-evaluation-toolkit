"""
Automated prompt optimisation (opt-in; needs the ``dspy`` extra).

Maintains the optimiser registry mapping optimiser names to their classes.
"""

from collections.abc import Callable
from typing import TYPE_CHECKING

from deet.data_models.enums import OptimiserName

if TYPE_CHECKING:
    from deet.extractors.base_extractor import DataExtractionConfig
    from deet.optimisers.base_optimiser import BaseOptimiser
    from deet.optimisers.config import OptimisationConfig


def _gepa() -> type["BaseOptimiser"]:
    """Import the GEPA optimiser lazily, so this package stays cheap to import."""
    from deet.optimisers.gepa import GEPAOptimiser  # noqa: PLC0415

    return GEPAOptimiser


OPTIMISER_REGISTRY: dict[OptimiserName, Callable[[], type["BaseOptimiser"]]] = {
    OptimiserName.GEPA: _gepa,
}


def get_optimiser(
    config: "OptimisationConfig",
    extraction_config: "DataExtractionConfig",
) -> "BaseOptimiser":
    """
    Instantiate the optimiser registered for ``config.optimiser``.

    Args:
        config: The optimisation config.
        extraction_config: The task-LM extraction config.

    Returns:
        An optimiser instance.

    """
    return OPTIMISER_REGISTRY[config.optimiser]()(config, extraction_config)
