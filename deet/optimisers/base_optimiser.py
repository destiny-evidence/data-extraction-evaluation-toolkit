"""Base class for automated prompt optimisers."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from deet.data_models.enums import OptimiserName
from deet.optimisers.config import OptimisationConfig

if TYPE_CHECKING:
    from deet.extractors.base_extractor import DataExtractionConfig


@dataclass(frozen=True)
class OptimisationResult:
    """A compiled program and a json-serialisable run report."""

    program: Any
    report: dict[str, Any]
    prompt_history: list[dict[str, Any]] = field(default_factory=list)
    # one row per candidate, seed first (see gepa.build_prompt_history)


class BaseOptimiser(ABC):
    """Compile a DSPy program on a trainset/valset split."""

    name: OptimiserName

    def __init__(
        self,
        config: OptimisationConfig,
        extraction_config: "DataExtractionConfig",
    ) -> None:
        """Store optimisation and task-LM configuration."""
        self.config = config
        self.extraction_config = extraction_config

    @abstractmethod
    def optimise(
        self,
        student: Any,  # noqa: ANN401
        trainset: list[Any],
        valset: list[Any],
        *,
        task_lm: Any,  # noqa: ANN401
        log_dir: Path,
    ) -> OptimisationResult:
        """Return the optimised program and a report."""
