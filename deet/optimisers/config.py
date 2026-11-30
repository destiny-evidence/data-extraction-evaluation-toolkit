"""Configuration models for automated prompt optimisation."""

from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, Field, model_validator

from deet.data_models.enums import OptimiserName
from deet.settings import LLMProvider


class GEPAConfig(BaseModel):
    """Settings for the DSPy GEPA optimiser. Exactly one budget must be set."""

    auto: Literal["light", "medium", "heavy"] | None = None
    max_full_evals: int | None = Field(default=None, ge=1)
    max_metric_calls: int | None = Field(default=None, ge=1)
    reflection_minibatch_size: int = Field(default=3, ge=1)
    candidate_selection_strategy: Literal["pareto", "current_best"] = "pareto"
    use_merge: bool = True
    # The reflection LM is chosen per experiment: required, no defaults.
    reflection_provider: LLMProvider
    reflection_model: str
    reflection_temperature: float = Field(default=1.0, ge=0.0)
    reflection_max_tokens: int | None = 32000

    @model_validator(mode="after")
    def exactly_one_budget(self) -> Self:
        """GEPA requires exactly one of auto, max_full_evals, max_metric_calls."""
        budgets = [self.auto, self.max_full_evals, self.max_metric_calls]
        if sum(b is not None for b in budgets) != 1:
            msg = "Set exactly one of auto, max_full_evals or max_metric_calls."
            raise ValueError(msg)
        return self


class OptimisationConfig(BaseModel):
    """Configuration for one prompt optimisation run."""

    optimiser: OptimiserName = OptimiserName.GEPA
    val_fraction: float = Field(default=0.3, gt=0.0, lt=1.0)
    seed: int = 42
    stratify: bool = True
    balance: bool = Field(
        default=False,
        description=(
            "Oversample the minority label in the optimiser trainset and valset"
            " (by repeating IDs). Needs stratify: true."
        ),
    )
    metric: str = Field(
        default="exact_match",
        description=(
            "A METRIC_REGISTRY name or an import path 'package.module:function'."
        ),
    )
    attribute_id: int | None = Field(
        default=None,
        description=(
            "Optimise only this attribute of the gold standard data, so no prompt"
            " csv is read. Needs seed_prompt_path. If unset, the attributes are the"
            " rows of the prompt csv."
        ),
    )
    seed_prompt_path: Path | None = Field(
        default=None,
        description=(
            "YAML file with the seed instructions for the optimiser (SeedPrompt)."
            " If unset, the seed is built from the system prompt and the"
            " attribute prompts."
        ),
    )
    gepa: GEPAConfig

    @model_validator(mode="after")
    def balance_needs_stratify(self) -> Self:
        """Balancing pads strata, so it needs stratification to be on."""
        if self.balance and not self.stratify:
            msg = "balance: true needs stratify: true."
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def attribute_id_needs_seed(self) -> Self:
        """Without a prompt csv, the seed file is the only source of the prompt."""
        if self.attribute_id is not None and self.seed_prompt_path is None:
            msg = "attribute_id needs seed_prompt_path."
            raise ValueError(msg)
        return self

    @classmethod
    def from_yaml(cls, path: Path) -> "OptimisationConfig":
        """Load an optimisation config from a yaml file."""
        if not path.exists():
            not_found = f"Optimisation config file not found at: {path}"
            raise FileNotFoundError(not_found)
        return cls.model_validate(yaml.safe_load(path.read_text()))


class _LiteralDumper(yaml.SafeDumper):
    """YAML dumper that writes multi-line strings as literal (``|``) blocks."""


def _represent_str(dumper: yaml.SafeDumper, data: str) -> yaml.ScalarNode:
    """Represent multi-line strings with the literal block style."""
    style = "|" if "\n" in data else None
    return dumper.represent_scalar("tag:yaml.org,2002:str", data, style=style)


_LiteralDumper.add_representer(str, _represent_str)


class SeedPrompt(BaseModel):
    """
    The instructions an optimisation run starts from.

    Stored as YAML so long, multi-line prompts stay readable and diffable
    (a ``|`` block scalar needs no quoting or escaping).
    """

    instructions: str
    source: str | None = Field(
        default=None,
        description="Free text: where the seed came from (e.g. a human prompt id).",
    )

    @classmethod
    def from_yaml(cls, path: Path) -> "SeedPrompt":
        """Load a seed prompt from a yaml file."""
        if not path.exists():
            not_found = f"Seed prompt file not found at: {path}"
            raise FileNotFoundError(not_found)
        return cls.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))

    def to_yaml(self, path: Path) -> None:
        """Write the seed prompt to yaml, using a block scalar for multi-line text."""
        data = self.model_dump(mode="json")
        # PyYAML falls back to quoted style when a line has trailing whitespace.
        data["instructions"] = "\n".join(
            line.rstrip() for line in self.instructions.split("\n")
        )
        path.write_text(
            yaml.dump(
                data,
                Dumper=_LiteralDumper,
                sort_keys=False,
                allow_unicode=True,
            ),
            encoding="utf-8",
        )
