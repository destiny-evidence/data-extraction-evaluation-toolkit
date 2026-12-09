"""Configuration models for automated prompt optimisation."""

from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

from deet.data_models.enums import (
    BALANCING_STRATEGIES_WITH_CONFIG,
    BalancingStrategy,
    OptimiserName,
)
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
    # Optional early stopping on the best valset score. None (null/None) = off.
    no_improvement_iterations: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Stop after this many GEPA iterations without a new best valset score."
        ),
    )
    score_threshold: float | None = Field(
        default=None,
        description="Stop once the best valset score reaches this value.",
    )

    @field_validator("no_improvement_iterations", "score_threshold", mode="before")
    @classmethod
    def none_string_is_none(cls, value: object) -> object:
        """Treat the yaml string 'None' / 'null' as unset."""
        if isinstance(value, str) and value.strip().lower() in {"none", "null", ""}:
            return None
        return value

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
    balancing_strategy: BalancingStrategy = Field(
        default=BalancingStrategy.NONE,
        description=(
            "How to balance the optimiser train and val sets after the split, which"
            " is always stratified on the gold label. One of: none (no balancing);"
            " resample_includes (repeat IDs until includes are include_ratio of each"
            " side); drop_excludes_random (drop random excludes until includes are"
            " include_ratio of each side); synthesize_includes (an LLM rewrites include"
            " abstracts; needs balancing_config_path); drop_excludes_clustered (embed"
            " and cluster the excludes, then drop them evenly per cluster; needs"
            " balancing_config_path)."
        ),
    )
    balancing_config_path: Path | None = Field(
        default=None,
        description=(
            "YAML file with the settings of the balancing strategy (relative to the"
            " project root, like seed_prompt_path). Required for synthesize_includes"
            " and drop_excludes_clustered, not allowed for the other strategies."
        ),
    )
    include_ratio: float = Field(
        default=0.5,
        gt=0.0,
        lt=1.0,
        description=(
            "Share of includes (INCLUDES/ALL) the balancing strategy aims for, per"
            " side. 0.5 = as many includes as excludes. Before 2026-12-09 this was"
            " fixed at 0.5. At most 2 decimals. Only for strategies other than none."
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
    screening: bool = Field(
        default=False,
        description=(
            "Use a screening signature: one boolean output called `include`"
            " (true = include, false = exclude) instead of `attribute_<id>`."
            " Needs exactly one attribute (set attribute_id)."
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

    @model_validator(mode="before")
    @classmethod
    def reject_removed_keys(cls, data: object) -> object:
        """
        Fail on the removed keys, which pydantic would otherwise ignore silently.

        An old config with `balance: true` or `stratify: false` would then run with
        different behaviour and no warning.
        """
        if isinstance(data, dict) and ("balance" in data or "stratify" in data):
            msg = (
                "`balance` was replaced by `balancing_strategy`; `stratify` was"
                " removed because splits are always stratified."
            )
            raise ValueError(msg)
        return data

    @model_validator(mode="after")
    def attribute_id_needs_seed(self) -> Self:
        """Without a prompt csv, the seed file is the only source of the prompt."""
        if self.attribute_id is not None and self.seed_prompt_path is None:
            msg = "attribute_id needs seed_prompt_path."
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def balancing_config_matches_strategy(self) -> Self:
        """Only the strategies with a config read one, and they must have one."""
        needs_config = self.balancing_strategy in BALANCING_STRATEGIES_WITH_CONFIG
        if needs_config and self.balancing_config_path is None:
            msg = (
                f"balancing_strategy {self.balancing_strategy.value} needs"
                " balancing_config_path."
            )
            raise ValueError(msg)
        if not needs_config and self.balancing_config_path is not None:
            msg = (
                "balancing_config_path is only for synthesize_includes, but"
                f" balancing_strategy is {self.balancing_strategy.value}."
            )
            raise ValueError(msg)
        return self

    @field_validator("include_ratio")
    @classmethod
    def include_ratio_has_two_decimals(cls, value: float) -> float:
        """Reject ratios with more than two decimals: folder names hold two."""
        if abs(round(value, 2) - value) >= 1e-9:  # noqa: PLR2004
            msg = f"include_ratio {value} has more than 2 decimals."
            raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def include_ratio_needs_a_strategy_that_uses_it(self) -> Self:
        """Strategy none keeps the split as it is, so it has no ratio to change."""
        if self.balancing_strategy == BalancingStrategy.NONE and (
            self.include_ratio != 0.5  # noqa: PLR2004
        ):
            msg = "include_ratio is not used by balancing_strategy none."
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def screening_needs_attribute_id(self) -> Self:
        """The screening signature has one output, so one attribute must be chosen."""
        if self.screening and self.attribute_id is None:
            msg = "screening: true needs attribute_id."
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
