"""Per-strategy settings for the balancing strategies, read from YAML files."""

import re
from pathlib import Path
from typing import Any, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from deet.data_models.enums import BalancingStrategy
from deet.settings import LLMProvider

# Mirrors dspy's check for OpenAI reasoning models (gpt-5*, o*), which dspy rejects
# unless temperature is 1.0 and max_tokens is None or at least 16000.
_REASONING_MODEL = re.compile(
    r"^(?:o[1345](?:-(?:mini|nano|pro))?(?:-\d{4}-\d{2}-\d{2})?"
    r"|gpt-5(?:\.\d+)*(?!-chat)(?:-.*)?)$"
)
_REASONING_MIN_MAX_TOKENS = 16000


def _is_reasoning_model(model: str) -> bool:
    """Return True for the model names that dspy treats as reasoning models."""
    family = model.rsplit("/", maxsplit=1)[-1].lower()
    return _REASONING_MODEL.match(family) is not None


def _non_blank(value: str) -> str:
    """Reject text that is empty or only whitespace."""
    if not value.strip():
        msg = "must not be empty"
        raise ValueError(msg)
    return value


class BalancingConfig(BaseModel):
    """Base for the settings of one balancing strategy. Unknown keys are errors."""

    model_config = ConfigDict(extra="forbid")

    @classmethod
    def from_yaml(cls, path: Path) -> Self:
        """Load and validate the settings from a yaml file."""
        if not path.exists():
            not_found = f"Balancing config file not found at: {path}"
            raise FileNotFoundError(not_found)
        return cls.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


class MutationConfig(BalancingConfig):
    """Settings for `synthesize_includes`: the LLM that rewrites include abstracts."""

    provider: LLMProvider
    model: str = Field(min_length=1)
    temperature: float = Field(default=1.0, ge=0.0)
    max_tokens: int | None = Field(default=16000, ge=1)
    max_context_tokens: int | None = Field(default=None, ge=1)
    inclusion_criteria: str = Field(
        description="Compressed description of what makes a record an include.",
    )
    instructions: str = Field(description="System text for the rewrite.")
    mutation_modes: dict[str, str] = Field(
        min_length=1,
        description="Mode name -> one-sentence instruction. Modes cycle over variants.",
    )
    num_threads: int = Field(default=8, ge=1)
    max_retries: int = Field(default=3, ge=0)
    max_synthetic_per_side: int | None = Field(
        default=None,
        ge=1,
        description="Spend cap: most synthetic includes per side. None = no cap.",
    )
    min_words: int = Field(default=40, ge=0)
    min_length_ratio: float = Field(default=0.6, gt=0.0)
    max_length_ratio: float = Field(default=1.5, gt=0.0)
    max_similarity: float = Field(default=0.9, gt=0.0, le=1.0)

    @field_validator("inclusion_criteria", "instructions")
    @classmethod
    def text_is_not_blank(cls, value: str) -> str:
        """Reject a blank criteria or instructions text, which the LLM needs."""
        return _non_blank(value)

    @field_validator("mutation_modes")
    @classmethod
    def modes_are_named_and_described(cls, value: dict[str, str]) -> dict[str, str]:
        """Every mode needs a name and an instruction."""
        for name, instruction in value.items():
            if not name.strip():
                msg = "mutation mode names must not be empty"
                raise ValueError(msg)
            _non_blank(instruction)
        return value

    @model_validator(mode="after")
    def check_ratios_and_reasoning_settings(self) -> Self:
        """Check the gate ranges and the settings that reasoning models require."""
        if self.min_length_ratio > self.max_length_ratio:
            msg = "min_length_ratio must not be larger than max_length_ratio."
            raise ValueError(msg)
        if _is_reasoning_model(self.model):
            if self.temperature != 1.0:
                msg = (
                    f"Reasoning model {self.model} needs temperature 1.0, got"
                    f" {self.temperature}."
                )
                raise ValueError(msg)
            if (
                self.max_tokens is not None
                and self.max_tokens < _REASONING_MIN_MAX_TOKENS
            ):
                msg = (
                    f"Reasoning model {self.model} needs max_tokens None or at least"
                    f" {_REASONING_MIN_MAX_TOKENS}, got {self.max_tokens}."
                )
                raise ValueError(msg)
        return self


# Strategies that read a config file, mapped to the model that validates it.
CONFIG_MODELS: dict[BalancingStrategy, type[BalancingConfig]] = {
    BalancingStrategy.SYNTHESIZE_INCLUDES: MutationConfig,
}

# Bump a version when the built-in prompt or the generation logic changes, so that
# stored sets made by the old code are not reused.
CODE_VERSIONS: dict[BalancingStrategy, int] = {
    BalancingStrategy.SYNTHESIZE_INCLUDES: 1,
}


def load_balancing_config(
    strategy: BalancingStrategy, path: Path | None
) -> BalancingConfig | None:
    """
    Return the validated config for ``strategy``, or None if it has none.

    Raises:
        NotImplementedError: For a strategy whose config is registered but whose
            balancer is not implemented yet.
        FileNotFoundError, yaml.YAMLError, pydantic.ValidationError: If the file
            cannot be read or is not valid.

    """
    strategy = BalancingStrategy(strategy)
    if strategy not in CONFIG_MODELS and strategy != (
        BalancingStrategy.DROP_EXCLUDES_CLUSTERED
    ):
        return None
    if strategy == BalancingStrategy.DROP_EXCLUDES_CLUSTERED:
        msg = f"balancing_strategy {strategy.value} is not implemented yet"
        raise NotImplementedError(msg)
    if path is None:
        msg = f"balancing_strategy {strategy.value} needs balancing_config_path."
        raise ValueError(msg)
    return CONFIG_MODELS[strategy].from_yaml(path)


def balancing_strategy_params(
    strategy: BalancingStrategy, config: BaseModel | None
) -> dict[str, Any]:
    """
    Return the settings that identify a stored set, for ``params["strategy_params"]``.

    Strategies without a config give ``{}``, so their stored folders keep the same
    hash as before configs existed.
    """
    if config is None:
        return {}
    return {
        "config": config.model_dump(mode="json"),
        "code_version": CODE_VERSIONS[BalancingStrategy(strategy)],
    }
