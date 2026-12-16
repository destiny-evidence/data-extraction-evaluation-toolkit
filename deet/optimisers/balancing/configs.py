"""Per-strategy settings for the balancing strategies, read from YAML files."""

import re
from pathlib import Path
from typing import Any, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from deet.data_models.enums import BalancingStrategy
from deet.optimisers.balancing.ratio import DEFAULT_INCLUDE_RATIO
from deet.settings import LLMProvider

# Mirrors dspy's check for OpenAI reasoning models (gpt-5*, o*), which dspy rejects
# unless temperature is 1.0 and max_tokens is None or at least 16000.
_REASONING_MODEL = re.compile(
    r"^(?:o[1345](?:-(?:mini|nano|pro))?(?:-\d{4}-\d{2}-\d{2})?"
    r"|gpt-5(?:\.\d+)*(?!-chat)(?:-.*)?)$"
)
_REASONING_MIN_MAX_TOKENS = 16000
_MIN_TERM_LENGTH = 2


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


class ClusteringConfig(BalancingConfig):
    """Settings for `drop_excludes_clustered`: embed and cluster the excludes."""

    embedding_backend: Literal["fastembed"] = "fastembed"
    embedding_model: str = Field(
        min_length=1,
        description="fastembed model name, as listed by fastembed.",
    )
    n_clusters: int = Field(
        ge=2,
        le=9,
        description="Fixed number of KMeans clusters (at most 9).",
    )
    min_cluster_size: int = Field(
        default=15,
        ge=2,
        description="Clusters smaller than this are merged into the nearest cluster.",
    )
    min_val_per_cluster: int = Field(
        default=2,
        ge=1,
        description="Each cluster gets this many excludes in val, or all it has.",
    )
    pca_components: int | None = Field(
        default=30,
        ge=2,
        description="PCA components before KMeans. None disables PCA.",
    )
    kmeans_n_init: int = Field(default=10, ge=1)
    embedding_batch_size: int = Field(default=64, ge=1)
    top_terms: int = Field(default=8, ge=1)
    # Guidance lexicon (opt-in). Without one, nothing below changes the output.
    lexicon_path: Path | None = Field(
        default=None,
        description=(
            "Yaml file mapping topic category -> list of terms, relative to this"
            " config file. Its content is loaded into `lexicon`."
        ),
    )
    lexicon: dict[str, list[str]] | None = Field(
        default=None,
        description=(
            "Topic category -> terms. With a lexicon, cluster_summary.csv lists the"
            " lexicon terms and categories of each cluster."
        ),
    )
    feature_mode: Literal["embedding", "anchors", "concat"] = Field(
        default="embedding",
        description=(
            "What is clustered: the abstract embeddings, the similarity of each"
            " abstract to the lexicon categories (anchors), or both."
        ),
    )
    anchor_weight: float = Field(
        default=1.0,
        gt=0,
        description="Weight of the anchor scores against the embeddings (concat).",
    )

    @classmethod
    def from_yaml(cls, path: Path) -> Self:
        """Load the settings, and the lexicon file that ``lexicon_path`` names."""
        if not path.exists():
            not_found = f"Balancing config file not found at: {path}"
            raise FileNotFoundError(not_found)
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        lexicon_path = data.get("lexicon_path") if isinstance(data, dict) else None
        if lexicon_path is not None:
            if "lexicon" in data:
                msg = "Give either lexicon_path or lexicon, not both."
                raise ValueError(msg)
            full_path = path.parent / str(lexicon_path)
            if not full_path.exists():
                not_found = f"Lexicon file not found at: {full_path}"
                raise FileNotFoundError(not_found)
            data["lexicon"] = yaml.safe_load(full_path.read_text(encoding="utf-8"))
        return cls.model_validate(data)

    @field_validator("lexicon")
    @classmethod
    def check_lexicon(
        cls, lexicon: dict[str, list[str]] | None
    ) -> dict[str, list[str]] | None:
        """Every category needs at least one term, and every term two characters."""
        if lexicon is None:
            return None
        if not lexicon:
            msg = "lexicon must have at least one category."
            raise ValueError(msg)
        for category, terms in lexicon.items():
            cleaned = [" ".join(term.split()) for term in terms]
            if not cleaned or any(len(term) < _MIN_TERM_LENGTH for term in cleaned):
                msg = (
                    f"lexicon category {category!r} needs at least one term, and every"
                    f" term at least {_MIN_TERM_LENGTH} characters."
                )
                raise ValueError(msg)
        return lexicon

    @model_validator(mode="after")
    def check_feature_mode_has_lexicon(self) -> Self:
        """Require a lexicon for the anchor features."""
        if self.feature_mode != "embedding" and self.lexicon is None:
            msg = f"feature_mode {self.feature_mode!r} needs a lexicon_path."
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def check_cluster_and_val_sizes(self) -> Self:
        """Reject a min_cluster_size below min_val_per_cluster."""
        if self.min_cluster_size < self.min_val_per_cluster:
            msg = (
                "min_cluster_size must not be smaller than min_val_per_cluster,"
                f" got {self.min_cluster_size} and {self.min_val_per_cluster}."
            )
            raise ValueError(msg)
        return self


# Settings added later. Left out of the identity of a stored set while at these values.
_LEXICON_DEFAULTS: dict[str, Any] = {
    "lexicon": None,
    "feature_mode": "embedding",
    "anchor_weight": 1.0,
}

# Strategies that read a config file, mapped to the model that validates it.
CONFIG_MODELS: dict[BalancingStrategy, type[BalancingConfig]] = {
    BalancingStrategy.SYNTHESIZE_INCLUDES: MutationConfig,
    BalancingStrategy.DROP_EXCLUDES_CLUSTERED: ClusteringConfig,
}

# Bump a version when the built-in prompt or the generation logic changes, so that
# stored sets made by the old code are not reused.
CODE_VERSIONS: dict[BalancingStrategy, int] = {
    BalancingStrategy.SYNTHESIZE_INCLUDES: 1,
    BalancingStrategy.DROP_EXCLUDES_CLUSTERED: 1,
}


def load_balancing_config(
    strategy: BalancingStrategy, path: Path | None
) -> BalancingConfig | None:
    """
    Return the validated config for ``strategy``, or None if it has none.

    Raises:
        FileNotFoundError, yaml.YAMLError, pydantic.ValidationError: If the file
            cannot be read or is not valid.

    """
    strategy = BalancingStrategy(strategy)
    if strategy not in CONFIG_MODELS:
        return None
    if path is None:
        msg = f"balancing_strategy {strategy.value} needs balancing_config_path."
        raise ValueError(msg)
    return CONFIG_MODELS[strategy].from_yaml(path)


def balancing_strategy_params(
    strategy: BalancingStrategy,
    config: BaseModel | None,
    include_ratio: float = DEFAULT_INCLUDE_RATIO,
) -> dict[str, Any]:
    """
    Return the settings that identify a stored set, for ``params["strategy_params"]``.

    Strategies without a config give ``{}``, so their stored folders keep the same
    hash as before configs existed. The same goes for the lexicon settings of a
    clustering config that does not use them. ``lexicon_path`` is left out because
    the lexicon content identifies the set.

    ``include_ratio`` is added as ``"include_ratio"`` only when it is not the default
    0.5, so sets made at 0.5 keep their hash too. Before 2026-12-09 the ratio was
    always 0.5.
    """
    params: dict[str, Any] = {}
    if config is not None:
        dump = config.model_dump(mode="json")
        if isinstance(config, ClusteringConfig):
            dump.pop("lexicon_path", None)
            for name, default in _LEXICON_DEFAULTS.items():
                if dump.get(name) == default:
                    dump.pop(name, None)
        params = {
            "config": dump,
            "code_version": CODE_VERSIONS[BalancingStrategy(strategy)],
        }
    if include_ratio != DEFAULT_INCLUDE_RATIO:
        params["include_ratio"] = include_ratio
    return params
