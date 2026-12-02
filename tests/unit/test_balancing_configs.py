"""Settings of the balancing strategies: the MutationConfig model and its rules."""

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from deet.data_models.enums import BalancingStrategy
from deet.optimisers.balancing.configs import (
    CODE_VERSIONS,
    CONFIG_MODELS,
    MutationConfig,
    balancing_strategy_params,
    load_balancing_config,
)
from deet.optimisers.config import GEPAConfig, OptimisationConfig
from deet.settings import LLMProvider

# The ic1 draft is read from the sibling repo when it is checked out; otherwise an
# inline copy of the same settings is used.
IC1_DRAFT = (
    Path(__file__).resolve().parents[3]
    / "impact-case-1"
    / "ic1"
    / "deet"
    / "projects"
    / "inout_automated"
    / "configs"
    / "mutation_config.yaml"
)
INLINE_DRAFT = """\
provider: azure
model: gpt-5.6-terra
temperature: 1.0
max_tokens: 16000
num_threads: 8
max_retries: 3
max_synthetic_per_side: 500
min_words: 40
min_length_ratio: 0.6
max_length_ratio: 1.5
max_similarity: 0.9
instructions: |
  You write synthetic scientific abstracts.
inclusion_criteria: |
  A record is an INCLUDE when it has BOTH a climate component and a pathway.
mutation_modes:
  paraphrase: Rewrite in different words.
  change_setting: Move the study to another region.
"""


def _draft_text() -> str:
    if IC1_DRAFT.exists():
        return IC1_DRAFT.read_text(encoding="utf-8")
    return INLINE_DRAFT


def _mutation(**overrides) -> dict:
    data = yaml.safe_load(INLINE_DRAFT)
    data.update(overrides)
    return data


def _gepa() -> GEPAConfig:
    return GEPAConfig(
        auto="light",
        reflection_provider=LLMProvider.OLLAMA,
        reflection_model="llama3",
    )


def test_mutation_config_accepts_the_ic1_draft(tmp_path):
    """The draft file in the ic1 project loads and validates."""
    path = tmp_path / "draft.yaml"
    path.write_text(_draft_text(), encoding="utf-8")
    config = MutationConfig.from_yaml(path)
    assert config.provider == LLMProvider.AZURE
    assert config.model == "gpt-5.6-terra"
    assert config.max_synthetic_per_side == 500
    assert list(config.mutation_modes)


def test_mutation_config_accepts_inline_draft():
    """The inline copy of the draft is valid on its own."""
    assert MutationConfig.model_validate(yaml.safe_load(INLINE_DRAFT)).num_threads == 8


def test_unknown_key_is_rejected():
    """A misspelt key is an error, not a silently ignored setting."""
    with pytest.raises(ValidationError, match="bogus"):
        MutationConfig.model_validate(_mutation(bogus=1))


@pytest.mark.parametrize("criteria", ["", "   \n  "])
def test_empty_inclusion_criteria_is_rejected(criteria):
    """The criteria are the prompt's main input, so they must not be blank."""
    with pytest.raises(ValidationError):
        MutationConfig.model_validate(_mutation(inclusion_criteria=criteria))


def test_missing_inclusion_criteria_is_rejected():
    """The criteria field is required."""
    data = _mutation()
    del data["inclusion_criteria"]
    with pytest.raises(ValidationError):
        MutationConfig.model_validate(data)


def test_empty_mutation_modes_are_rejected():
    """At least one mode is needed to make variants."""
    with pytest.raises(ValidationError):
        MutationConfig.model_validate(_mutation(mutation_modes={}))


@pytest.mark.parametrize(
    "overrides",
    [
        {"max_similarity": 0.0},
        {"max_similarity": 1.5},
        {"min_length_ratio": 2.0, "max_length_ratio": 1.5},
        {"min_words": -1},
        {"num_threads": 0},
        {"max_synthetic_per_side": 0},
    ],
)
def test_bad_gate_or_limit_values_are_rejected(overrides):
    """Gates and limits must be in range."""
    with pytest.raises(ValidationError):
        MutationConfig.model_validate(_mutation(**overrides))


def test_reasoning_model_needs_temperature_one():
    """dspy rejects a gpt-5 model at any other temperature, so fail at load."""
    with pytest.raises(ValidationError, match=r"temperature 1\.0"):
        MutationConfig.model_validate(_mutation(temperature=0.7))


def test_reasoning_model_needs_enough_max_tokens():
    """A gpt-5 model needs max_tokens None or at least 16000."""
    with pytest.raises(ValidationError, match="max_tokens"):
        MutationConfig.model_validate(_mutation(max_tokens=8000))
    assert MutationConfig.model_validate(_mutation(max_tokens=None)).max_tokens is None


def test_other_models_may_use_any_temperature():
    """The reasoning rules apply only to reasoning model names."""
    data = _mutation(provider=LLMProvider.OLLAMA, model="llama3", temperature=0.7)
    data["max_tokens"] = 100
    assert MutationConfig.model_validate(data).temperature == 0.7


def test_from_yaml_missing_file_raises(tmp_path):
    """A missing file is a FileNotFoundError, like the other config loaders."""
    with pytest.raises(FileNotFoundError):
        MutationConfig.from_yaml(tmp_path / "missing.yaml")


def test_config_registry_holds_only_synthesize_includes():
    """Only the synthesize strategy reads a config model for now."""
    assert set(CONFIG_MODELS) == {BalancingStrategy.SYNTHESIZE_INCLUDES}
    assert CONFIG_MODELS[BalancingStrategy.SYNTHESIZE_INCLUDES] is MutationConfig
    assert CODE_VERSIONS[BalancingStrategy.SYNTHESIZE_INCLUDES] == 1


def test_load_balancing_config_is_none_for_strategies_without_config():
    """The older strategies have no config and must not read the path."""
    for strategy in (
        BalancingStrategy.NONE,
        BalancingStrategy.RESAMPLING_INCLUDES,
        BalancingStrategy.DROP_EXCLUDES_RANDOM,
    ):
        assert load_balancing_config(strategy, None) is None


def test_load_balancing_config_raises_for_clustered_strategy(tmp_path):
    """The clustered strategy is registered but not implemented: it fails at load."""
    with pytest.raises(NotImplementedError, match="drop_excludes_clustered"):
        load_balancing_config(BalancingStrategy.DROP_EXCLUDES_CLUSTERED, tmp_path)


def test_load_balancing_config_reads_the_synthesize_file(tmp_path):
    """The synthesize strategy's file is parsed into a MutationConfig."""
    path = tmp_path / "draft.yaml"
    path.write_text(INLINE_DRAFT, encoding="utf-8")
    config = load_balancing_config(BalancingStrategy.SYNTHESIZE_INCLUDES, path)
    assert isinstance(config, MutationConfig)


def test_strategy_params_are_empty_without_a_config():
    """Strategies without a config keep an empty strategy_params, so hashes stay."""
    assert balancing_strategy_params(BalancingStrategy.NONE, None) == {}


def test_strategy_params_hold_the_config_and_code_version(tmp_path):
    """A config contributes its values and the code version to the identity."""
    config = MutationConfig.model_validate(yaml.safe_load(INLINE_DRAFT))
    params = balancing_strategy_params(BalancingStrategy.SYNTHESIZE_INCLUDES, config)
    assert params["code_version"] == 1
    assert params["config"]["model"] == "gpt-5.6-terra"
    assert params["config"]["provider"] == "azure"


def _config_settings(strategy_name: str, path: str | None) -> dict:
    data = {"balancing_strategy": strategy_name, "gepa": _gepa()}
    if path is not None:
        data["balancing_config_path"] = path
    return data


def test_synthesize_needs_a_config_path():
    """synthesize_includes cannot run without the file it reads its settings from."""
    with pytest.raises(ValidationError, match="synthesize_includes needs"):
        OptimisationConfig(**_config_settings("synthesize_includes", None))


@pytest.mark.parametrize(
    "strategy",
    ["none", "resampling_includes", "drop_excludes_random"],
)
def test_strategies_without_config_reject_a_config_path(strategy):
    """A config file for a strategy that does not read one is an error."""
    with pytest.raises(ValidationError, match=strategy):
        OptimisationConfig(**_config_settings(strategy, "balancing.yaml"))


def test_clustered_strategy_needs_a_config_path_too():
    """The config rule covers every strategy that reads a config file."""
    with pytest.raises(ValidationError, match="drop_excludes_clustered needs"):
        OptimisationConfig(**_config_settings("drop_excludes_clustered", None))


def test_config_path_is_kept_as_given():
    """The path is stored as written, relative to the project folder."""
    config = OptimisationConfig(
        **_config_settings("synthesize_includes", "configs/mutation_config.yaml")
    )
    assert config.balancing_config_path == Path("configs/mutation_config.yaml")
