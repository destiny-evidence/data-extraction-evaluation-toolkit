"""Configuration models for prompt optimisation and seed prompts."""

import pytest
import yaml
from pydantic import ValidationError

from deet.data_models.enums import BALANCING_STRATEGIES_WITH_CONFIG, BalancingStrategy
from deet.optimisers.config import GEPAConfig, OptimisationConfig, SeedPrompt
from deet.settings import LLMProvider

REFLECTION = {"reflection_provider": LLMProvider.OLLAMA, "reflection_model": "llama3"}


@pytest.mark.parametrize(
    "budgets",
    [
        {},
        {"auto": "light", "max_full_evals": 2},
        {"auto": "light", "max_metric_calls": 50},
        {"max_full_evals": 2, "max_metric_calls": 50},
        {"auto": "light", "max_full_evals": 2, "max_metric_calls": 50},
    ],
)
def test_zero_or_several_budgets_are_rejected(budgets):
    """GEPA needs exactly one budget."""
    with pytest.raises(ValidationError):
        GEPAConfig(**budgets, **REFLECTION)


@pytest.mark.parametrize(
    "budget",
    [{"auto": "light"}, {"max_full_evals": 2}, {"max_metric_calls": 50}],
)
def test_exactly_one_budget_is_accepted(budget):
    """One budget of any kind is valid."""
    assert GEPAConfig(**budget, **REFLECTION) is not None


@pytest.mark.parametrize("missing", ["reflection_provider", "reflection_model"])
def test_reflection_lm_has_no_default(missing):
    """The reflection LM must be chosen per experiment."""
    values = {"auto": "light", **REFLECTION}
    del values[missing]
    with pytest.raises(ValidationError):
        GEPAConfig(**values)


def test_optimisation_config_from_missing_file_raises(tmp_path):
    """A missing optimisation config file is a FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        OptimisationConfig.from_yaml(tmp_path / "missing.yaml")


def test_optimisation_config_loads_from_yaml(tmp_path):
    """A valid yaml file loads into an OptimisationConfig with GEPA settings."""
    path = tmp_path / "opt.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "val_fraction": 0.25,
                "gepa": {
                    "auto": "light",
                    "reflection_provider": "ollama",
                    "reflection_model": "llama3",
                },
            }
        ),
        encoding="utf-8",
    )
    config = OptimisationConfig.from_yaml(path)
    assert config.val_fraction == 0.25
    assert config.gepa.auto == "light"


MULTILINE = "You screen records.  \n\nAnswer every attribute.\nKeep it short."


def test_seed_prompt_round_trips_multiline_text(tmp_path):
    """to_yaml then from_yaml keeps the text, minus trailing spaces on each line."""
    path = tmp_path / "seed.yaml"
    SeedPrompt(instructions=MULTILINE, source="test").to_yaml(path)

    loaded = SeedPrompt.from_yaml(path)
    expected = "\n".join(line.rstrip() for line in MULTILINE.split("\n"))
    assert loaded.instructions == expected
    assert loaded.source == "test"


def test_seed_prompt_is_written_as_a_block_scalar(tmp_path):
    """Multi-line instructions are written with the literal ``|`` style."""
    path = tmp_path / "seed.yaml"
    SeedPrompt(instructions=MULTILINE).to_yaml(path)
    assert "instructions: |" in path.read_text(encoding="utf-8")


def test_seed_prompt_from_missing_file_raises(tmp_path):
    """A missing seed prompt file is a FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        SeedPrompt.from_yaml(tmp_path / "missing.yaml")


def _config(**kwargs) -> OptimisationConfig:
    return OptimisationConfig(gepa=GEPAConfig(auto="light", **REFLECTION), **kwargs)


def test_balancing_strategy_defaults_to_none():
    """Balancing is opt-in: the default is `none`."""
    assert _config().balancing_strategy == BalancingStrategy.NONE


@pytest.mark.parametrize("strategy", list(BalancingStrategy))
def test_each_balancing_strategy_string_parses(strategy):
    """Every strategy is accepted by its value, with a config path if it needs one."""
    path = "balancing.yaml" if strategy in BALANCING_STRATEGIES_WITH_CONFIG else None
    config = _config(balancing_strategy=strategy.value, balancing_config_path=path)
    assert config.balancing_strategy == strategy


def test_unknown_balancing_strategy_is_rejected():
    """A misspelt strategy fails validation rather than running unbalanced."""
    with pytest.raises(ValidationError):
        _config(balancing_strategy="resampling")


@pytest.mark.parametrize(
    "removed",
    [{"balance": True}, {"balance": False}, {"stratify": True}, {"stratify": False}],
)
def test_removed_keys_are_rejected_from_yaml(removed):
    """Old keys are ignored silently by pydantic, so they must fail loudly."""
    data = {"gepa": {"auto": "light", **REFLECTION}, **removed}
    with pytest.raises(ValidationError, match="balancing_strategy"):
        OptimisationConfig.model_validate(data)


@pytest.mark.parametrize(
    ("strategy", "folder"),
    [
        (BalancingStrategy.NONE, "unbalanced"),
        (BalancingStrategy.RESAMPLE_INCLUDES, "resample_includes"),
        (BalancingStrategy.DROP_EXCLUDES_RANDOM, "drop_excludes_random"),
        (BalancingStrategy.DROP_EXCLUDES_CLUSTERED, "drop_excludes_clustered"),
        (BalancingStrategy.SYNTHESIZE_INCLUDES, "synthesize_includes"),
    ],
)
def test_folder_name_of_each_strategy(strategy, folder):
    """`none` is stored as `unbalanced`; the others use their value."""
    assert strategy.folder_name == folder


def test_include_ratio_defaults_to_one_half():
    """Before 2026-12-09 the balancing aimed for equal counts; still the default."""
    assert _config().include_ratio == 0.5


@pytest.mark.parametrize("ratio", [0.01, 0.3, 0.33, 0.7, 0.99])
def test_include_ratio_with_two_decimals_is_accepted(ratio):
    """Any ratio in (0, 1) with at most two decimals is valid."""
    config = _config(
        balancing_strategy=BalancingStrategy.RESAMPLE_INCLUDES, include_ratio=ratio
    )
    assert config.include_ratio == ratio


@pytest.mark.parametrize("ratio", [0.125, 0.3333, 0.001])
def test_include_ratio_with_more_than_two_decimals_is_rejected(ratio):
    """Folder names hold two decimals, so a finer ratio is an error."""
    with pytest.raises(ValidationError, match="more than 2 decimals"):
        _config(
            balancing_strategy=BalancingStrategy.RESAMPLE_INCLUDES,
            include_ratio=ratio,
        )


@pytest.mark.parametrize("ratio", [0.0, 1.0, -0.2, 1.5])
def test_include_ratio_must_be_strictly_between_zero_and_one(ratio):
    """0 and 1 would leave one label with no share at all."""
    with pytest.raises(ValidationError):
        _config(
            balancing_strategy=BalancingStrategy.RESAMPLE_INCLUDES, include_ratio=ratio
        )


def test_include_ratio_other_than_half_is_rejected_for_strategy_none():
    """Strategy none keeps the split as it is, so a ratio would do nothing."""
    with pytest.raises(ValidationError, match="not used by balancing_strategy none"):
        _config(balancing_strategy=BalancingStrategy.NONE, include_ratio=0.3)


def test_half_include_ratio_is_accepted_for_strategy_none():
    """The default ratio is allowed with strategy none."""
    config = _config(balancing_strategy=BalancingStrategy.NONE, include_ratio=0.5)
    assert config.include_ratio == 0.5
