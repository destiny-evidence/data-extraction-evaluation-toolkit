"""Configuration models for prompt optimisation and seed prompts."""

import pytest
import yaml
from pydantic import ValidationError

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


def test_balance_without_stratify_is_rejected():
    """Balancing needs stratification, so balance with stratify off fails validation."""
    gepa = GEPAConfig(auto="light", **REFLECTION)
    with pytest.raises(ValidationError):
        OptimisationConfig(gepa=gepa, balance=True, stratify=False)


def test_balance_defaults_to_off():
    """Balancing is opt-in."""
    gepa = GEPAConfig(auto="light", **REFLECTION)
    assert OptimisationConfig(gepa=gepa).balance is False
