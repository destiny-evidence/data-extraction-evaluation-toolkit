"""Opt-in guarantees: default deet behaviour is unchanged without optimisation."""

import hashlib
import subprocess
import sys
from pathlib import Path

import yaml

from deet.data_models.project import ExperimentArtefacts
from deet.extractors.base_extractor import DataExtractionConfig

# Keys of DataExtractionConfig().model_dump(mode="json") from Phase 1
# (see claude_planning_sessions/phase1_baseline.md).
EXPECTED_CONFIG_KEYS = [
    "method",
    "provider",
    "max_workers",
    "model",
    "semantic_similarity_threshold",
    "temperature",
    "max_tokens",
    "max_context_tokens",
    "default_context_type",
    "truncate_on_overflow",
    "prompt_config",
    "dynamic_json_schema",
    "include_reasoning",
    "include_additional_text",
    "edit_distance_match_threshold",
]

# sha256 of the default config template dump, from phase1_baseline.md.
EXPECTED_CONFIG_SHA256 = (
    "4b8533d7db7532855557042a36c8ecbba8664886f47567297f68c7524c2f3342"
)

NEW_ARTEFACT_NAMES = [
    "optimised_program",
    "optimised_prompt",
    "optimisation_config_snapshot",
    "optimisation_splits_snapshot",
    "optimisation_report",
    "optimisation_log_dir",
    "seed_prompt_snapshot",
    "optimisation_prompts",
    "token_usage",
]


def test_default_config_keys_are_unchanged():
    """The default config dump has exactly the Phase 1 keys, with no program_path."""
    dumped = DataExtractionConfig().model_dump(mode="json")
    assert list(dumped) == EXPECTED_CONFIG_KEYS


def test_default_config_template_hash_is_unchanged():
    """The default template bytes are the same as before optimisation existed."""
    dump = DataExtractionConfig().model_dump(mode="json")
    text = yaml.safe_dump(dump, sort_keys=False)
    assert hashlib.sha256(text.encode()).hexdigest() == EXPECTED_CONFIG_SHA256


def test_program_path_round_trips_through_yaml(tmp_path: Path):
    """program_path survives a yaml round trip and is stored with forward slashes."""
    config = DataExtractionConfig(program_path=Path("x/y.json"))
    dumped = config.model_dump(mode="json")
    assert dumped["program_path"] == "x/y.json"

    loaded = DataExtractionConfig.model_validate(
        yaml.safe_load(yaml.safe_dump(dumped, sort_keys=False))
    )
    assert loaded.program_path == Path("x/y.json")


def test_program_path_is_omitted_when_unset():
    """A config without program_path dumps no such key, so snapshots stay identical."""
    assert "program_path" not in DataExtractionConfig().model_dump(mode="json")


def test_experiment_create_makes_no_optimisation_artefacts(tmp_path: Path):
    """Creating an experiment folder does not create any optimisation artefacts."""
    artefacts = ExperimentArtefacts.create(tmp_path, run_name="x")

    for name in NEW_ARTEFACT_NAMES:
        path = getattr(artefacts, name)
        assert not path.exists(), f"{name} should not exist after create()"

    created = {p.name for p in artefacts.base_dir.iterdir()}
    assert created <= {"deet.log"}


def test_importing_public_modules_does_not_load_dspy():
    """Importing the default CLI and registry paths never loads dspy."""
    code = (
        "import sys\n"
        "import deet.extractors.extractor_registry\n"
        "import deet.optimisers\n"
        "import deet.optimisers.gepa\n"
        "import deet.scripts.cli\n"
        "print('dspy' in sys.modules)\n"
    )
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip().splitlines()[-1] == "False"
