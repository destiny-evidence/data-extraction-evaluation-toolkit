"""Settings of the balancing strategies: the MutationConfig model and its rules."""

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from deet.data_models.enums import BalancingStrategy
from deet.optimisers.balancing.canonical import canonical_json, short_hash
from deet.optimisers.balancing.configs import (
    CODE_VERSIONS,
    CONFIG_MODELS,
    ClusteringConfig,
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


IC1_CLUSTERING = IC1_DRAFT.with_name("clustering_config.yaml")
INLINE_CLUSTERING = """\
embedding_backend: fastembed
embedding_model: sentence-transformers/all-MiniLM-L6-v2
n_clusters: 6
min_cluster_size: 15
min_val_per_cluster: 2
pca_components: 30
kmeans_n_init: 10
embedding_batch_size: 64
top_terms: 8
"""


def _draft_text() -> str:
    if IC1_DRAFT.exists():
        return IC1_DRAFT.read_text(encoding="utf-8")
    return INLINE_DRAFT


def _clustering_text() -> str:
    if IC1_CLUSTERING.exists():
        return IC1_CLUSTERING.read_text(encoding="utf-8")
    return INLINE_CLUSTERING


def _clustering(**overrides) -> dict:
    data = yaml.safe_load(INLINE_CLUSTERING)
    data.update(overrides)
    return data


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


def test_config_registry_holds_the_two_strategies_that_read_a_file():
    """Synthesize and clustered read a config file; the older strategies do not."""
    assert set(CONFIG_MODELS) == {
        BalancingStrategy.SYNTHESIZE_INCLUDES,
        BalancingStrategy.DROP_EXCLUDES_CLUSTERED,
    }
    assert CONFIG_MODELS[BalancingStrategy.SYNTHESIZE_INCLUDES] is MutationConfig
    assert CONFIG_MODELS[BalancingStrategy.DROP_EXCLUDES_CLUSTERED] is ClusteringConfig
    assert CODE_VERSIONS[BalancingStrategy.SYNTHESIZE_INCLUDES] == 1
    assert CODE_VERSIONS[BalancingStrategy.DROP_EXCLUDES_CLUSTERED] == 1


def test_load_balancing_config_is_none_for_strategies_without_config():
    """The older strategies have no config and must not read the path."""
    for strategy in (
        BalancingStrategy.NONE,
        BalancingStrategy.RESAMPLE_INCLUDES,
        BalancingStrategy.DROP_EXCLUDES_RANDOM,
    ):
        assert load_balancing_config(strategy, None) is None


def test_load_balancing_config_reads_the_clustering_file(tmp_path):
    """The clustered strategy's file is parsed into a ClusteringConfig."""
    path = tmp_path / "clustering.yaml"
    path.write_text(INLINE_CLUSTERING, encoding="utf-8")
    config = load_balancing_config(BalancingStrategy.DROP_EXCLUDES_CLUSTERED, path)
    assert isinstance(config, ClusteringConfig)
    assert config.n_clusters == 6


def test_load_balancing_config_needs_a_path_for_clustered(tmp_path):
    """Without a path the clustered strategy fails with a clear message."""
    with pytest.raises(ValueError, match="drop_excludes_clustered needs"):
        load_balancing_config(BalancingStrategy.DROP_EXCLUDES_CLUSTERED, None)
    with pytest.raises(FileNotFoundError):
        ClusteringConfig.from_yaml(tmp_path / "missing.yaml")


def test_clustering_config_accepts_the_ic1_file(tmp_path):
    """The ic1 clustering file (or its inline copy) loads and validates."""
    path = tmp_path / "clustering.yaml"
    if IC1_CLUSTERING.exists():
        path = IC1_CLUSTERING  # load in place: it may name a lexicon file beside it
    else:
        path.write_text(INLINE_CLUSTERING, encoding="utf-8")
    config = ClusteringConfig.from_yaml(path)
    assert config.embedding_backend == "fastembed"
    assert config.embedding_model
    assert config.n_clusters == 6


def test_clustering_config_defaults():
    """Only the model and the cluster count are required."""
    config = ClusteringConfig(embedding_model="m", n_clusters=6)
    assert config.min_cluster_size == 15
    assert config.min_val_per_cluster == 2
    assert config.pca_components == 30
    assert config.kmeans_n_init == 10
    assert config.embedding_batch_size == 64
    assert config.top_terms == 8


@pytest.mark.parametrize("n_clusters", [1, 10])
def test_clustering_n_clusters_outside_two_to_nine_is_rejected(n_clusters):
    """Fewer than two clusters, or ten or more, is an error."""
    with pytest.raises(ValidationError):
        ClusteringConfig(embedding_model="m", n_clusters=n_clusters)


@pytest.mark.parametrize("n_clusters", [2, 9])
def test_clustering_n_clusters_bounds_are_accepted(n_clusters):
    """The bounds 2 and 9 are allowed."""
    config = ClusteringConfig(embedding_model="m", n_clusters=n_clusters)
    assert config.n_clusters == n_clusters


def test_clustering_min_cluster_size_must_cover_min_val():
    """A cluster merged up to the minimum size must be able to fill its val share."""
    with pytest.raises(ValidationError, match="min_cluster_size"):
        ClusteringConfig(
            embedding_model="m",
            n_clusters=6,
            min_cluster_size=2,
            min_val_per_cluster=3,
        )


def test_clustering_config_rejects_unknown_key():
    """A misspelt key is an error, as for the other configs."""
    with pytest.raises(ValidationError, match="bogus"):
        ClusteringConfig.model_validate(_clustering(bogus=1))


def test_clustering_config_rejects_other_backends():
    """Only fastembed is supported for now."""
    with pytest.raises(ValidationError):
        ClusteringConfig.model_validate(_clustering(embedding_backend="openai"))


def test_clustering_strategy_params_hold_the_config_and_code_version():
    """The clustering settings are part of the stored set's identity."""
    config = ClusteringConfig.model_validate(_clustering())
    params = balancing_strategy_params(
        BalancingStrategy.DROP_EXCLUDES_CLUSTERED, config
    )
    assert params["code_version"] == 1
    assert params["config"]["n_clusters"] == 6
    assert params["config"]["embedding_model"] == config.embedding_model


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
    ["none", "resample_includes", "drop_excludes_random"],
)
def test_strategies_without_config_reject_a_config_path(strategy):
    """A config file for a strategy that does not read one is an error."""
    with pytest.raises(ValidationError, match=strategy):
        OptimisationConfig(**_config_settings(strategy, "balancing.yaml"))


def test_clustered_strategy_needs_a_config_path_too():
    """The config rule covers every strategy that reads a config file."""
    with pytest.raises(ValidationError, match="drop_excludes_clustered needs"):
        OptimisationConfig(**_config_settings("drop_excludes_clustered", None))


def test_clustered_strategy_accepts_a_config_path():
    """With a path the clustered strategy validates."""
    config = OptimisationConfig(
        **_config_settings("drop_excludes_clustered", "configs/clustering_config.yaml")
    )
    assert config.balancing_strategy == BalancingStrategy.DROP_EXCLUDES_CLUSTERED


def test_config_path_is_kept_as_given():
    """The path is stored as written, relative to the project folder."""
    config = OptimisationConfig(
        **_config_settings("synthesize_includes", "configs/mutation_config.yaml")
    )
    assert config.balancing_config_path == Path("configs/mutation_config.yaml")


def test_strategy_params_gain_the_ratio_only_when_it_is_not_half():
    """A ratio other than 0.5 is part of the identity; 0.5 changes nothing."""
    assert balancing_strategy_params(BalancingStrategy.DROP_EXCLUDES_RANDOM, None) == {}
    assert (
        balancing_strategy_params(BalancingStrategy.DROP_EXCLUDES_RANDOM, None, 0.5)
        == {}
    )
    assert balancing_strategy_params(
        BalancingStrategy.DROP_EXCLUDES_RANDOM, None, 0.3
    ) == {"include_ratio": 0.3}


def test_strategy_params_keep_the_config_and_add_the_ratio():
    """With a config and a ratio other than 0.5, both are in the identity."""
    config = MutationConfig.model_validate(yaml.safe_load(INLINE_DRAFT))
    params = balancing_strategy_params(
        BalancingStrategy.SYNTHESIZE_INCLUDES, config, 0.7
    )
    assert params["code_version"] == 1
    assert params["config"]["model"] == "gpt-5.6-terra"
    assert params["include_ratio"] == 0.7


def test_hashes_of_half_ratio_sets_are_unchanged():
    """
    Params at 0.5 hash to what they hashed to before include_ratio existed.

    The expected hashes were computed on the code before 2026-12-09.
    """
    base = {
        "seed": 42,
        "val_fraction": 0.3,
        "attribute_id": 1,
        "screening": False,
    }
    none_params = {**base, "strategy": "none", "strategy_params": {}}
    random_params = {
        **base,
        "strategy": "drop_excludes_random",
        "strategy_params": balancing_strategy_params(
            BalancingStrategy.DROP_EXCLUDES_RANDOM, None, 0.5
        ),
    }
    synth_config = MutationConfig.model_validate(
        {
            "provider": "ollama",
            "model": "m",
            "inclusion_criteria": "x",
            "instructions": "y",
            "mutation_modes": {"a": "do a"},
        }
    )
    synth_params = {
        **base,
        "strategy": "synthesize_includes",
        "strategy_params": balancing_strategy_params(
            BalancingStrategy.SYNTHESIZE_INCLUDES, synth_config, 0.5
        ),
    }
    assert short_hash(canonical_json(none_params)) == "83ba162e"
    assert short_hash(canonical_json(random_params)) == "8032f10a"
    assert short_hash(canonical_json(synth_params)) == "861fc372"
