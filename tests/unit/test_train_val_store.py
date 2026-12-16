"""Stored optimiser train and val sets: layout, reuse and verification."""

import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import typer
import yaml

from deet.data_models.base import AttributeType
from deet.data_models.enums import BALANCING_STRATEGIES_WITH_CONFIG, BalancingStrategy
from deet.exceptions import ClusteringFailedError
from deet.optimisers import cli_helpers
from deet.optimisers.balancing import embeddings
from deet.optimisers.balancing.base import BalancingContext, SyntheticExample
from deet.optimisers.balancing.configs import (
    ClusteringConfig,
    MutationConfig,
    balancing_strategy_params,
)
from deet.optimisers.config import GEPAConfig, OptimisationConfig
from deet.optimisers.program import attribute_field_name
from deet.optimisers.splits import OptimisationSplits
from deet.optimisers.train_val_store import (
    StoredSplitsMismatchError,
    legacy_strategy_dir,
    load_stored_splits,
    save_splits,
    store_key,
    strategy_dir,
)
from deet.settings import LLMProvider

DOC_IDS = list(range(1, 41))
ATTRIBUTE_ID = 9
PARAMS = {
    "strategy": "none",
    "seed": 42,
    "val_fraction": 0.25,
    "attribute_id": ATTRIBUTE_ID,
    "screening": False,
    "strategy_params": {},
}
EVAL_CONTENT = {"current_stage": "development", "development": [1, 2, 3]}


def _labels() -> dict[int, bool]:
    return {doc_id: doc_id % 4 == 0 for doc_id in DOC_IDS}


def _label_text(labels: dict[int, bool]) -> dict[int, str]:
    return {doc_id: "include" if v else "exclude" for doc_id, v in labels.items()}


def _write_eval(path, content=EVAL_CONTENT, *, indent=2):
    path.write_text(json.dumps(content, indent=indent), encoding="utf-8")
    return path


def _make_set(tmp_path, *, strategy=BalancingStrategy.NONE, params=None, labels=None):
    """Create and save one set; return (folder, splits, params, labels, eval_path)."""
    eval_path = _write_eval(tmp_path / "evaluation_splits.json")
    params = {**PARAMS, **(params or {})}
    labels = _labels() if labels is None else labels
    splits = OptimisationSplits.create(
        DOC_IDS,
        val_fraction=params["val_fraction"],
        seed=params["seed"],
        source_stage="development",
        strata=labels,
        stratified_on_attribute_id=ATTRIBUTE_ID,
        balancing_strategy=strategy,
    )
    snapshot_hash, params_hash = store_key(eval_path, params)
    folder = strategy_dir(
        tmp_path / "train-val_splits",
        len(DOC_IDS),
        strategy,
        snapshot_hash,
        params_hash,
    )
    save_splits(
        folder,
        splits,
        params=params,
        labels=_label_text(labels),
        evaluation_splits_path=eval_path,
        artefacts={},
    )
    return folder, splits, params, labels, eval_path


def test_folder_names_follow_the_layout(tmp_path):
    """Dev folder is n_samples_<N>_<hash>; strategy folder is <name>_<hash>."""
    folder, _, _, _, eval_path = _make_set(tmp_path)
    snapshot_hash, params_hash = store_key(eval_path, PARAMS)

    dev_folder = tmp_path / "train-val_splits" / f"n_samples_40_{snapshot_hash}"
    assert folder == dev_folder / f"unbalanced_{params_hash}"
    assert (folder / "splits.json").exists()
    assert (folder / "labels.json").exists()
    assert (folder / "manifest.json").exists()
    assert (dev_folder / "development_snapshot.json").exists()


def test_none_is_stored_as_unbalanced_and_other_strategies_by_value(tmp_path):
    """The folder name comes from the strategy, with `none` as `unbalanced`."""
    folder, *_ = _make_set(
        tmp_path,
        strategy=BalancingStrategy.RESAMPLE_INCLUDES,
        params={"strategy": "resample_includes"},
    )
    assert folder.name.startswith("resample_includes_")


def test_labels_are_stored_as_include_and_exclude_strings(tmp_path):
    """labels.json uses strings, not booleans."""
    folder, *_ = _make_set(tmp_path)
    stored = json.loads((folder / "labels.json").read_text(encoding="utf-8"))
    assert set(stored.values()) == {"include", "exclude"}
    assert stored["4"] == "include"
    assert stored["1"] == "exclude"


def test_stored_splits_are_loaded_back(tmp_path):
    """A complete set with matching settings is returned unchanged."""
    folder, splits, params, labels, eval_path = _make_set(tmp_path)
    loaded = load_stored_splits(
        folder,
        params=params,
        labels=_label_text(labels),
        evaluation_splits_path=eval_path,
    )
    assert loaded.splits == splits
    assert loaded.synthetic_examples == []


def test_missing_manifest_is_a_miss(tmp_path):
    """Without the manifest the set is incomplete, so it is treated as absent."""
    folder, _, params, labels, eval_path = _make_set(tmp_path)
    (folder / "manifest.json").unlink()
    assert (
        load_stored_splits(
            folder,
            params=params,
            labels=_label_text(labels),
            evaluation_splits_path=eval_path,
        )
        is None
    )


def test_changed_val_fraction_or_seed_gives_a_new_strategy_folder(tmp_path):
    """Different settings give different folders, so new sets are created."""
    eval_path = _write_eval(tmp_path / "evaluation_splits.json")
    base = store_key(eval_path, PARAMS)[1]
    assert store_key(eval_path, {**PARAMS, "seed": 7})[1] != base
    assert store_key(eval_path, {**PARAMS, "val_fraction": 0.3})[1] != base


def test_changed_snapshot_content_gives_a_new_dev_folder(tmp_path):
    """Different evaluation splits content gives a different dev folder."""
    eval_path = _write_eval(tmp_path / "evaluation_splits.json")
    first = store_key(eval_path, PARAMS)[0]
    _write_eval(eval_path, {**EVAL_CONTENT, "development": [1, 2, 3, 4]})
    assert store_key(eval_path, PARAMS)[0] != first


def test_same_content_under_another_file_name_gives_the_same_folder(tmp_path):
    """The file name is not part of the identity, only the content."""
    first = _write_eval(tmp_path / "evaluation_splits.json")
    other = _write_eval(tmp_path / "evaluation_splits.sampled100.json")
    assert store_key(first, PARAMS) == store_key(other, PARAMS)


def test_whitespace_and_key_order_do_not_change_the_hash(tmp_path):
    """Only the parsed content counts, so reformatting the file is not a change."""
    first = _write_eval(tmp_path / "a.json", indent=2)
    reordered = {"development": [1, 2, 3], "current_stage": "development"}
    second = _write_eval(tmp_path / "b.json", reordered, indent=None)
    assert store_key(first, PARAMS)[0] == store_key(second, PARAMS)[0]


def test_hand_edited_manifest_raises(tmp_path):
    """A manifest whose seed differs from the settings is a mismatch, not a reuse."""
    folder, _, params, labels, eval_path = _make_set(tmp_path)
    manifest_path = folder / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["seed"] = 999
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(StoredSplitsMismatchError, match="seed"):
        load_stored_splits(
            folder,
            params=params,
            labels=_label_text(labels),
            evaluation_splits_path=eval_path,
        )


def test_changed_gold_label_raises(tmp_path):
    """Gold labels that changed since the sets were made are a mismatch."""
    folder, _, params, labels, eval_path = _make_set(tmp_path)
    changed = {**labels, 1: True}
    with pytest.raises(StoredSplitsMismatchError, match="gold labels"):
        load_stored_splits(
            folder,
            params=params,
            labels=_label_text(changed),
            evaluation_splits_path=eval_path,
        )


def test_mismatch_message_names_the_folder_to_delete(tmp_path):
    """The message says what to delete, so the user can regenerate the sets."""
    folder, _, params, labels, eval_path = _make_set(tmp_path)
    with pytest.raises(StoredSplitsMismatchError, match="Delete this folder"):
        load_stored_splits(
            folder,
            params={**params, "screening": True},
            labels=_label_text(labels),
            evaluation_splits_path=eval_path,
        )


def _project(tmp_path):
    """Return a stand-in for DeetProject with the two paths the store flow uses."""
    eval_path = _write_eval(tmp_path / "evaluation_splits.json")
    return SimpleNamespace(
        evaluation_splits_path=eval_path,
        train_val_splits_dir=tmp_path / "train-val_splits",
    )


def _opt_config(
    strategy=BalancingStrategy.NONE, include_ratio=0.5
) -> OptimisationConfig:
    needs_config = strategy in BALANCING_STRATEGIES_WITH_CONFIG
    return OptimisationConfig(
        val_fraction=0.25,
        seed=42,
        balancing_strategy=strategy,
        include_ratio=include_ratio,
        balancing_config_path=Path("balancing.yaml") if needs_config else None,
        gepa=GEPAConfig(
            auto="light",
            reflection_provider=LLMProvider.OLLAMA,
            reflection_model="llama3",
        ),
    )


def _processed() -> SimpleNamespace:
    attribute = SimpleNamespace(
        attribute_id=ATTRIBUTE_ID, output_data_type=AttributeType.BOOL
    )
    return SimpleNamespace(attributes=[attribute])


def _examples() -> dict[int, dict]:
    field = attribute_field_name(
        SimpleNamespace(attribute_id=ATTRIBUTE_ID), screening=False
    )
    return {
        doc_id: {field: value, "context": f"Abstract of document {doc_id}."}
        for doc_id, value in _labels().items()
    }


_REAL_CREATE_SPLITS = cli_helpers._create_splits


def _run(project, opt_config, monkeypatch, calls: list[int]):
    """Call the CLI flow, counting how often the sets are built."""

    def counting(opt_config, strata, attribute_id, source_stage, context):
        calls.append(1)
        return _REAL_CREATE_SPLITS(
            opt_config, strata, attribute_id, source_stage, context
        )

    monkeypatch.setattr(cli_helpers, "_create_splits", counting)
    return cli_helpers._load_or_create_splits(
        project, opt_config, _examples(), _processed(), "development", None
    )


def test_second_call_loads_the_stored_sets_without_rebuilding(tmp_path, monkeypatch):
    """The first call builds and stores; the second loads and does not rebuild."""
    project = _project(tmp_path)
    calls: list[int] = []

    first = _run(project, _opt_config(), monkeypatch, calls)
    second = _run(project, _opt_config(), monkeypatch, calls)

    assert len(calls) == 1
    assert first == second


def test_none_is_stored_too(tmp_path, monkeypatch):
    """The `none` strategy writes its own folder like the others."""
    project = _project(tmp_path)
    _run(project, _opt_config(BalancingStrategy.NONE), monkeypatch, [])
    dev_folders = list((tmp_path / "train-val_splits").iterdir())
    assert len(dev_folders) == 1
    strategy_folders = [p.name for p in dev_folders[0].iterdir() if p.is_dir()]
    assert [name.split("_")[0] for name in strategy_folders] == ["unbalanced"]


def test_strategies_share_the_dev_folder_but_not_the_set_folder(tmp_path, monkeypatch):
    """Two strategies over the same development set store two sets side by side."""
    project = _project(tmp_path)
    _run(project, _opt_config(BalancingStrategy.NONE), monkeypatch, [])
    _run(
        project,
        _opt_config(BalancingStrategy.RESAMPLE_INCLUDES),
        monkeypatch,
        [],
    )
    dev_folders = list((tmp_path / "train-val_splits").iterdir())
    assert len(dev_folders) == 1
    assert len([p for p in dev_folders[0].iterdir() if p.is_dir()]) == 2


def test_incomplete_set_is_rebuilt_in_place(tmp_path, monkeypatch):
    """A set without a manifest (a crash before it was written) is rebuilt."""
    project = _project(tmp_path)
    calls: list[int] = []
    _run(project, _opt_config(), monkeypatch, calls)
    for manifest in (tmp_path / "train-val_splits").rglob("manifest.json"):
        manifest.unlink()

    _run(project, _opt_config(), monkeypatch, calls)
    assert len(calls) == 2
    assert len(list((tmp_path / "train-val_splits").rglob("manifest.json"))) == 1


def test_clustering_failure_creates_no_set_files(tmp_path, monkeypatch):
    """If the embedder is unavailable, no splits, labels or manifest are written."""
    project = _project(tmp_path)
    opt_config, _ = _clustered_opt_config(tmp_path)

    def no_fastembed(model_name):
        msg = "needs the semantic extra"
        raise ClusteringFailedError(msg)

    monkeypatch.setattr(embeddings, "_load_model", no_fastembed)
    with pytest.raises(typer.Exit):
        _run_clustered(project, opt_config, _clustering_config(), monkeypatch)
    assert not list((tmp_path / "train-val_splits").rglob("splits.json"))
    assert not list((tmp_path / "train-val_splits").rglob("manifest.json"))


# Stored sets of drop_excludes_clustered: artefacts, cache location and checks.

CLUSTER_YAML = """\
embedding_backend: fastembed
embedding_model: fake-model
n_clusters: 3
min_cluster_size: 2
min_val_per_cluster: 1
pca_components: null
kmeans_n_init: 2
"""
CLUSTER_STORE_FILES = {
    "splits.json",
    "labels.json",
    "manifest.json",
    "balancing_config.yaml",
    "clusters.csv",
    "cluster_summary.csv",
    "balancing_report.json",
}


def _clustering_config() -> ClusteringConfig:
    return ClusteringConfig.model_validate(yaml.safe_load(CLUSTER_YAML))


def _clustered_opt_config(tmp_path) -> tuple[OptimisationConfig, Path]:
    config_path = tmp_path / "clustering.yaml"
    config_path.write_text(CLUSTER_YAML, encoding="utf-8")
    opt_config = OptimisationConfig(
        val_fraction=0.25,
        seed=42,
        balancing_strategy=BalancingStrategy.DROP_EXCLUDES_CLUSTERED,
        balancing_config_path=config_path,
        gepa=GEPAConfig(
            auto="light",
            reflection_provider=LLMProvider.OLLAMA,
            reflection_model="llama3",
        ),
    )
    return opt_config, config_path


class _CountingEmbedder:
    """Counts how often a model is loaded and how many texts are embedded."""

    def __init__(self) -> None:
        self.loads = 0
        self.texts = 0

    def load(self, model_name):
        del model_name
        self.loads += 1
        counter = self

        class _Model:
            def embed(self, texts):
                for text in texts:
                    counter.texts += 1
                    seed = int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)
                    yield np.random.default_rng(seed).normal(size=6)

        return _Model()


def _run_clustered(project, opt_config, cfg, monkeypatch):
    """Run the CLI flow for the clustered strategy with the given clustering config."""
    return cli_helpers._load_or_create_splits(
        project, opt_config, _examples(), _processed(), "development", cfg
    )


def _clustered_set(tmp_path, monkeypatch):
    """Build and save one clustered set through the real create path."""
    eval_path = _write_eval(tmp_path / "evaluation_splits.json")
    config = _clustering_config()
    config_path = tmp_path / "clustering.yaml"
    config_path.write_text(CLUSTER_YAML, encoding="utf-8")
    params = {
        **PARAMS,
        "strategy": "drop_excludes_clustered",
        "strategy_params": balancing_strategy_params(
            BalancingStrategy.DROP_EXCLUDES_CLUSTERED, config
        ),
    }
    labels = _label_text(_labels())
    snapshot_hash, params_hash = store_key(eval_path, params)
    folder = strategy_dir(
        tmp_path / "train-val_splits",
        len(DOC_IDS),
        BalancingStrategy.DROP_EXCLUDES_CLUSTERED,
        snapshot_hash,
        params_hash,
    )
    context = BalancingContext(
        texts={doc_id: f"Abstract {doc_id}." for doc_id in DOC_IDS},
        config=config,
        workdir=folder / "_partial",
        seed=params["seed"],
        cache_dir=folder.parent,
    )
    splits, balanced = OptimisationSplits.create_with_artefacts(
        DOC_IDS,
        val_fraction=params["val_fraction"],
        seed=params["seed"],
        source_stage="development",
        strata=_labels(),
        stratified_on_attribute_id=ATTRIBUTE_ID,
        balancing_strategy=BalancingStrategy.DROP_EXCLUDES_CLUSTERED,
        balancing_context=context,
    )
    save_splits(
        folder,
        splits,
        params=params,
        labels=labels,
        evaluation_splits_path=eval_path,
        artefacts=balanced.artefacts,
        balancing_config_path=config_path,
    )
    return folder, splits, params, labels, eval_path


@pytest.fixture
def fake_clustering_embedder(monkeypatch):
    """Replace the fastembed model with a counting fake for the clustered tests."""
    counter = _CountingEmbedder()
    monkeypatch.setattr(embeddings, "_load_model", counter.load)
    return counter


def test_clustered_set_round_trips_with_its_artefacts(
    tmp_path, fake_clustering_embedder
):
    """The splits and the three cluster files are stored and read back unchanged."""
    folder, splits, params, labels, eval_path = _clustered_set(tmp_path, None)
    assert {p.name for p in folder.iterdir()} >= CLUSTER_STORE_FILES
    loaded = load_stored_splits(
        folder, params=params, labels=labels, evaluation_splits_path=eval_path
    )
    assert loaded.splits == splits


def test_clustered_embedding_cache_is_in_the_dev_folder(
    tmp_path, fake_clustering_embedder
):
    """The vectors live one level above the strategy folder, not inside it."""
    folder, *_ = _clustered_set(tmp_path, None)
    assert list(folder.parent.glob("embeddings_*.npz"))
    assert not list(folder.glob("embeddings_*.npz"))


def test_removing_a_cluster_row_raises(tmp_path, fake_clustering_embedder):
    """clusters.csv must have a row for every stored exclude."""
    folder, _, params, labels, eval_path = _clustered_set(tmp_path, None)
    clusters_path = folder / "clusters.csv"
    lines = clusters_path.read_text(encoding="utf-8").splitlines(keepends=True)
    clusters_path.write_text("".join(lines[:-1]), encoding="utf-8")
    with pytest.raises(StoredSplitsMismatchError, match="not the stored excludes"):
        load_stored_splits(
            folder, params=params, labels=labels, evaluation_splits_path=eval_path
        )


def test_changed_final_side_raises(tmp_path, fake_clustering_embedder):
    """A row whose final_side names another side than the one it is on fails."""
    folder, splits, params, labels, eval_path = _clustered_set(tmp_path, None)
    clusters_path = folder / "clusters.csv"
    with clusters_path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    train_exclude = next(r for r in rows if int(r["doc_id"]) in set(splits.train_ids))
    train_exclude["final_side"] = "val"
    with clusters_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(StoredSplitsMismatchError, match="is on the train side"):
        load_stored_splits(
            folder, params=params, labels=labels, evaluation_splits_path=eval_path
        )


def test_clustered_pipeline_stores_then_reuses_without_embedding(
    tmp_path, monkeypatch, fake_clustering_embedder
):
    """The first call embeds and stores; the second loads with no embedder call."""
    project = _project(tmp_path)
    opt_config, _ = _clustered_opt_config(tmp_path)

    first_splits, _ = _run_clustered(
        project, opt_config, _clustering_config(), monkeypatch
    )
    assert fake_clustering_embedder.loads == 1
    assert fake_clustering_embedder.texts == 30  # the 30 excludes, once each

    manifests = list((tmp_path / "train-val_splits").rglob("manifest.json"))
    assert len(manifests) == 1
    folder = manifests[0].parent
    assert {p.name for p in folder.iterdir()} >= CLUSTER_STORE_FILES
    dev_folder = folder.parent
    assert list(dev_folder.glob("embeddings_*.npz"))
    assert not list(folder.glob("embeddings_*.npz"))

    fake_clustering_embedder.loads = 0
    fake_clustering_embedder.texts = 0
    second_splits, _ = _run_clustered(
        project, opt_config, _clustering_config(), monkeypatch
    )
    assert second_splits == first_splits
    assert fake_clustering_embedder.loads == 0
    assert fake_clustering_embedder.texts == 0


# Stored sets of synthesize_includes: synthetic examples, config snapshot, checks.

SYNTH_YAML = """\
provider: azure
model: gpt-5.6-terra
inclusion_criteria: Climate and health.
instructions: Write an abstract.
mutation_modes:
  paraphrase: Rewrite in other words.
"""


def _mutation_config_file(tmp_path, text=SYNTH_YAML) -> Path:
    path = tmp_path / "mutation.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def _synth_params(config_path: Path) -> dict:
    config = MutationConfig.from_yaml(config_path)
    strategy_params = balancing_strategy_params(
        BalancingStrategy.SYNTHESIZE_INCLUDES, config
    )
    return {
        **PARAMS,
        "strategy": "synthesize_includes",
        "strategy_params": strategy_params,
    }


def _synth_examples() -> list[SyntheticExample]:
    return [
        SyntheticExample(
            synthetic_id=-1,
            source_doc_id=4,
            side="train",
            context="First line, with a comma.\nSecond line.",
            mode="paraphrase",
            variant=1,
            model="gpt-5.6-terra",
            created_at="2026-12-02T10:00:00+00:00",
        ),
        SyntheticExample(
            synthetic_id=-2,
            source_doc_id=8,
            side="val",
            context="A second synthetic abstract.",
            mode="paraphrase",
            variant=1,
            model="gpt-5.6-terra",
            created_at="2026-12-02T10:00:01+00:00",
        ),
    ]


def _synth_splits() -> OptimisationSplits:
    return OptimisationSplits(
        seed=42,
        val_fraction=0.25,
        source_stage="development",
        stratified_on_attribute_id=ATTRIBUTE_ID,
        balancing_strategy=BalancingStrategy.SYNTHESIZE_INCLUDES,
        train_ids=[-1, 1, 2, 3, 4],
        val_ids=[-2, 5, 6, 7, 8],
    )


def _save_synth(tmp_path, *, examples=None, config_path=None):
    """Save a synthesize_includes set; return (folder, params, labels, eval_path)."""
    eval_path = _write_eval(tmp_path / "evaluation_splits.json")
    config_path = config_path or _mutation_config_file(tmp_path)
    params = _synth_params(config_path)
    labels = _label_text(_labels())
    examples = _synth_examples() if examples is None else examples
    snapshot_hash, params_hash = store_key(eval_path, params)
    folder = strategy_dir(
        tmp_path / "train-val_splits",
        len(DOC_IDS),
        BalancingStrategy.SYNTHESIZE_INCLUDES,
        snapshot_hash,
        params_hash,
    )
    save_splits(
        folder,
        _synth_splits(),
        params=params,
        labels=labels,
        evaluation_splits_path=eval_path,
        artefacts={},
        synthetic_examples=examples,
        balancing_config_path=config_path,
    )
    return folder, params, labels, eval_path


def test_synthetic_set_round_trips_with_its_config(tmp_path):
    """The splits, synthetic examples, CSV and config snapshot are read back."""
    folder, params, labels, eval_path = _save_synth(tmp_path)
    loaded = load_stored_splits(
        folder, params=params, labels=labels, evaluation_splits_path=eval_path
    )
    assert loaded.splits == _synth_splits()
    # Stored and returned sorted by synthetic_id (ascending, so -2 before -1).
    assert loaded.synthetic_examples == sorted(
        _synth_examples(), key=lambda e: e.synthetic_id
    )
    assert (folder / "synthetic_examples.csv").exists()
    assert (folder / "balancing_config.yaml").exists()
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["n_synthetic"] == 2
    assert manifest["strategy_params"] == params["strategy_params"]


def test_changed_config_value_gives_a_new_strategy_folder(tmp_path):
    """A different criteria text is a different set, so a different folder."""
    eval_path = _write_eval(tmp_path / "evaluation_splits.json")
    base = _synth_params(_mutation_config_file(tmp_path))
    changed_text = SYNTH_YAML.replace("Climate and health.", "Climate only.")
    changed = _synth_params(_mutation_config_file(tmp_path, changed_text))
    assert store_key(eval_path, base)[1] != store_key(eval_path, changed)[1]


def test_comment_only_edit_to_the_config_keeps_the_folder(tmp_path):
    """Comments and layout do not change the set, so the folder and the load stay."""
    config_path = _mutation_config_file(tmp_path)
    eval_path = _write_eval(tmp_path / "evaluation_splits.json")
    before = store_key(eval_path, _synth_params(config_path))
    config_path.write_text("# a new comment\n" + SYNTH_YAML, encoding="utf-8")
    assert store_key(eval_path, _synth_params(config_path)) == before

    saved = tmp_path / "saved"
    saved.mkdir()
    folder, params, labels, eval_path = _save_synth(saved)
    snapshot = folder / "balancing_config.yaml"
    snapshot.write_text("# note added later\n" + snapshot.read_text(), encoding="utf-8")
    assert load_stored_splits(
        folder, params=params, labels=labels, evaluation_splits_path=eval_path
    )


def test_tampered_config_snapshot_raises(tmp_path):
    """A snapshot whose values differ from the stored settings is a mismatch."""
    folder, params, labels, eval_path = _save_synth(tmp_path)
    snapshot = folder / "balancing_config.yaml"
    snapshot.write_text(
        snapshot.read_text(encoding="utf-8").replace("Climate and health.", "Other."),
        encoding="utf-8",
    )
    with pytest.raises(StoredSplitsMismatchError, match="balancing config changed"):
        load_stored_splits(
            folder, params=params, labels=labels, evaluation_splits_path=eval_path
        )


def test_tampered_manifest_strategy_params_raises(tmp_path):
    """A manifest that records other balancing settings is a mismatch."""
    folder, params, labels, eval_path = _save_synth(tmp_path)
    manifest_path = folder / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["strategy_params"]["code_version"] = 99
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(StoredSplitsMismatchError, match="balancing settings"):
        load_stored_splits(
            folder, params=params, labels=labels, evaluation_splits_path=eval_path
        )


def test_synthetic_row_from_an_exclude_raises(tmp_path):
    """A synthetic example must come from a stored include."""
    folder, params, labels, eval_path = _save_synth(
        tmp_path,
        examples=[
            _synth_examples()[0].model_copy(update={"source_doc_id": 1}),
            _synth_examples()[1],
        ],
    )
    with pytest.raises(StoredSplitsMismatchError, match="not a stored include"):
        load_stored_splits(
            folder, params=params, labels=labels, evaluation_splits_path=eval_path
        )


def test_synthetic_row_on_the_wrong_side_raises(tmp_path):
    """A synthetic example must sit in the split side its row names."""
    folder, params, labels, eval_path = _save_synth(
        tmp_path,
        examples=[
            _synth_examples()[0].model_copy(update={"side": "val"}),
            _synth_examples()[1],
        ],
    )
    with pytest.raises(StoredSplitsMismatchError, match="not in that side"):
        load_stored_splits(
            folder, params=params, labels=labels, evaluation_splits_path=eval_path
        )


def test_partial_folder_is_removed_once_the_manifest_is_written(tmp_path):
    """Checkpoints of an unfinished run are gone from a complete set."""
    config_path = _mutation_config_file(tmp_path)
    eval_path = _write_eval(tmp_path / "evaluation_splits.json")
    params = _synth_params(config_path)
    snapshot_hash, params_hash = store_key(eval_path, params)
    folder = strategy_dir(
        tmp_path / "train-val_splits",
        len(DOC_IDS),
        BalancingStrategy.SYNTHESIZE_INCLUDES,
        snapshot_hash,
        params_hash,
    )
    partial = folder / "_partial"
    partial.mkdir(parents=True)
    (partial / "synthetic.jsonl").write_text("{}\n", encoding="utf-8")

    save_splits(
        folder,
        _synth_splits(),
        params=params,
        labels=_label_text(_labels()),
        evaluation_splits_path=eval_path,
        artefacts={},
        synthetic_examples=_synth_examples(),
        balancing_config_path=config_path,
    )
    assert (folder / "manifest.json").exists()
    assert not partial.exists()


def test_strategies_without_config_keep_their_params_hash(tmp_path):
    """Hashes of the older strategies are unchanged: their strategy_params is {}."""
    eval_path = _write_eval(tmp_path / "evaluation_splits.json")
    params = {
        "strategy": "resample_includes",
        "seed": 42,
        "val_fraction": 0.25,
        "attribute_id": ATTRIBUTE_ID,
        "screening": False,
        "strategy_params": {},
    }
    # Computed before the balancing configs were added.
    assert store_key(eval_path, params) == ("c4c6c0ae", "aa2d2090")


def test_manifest_without_strategy_params_still_loads(tmp_path):
    """A set stored before this change (no strategy_params in the manifest) loads."""
    folder, _, params, labels, eval_path = _make_set(tmp_path)
    manifest_path = folder / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    del manifest["strategy_params"]
    manifest.pop("n_synthetic")
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    loaded = load_stored_splits(
        folder,
        params=params,
        labels=_label_text(labels),
        evaluation_splits_path=eval_path,
    )
    assert loaded.synthetic_examples == []


def test_strategy_folder_carries_the_ratio_but_none_does_not(tmp_path):
    """Folder names have the ratio as r0.xx; strategy none keeps unbalanced_<hash>."""
    root = tmp_path / "train-val_splits"
    random_strategy = BalancingStrategy.DROP_EXCLUDES_RANDOM
    half = strategy_dir(root, 40, random_strategy, "snap", "abc")
    thirty = strategy_dir(root, 40, random_strategy, "snap", "abc", include_ratio=0.3)
    none = strategy_dir(root, 40, BalancingStrategy.NONE, "snap", "abc")
    assert half.name == "drop_excludes_random_r0.50_abc"
    assert thirty.name == "drop_excludes_random_r0.30_abc"
    assert none.name == "unbalanced_abc"


def test_legacy_folder_is_the_name_without_the_ratio(tmp_path):
    """Sets made before include_ratio are found under the name without the ratio."""
    root = tmp_path / "train-val_splits"
    legacy = legacy_strategy_dir(
        root, 40, BalancingStrategy.DROP_EXCLUDES_RANDOM, "snap", "abc"
    )
    assert legacy == root / "n_samples_40_snap" / "drop_excludes_random_abc"


def test_manifest_records_the_ratio_and_defaults_to_half(tmp_path):
    """Each manifest has its include_ratio; a set at 0.3 records 0.3."""
    folder, *_ = _make_set(
        tmp_path,
        strategy=BalancingStrategy.RESAMPLE_INCLUDES,
        params={
            "strategy": "resample_includes",
            "strategy_params": {"include_ratio": 0.3},
        },
    )
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["include_ratio"] == 0.3

    (tmp_path / "half").mkdir()
    folder_half, *_ = _make_set(
        tmp_path / "half",
        strategy=BalancingStrategy.RESAMPLE_INCLUDES,
        params={"strategy": "resample_includes"},
    )
    manifest_half = json.loads(
        (folder_half / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest_half["include_ratio"] == 0.5


def test_old_manifest_without_a_ratio_verifies_as_half(tmp_path):
    """A manifest from before include_ratio is read as 0.5 and still loads."""
    params = {"strategy": "resample_includes"}
    folder, _, params, labels, eval_path = _make_set(
        tmp_path, strategy=BalancingStrategy.RESAMPLE_INCLUDES, params=params
    )
    manifest_path = folder / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    del manifest["include_ratio"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    loaded = load_stored_splits(
        folder,
        params=params,
        labels=_label_text(labels),
        evaluation_splits_path=eval_path,
    )
    assert loaded is not None


def test_old_manifest_does_not_verify_at_another_ratio(tmp_path):
    """Read as 0.5, an old manifest is a mismatch for a request at 0.3."""
    params = {"strategy": "resample_includes"}
    folder, _, _, labels, eval_path = _make_set(
        tmp_path, strategy=BalancingStrategy.RESAMPLE_INCLUDES, params=params
    )
    manifest_path = folder / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    del manifest["include_ratio"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    thirty = {**params, "strategy_params": {"include_ratio": 0.3}}
    with pytest.raises(StoredSplitsMismatchError, match=r"include_ratio is 0\.5"):
        load_stored_splits(
            folder,
            params={**PARAMS, **thirty},
            labels=_label_text(labels),
            evaluation_splits_path=eval_path,
        )


def test_new_set_at_half_ratio_is_written_to_the_ratio_folder(tmp_path, monkeypatch):
    """A new set at 0.5 goes to the folder with the ratio in its name."""
    project = _project(tmp_path)
    _run(project, _opt_config(BalancingStrategy.RESAMPLE_INCLUDES), monkeypatch, [])
    names = [
        p.name
        for p in (tmp_path / "train-val_splits").rglob("*")
        if p.is_dir() and p.name.startswith("resample_includes")
    ]
    assert len(names) == 1
    assert names[0].startswith("resample_includes_r0.50_")


def test_set_at_another_ratio_is_stored_under_its_own_folder(tmp_path, monkeypatch):
    """A ratio of 0.3 gets its own folder, and a second call reuses it."""
    project = _project(tmp_path)
    calls: list[int] = []
    opt = _opt_config(BalancingStrategy.RESAMPLE_INCLUDES, include_ratio=0.3)
    first = _run(project, opt, monkeypatch, calls)
    second = _run(project, opt, monkeypatch, calls)
    assert len(calls) == 1
    assert first == second
    folders = [
        p.name
        for p in (tmp_path / "train-val_splits").rglob("*")
        if p.is_dir() and p.name.startswith("resample_includes")
    ]
    assert len(folders) == 1
    assert folders[0].startswith("resample_includes_r0.30_")


def test_set_in_the_legacy_folder_is_reused_at_half_ratio(
    tmp_path, monkeypatch, capsys
):
    """A set made before include_ratio is loaded from its old name, not rebuilt."""
    project = _project(tmp_path)
    calls: list[int] = []
    opt = _opt_config(BalancingStrategy.RESAMPLE_INCLUDES)
    _run(project, opt, monkeypatch, calls)

    new_folder = next(
        p
        for p in (tmp_path / "train-val_splits").rglob("*")
        if p.is_dir() and p.name.startswith("resample_includes_r0.50_")
    )
    snapshot_hash = new_folder.parent.name.split("_")[-1]
    params_hash = new_folder.name.split("_")[-1]
    legacy = legacy_strategy_dir(
        tmp_path / "train-val_splits",
        len(DOC_IDS),
        BalancingStrategy.RESAMPLE_INCLUDES,
        snapshot_hash,
        params_hash,
    )
    # Make the folder look as an old run left it: old name, no include_ratio.
    new_folder.rename(legacy)
    manifest_path = legacy / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    del manifest["include_ratio"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    capsys.readouterr()
    loaded = _run(project, opt, monkeypatch, calls)
    assert len(calls) == 1
    assert loaded[0].train_ids
    assert "legacy folder" in capsys.readouterr().out
    assert not any(
        "_r0.50_" in p.name for p in (tmp_path / "train-val_splits").rglob("*")
    )
