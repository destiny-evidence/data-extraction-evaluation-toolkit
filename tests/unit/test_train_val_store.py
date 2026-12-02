"""Stored optimiser train and val sets: layout, reuse and verification."""

import json
from types import SimpleNamespace

import pytest
import typer

from deet.data_models.base import AttributeType
from deet.data_models.enums import BalancingStrategy
from deet.optimisers import cli_helpers
from deet.optimisers.config import GEPAConfig, OptimisationConfig
from deet.optimisers.program import attribute_field_name
from deet.optimisers.splits import OptimisationSplits
from deet.optimisers.train_val_store import (
    StoredSplitsMismatchError,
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
        strategy=BalancingStrategy.RESAMPLING_INCLUDES,
        params={"strategy": "resampling_includes"},
    )
    assert folder.name.startswith("resampling_includes_")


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
    assert loaded == splits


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


def _opt_config(strategy=BalancingStrategy.NONE) -> OptimisationConfig:
    return OptimisationConfig(
        val_fraction=0.25,
        seed=42,
        balancing_strategy=strategy,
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
    return {doc_id: {field: value} for doc_id, value in _labels().items()}


_REAL_CREATE_SPLITS = cli_helpers._create_splits


def _run(project, opt_config, monkeypatch, calls: list[int]):
    """Call the CLI flow, counting how often the sets are built."""

    def counting(opt_config, strata, attribute_id, source_stage):
        calls.append(1)
        return _REAL_CREATE_SPLITS(opt_config, strata, attribute_id, source_stage)

    monkeypatch.setattr(cli_helpers, "_create_splits", counting)
    return cli_helpers._load_or_create_splits(
        project, opt_config, _examples(), _processed(), "development"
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
        _opt_config(BalancingStrategy.RESAMPLING_INCLUDES),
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


@pytest.mark.parametrize(
    "strategy",
    [BalancingStrategy.DROP_EXCLUDES_CLUSTERED, BalancingStrategy.SYNTHESIZE_INCLUDES],
)
def test_unimplemented_strategies_create_no_folder(tmp_path, monkeypatch, strategy):
    """The placeholder strategies fail before any train-val folder is written."""
    project = _project(tmp_path)
    with pytest.raises(typer.Exit):
        _run(project, _opt_config(strategy), monkeypatch, [])
    assert not (tmp_path / "train-val_splits").exists()
