"""Sub-split of the development set into optimiser train and val sets."""

from collections import Counter

import pytest

from deet.exceptions import SplitsValidationError
from deet.optimisers.splits import OptimisationSplits

DOC_IDS = list(range(1, 101))


def _split(seed: int = 42, **kwargs) -> OptimisationSplits:
    return OptimisationSplits.create(
        DOC_IDS,
        val_fraction=kwargs.pop("val_fraction", 0.3),
        seed=seed,
        source_stage="development",
        **kwargs,
    )


def test_same_seed_gives_same_split():
    """The same inputs and seed always give the same split."""
    assert _split(seed=7) == _split(seed=7)


def test_different_seeds_give_different_splits():
    """Changing the seed changes which documents land in validation."""
    assert _split(seed=1).val_ids != _split(seed=2).val_ids


def test_train_and_val_are_disjoint_and_cover_all_ids():
    """Every document is in exactly one of train and val."""
    split = _split()
    assert set(split.train_ids).isdisjoint(split.val_ids)
    assert sorted(split.train_ids + split.val_ids) == DOC_IDS


def test_val_size_follows_val_fraction_without_strata():
    """Without strata the validation set has round(n * val_fraction) documents."""
    assert len(_split(val_fraction=0.3).val_ids) == round(len(DOC_IDS) * 0.3)


def test_strata_keep_each_label_share_within_one_document():
    """Each stratum's validation share is within one document of its target."""
    labels = {doc_id: doc_id % 3 for doc_id in DOC_IDS}
    split = _split(strata=labels, stratified_on_attribute_id=9, val_fraction=0.3)

    group_sizes = Counter(labels.values())
    val_counts = Counter(labels[doc_id] for doc_id in split.val_ids)
    for label, size in group_sizes.items():
        target = round(size * 0.3)
        assert abs(val_counts[label] - target) <= 1, (label, val_counts[label], target)
    assert split.stratified_on_attribute_id == 9


def test_raises_when_validation_would_be_empty():
    """A split that leaves the validation set empty is rejected."""
    with pytest.raises(SplitsValidationError):
        OptimisationSplits.create(
            [1, 2], val_fraction=0.1, seed=1, source_stage="development"
        )


def test_raises_when_train_would_be_empty():
    """A split that leaves the train set empty is rejected."""
    with pytest.raises(SplitsValidationError):
        OptimisationSplits.create(
            [1, 2], val_fraction=0.99, seed=1, source_stage="development"
        )


def test_dump_to_json_round_trips(tmp_path):
    """The json snapshot records the split that was made."""
    split = _split()
    path = tmp_path / "optimisation_splits.json"
    split.dump_to_json(path)
    assert OptimisationSplits.model_validate_json(path.read_text("utf-8")) == split


def _imbalanced_labels() -> dict[int, int]:
    """Ten positives and ninety negatives."""
    return {doc_id: int(doc_id <= 10) for doc_id in DOC_IDS}


def test_balance_off_leaves_split_unchanged():
    """With balance=False the split matches the default and is not marked balanced."""
    labels = _imbalanced_labels()
    default = _split(strata=labels, stratified_on_attribute_id=9)
    explicit = _split(strata=labels, stratified_on_attribute_id=9, balance=False)
    assert default == explicit
    assert not explicit.balanced


def test_balance_gives_equal_label_counts_in_train_and_val():
    """Each label has the same number of entries in train, and in val."""
    labels = _imbalanced_labels()
    split = _split(strata=labels, stratified_on_attribute_id=9, balance=True)

    assert split.balanced
    for ids in (split.train_ids, split.val_ids):
        counts = Counter(labels[doc_id] for doc_id in ids)
        assert counts[0] == counts[1], counts


def test_balance_is_deterministic_for_a_fixed_seed():
    """The same inputs and seed give the same balanced split."""
    labels = _imbalanced_labels()
    first = _split(seed=5, strata=labels, balance=True)
    assert first == _split(seed=5, strata=labels, balance=True)


def test_balanced_train_and_val_are_disjoint_as_sets():
    """Balancing repeats IDs only within a side, never across train and val."""
    split = _split(strata=_imbalanced_labels(), balance=True)
    assert set(split.train_ids).isdisjoint(split.val_ids)
    assert set(split.train_ids) | set(split.val_ids) == set(DOC_IDS)


def test_balance_without_strata_is_not_applied():
    """Without strata there is nothing to balance, so the flag stays off."""
    split = _split(balance=True)
    assert not split.balanced
    assert len(split.val_ids) == round(len(DOC_IDS) * 0.3)


def test_balance_raises_when_a_stratum_is_missing_from_val():
    """A label with too few documents to reach val cannot be balanced."""
    labels = dict.fromkeys(DOC_IDS, 0)
    labels[100] = 1
    with pytest.raises(SplitsValidationError):
        _split(strata=labels, balance=True)
