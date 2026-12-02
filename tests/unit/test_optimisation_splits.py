"""Sub-split of the development set into optimiser train and val sets."""

from collections import Counter

import pytest

from deet.data_models.enums import BalancingStrategy
from deet.exceptions import SplitsValidationError
from deet.optimisers.splits import OptimisationSplits, include_flag

DOC_IDS = list(range(1, 101))


def _default_strata() -> dict[int, bool]:
    """Return labels where a quarter of the documents are includes."""
    return {doc_id: doc_id % 4 == 0 for doc_id in DOC_IDS}


def _split(seed: int = 42, **kwargs) -> OptimisationSplits:
    kwargs.setdefault("strata", _default_strata())
    kwargs.setdefault("stratified_on_attribute_id", 9)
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


def test_val_size_follows_val_fraction_for_one_stratum():
    """With one stratum the validation set has round(n * val_fraction) documents."""
    split = _split(strata=dict.fromkeys(DOC_IDS, True), val_fraction=0.3)
    assert len(split.val_ids) == round(len(DOC_IDS) * 0.3)


def test_strata_keep_each_label_share_within_one_document():
    """Each stratum's validation share is within one document of its target."""
    labels = {doc_id: doc_id % 3 == 0 for doc_id in DOC_IDS}
    split = _split(strata=labels, val_fraction=0.3)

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
            [1, 2],
            val_fraction=0.1,
            seed=1,
            source_stage="development",
            strata={1: False, 2: True},
            stratified_on_attribute_id=9,
        )


def test_raises_when_train_would_be_empty():
    """A split that leaves the train set empty is rejected."""
    with pytest.raises(SplitsValidationError):
        OptimisationSplits.create(
            [1, 2],
            val_fraction=0.99,
            seed=1,
            source_stage="development",
            strata={1: False, 2: True},
            stratified_on_attribute_id=9,
        )


def test_raises_when_a_document_has_no_stratum():
    """Every document needs a gold label to be stratified."""
    strata = _default_strata()
    del strata[5]
    with pytest.raises(SplitsValidationError, match="5"):
        _split(strata=strata)


def test_dump_to_json_round_trips(tmp_path):
    """The json snapshot records the split that was made."""
    split = _split()
    path = tmp_path / "optimisation_splits.json"
    split.dump_to_json(path)
    assert OptimisationSplits.model_validate_json(path.read_text("utf-8")) == split


def test_split_records_the_balancing_strategy():
    """The model stores which balancing strategy produced the split."""
    split = _split(balancing_strategy=BalancingStrategy.RESAMPLING_INCLUDES)
    assert split.balancing_strategy == BalancingStrategy.RESAMPLING_INCLUDES


def test_default_strategy_is_none():
    """Without a strategy the split is stored as `none`."""
    assert _split().balancing_strategy == BalancingStrategy.NONE


def test_none_strategy_matches_default_split():
    """`none` leaves the stratified split unchanged."""
    labels = _imbalanced_labels()
    default = _split(strata=labels)
    explicit = _split(strata=labels, balancing_strategy=BalancingStrategy.NONE)
    assert default == explicit


def _imbalanced_labels() -> dict[int, bool]:
    """Ten includes and ninety excludes."""
    return {doc_id: doc_id <= 10 for doc_id in DOC_IDS}


def test_resampling_gives_equal_label_counts_in_train_and_val():
    """Each label has the same number of entries in train, and in val."""
    labels = _imbalanced_labels()
    split = _split(
        strata=labels, balancing_strategy=BalancingStrategy.RESAMPLING_INCLUDES
    )

    for ids in (split.train_ids, split.val_ids):
        counts = Counter(labels[doc_id] for doc_id in ids)
        assert counts[False] == counts[True], counts


def test_resampling_is_deterministic_for_a_fixed_seed():
    """The same inputs and seed give the same balanced split."""
    labels = _imbalanced_labels()
    strategy = BalancingStrategy.RESAMPLING_INCLUDES
    first = _split(seed=5, strata=labels, balancing_strategy=strategy)
    assert first == _split(seed=5, strata=labels, balancing_strategy=strategy)


def test_resampled_train_and_val_are_disjoint_as_sets():
    """Resampling repeats IDs only within a side, never across train and val."""
    split = _split(
        strata=_imbalanced_labels(),
        balancing_strategy=BalancingStrategy.RESAMPLING_INCLUDES,
    )
    assert set(split.train_ids).isdisjoint(split.val_ids)
    assert set(split.train_ids) | set(split.val_ids) == set(DOC_IDS)


def test_resampling_raises_when_a_stratum_is_missing_from_val():
    """A label with too few documents to reach val cannot be balanced."""
    labels = dict.fromkeys(DOC_IDS, False)
    labels[100] = True
    with pytest.raises(SplitsValidationError):
        _split(
            strata=labels,
            balancing_strategy=BalancingStrategy.RESAMPLING_INCLUDES,
        )


def test_drop_excludes_random_gives_equal_counts_in_train_and_val():
    """Each side keeps every include and has as many excludes."""
    labels = _imbalanced_labels()
    split = _split(
        strata=labels, balancing_strategy=BalancingStrategy.DROP_EXCLUDES_RANDOM
    )

    for ids in (split.train_ids, split.val_ids):
        counts = Counter(labels[doc_id] for doc_id in ids)
        assert counts[False] == counts[True], counts
    assert {d for d in split.train_ids + split.val_ids if labels[d]} == {
        d for d in DOC_IDS if labels[d]
    }


def test_unimplemented_strategies_raise_on_split():
    """The placeholder strategies cannot produce a split yet."""
    for strategy in (
        BalancingStrategy.DROP_EXCLUDES_CLUSTERED,
        BalancingStrategy.SYNTHESIZE_INCLUDES,
    ):
        with pytest.raises(NotImplementedError):
            _split(strata=_imbalanced_labels(), balancing_strategy=strategy)


@pytest.mark.parametrize(("value", "expected"), [(True, True), (0, False), (1, True)])
def test_include_flag_reads_bools_and_zero_one(value, expected):
    """Booleans and integer 0/1 are the only accepted include values."""
    assert include_flag(value) is expected


@pytest.mark.parametrize("value", [None, 2, "include", 0.5])
def test_include_flag_rejects_other_values(value):
    """Anything else is an error, not a guess at include or exclude."""
    with pytest.raises(SplitsValidationError):
        include_flag(value)
