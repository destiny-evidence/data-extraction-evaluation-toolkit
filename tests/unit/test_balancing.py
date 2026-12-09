"""Balancing strategies for the optimiser train and val sets."""

import random
from collections import Counter
from pathlib import Path

import pytest

from deet.data_models.enums import BalancingStrategy
from deet.exceptions import SplitsValidationError
from deet.optimisers.balancing import BalancingContext, get_balancer
from deet.optimisers.balancing.drop_excludes_clustered import (
    balance_drop_excludes_clustered,
)
from deet.optimisers.balancing.drop_excludes_random import (
    balance_drop_excludes_random,
)
from deet.optimisers.balancing.resample_includes import balance_resample_includes
from deet.optimisers.balancing.unbalanced import balance_none


def _context(include_ratio: float = 0.5) -> BalancingContext:
    """Return a context for strategies that need no texts or config."""
    return BalancingContext(
        texts={},
        config=None,
        workdir=Path("unused"),
        seed=0,
        include_ratio=include_ratio,
    )


def _labels(n_include: int, n_exclude: int) -> dict[int, bool]:
    """IDs 1..n_include are includes; the next n_exclude IDs are excludes."""
    total = n_include + n_exclude
    return {doc_id: doc_id <= n_include for doc_id in range(1, total + 1)}


def _alternating_sides() -> tuple[list[int], list[int]]:
    """Split IDs 1..100 so both sides hold includes (IDs 1..10) and many excludes."""
    train = [d for d in range(1, 101) if d % 5 != 0]
    val = [d for d in range(1, 101) if d % 5 == 0]
    return train, val


def _counts(ids: list[int], is_include: dict[int, bool]) -> Counter:
    return Counter(is_include[doc_id] for doc_id in ids)


def _drop(train, val, is_include, rng):
    return balance_drop_excludes_random(train, val, is_include, rng, _context())


def test_unbalanced_returns_sorted_copies_unchanged():
    """`none` returns both sets sorted and otherwise untouched."""
    result = balance_none(
        [3, 1, 2],
        [9, 7],
        _labels(2, 5),
        random.Random(0),  # noqa: S311
        _context(),
    )
    assert result.train_ids == [1, 2, 3]
    assert result.val_ids == [7, 9]
    assert result.artefacts == {}
    assert result.synthetic_examples == []


def test_unbalanced_consumes_no_random_values():
    """`none` leaves the random generator in the same state."""
    rng = random.Random(3)  # noqa: S311
    before = rng.getstate()
    balance_none([1, 2], [3], _labels(1, 2), rng, _context())
    assert rng.getstate() == before


def test_drop_excludes_random_gives_equal_counts_per_side():
    """Each side has as many excludes as includes, and keeps every include."""
    is_include = _labels(10, 90)
    train = [d for d in is_include if d % 2 == 0]
    val = [d for d in is_include if d % 2 == 1]
    result = _drop(train, val, is_include, random.Random(1))  # noqa: S311

    for side, ids in ((train, result.train_ids), (val, result.val_ids)):
        kept = _counts(ids, is_include)
        assert kept[True] == _counts(side, is_include)[True]
        assert kept[False] == kept[True], kept


def test_drop_excludes_random_is_deterministic_for_a_fixed_seed():
    """The same inputs and seed drop the same excludes."""
    is_include = _labels(10, 90)
    train, val = _alternating_sides()

    def run(seed: int):
        return _drop(train, val, is_include, random.Random(seed))  # noqa: S311

    assert run(5) == run(5)
    assert run(5).train_ids != run(6).train_ids


def test_drop_excludes_random_keeps_train_and_val_disjoint():
    """Dropping excludes never moves an ID between train and val."""
    is_include = _labels(10, 90)
    train, val = _alternating_sides()
    result = _drop(train, val, is_include, random.Random(2))  # noqa: S311
    assert set(result.train_ids).isdisjoint(result.val_ids)
    assert set(result.train_ids) <= set(train)
    assert set(result.val_ids) <= set(val)


def test_drop_excludes_random_raises_when_excludes_are_fewer_than_the_ratio_needs():
    """Fewer excludes than the ratio needs is an error, not a warning, at any ratio."""
    is_include = _labels(5, 2)
    ids = list(is_include)
    with pytest.raises(SplitsValidationError, match=r"include_ratio 0\.50 needs 5"):
        _drop(ids, ids, is_include, random.Random(0))  # noqa: S311


def test_drop_excludes_random_raises_when_a_side_has_no_includes():
    """A side with no includes cannot be balanced by dropping excludes."""
    is_include = _labels(0, 10)
    with pytest.raises(SplitsValidationError, match="train"):
        _drop(
            list(range(1, 6)),
            list(range(6, 11)),
            is_include,
            random.Random(0),  # noqa: S311
        )


def test_registry_maps_clustered_to_its_balancer():
    """The clustered strategy is registered to the real balancer, not a stub."""
    balancer = get_balancer(BalancingStrategy.DROP_EXCLUDES_CLUSTERED)
    assert balancer is balance_drop_excludes_clustered


def test_clustered_balancer_needs_a_clustering_config():
    """Without its config the clustered balancer fails before any work is done."""
    balancer = get_balancer(BalancingStrategy.DROP_EXCLUDES_CLUSTERED)
    with pytest.raises(TypeError, match="ClusteringConfig"):
        balancer([1], [2], {1: True, 2: False}, random.Random(0), _context())  # noqa: S311


def test_registry_covers_every_strategy():
    """Each strategy value has a balancer."""
    for strategy in BalancingStrategy:
        assert callable(get_balancer(strategy))


def test_registry_rejects_unknown_strategy():
    """An unknown value is a ValueError."""
    with pytest.raises(ValueError, match="Unknown balancing_strategy"):
        get_balancer("nonsense")  # type: ignore[arg-type]


def test_context_defaults_to_the_half_ratio():
    """Code that builds a context without a ratio gets the old equal-counts ratio."""
    context = BalancingContext(texts={}, config=None, workdir=Path("unused"), seed=0)
    assert context.include_ratio == 0.5


# Dataset of the regression tests: IDs 1..90, includes are the IDs with d % 4 == 1.
# The sets below were recorded from the code before include_ratio existed
# (2026-12-09), with random.Random(seed) for seed 42. At ratio 0.5 they must not change.
REGRESSION_IS_INCLUDE = {d: d % 4 == 1 for d in range(1, 91)}
REGRESSION_TRAIN = [
    1, 3, 4, 7, 10, 11, 14, 15, 17, 18, 20, 22, 23, 26, 27, 28, 29, 30,
    31, 32, 33, 34, 35, 36, 37, 38, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49,
    50, 52, 53, 54, 55, 56, 59, 62, 63, 64, 65, 67, 68, 70, 71, 73, 74, 75,
    78, 80, 81, 82, 88, 89,
]  # fmt: skip
REGRESSION_VAL = [
    2, 5, 6, 8, 9, 12, 13, 16, 19, 21, 24, 25, 39, 51, 57, 58, 60, 61,
    66, 69, 72, 76, 77, 79, 83, 84, 85, 86, 87, 90,
]  # fmt: skip
DROP_RANDOM_TRAIN = [
    1, 10, 11, 17, 22, 23, 27, 29, 33, 37, 40, 41, 43, 44, 45, 49, 52, 53,
    54, 63, 65, 68, 73, 75, 81, 89,
]  # fmt: skip
DROP_RANDOM_VAL = [
    2, 5, 8, 9, 13, 19, 21, 24, 25, 39, 57, 61, 66, 69, 76, 77, 83, 84,
    85, 87,
]  # fmt: skip
RESAMPLE_TRAIN = [
    1, 1, 1, 3, 4, 7, 10, 11, 14, 15, 17, 17, 17, 18, 20, 22, 23, 26,
    27, 28, 29, 29, 29, 29, 30, 31, 32, 33, 33, 33, 33, 34, 35, 36, 37, 37,
    37, 37, 38, 40, 41, 41, 41, 41, 42, 43, 44, 45, 45, 45, 45, 46, 47, 48,
    49, 49, 49, 50, 52, 53, 53, 53, 54, 55, 56, 59, 62, 63, 64, 65, 65, 65,
    65, 67, 68, 70, 71, 73, 73, 73, 73, 74, 75, 78, 80, 81, 81, 81, 81, 82,
    88, 89, 89, 89,
]  # fmt: skip
RESAMPLE_VAL = [
    2, 5, 5, 6, 8, 9, 9, 12, 13, 13, 16, 19, 21, 21, 24, 25, 25, 39,
    51, 57, 57, 58, 60, 61, 61, 66, 69, 69, 72, 76, 77, 77, 79, 83, 84, 85,
    85, 86, 87, 90,
]  # fmt: skip


def test_drop_excludes_random_at_half_ratio_matches_the_recorded_sets():
    """At 0.5 the sets are the ones the code made before include_ratio existed."""
    result = balance_drop_excludes_random(
        REGRESSION_TRAIN,
        REGRESSION_VAL,
        REGRESSION_IS_INCLUDE,
        random.Random(42),  # noqa: S311
        _context(0.5),
    )
    assert result.train_ids == DROP_RANDOM_TRAIN
    assert result.val_ids == DROP_RANDOM_VAL


def test_resample_at_half_ratio_matches_the_recorded_sets():
    """At 0.5 the sets are the ones the code made before include_ratio existed."""
    result = balance_resample_includes(
        REGRESSION_TRAIN,
        REGRESSION_VAL,
        REGRESSION_IS_INCLUDE,
        random.Random(42),  # noqa: S311
        _context(0.5),
    )
    assert result.train_ids == RESAMPLE_TRAIN
    assert result.val_ids == RESAMPLE_VAL


def _two_sides(train_inc: int, train_exc: int, val_inc: int, val_exc: int):
    """Build train and val as ID lists, with includes first and excludes after."""
    is_include: dict[int, bool] = {}
    sides: list[list[int]] = []
    next_id = 1
    for n_inc, n_exc in ((train_inc, train_exc), (val_inc, val_exc)):
        ids = list(range(next_id, next_id + n_inc + n_exc))
        is_include.update({d: i < n_inc for i, d in enumerate(ids)})
        sides.append(ids)
        next_id += n_inc + n_exc
    return sides[0], sides[1], is_include


def _share(ids: list[int], is_include: dict[int, bool]) -> tuple[int, int]:
    """Return (includes, excludes) of an ID list."""
    counts = _counts(ids, is_include)
    return counts[True], counts[False]


@pytest.mark.parametrize(
    ("include_ratio", "train_excludes", "val_excludes"),
    [(0.3, 47, 23), (0.7, 9, 4)],
)
def test_drop_excludes_random_reaches_the_ratio_on_each_side(
    include_ratio, train_excludes, val_excludes
):
    """Train keeps 20 includes and val 10; excludes follow the ratio on each side."""
    train, val, is_include = _two_sides(20, 200, 10, 100)
    result = balance_drop_excludes_random(
        train,
        val,
        is_include,
        random.Random(4),  # noqa: S311
        _context(include_ratio),
    )
    assert _share(result.train_ids, is_include) == (20, train_excludes)
    assert _share(result.val_ids, is_include) == (10, val_excludes)
    assert set(result.train_ids).isdisjoint(result.val_ids)


@pytest.mark.parametrize(
    ("include_ratio", "train_includes", "val_includes"),
    [(0.3, 86, 43), (0.7, 467, 234)],
)
def test_resample_reaches_the_ratio_on_each_side(
    include_ratio, train_includes, val_includes
):
    """The include side grows to the fewest includes that reach the ratio."""
    train, val, is_include = _two_sides(20, 200, 10, 100)
    result = balance_resample_includes(
        train,
        val,
        is_include,
        random.Random(4),  # noqa: S311
        _context(include_ratio),
    )
    assert _share(result.train_ids, is_include) == (train_includes, 200)
    assert _share(result.val_ids, is_include) == (val_includes, 100)
    for inc, exc in (
        _share(result.train_ids, is_include),
        _share(result.val_ids, is_include),
    ):
        assert inc / (inc + exc) >= include_ratio


def test_resample_grows_excludes_when_a_side_has_too_many_includes():
    """A side above the ratio keeps its includes and gets more excludes, not fewer."""
    train, val, is_include = _two_sides(50, 10, 10, 100)
    result = balance_resample_includes(
        train,
        val,
        is_include,
        random.Random(4),  # noqa: S311
        _context(0.3),
    )
    # 50 includes at 0.3 need ceil(50 * 70 / 30) = 117 excludes.
    assert _share(result.train_ids, is_include) == (50, 117)
    inc, exc = _share(result.train_ids, is_include)
    assert inc / (inc + exc) <= 0.3


def test_drop_excludes_random_raises_when_the_ratio_needs_more_excludes():
    """A side short of excludes for the ratio fails, rather than staying imbalanced."""
    train, val, is_include = _two_sides(20, 40, 10, 100)
    with pytest.raises(SplitsValidationError, match=r"include_ratio 0\.30 needs 47"):
        balance_drop_excludes_random(
            train,
            val,
            is_include,
            random.Random(4),  # noqa: S311
            _context(0.3),
        )
