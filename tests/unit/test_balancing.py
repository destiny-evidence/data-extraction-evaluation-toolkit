"""Balancing strategies for the optimiser train and val sets."""

import random
from collections import Counter
from pathlib import Path

import pytest
from loguru import logger

from deet.data_models.enums import BalancingStrategy
from deet.exceptions import SplitsValidationError
from deet.optimisers.balancing import BalancingContext, get_balancer
from deet.optimisers.balancing.drop_excludes_clustered import (
    balance_drop_excludes_clustered,
)
from deet.optimisers.balancing.drop_excludes_random import (
    balance_drop_excludes_random,
)
from deet.optimisers.balancing.unbalanced import balance_none


def _context() -> BalancingContext:
    """Return a context for strategies that need no texts or config."""
    return BalancingContext(texts={}, config=None, workdir=Path("unused"), seed=0)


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


def test_drop_excludes_random_warns_and_keeps_all_excludes_when_fewer():
    """With fewer excludes than includes, all excludes stay and a warning is logged."""
    is_include = _labels(5, 2)
    ids = list(is_include)
    messages: list[str] = []
    handle = logger.add(lambda m: messages.append(m.record["message"]), level="WARNING")
    try:
        result = _drop(ids, ids, is_include, random.Random(0))  # noqa: S311
    finally:
        logger.remove(handle)

    assert _counts(result.train_ids, is_include)[False] == 2
    assert any("stays imbalanced" in m for m in messages), messages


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
