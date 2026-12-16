"""Metric lookup for the optimiser: registry names and import paths."""

import pytest

from deet.optimisers.metrics import (
    METRIC_REGISTRY,
    exact_match_metric,
    get_metric,
)


def test_registry_name_still_resolves():
    """Registry names return the registered function unchanged."""
    assert get_metric("exact_match") is METRIC_REGISTRY["exact_match"]


def test_import_path_resolves_to_function():
    """An import path returns the named function."""
    metric = get_metric("deet.optimisers.metrics:exact_match_metric")
    assert metric is exact_match_metric


def test_unknown_name_without_colon_is_rejected():
    """A name that is neither registered nor an import path raises."""
    with pytest.raises(ValueError, match="Unknown metric"):
        get_metric("does_not_exist")


def test_name_with_two_colons_is_rejected():
    """More than one colon is not a valid import path."""
    with pytest.raises(ValueError, match="Unknown metric"):
        get_metric("a:b:c")


def test_bad_module_raises_value_error():
    """A module that cannot be imported raises ValueError."""
    with pytest.raises(ValueError, match="Cannot import metric module"):
        get_metric("no_such_package_xyz.module:fn")


def test_missing_attribute_raises_value_error():
    """A missing attribute raises ValueError."""
    with pytest.raises(ValueError, match="has no attribute"):
        get_metric("deet.optimisers.metrics:no_such_function")


def test_non_callable_attribute_raises_value_error():
    """An attribute that is not callable raises ValueError."""
    with pytest.raises(ValueError, match="not callable"):
        get_metric("deet.optimisers.metrics:METRIC_REGISTRY")
