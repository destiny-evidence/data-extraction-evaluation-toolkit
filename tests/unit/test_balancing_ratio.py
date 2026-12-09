"""Integer maths of the include ratio: identity at 0.5, other ratios, exact ceilings."""

import pytest

from deet.optimisers.balancing.ratio import (
    ceil_excludes,
    ceil_includes,
    folder_suffix,
    needed_includes,
    percent,
    target_excludes,
)


@pytest.mark.parametrize("n", range(200))
def test_half_ratio_is_the_identity(n):
    """At 0.5 every count maps to itself, so the default sets do not change."""
    assert target_excludes(n, 0.5) == n
    assert needed_includes(n, 0.5) == n
    assert ceil_includes(n, 0.5) == n
    assert ceil_excludes(n, 0.5) == n


def test_percent_is_exact_for_two_decimal_ratios():
    """Float error in r * 100 is removed by rounding to a whole percent."""
    assert percent(0.3) == 30
    assert percent(0.07) == 7
    assert percent(0.5) == 50


def test_ratio_30_target_excludes_round_half_up():
    """3 includes want exactly 7 excludes; 1 include wants 2.33, which rounds to 2."""
    assert target_excludes(3, 0.3) == 7
    assert target_excludes(1, 0.3) == 2


def test_ratio_30_needed_includes_round_half_up():
    """7 excludes want exactly 3 includes; 1 exclude wants 0.43, which rounds to 0."""
    assert needed_includes(7, 0.3) == 3
    assert needed_includes(1, 0.3) == 0


def test_ratio_30_ceilings():
    """The ceiling versions never fall short of the ratio."""
    assert ceil_excludes(3, 0.3) == 7
    assert ceil_excludes(1, 0.3) == 3
    assert ceil_includes(1, 0.3) == 1


def test_ratio_70_is_the_mirror_of_30():
    """At 70 percent the roles of includes and excludes swap."""
    assert target_excludes(7, 0.7) == 3
    assert needed_includes(3, 0.7) == 7
    assert ceil_includes(3, 0.7) == 7
    assert ceil_excludes(7, 0.7) == 3


def test_ceil_includes_is_exact_where_float_division_is_not():
    """0.3 * 7 / 0.7 is exactly 3, but in floats it comes out just above 3."""
    assert 0.3 * 7 / 0.7 > 3  # the float trap that the integer maths avoids
    assert ceil_includes(7, 0.3) == 3


@pytest.mark.parametrize("percent_value", [5, 20, 30, 33, 50, 70, 95])
def test_ceilings_are_the_smallest_counts_on_the_right_side(percent_value):
    """Each ceiling reaches the ratio (or stays under it) and one less does not."""
    r = percent_value / 100
    for n in range(1, 60):
        inc = ceil_includes(n, r)
        assert 100 * inc >= percent_value * (inc + n)
        assert 100 * (inc - 1) < percent_value * (inc - 1 + n)

        exc = ceil_excludes(n, r)
        assert 100 * n <= percent_value * (n + exc)
        assert 100 * n > percent_value * (n + exc - 1)


def test_folder_suffix_has_two_decimals():
    """The folder name carries the ratio with two decimals."""
    assert folder_suffix(0.5) == "r0.50"
    assert folder_suffix(0.3) == "r0.30"
    assert folder_suffix(0.07) == "r0.07"
