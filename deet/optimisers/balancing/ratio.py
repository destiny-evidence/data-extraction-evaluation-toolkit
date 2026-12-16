"""
Integer maths for the include ratio of the balancing strategies.

``include_ratio`` is the share INCLUDES / ALL that a balancing strategy aims for on
each side (train and val). It is held as an integer percent ``p`` so that the
rounding is exact: float ``ceil`` would give wrong answers for values such as
``0.3 * 7 / 0.7`` (3.0000000000000004). At ``include_ratio=0.5`` every function here
returns the count that the balancing strategies used before 2026-12-09.
"""

# The ratio used before include_ratio existed (equal counts of includes and excludes).
DEFAULT_INCLUDE_RATIO = 0.5


def percent(include_ratio: float) -> int:
    """Return the include ratio as an integer percent, e.g. 0.3 -> 30."""
    return round(include_ratio * 100)


def _ceil_div(numerator: int, denominator: int) -> int:
    """Return ``numerator / denominator`` rounded up, for positive integers."""
    return -(-numerator // denominator)


def target_excludes(n_inc: int, include_ratio: float) -> int:
    """
    Return the number of excludes that makes ``n_inc`` includes the given share.

    Rounded half up. At 50 percent this is ``n_inc``.
    """
    p = percent(include_ratio)
    return (2 * n_inc * (100 - p) + p) // (2 * p)


def needed_includes(n_exc: int, include_ratio: float) -> int:
    """
    Return the number of includes that makes ``n_exc`` excludes the given share.

    Rounded half up. At 50 percent this is ``n_exc``.
    """
    p = percent(include_ratio)
    return (2 * n_exc * p + (100 - p)) // (2 * (100 - p))


def ceil_includes(n_exc: int, include_ratio: float) -> int:
    """
    Return the fewest includes whose share of ``n_exc`` excludes is at least the ratio.

    Rounded up, so the share is never below the ratio.
    """
    p = percent(include_ratio)
    return _ceil_div(p * n_exc, 100 - p)


def ceil_excludes(n_inc: int, include_ratio: float) -> int:
    """
    Return the fewest excludes that keep the include share at most the ratio.

    ``n_inc`` is the number of includes. Rounded up, so the share is never above the
    ratio.
    """
    p = percent(include_ratio)
    return _ceil_div(n_inc * (100 - p), p)


def folder_suffix(include_ratio: float) -> str:
    """Return the folder-name part for the ratio, e.g. 0.5 -> ``r0.50``."""
    return f"r{include_ratio:.2f}"
