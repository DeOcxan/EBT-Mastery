"""The one search of the statistics package: bisection for the argument at which an increasing
function reaches a target, with the upper end of the bracket doubled until it does."""

import math
from collections.abc import Callable

MAX_BISECTIONS = 200
"""Bisection steps at most; the search also stops when the bracket no longer shrinks."""
MAX_DOUBLINGS = 2000
"""Doublings of the upper end at most; ValueError beyond."""


def increasing_root(
    function: Callable[[float], float],
    target: float,
    low: float,
    high: float,
    largest: float | None = None,
) -> float:
    """The argument in (low, ∞), or in (low, `largest`], where the increasing `function` reaches
    `target`: `high` is doubled (at most to `largest`) until function(high) ≥ target, then
    [low, high] is bisected to the resolution of a double.

    ValueError if `high` is not finite or not above max(low, 0) (doubling would not move it
    up), if function(low) ≥ target (the root does not lie above `low`), if function(`largest`)
    < target, if `function` returns a value that is not finite, or if MAX_DOUBLINGS doublings
    do not reach the target (an end that doubles past the largest double is not finite)."""
    if not (math.isfinite(high) and high > max(low, 0.0)):
        raise ValueError(f"the upper end {high} must be finite and above max(low, 0) = "
                         f"{max(low, 0.0)}")  # fmt: skip

    def value(x: float) -> float:
        result = function(x)
        if not math.isfinite(result):
            raise ValueError(f"the function is not finite at {x}: {result}")
        return result

    if value(low) >= target:
        raise ValueError(f"the function reaches {target} already at the lower end {low}")
    doublings = 0
    while value(high) < target:
        if largest is not None and high >= largest:
            raise ValueError(f"the function stays below {target} up to the largest value {largest}")
        if doublings == MAX_DOUBLINGS:
            raise ValueError(f"the function stays below {target} after {doublings} doublings")
        low, high = high, 2.0 * high if largest is None else min(2.0 * high, largest)
        doublings += 1
        if not math.isfinite(high):
            raise ValueError(f"the function stays below {target} up to the largest double")
    for _ in range(MAX_BISECTIONS):
        middle = (low + high) / 2.0
        if middle in (low, high):
            break
        low, high = (middle, high) if value(middle) < target else (low, middle)
    return (low + high) / 2.0
