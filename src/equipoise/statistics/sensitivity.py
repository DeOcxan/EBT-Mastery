"""The sensitivity of the C1 conclusions to the FLOP rule (method.md section 22.5; design.md
section 4.9, item 4): the value at a budget between two cooled-down endpoints, and the cost
multiplier at which a conclusion changes.

`log_flop_interpolation` interpolates linearly in log FLOPs between the two neighbouring
cooled-down endpoints and never extrapolates: a budget outside them is not measured (None).
`tipping_point` finds, in each direction from the multiplier 1, the multiplier at which a
conclusion first differs from the one at 1: the grid is walked outward from 1, and between the
last grid multiplier with the conclusion at 1 and the first with another defined conclusion the
change is bisected in log multiplier to `resolution`, each evaluation a full recomputation
(`compare`). An undefined conclusion (not measured, too few seeds) is no change: it stops the
walk, and the conclusion is measured only up to the multiplier before it.

The module is not exported from `equipoise.statistics`: import it as
`equipoise.statistics.sensitivity`, so that the v1.0 code, which imports the package, keeps its
code fingerprint.
"""

import itertools
import math
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass


def log_flop_interpolation(
    marks: Sequence[float], values: Sequence[float], flops: float
) -> float | None:
    """The value at `flops` by linear interpolation in ln FLOPs between the two neighbouring
    marks of `marks` (increasing FLOPs of cooled-down endpoints, with `values` at them): at a
    mark its value exactly; None outside [marks[0], marks[-1]], where nothing is extrapolated.
    ValueError for unequal lengths, no mark, marks not strictly increasing, a mark or `flops`
    that is not positive and finite, or a value that is not finite."""
    if len(marks) != len(values):
        raise ValueError(f"{len(marks)} marks and {len(values)} values")
    if not marks:
        raise ValueError("no mark to interpolate between")
    for flop in (*marks, flops):
        if not (math.isfinite(flop) and flop > 0):
            raise ValueError(f"FLOPs must be positive and finite, not {flop}")
    if any(b <= a for a, b in itertools.pairwise(marks)):
        raise ValueError(f"the marks are not strictly increasing: {list(marks)}")
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f"a value is not finite: {list(values)}")
    if flops < marks[0] or flops > marks[-1]:
        return None
    for index, mark in enumerate(marks):
        if flops == mark:
            return values[index]
    upper = next(index for index, mark in enumerate(marks) if mark > flops)
    low, high = marks[upper - 1], marks[upper]
    share = (math.log(flops) - math.log(low)) / (math.log(high) - math.log(low))
    return values[upper - 1] + (values[upper] - values[upper - 1]) * share


RESOLUTION = 1e-3
"""The default resolution of a tipping point, in natural-log multiplier (about 0.1%)."""


@dataclass(frozen=True)
class Change:
    """Where the conclusion first changes in one direction from the multiplier 1."""

    at: float | None
    """The multiplier nearest 1 known to give another defined conclusion than at 1, within the
    resolution of the bisection; None if the walk met none."""
    measured_to: float | None
    """Where an undefined conclusion stopped the search: the last multiplier with the conclusion
    at 1 before it. On the grid, the conclusion is measured only up to here and `at` is None;
    inside a bisection, the change lies between here and `at`. None if no undefined conclusion
    was met."""


@dataclass(frozen=True)
class TippingPoint:
    """The change of the conclusion in each direction from 1."""

    below: Change
    above: Change
    conclusions: dict
    """The conclusion at each multiplier of the grid, None where undefined."""
    resolution: float
    """The bisection's resolution, in ln multiplier."""


def tipping_point(
    compare: Callable[[float], Hashable | None],
    multipliers: Sequence[float],
    resolution: float = RESOLUTION,
) -> TippingPoint:
    """The tipping points of `compare` (the conclusion at a cost multiplier, recomputed in full
    at each call; None where it is undefined) over the grid `multipliers`, which must be sorted,
    positive, without duplicates and contain 1, where the conclusion must be defined.

    In each direction the grid is walked outward from 1. An undefined conclusion is no change of
    conclusion: the walk stops there, and the conclusion is measured only up to the multiplier
    before it. At the first grid multiplier with another defined conclusion, the change is
    bisected in ln multiplier between it and the previous grid multiplier, to `resolution`; the
    bisection stays between two defined, different conclusions, and an undefined one at a
    bisection point stops it there. ValueError for a grid that breaks these conditions, a
    resolution that is not positive, or no conclusion at 1."""
    grid = list(multipliers)
    if 1 not in grid:
        raise ValueError(f"the multipliers {grid} do not contain 1")
    if any(not (math.isfinite(m) and m > 0) for m in grid):
        raise ValueError(f"the multipliers must be positive and finite: {grid}")
    if any(b <= a for a, b in itertools.pairwise(grid)):
        raise ValueError(f"the multipliers must be sorted without duplicates: {grid}")
    if not resolution > 0:
        raise ValueError(f"the resolution must be positive, not {resolution}")
    conclusions = {multiplier: compare(multiplier) for multiplier in grid}
    reference = conclusions[1]
    if reference is None:
        raise ValueError("the conclusion at the multiplier 1 is undefined: no tipping point")
    centre = grid.index(1)

    def outward(order: list[float]) -> Change:
        inside = 1.0
        for multiplier in order:
            if conclusions[multiplier] is None:
                return Change(None, inside)
            if conclusions[multiplier] != reference:
                return bisect(compare, reference, inside, multiplier, resolution)
            inside = multiplier
        return Change(None, None)

    return TippingPoint(
        outward(grid[:centre][::-1]), outward(grid[centre + 1 :]), conclusions, resolution
    )


def bisect(
    compare: Callable[[float], Hashable | None],
    reference: Hashable,
    inside: float,
    outside: float,
    resolution: float,
) -> Change:
    """The change between `inside` (whose conclusion is `reference`) and `outside` (whose
    conclusion is defined and another), bisected in ln multiplier to `resolution`: the multiplier
    nearest `inside` known to differ. An undefined conclusion at a bisection point stops it, and
    the change is known to lie between the last multiplier with `reference` and that one."""
    low, high = math.log(inside), math.log(outside)
    while abs(high - low) > resolution:
        middle = (low + high) / 2
        found = compare(math.exp(middle))
        if found is None:
            return Change(math.exp(high), math.exp(low))
        if found == reference:
            low = middle
        else:
            high = middle
    return Change(math.exp(high), None)
