"""The "not converged" rule of design.md section 4.4.

A family still improving by more than δ at the final mark is reported as not converged. The
improvement is measured over a window at the end of the run, given as a fraction of the run's
FLOPs. δ and the window are both open parts of design.md section 4.9, item 18, to be fixed from
the late-curve noise of the list-fixing pilot, pooled across the families (item 28). The rule has no
precedent in the cited papers; it is this project's own.
"""

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass

from equipoise.statistics import BlindedPooledSd, blinded_pooled_sd

Curve = Sequence[tuple[int, float]]
"""A lower-is-better curve of (training FLOPs, value) pairs, in increasing FLOPs."""


def validation_value(losses: Sequence[float], windows: int, batch: int) -> float:
    """The validation BPC from the per-chunk BPC of a validation record, each chunk weighted by
    its windows (chunks of `batch` windows, the last one shorter): the points of the pilot's and
    the final runs' curves."""
    sizes = [min(batch, windows - start) for start in range(0, windows, batch)]
    return math.fsum(loss * size for loss, size in zip(losses, sizes, strict=True)) / windows


def late_change(curve: Curve, window: float) -> float:
    """The statistic of the "not converged" rule: the value at the last point at or before
    (1 - window) · F, with F the FLOPs of the last point, minus the last value (positive while
    the curve still falls). ValueError for an empty or unordered curve, a window outside (0, 1],
    or no point at or before the window's start."""
    if not curve:
        raise ValueError("the curve is empty")
    if any(b[0] <= a[0] for a, b in itertools.pairwise(curve)):
        raise ValueError("the curve's FLOPs must increase")
    if not 0 < window <= 1:
        raise ValueError("window must lie in (0, 1]")
    last_flops, last_value = curve[-1]
    start = (1 - window) * last_flops
    before = [value for point_flops, value in curve if point_flops <= start]
    if not before:
        raise ValueError(f"no point of the curve at or before {start} FLOPs")
    return before[-1] - last_value


def not_converged(curve: Curve, window: float, delta: float) -> bool:
    """Whether the curve improved by more than `delta` over the last `window` of the run's
    FLOPs: `late_change` compared with `delta`."""
    return late_change(curve, window) > delta


@dataclass(frozen=True)
class LateCurveNoise:
    """The late-curve noise at one window: the blinded pooled standard deviation of
    `late_change` over every run, without family labels (design.md section 4.9, items 18 and
    28)."""

    window: float
    pooled: BlindedPooledSd


def late_curve_noise(curves: Sequence[Curve], windows: Sequence[float]) -> list[LateCurveNoise]:
    """For each window, `blinded_pooled_sd` of the statistic of the "not converged" rule over
    `curves`, one flat sequence of the runs of every family with no labels. δ is a threshold on
    that statistic, so its spread across runs is the scale δ is read against."""
    return [
        LateCurveNoise(window, blinded_pooled_sd([late_change(curve, window) for curve in curves]))
        for window in windows
    ]
