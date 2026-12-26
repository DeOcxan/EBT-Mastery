"""Per-seed summaries that the v1.1 report tests (design.md section 4.9, items 17, 29 and 30):
C2's normalized area under quality against log inference FLOPs, C7's learning-rate sensitivity
and W2's perplexity improvement.

W2 (item 29). [EBT] reports its gain from thinking as a percent improvement of perplexity
(Figure 6(a): "as much as 29%"); the perplexity of a character model is 2^BPC, so the
improvement from 1 to 4 steps is 1 − 2^BPC₄ / 2^BPC₁ = 1 − 2^(BPC₄ − BPC₁).

C2 (item 30). The precedent is the area under the learning curve of the ChaLearn AutoDL challenge
[AutoDL] (section 2.3, equations 1 and 2): the score integrated over a log-transformed time
normalized to [0, 1]. Applying it to inference FLOPs is this project's, and so are the interval,
the interpolation and the absence of extrapolation: for a curve of measured points (x_j, y_j),
x the natural log of the inference FLOPs per character at a knob value and y the quality there,
the area over [low, high] is the integral of the linear interpolation of y in x divided by
high − low, so that it is a mean quality in the metric's own units. [low, high] is the range
common to every curve compared (`common_range`); a curve that does not cover it is refused, and
no curve is extrapolated.

C7 (item 17). The learning-rate sensitivity of [Wortsman] (section 2.2): with ℓ(η) the loss after
training at the learning rate η of the grid, ℓ* = min_η ℓ(η) the loss at the best one and ℓ0 the
loss at initialization, E_η[min(ℓ(η), ℓ0) − ℓ*], the expectation the mean over the grid. A run
that diverged has no loss; it contributes ℓ0 (this project's rule: dropping it would hide the
instability C7 asks about), as ℓ(η) and so in ℓ*. When every run diverged there is no
sensitivity: ℓ* = ℓ0 would score the seed 0, the best value, so it is undefined (None; owner,
2026-11-29).
"""

import itertools
import math
from collections.abc import Sequence


def common_range(curves: Sequence[Sequence[tuple[float, float]]]) -> tuple[float, float] | None:
    """[the largest smallest x, the smallest largest x] over `curves`, each of points (x, y);
    None without a curve or when that interval is empty or a single point."""
    if not curves or any(not curve for curve in curves):
        return None
    low = max(min(x for x, _ in curve) for curve in curves)
    high = min(max(x for x, _ in curve) for curve in curves)
    return (low, high) if high > low else None


def normalized_area(points: Sequence[tuple[float, float]], low: float, high: float) -> float:
    """The integral over [low, high] of the linear interpolation of the points (x, y), divided
    by high − low. ValueError for two points at one x, a non-finite value, low ≥ high, or an
    interval the points do not cover (no extrapolation)."""
    if not low < high:
        raise ValueError("the interval needs low < high")
    ordered = sorted(points)
    xs = [x for x, _ in ordered]
    if any(not (math.isfinite(x) and math.isfinite(y)) for x, y in ordered):
        raise ValueError("the points must be finite")
    if len(set(xs)) != len(xs):
        raise ValueError("two points share one x")
    if not ordered or xs[0] > low or xs[-1] < high:
        raise ValueError(f"the points cover [{xs[0] if xs else None}, {xs[-1] if xs else None}], "
                         f"not [{low}, {high}]: no extrapolation")  # fmt: skip

    def at(x: float, left: tuple[float, float], right: tuple[float, float]) -> float:
        (x0, y0), (x1, y1) = left, right
        return y0 + (y1 - y0) * (x - x0) / (x1 - x0)

    pieces = []
    for left, right in itertools.pairwise(ordered):
        start, end = max(left[0], low), min(right[0], high)
        if end <= start:
            continue
        pieces.append((end - start) * (at(start, left, right) + at(end, left, right)) / 2.0)
    return math.fsum(pieces) / (high - low)


def lr_sensitivity(losses: Sequence[float | None], initial: float) -> float | None:
    """[Wortsman]'s sensitivity over the grid: `losses` one per learning rate, None for a run that
    diverged (it contributes `initial`, ℓ0); the mean of min(ℓ, ℓ0) − ℓ*, ℓ* the smallest
    loss; None when every run diverged. ValueError without a loss or for a non-finite value."""
    if not losses:
        raise ValueError("the grid has at least one learning rate")
    if not math.isfinite(initial):
        raise ValueError("the loss at initialization must be finite")
    if all(loss is None for loss in losses):
        return None
    values = [initial if loss is None else loss for loss in losses]
    if any(not math.isfinite(value) for value in values):
        raise ValueError("a run that did not diverge has a finite loss")
    best = min(values)
    return math.fsum(min(value, initial) - best for value in values) / len(values)


def perplexity_improvement(bpc_before: float, bpc_after: float) -> float:
    """1 − 2^(after − before): the relative fall of the perplexity 2^BPC, positive when the
    BPC falls."""
    return 1.0 - 2.0 ** (bpc_after - bpc_before)
