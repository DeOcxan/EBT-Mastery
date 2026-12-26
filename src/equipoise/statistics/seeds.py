"""Mean and confidence interval over seeds (questions.md), as in v1.0."""

import math
from collections.abc import Sequence

from equipoise.statistics.student_t import student_t_quantile


def mean(values: Sequence[float]) -> float:
    """The arithmetic mean."""
    return sum(values) / len(values)


def sample_variance(values: Sequence[float]) -> float:
    """The sample variance (divisor n - 1), with the arithmetic of v1.0; values need n ≥ 2."""
    centre = mean(values)
    return sum((v - centre) ** 2 for v in values) / (len(values) - 1)


def sample_std(values: Sequence[float]) -> float:
    """The sample standard deviation (divisor n - 1); 0 for fewer than two values."""
    if len(values) < 2:
        return 0.0
    return math.sqrt(sample_variance(values))


def mean_interval(values: Sequence[float], confidence: float = 0.95) -> tuple[float, float]:
    """Mean and half-width of the two-sided t confidence interval of the mean.

    The half-width is t_{(1+confidence)/2, n-1} · s / √n, with s the sample standard deviation.
    """
    n = len(values)
    if n < 2:
        raise ValueError("at least two values are needed for an interval")
    centre = mean(values)
    variance = sample_variance(values)
    t = student_t_quantile((1 + confidence) / 2, n - 1)
    return centre, t * math.sqrt(variance / n)
