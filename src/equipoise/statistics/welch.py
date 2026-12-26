"""Welch's unequal-variance comparison of two families (method.md section 24.4; design.md
section 4.5).

For values a (n_a runs) and b (n_b runs) with sample variances s_a², s_b² (divisor n - 1): the
difference D = mean(a) - mean(b), its standard error SE = sqrt(s_a²/n_a + s_b²/n_b), the
Welch–Satterthwaite degrees of freedom ν = SE⁴ / ((s_a²/n_a)²/(n_a - 1) + (s_b²/n_b)²/(n_b - 1)),
t = D / SE and the two-sided p-value 2 P(T_ν > |t|). The interval at level 1 - α is
D ± t_{1-α/2, ν} · SE; the Bonferroni interval of a family of m tests is the one at α = 0.05 / m.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

from equipoise.statistics.multiplicity import FAMILY_ALPHA
from equipoise.statistics.seeds import mean, sample_variance
from equipoise.statistics.student_t import student_t_ppf, student_t_sf


@dataclass(frozen=True)
class WelchDifference:
    difference: float
    """mean(a) - mean(b)."""
    standard_error: float
    degrees_of_freedom: float | None
    """None when both groups are constant (standard error 0)."""
    t: float | None
    p_value: float | None
    """Two-sided; None when the standard error is 0."""
    sizes: tuple[int, int]


def moments(values: Sequence[float]) -> tuple[int, float, float]:
    """n, the mean and the sample variance (divisor n - 1); ValueError below 2 values."""
    if len(values) < 2:
        raise ValueError("each group needs at least 2 values")
    return len(values), mean(values), sample_variance(values)


def welch_difference(a: Sequence[float], b: Sequence[float]) -> WelchDifference:
    """Welch's test of mean(a) = mean(b)."""
    (na, ma, va), (nb, mb, vb) = moments(a), moments(b)
    qa, qb = va / na, vb / nb
    se = math.sqrt(qa + qb)
    difference = ma - mb
    if se == 0:
        return WelchDifference(difference, 0.0, None, None, None, (na, nb))
    df = (qa + qb) ** 2 / (qa**2 / (na - 1) + qb**2 / (nb - 1))
    t = difference / se
    p = min(1.0, 2.0 * student_t_sf(abs(t), df))
    return WelchDifference(difference, se, df, t, p, (na, nb))


@dataclass(frozen=True)
class Interval:
    low: float
    high: float
    level: float
    """1 - α."""
    difference: float
    standard_error: float
    degrees_of_freedom: float | None


def welch_interval(a: Sequence[float], b: Sequence[float], alpha: float) -> Interval:
    """The two-sided Welch interval of mean(a) - mean(b) at level 1 - `alpha`; a single point
    when both groups are constant."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    test = welch_difference(a, b)
    if test.degrees_of_freedom is None:
        half = 0.0
    else:
        half = student_t_ppf(1.0 - alpha / 2.0, test.degrees_of_freedom) * test.standard_error
    return Interval(
        test.difference - half,
        test.difference + half,
        1.0 - alpha,
        test.difference,
        test.standard_error,
        test.degrees_of_freedom,
    )


def bonferroni_interval(a: Sequence[float], b: Sequence[float], m: int) -> Interval:
    """The two-sided Welch interval at level 1 - 0.05 / m for a family of m tests."""
    if m < 1:
        raise ValueError("a family has at least one test")
    return welch_interval(a, b, FAMILY_ALPHA / m)
