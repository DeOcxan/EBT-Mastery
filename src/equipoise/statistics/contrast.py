"""A linear contrast of independent groups with Welch–Satterthwaite degrees of freedom, which
the report uses as the one-sample test of W2 to W5 (design.md section 4.9, item 29; method.md
section 24.4). Welch's difference of two groups is the contrast (1, −1); the
report keeps `welch.welch_difference` for it, unchanged.

For groups x_1, …, x_k (n_i values, sample variances s_i², divisor n − 1) and coefficients c_i:
the estimate L = Σ c_i mean(x_i), its standard error SE = √(Σ q_i) with q_i = c_i² s_i² / n_i,
the Satterthwaite degrees of freedom ν = (Σ q_i)² / Σ (q_i² / (n_i − 1)), t = L / SE and the
two-sided p-value 2 P(T_ν > |t|). One group with c = 1 is the one-sample t-test of mean(x) = 0
(ν = n − 1). The interval at level 1 − α is L ± t_{1−α/2, ν} SE, and the equivalence p-value
within ± a bound B is the larger of P(T_ν > (L + B) / SE) and P(T_ν > (B − L) / SE), as `tost`
computes for two groups.

Power under the planning assumption of section 24.5, extended to k groups: equal sizes n and a
common standard deviation σ, so a standardized contrast d = L / σ has the noncentrality
δ = d √n / √(Σ c_i²) and ν = (Σ c_i²)² (n − 1) / Σ c_i⁴; for (1, −1) these are Welch's
δ = d √(n/2) and 2n − 2 (`power.power_welch`), for one group d √n and n − 1.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

from equipoise.statistics.equivalence import Equivalence
from equipoise.statistics.multiplicity import FAMILY_ALPHA
from equipoise.statistics.power import two_sided_t_power
from equipoise.statistics.search import increasing_root
from equipoise.statistics.student_t import student_t_ppf, student_t_sf
from equipoise.statistics.welch import Interval, moments

ONE_SAMPLE = (1.0,)
"""The coefficients of the one-sample test of a mean against 0."""


@dataclass(frozen=True)
class Contrast:
    coefficients: tuple[float, ...]
    estimate: float
    """Σ c_i mean(x_i)."""
    standard_error: float
    degrees_of_freedom: float | None
    """None when every group is constant (standard error 0)."""
    t: float | None
    p_value: float | None
    """Two-sided; None when the standard error is 0."""
    sizes: tuple[int, ...]


def check_coefficients(samples: Sequence[Sequence[float]], coefficients: Sequence[float]) -> None:
    if not samples or len(samples) != len(coefficients):
        raise ValueError("one coefficient per group, and at least one group")
    if any(c == 0 for c in coefficients):
        raise ValueError("a group with coefficient 0 belongs to no contrast")


def linear_contrast(samples: Sequence[Sequence[float]], coefficients: Sequence[float]) -> Contrast:
    """The test of Σ c_i mean(x_i) = 0; ValueError below 2 values in a group."""
    check_coefficients(samples, coefficients)
    found = [moments(values) for values in samples]
    estimate = math.fsum(c * mean for c, (_, mean, _) in zip(coefficients, found, strict=True))
    shares = [c * c * variance / n for c, (n, _, variance) in zip(coefficients, found, strict=True)]
    total = math.fsum(shares)
    sizes = tuple(n for n, _, _ in found)
    coefficients = tuple(float(c) for c in coefficients)
    if total == 0:
        return Contrast(coefficients, estimate, 0.0, None, None, None, sizes)
    se = math.sqrt(total)
    df = total**2 / math.fsum(q * q / (n - 1) for q, n in zip(shares, sizes, strict=True))
    t = estimate / se
    p = min(1.0, 2.0 * student_t_sf(abs(t), df))
    return Contrast(coefficients, estimate, se, df, t, p, sizes)


def contrast_interval(
    samples: Sequence[Sequence[float]], coefficients: Sequence[float], alpha: float
) -> Interval:
    """The two-sided interval of the contrast at level 1 − `alpha`; a single point when every
    group is constant."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    test = linear_contrast(samples, coefficients)
    df = test.degrees_of_freedom
    half = 0.0 if df is None else student_t_ppf(1.0 - alpha / 2.0, df) * test.standard_error
    return Interval(test.estimate - half, test.estimate + half, 1.0 - alpha, test.estimate,
                    test.standard_error, df)  # fmt: skip


def bonferroni_contrast_interval(
    samples: Sequence[Sequence[float]], coefficients: Sequence[float], m: int
) -> Interval:
    """The interval at level 1 − 0.05 / m for a family of m tests."""
    if m < 1:
        raise ValueError("a family has at least one test")
    return contrast_interval(samples, coefficients, FAMILY_ALPHA / m)


def contrast_tost(
    samples: Sequence[Sequence[float]], coefficients: Sequence[float], bound: float
) -> Equivalence:
    """Two one-sided tests of the contrast against ±`bound`."""
    if not bound > 0:
        raise ValueError("the equivalence bound must be positive")
    test = linear_contrast(samples, coefficients)
    estimate, se, df = test.estimate, test.standard_error, test.degrees_of_freedom
    if df is None:
        return Equivalence(bound, estimate, se, None, None, None, None)
    p_lower = student_t_sf((estimate + bound) / se, df)
    p_upper = student_t_sf((bound - estimate) / se, df)
    return Equivalence(bound, estimate, se, df, p_lower, p_upper, max(p_lower, p_upper))


def planning(n: int, coefficients: Sequence[float]) -> tuple[float, float]:
    """The degrees of freedom and the factor of d in the noncentrality, under the planning
    assumption (module docstring)."""
    squares = math.fsum(c * c for c in coefficients)
    fourth = math.fsum(c**4 for c in coefficients)
    return squares * squares * (n - 1) / fourth, math.sqrt(n / squares)


def power_contrast(d: float, n: int, alpha: float, coefficients: Sequence[float]) -> float:
    """The power of the two-sided contrast test at `alpha` for a standardized contrast `d` with n
    values per group, under the planning assumption."""
    if n < 2 or not 0.0 < alpha < 1.0 or not coefficients:
        raise ValueError("n ≥ 2, alpha in (0, 1) and at least one coefficient")
    df, factor = planning(n, coefficients)
    return two_sided_t_power(df, d * factor, alpha)


def detectable_contrast(n: int, m: int, power: float, coefficients: Sequence[float]) -> float:
    """The standardized contrast that the test detects with `power` at α = 0.05 / m and n values
    per group, by the search of `power.detectable_effect`."""
    if not 0.0 < power < 1.0 or m < 1:
        raise ValueError("power in (0, 1) and m ≥ 1")
    alpha = FAMILY_ALPHA / m
    return increasing_root(lambda d: power_contrast(d, n, alpha, coefficients), power, 0.0, 1.0)
