"""Equivalence by two one-sided tests with Welch statistics (method.md section 24.4; design.md
section 4.5) [Lakens].

With D, SE and ν of `welch.welch_difference` and the bound B > 0 (the practical floor, a required
argument): the test of D ≤ -B has p_lower = P(T_ν > (D + B) / SE), the test of D ≥ B has
p_upper = P(T_ν < (D - B) / SE), and the equivalence p-value is the larger of the two. Within a
question these p-values take Holm's correction like the superiority tests. Interval form: at
α' = 0.05 / m both one-sided tests reject exactly when the Welch interval at level 1 - 2α' lies
inside (-B, B).
"""

from collections.abc import Sequence
from dataclasses import dataclass

from equipoise.statistics.student_t import student_t_sf
from equipoise.statistics.welch import welch_difference


@dataclass(frozen=True)
class Equivalence:
    bound: float
    difference: float
    standard_error: float
    degrees_of_freedom: float | None
    p_lower: float | None
    """The test of difference ≤ -bound; None when the standard error is 0."""
    p_upper: float | None
    """The test of difference ≥ bound."""
    p_value: float | None
    """The larger of the two; None when the standard error is 0."""


def tost(a: Sequence[float], b: Sequence[float], bound: float) -> Equivalence:
    """Two one-sided Welch tests of mean(a) - mean(b) against ±`bound`."""
    if not bound > 0:
        raise ValueError("the equivalence bound must be positive")
    test = welch_difference(a, b)
    d, se, df = test.difference, test.standard_error, test.degrees_of_freedom
    if df is None:
        return Equivalence(bound, d, se, None, None, None, None)
    p_lower = student_t_sf((d + bound) / se, df)
    p_upper = student_t_sf((bound - d) / se, df)
    return Equivalence(bound, d, se, df, p_lower, p_upper, max(p_lower, p_upper))
