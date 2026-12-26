"""Power of Welch's test and the number of seeds (method.md sections 24.1, 24.2 and 24.5).

Planning assumption, stated: equal variances and equal sizes n per family, so Welch's
degrees of freedom are 2n - 2 and a standardized difference d (difference of the means over the
common standard deviation) gives the noncentrality δ = d √(n/2). The power of the two-sided test
at α is P(T > c) + P(T < -c) for T noncentral t with 2n - 2 degrees of freedom and noncentrality
δ, c = t_{1-α/2, 2n-2}.

The noncentral t distribution function is the series of algorithm AS 243 (Lenth 1989): for
t ≥ 0, with x = t² / (t² + ν), b = ν/2 and μ = δ²/2,

    P(T ≤ t) = Φ(-δ) + Σ_j [p_j I_x(j + 1/2, b) + q_j I_x(j + 1, b)],
    p_j = e^(-μ) μ^j / (2 j!),  q_j = δ e^(-μ) μ^j / (2 √2 Γ(j + 3/2)),

and for t < 0 the complement at (-t, -δ). AS 243 sums from j = 0, where p_0 = e^(-μ)/2
underflows beyond μ = 745. Here the sum starts at the mode of the Poisson weights, j = ⌊μ⌋, and
runs outward in both directions (as Benton and Krishnamoorthy 2003 do): the weights and the
incomplete beta steps g_a = x^a (1 - x)^b / (a B(a, b)) are carried as logarithms, with
I_x(a + 1, b) = I_x(a, b) - g_a, so no weight underflows whatever δ. Each direction stops once
its terms can no longer reach RELATIVE_STOP of the sum: below the mode the remaining terms are
bounded by their weights, above it by their weights times the current I_x, which only falls.
Against the same series in mpmath at 30 digits, for ν in {1, 2, 8, 60} and t in {±0.7, ±4.3,
±76.4, ±400}, the largest absolute difference is 7.7e-13 for |δ| ≤ 37.4, 3.1e-12 for |δ| ≤ 100
and 6.1e-11 for |δ| ≤ 400 (measured on 27 November 2026): the logarithms of the weights at the
mode, through lgamma of arguments near μ, set this floor, which grows with μ. It reproduces Table
2 of Benton and Krishnamoorthy (2003) to 3.4e-13.

`two_sided_t_power` returns 1 without the series only where a bound in ν proves the power within
POWER_ONE_BOUND of 1: with T = (Z + δ) / √(V/ν), V chi-square with ν degrees of freedom, and
δ > 0, 1 - power ≤ P(T ≤ c) ≤ P(Z ≤ -δ/2) + P(V ≥ ν (δ / 2c)²), and the chi-square tail is at
most (u e^(1 - u))^(ν/2) for u = (δ / 2c)² > 1 (Chernoff); for δ < 0 the same with |δ|.
"""

import math
from dataclasses import dataclass

from equipoise.statistics.multiplicity import FAMILY_ALPHA
from equipoise.statistics.search import increasing_root
from equipoise.statistics.student_t import incomplete_beta, student_t_ppf

RELATIVE_STOP = 1e-17
"""Each direction of the series stops when its terms fall below this fraction of the sum."""
MAX_TERMS = 1_000_000
"""The most terms of the series; ArithmeticError beyond."""
POWER_ONE_BOUND = 1e-15
"""The power is returned as 1 only when the bound proves it within this of 1."""


def normal_sf(x: float) -> float:
    """P(Z > x) for a standard normal Z."""
    return 0.5 * math.erfc(x / math.sqrt(2.0))


def _series(x: float, b: float, delta: float, total: float) -> float:
    """`total` plus Σ_j [p_j I_x(j + 1/2, b) + q_j I_x(j + 1, b)], summed outward from the mode
    of the Poisson weights (module docstring); 0 < x < 1."""
    mu = delta * delta / 2.0
    if mu == 0.0:
        return total + 0.5 * incomplete_beta(x, 0.5, b)
    log_x, log_1mx, log_mu = math.log(x), math.log1p(-x), math.log(mu)
    log_q_factor = math.log(abs(delta)) - 1.5 * math.log(2.0)
    sign = 1.0 if delta > 0 else -1.0

    def log_weights(j: int) -> tuple[float, float]:
        common = -mu + j * log_mu
        return (common - math.log(2.0) - math.lgamma(j + 1.0),
                common + log_q_factor - math.lgamma(j + 1.5))  # fmt: skip

    def log_step(a: float) -> float:
        """log g_a, the step from I_x(a, b) to I_x(a + 1, b)."""
        return (math.lgamma(a + b) - math.lgamma(a + 1.0) - math.lgamma(b)
                + a * log_x + b * log_1mx)  # fmt: skip

    mode = int(mu)
    odd, even = incomplete_beta(x, mode + 0.5, b), incomplete_beta(x, mode + 1.0, b)
    log_p, log_q = log_weights(mode)
    total += math.exp(log_p) * odd + sign * math.exp(log_q) * even
    terms = 1
    # Upward: I_x falls with j, so a term is at most its weights times the current odd I_x.
    up_odd, up_even, up_p, up_q = odd, even, log_p, log_q
    j = mode
    while True:
        up_odd -= math.exp(log_step(j + 0.5))
        up_even -= math.exp(log_step(j + 1.0))
        up_odd, up_even = max(up_odd, 0.0), max(up_even, 0.0)
        j += 1
        up_p += log_mu - math.log(j)
        up_q += log_mu - math.log(j + 0.5)
        p, q = math.exp(up_p), math.exp(up_q)
        total += p * up_odd + sign * q * up_even
        terms += 1
        if (p + q) * up_odd <= RELATIVE_STOP * abs(total):
            break
        if terms > MAX_TERMS:
            raise ArithmeticError("the noncentral t series did not converge")
    # Downward: I_x rises towards j = 0 but stays at most 1.
    down_odd, down_even, down_p, down_q = odd, even, log_p, log_q
    j = mode
    while j > 0:
        j -= 1
        down_odd += math.exp(log_step(j + 0.5))
        down_even += math.exp(log_step(j + 1.0))
        down_odd, down_even = min(down_odd, 1.0), min(down_even, 1.0)
        down_p -= log_mu - math.log(j + 1)
        down_q -= log_mu - math.log(j + 1.5)
        p, q = math.exp(down_p), math.exp(down_q)
        total += p * down_odd + sign * q * down_even
        terms += 1
        if p + q <= RELATIVE_STOP * abs(total):
            break
        if terms > MAX_TERMS:
            raise ArithmeticError("the noncentral t series did not converge")
    return total


def noncentral_t_cdf(t: float, degrees_of_freedom: float, noncentrality: float) -> float:
    """P(T ≤ t) for the noncentral t distribution: the AS 243 series summed outward from the
    mode of its Poisson weights (module docstring), for any noncentrality."""
    if not degrees_of_freedom > 0:
        raise ValueError("the degrees of freedom must be positive")
    if not (math.isfinite(t) and math.isfinite(noncentrality)):
        raise ValueError("t and the noncentrality must be finite")
    if t < 0:
        return 1.0 - noncentral_t_cdf(-t, degrees_of_freedom, -noncentrality)
    total = normal_sf(noncentrality)
    if t > 0:
        nu = degrees_of_freedom
        x = t * t / (t * t + nu)
        if not x < 1.0:
            raise ArithmeticError(f"t = {t}: t² / (t² + ν) rounds to 1 for ν = {nu}")
        total = _series(x, nu / 2.0, noncentrality, total)
    return min(max(total, 0.0), 1.0)


def power_one_bound(degrees_of_freedom: float, noncentrality: float, critical: float) -> float:
    """An upper bound on 1 - power of the two-sided t test with critical value `critical`
    (module docstring): P(Z ≤ -|δ|/2) + the Chernoff bound on P(V ≥ ν (|δ| / 2c)²); 1 when
    (|δ| / 2c)² ≤ 1."""
    half = abs(noncentrality) / 2.0
    u = (half / critical) ** 2
    if u <= 1.0:
        return 1.0
    chernoff = math.exp(-0.5 * degrees_of_freedom * (u - 1.0 - math.log(u)))
    return normal_sf(half) + chernoff


def two_sided_t_power(degrees_of_freedom: float, noncentrality: float, alpha: float) -> float:
    """The power of a two-sided t test at `alpha`: P(T > c) + P(T < -c) for T noncentral t with
    the given degrees of freedom and noncentrality, c = t_{1-α/2, df}. Exactly 1 only where
    `power_one_bound` proves it within POWER_ONE_BOUND of 1; otherwise the series."""
    c = student_t_ppf(1.0 - alpha / 2.0, degrees_of_freedom)
    if power_one_bound(degrees_of_freedom, noncentrality, c) <= POWER_ONE_BOUND:
        return 1.0
    lower = noncentral_t_cdf(-c, degrees_of_freedom, noncentrality)
    return 1.0 - noncentral_t_cdf(c, degrees_of_freedom, noncentrality) + lower


def power_welch(d: float, n: int, alpha: float) -> float:
    """The power of the two-sided Welch test at `alpha` for a standardized difference `d` with
    n runs per family, under the planning assumption (df = 2n - 2, δ = d √(n/2))."""
    if n < 2 or not 0.0 < alpha < 1.0:
        raise ValueError("n ≥ 2 and alpha in (0, 1)")
    return two_sided_t_power(2 * n - 2, d * math.sqrt(n / 2.0), alpha)


def power_paired(d: float, n: int, alpha: float, correlation: float) -> float:
    """The power of the two-sided paired t test on n pairs at `alpha` for a standardized
    difference `d` when the pairs correlate by `correlation`: df = n - 1 and δ = d √n /
    √(2 (1 - ρ)) (method.md section 24.2)."""
    if n < 2 or not -1.0 < correlation < 1.0:
        raise ValueError("n ≥ 2 and a correlation in (-1, 1)")
    delta = d * math.sqrt(n) / math.sqrt(2.0 * (1.0 - correlation))
    return two_sided_t_power(n - 1, delta, alpha)


def detectable_effect(n: int, m: int, power: float) -> float:
    """The standardized effect that Welch's test detects with `power` at α = 0.05 / m and n runs
    per family (the table of method.md section 24.1). The search starts at the effect 0, whose
    power is the size of the test; ValueError for a power at most that size."""
    if not 0.0 < power < 1.0 or m < 1:
        raise ValueError("power in (0, 1) and m ≥ 1")
    alpha = FAMILY_ALPHA / m
    return increasing_root(lambda d: power_welch(d, n, alpha), power, 0.0, 1.0)


CORRELATION_BRACKET = (-0.99, 0.99)
"""The correlations searched for the paired test's break-even point."""


def break_even_correlation(n: int, m: int, power: float) -> float:
    """The pair correlation at which the paired test on n pairs reaches `power` at the effect that
    Welch's test detects with `power` (method.md section 24.2)."""
    d = detectable_effect(n, m, power)
    alpha = FAMILY_ALPHA / m
    low, high = CORRELATION_BRACKET
    return increasing_root(
        lambda rho: power_paired(d, n, alpha, rho), power, low, high, largest=high
    )


@dataclass(frozen=True)
class SeedPlan:
    effect: float
    m: int
    target_power: float
    cap: int
    n: int
    """The smallest n ≥ 2 with the target power, or the cap when the cap binds."""
    power: float
    """The power at n."""
    cap_binds: bool
    detectable_effect: float | None
    """When the cap binds, the effect detectable with the target power at the cap; else None."""


def seeds_for_power(d: float, m: int, power: float, cap: int) -> SeedPlan:
    """The fewest runs per family, from 2 to `cap`, at which Welch's test at α = 0.05 / m has
    `power` for the standardized effect `d`; when none does, the achieved power at the cap and the
    effect detectable there."""
    if cap < 2 or m < 1 or not 0.0 < power < 1.0 or not d > 0:
        raise ValueError("cap ≥ 2, m ≥ 1, power in (0, 1) and d > 0")
    alpha = FAMILY_ALPHA / m
    for n in range(2, cap + 1):
        achieved = power_welch(d, n, alpha)
        if achieved >= power:
            return SeedPlan(d, m, power, cap, n, achieved, False, None)
    return SeedPlan(d, m, power, cap, cap, achieved, True, detectable_effect(cap, m, power))
