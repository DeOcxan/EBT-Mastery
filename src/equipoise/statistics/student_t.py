"""Student's t distribution (method.md section 24.3).

`student_t_quantile` is the v1.0 quantile for integer degrees of freedom, unchanged: bisection on
the distribution function computed by Simpson's rule, which the v1.0 intervals use.

For real degrees of freedom (Welch's test), the distribution function comes from the regularized
incomplete beta function, Abramowitz & Stegun 26.5.27: the upper tail of t > 0 with ν degrees of
freedom is (1/2) I_x(ν/2, 1/2) with x = ν / (ν + t²). I_x(a, b) is evaluated by the continued
fraction of DLMF 8.17.22 with the coefficients of 8.17.23, by the modified Lentz method, for
x < (a + 1) / (a + b + 2), where it converges rapidly, and through the symmetry
I_x(a, b) = 1 - I_{1-x}(b, a) (DLMF 8.17.4) otherwise.
"""

import math

from equipoise.statistics.search import increasing_root

SIMPSON_INTERVALS = 2000
"""Even number of Simpson intervals for integrating the Student t density."""


V1_0_MAX_PROBABILITY = 0.995
"""The largest probability `student_t_quantile` accepts: its Simpson integration was checked up to
there, which covers every v1.0 interval (0.975)."""


def student_t_quantile(probability: float, degrees_of_freedom: int) -> float:
    """The `probability` quantile of Student's t distribution, for probability in (0.5, 1).

    Computed by bisection on the distribution function, which is 1/2 plus the integral of the
    density f(t) = Γ((ν+1)/2) / (√(νπ) Γ(ν/2)) · (1 + t²/ν)^(-(ν+1)/2) from 0, evaluated with
    Simpson's rule.
    """
    if not 0.5 < probability <= V1_0_MAX_PROBABILITY or degrees_of_freedom < 1:
        raise ValueError(
            f"probability must lie in (0.5, {V1_0_MAX_PROBABILITY}] and degrees_of_freedom be >= 1"
        )
    nu = degrees_of_freedom
    log_norm = math.lgamma((nu + 1) / 2) - math.lgamma(nu / 2) - 0.5 * math.log(nu * math.pi)

    def density(t: float) -> float:
        return math.exp(log_norm - (nu + 1) / 2 * math.log1p(t * t / nu))

    # The v1.0 computation, kept so that the v1.0 reports reproduce exactly, bit for bit.
    # `student_t_ppf` would move these quantiles by at most 4.2e-14 relative at 0.975 and
    # 1.6e-13 relative up to 0.995 for 1 to 40 degrees of freedom (method.md section 24.3).
    # New code uses `student_t_cdf` and `student_t_ppf`.
    def distribution(upper: float) -> float:
        h = upper / SIMPSON_INTERVALS
        total = density(0.0) + density(upper)
        for i in range(1, SIMPSON_INTERVALS):
            total += (4 if i % 2 else 2) * density(i * h)
        return 0.5 + total * h / 3

    low, high = 0.0, 1.0
    while distribution(high) < probability:
        high *= 2
    for _ in range(60):
        middle = (low + high) / 2
        low, high = (middle, high) if distribution(middle) < probability else (low, middle)
    return (low + high) / 2


CONTINUED_FRACTION_EPSILON = 1e-16
"""Relative change of a continued-fraction step at which the evaluation stops."""
CONTINUED_FRACTION_TERMS = 1000
TINY = 1e-300
"""Floor of the modified Lentz method's denominators."""


def _continued_fraction(a: float, b: float, x: float) -> float:
    """1 / (1 + d_1 / (1 + d_2 / (1 + ...))) of DLMF 8.17.22, with d_{2m} = m (b - m) x /
    ((a + 2m - 1)(a + 2m)) and d_{2m+1} = -(a + m)(a + b + m) x / ((a + 2m)(a + 2m + 1)) (DLMF
    8.17.23), by the modified Lentz method."""

    def floored(value: float) -> float:
        return value if abs(value) > TINY else TINY

    c, d = 1.0, 1.0 / floored(1.0 - (a + b) * x / (a + 1.0))
    result = d
    for m in range(1, CONTINUED_FRACTION_TERMS):
        for numerator in (
            m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
            -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1)),
        ):
            d = 1.0 / floored(1.0 + numerator * d)
            c = floored(1.0 + numerator / c)
            step = c * d
            result *= step
        if abs(step - 1.0) < CONTINUED_FRACTION_EPSILON:
            return result
    raise ArithmeticError(f"the continued fraction did not converge at a={a}, b={b}, x={x}")


def incomplete_beta(x: float, a: float, b: float) -> float:
    """The regularized incomplete beta function I_x(a, b) for x in [0, 1], a, b > 0."""
    if not (0.0 <= x <= 1.0 and a > 0 and b > 0):
        raise ValueError("I_x(a, b) needs x in [0, 1] and a, b > 0")
    if x in (0.0, 1.0):
        return x
    log_front = (
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log1p(-x)
    )  # fmt: skip
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(log_front) * _continued_fraction(a, b, x) / a
    return 1.0 - math.exp(log_front) * _continued_fraction(b, a, 1.0 - x) / b


def student_t_sf(t: float, degrees_of_freedom: float) -> float:
    """P(T > t) for Student's t with real degrees of freedom ν > 0 (A&S 26.5.27); checked against
    scipy to a relative 1e-12 for ν from about 1 up to about 1e3, the range Welch's test meets
    here."""
    if not degrees_of_freedom > 0:
        raise ValueError("the degrees of freedom must be positive")
    nu = degrees_of_freedom
    tail = 0.5 * incomplete_beta(nu / (nu + t * t), nu / 2.0, 0.5)
    return tail if t >= 0 else 1.0 - tail


def student_t_cdf(t: float, degrees_of_freedom: float) -> float:
    """P(T ≤ t) for Student's t with real degrees of freedom ν > 0."""
    return student_t_sf(-t, degrees_of_freedom)


def student_t_ppf(probability: float, degrees_of_freedom: float) -> float:
    """The `probability` quantile, probability in (0, 1), of Student's t with real degrees of
    freedom: bisection on `student_t_cdf` to the resolution of a double."""
    if not 0.0 < probability < 1.0:
        raise ValueError("probability must lie in (0, 1)")
    if probability < 0.5:
        return -student_t_ppf(1.0 - probability, degrees_of_freedom)
    if probability == 0.5:
        return 0.0
    return increasing_root(lambda t: student_t_cdf(t, degrees_of_freedom), probability, 0.0, 1.0)
