"""The statistics of the v1.1 comparisons (method.md section 24; design.md section 4.5).

Reference values marked "scipy" were computed once with scipy 1.18.1 (NumPy 2.5.5) outside the
package (scipy.stats.t, scipy.stats.nct, scipy.stats.ttest_ind with equal_var=False) and are
hard-coded here; scipy is not a dependency.
"""

import math
import random

import pytest

from equipoise.statistics import (
    PRACTICAL_FLOORS,
    Scale,
    blinded_pooled_sd,
    bonferroni_interval,
    break_even_correlation,
    contrast,
    detectable_effect,
    divergence_floor,
    holm,
    incomplete_beta,
    minimum_effect,
    noncentral_t_cdf,
    power_welch,
    sample_std,
    seeds_for_power,
    selection_floor,
    student_t_cdf,
    student_t_ppf,
    student_t_quantile,
    summaries,
    tost,
    welch_difference,
    welch_interval,
)
from equipoise.statistics import power as power_module
from equipoise.statistics.search import increasing_root

# Student's t


V1_0_QUANTILES = [
    (1, 0.975, 12.70620473617474),
    (2, 0.975, 4.302652729749507),
    (3, 0.975, 3.1824463052837517),
    (4, 0.975, 2.7764451051978307),
    (7, 0.975, 2.364624251592823),
    (9, 0.975, 2.2621571627982364),
    (30, 0.975, 2.042272456301304),
    (4, 0.995, 4.604094871350078),
]
"""The outputs of the v1.0 `student_t_quantile`, which the v1.0 intervals use; they must not
change."""


@pytest.mark.parametrize(("df", "p", "value"), V1_0_QUANTILES)
def test_the_v1_0_quantile_keeps_its_exact_outputs(df, p, value):
    assert student_t_quantile(p, df) == value


SCIPY_CDF = [
    (2.0, 3.0, 0.9303370157205785),
    (1.5, 7.3, 0.912218453598457),
    (-0.8, 4.5, 0.23191314374226174),
    (2.5, 12.7, 0.9865185232404405),
    (0.3, 1.5, 0.5997639015982075),
    (4.0, 2.2, 0.975634686636118),
]
SCIPY_PPF = [
    (0.975, 5.5, 2.501858617589239),
    (0.99375, 8.2, 3.1846904110010223),
    (0.9, 2.7, 1.6881081751466431),
    (0.995, 30.4, 2.7475643330333304),
]


@pytest.mark.parametrize(("t", "df", "value"), SCIPY_CDF)
def test_the_t_distribution_function_at_real_degrees_of_freedom_against_scipy(t, df, value):
    assert student_t_cdf(t, df) == pytest.approx(value, rel=1e-12, abs=1e-14)


@pytest.mark.parametrize(("p", "df", "value"), SCIPY_PPF)
def test_the_t_quantile_at_real_degrees_of_freedom_against_scipy(p, df, value):
    assert student_t_ppf(p, df) == pytest.approx(value, rel=1e-12)
    assert student_t_ppf(1 - p, df) == pytest.approx(-value, rel=1e-12)


def test_the_t_distribution_against_closed_forms_and_tables():
    # One degree of freedom: Cauchy, F(t) = 1/2 + arctan(t)/π; two: F(t) = 1/2 + t/(2√(2 + t²)).
    for t in (-3.0, -0.5, 0.0, 0.7, 4.0):
        assert student_t_cdf(t, 1) == pytest.approx(0.5 + math.atan(t) / math.pi, abs=1e-15)
        assert student_t_cdf(t, 2) == pytest.approx(0.5 + t / (2 * math.sqrt(2 + t * t)), abs=1e-15)
    # Printed tables: t_{0.975, 10} = 2.228, t_{0.995, 4} = 4.604, t_{0.95, 20} = 1.725.
    assert round(student_t_ppf(0.975, 10), 3) == 2.228
    assert round(student_t_ppf(0.995, 4), 3) == 4.604
    assert round(student_t_ppf(0.95, 20), 3) == 1.725


def test_the_incomplete_beta_function_on_closed_forms():
    for x in (0.0, 0.1, 0.5, 0.93, 1.0):
        assert incomplete_beta(x, 1.0, 1.0) == pytest.approx(x, abs=1e-15)
        assert incomplete_beta(x, 3.0, 1.0) == pytest.approx(x**3, abs=1e-15)
        assert incomplete_beta(x, 1.0, 2.0) == pytest.approx(1 - (1 - x) ** 2, abs=1e-15)
        assert incomplete_beta(x, 2.5, 0.7) == pytest.approx(
            1 - incomplete_beta(1 - x, 0.7, 2.5), abs=1e-14
        )


# Welch


A, B = [1.0, 2.0, 4.0, 7.0], [2.0, 3.0, 3.5]


def test_welch_by_hand_with_unequal_variances_and_sizes():
    """Means 3.5 and 17/6; s_a²/n_a = 7/4, s_b²/n_b = 7/36; SE² = 35/18;
    ν = (35/18)² / ((7/4)²/3 + (7/36)²/2) = 40/11; t = (2/3) / √(35/18)."""
    test = welch_difference(A, B)
    assert test.difference == pytest.approx(2 / 3, abs=1e-15)
    assert test.standard_error == pytest.approx(math.sqrt(35 / 18), abs=1e-15)
    assert test.degrees_of_freedom == pytest.approx(40 / 11, abs=1e-13)
    assert test.t == pytest.approx((2 / 3) / math.sqrt(35 / 18), abs=1e-15)
    # scipy: ttest_ind(A, B, equal_var=False) gives t 0.4780914437337574, p 0.6598906830493366.
    assert test.t == pytest.approx(0.4780914437337574, rel=1e-13)
    assert test.p_value == pytest.approx(0.6598906830493366, rel=1e-11)
    assert test.sizes == (4, 3)


def test_the_welch_interval_against_scipy_and_fewer_than_two_values():
    interval = welch_interval(A, B, 0.05)
    # scipy: the result's confidence_interval(0.95).
    assert interval.low == pytest.approx(-3.362473788140807, rel=1e-11)
    assert interval.high == pytest.approx(4.6958071214741395, rel=1e-11)
    assert interval.level == 0.95
    with pytest.raises(ValueError, match="at least 2"):
        welch_difference([1.0], B)
    constant = welch_difference([1.0, 1.0], [2.0, 2.0])
    assert (constant.t, constant.p_value, constant.degrees_of_freedom) == (None, None, None)


# Holm


def test_holm_by_hand():
    """p = (0.01, 0.04, 0.03, 0.005): ordered 0.005, 0.01, 0.03, 0.04, times 4, 3, 2, 1 gives
    0.02, 0.03, 0.06, 0.04, and the running maximum makes the last 0.06."""
    result = holm([0.01, 0.04, 0.03, 0.005], 0.05)
    assert result.adjusted == pytest.approx((0.03, 0.06, 0.06, 0.02))
    assert result.rejected == (True, False, False, True)


def test_holm_with_ties_and_the_cap_at_1():
    assert holm([0.02, 0.02, 0.5]).adjusted == pytest.approx((0.06, 0.06, 0.5))
    assert holm([0.6, 0.7]).adjusted == (1.0, 1.0)
    assert holm([0.05]).rejected == (True,)
    with pytest.raises(ValueError):
        holm([])


def random_groups(rng: random.Random) -> tuple[list[float], list[float]]:
    shift = rng.uniform(-3, 3)
    a = [rng.gauss(0, rng.uniform(0.3, 2)) for _ in range(rng.randint(2, 8))]
    b = [rng.gauss(shift, rng.uniform(0.3, 2)) for _ in range(rng.randint(2, 8))]
    return a, b


def test_the_bonferroni_interval_excludes_0_exactly_when_the_bonferroni_test_rejects():
    rng = random.Random(0)
    outcomes = set()
    for _ in range(40):
        m = rng.randint(1, 8)
        comparisons = [random_groups(rng) for _ in range(m)]
        p_values = [welch_difference(a, b).p_value for a, b in comparisons]
        marked = [
            not (interval.low <= 0 <= interval.high)
            for interval in (bonferroni_interval(a, b, m) for a, b in comparisons)
        ]
        assert marked == [p < 0.05 / m for p in p_values]
        rejected = holm(p_values, 0.05).rejected
        assert all(r for mark, r in zip(marked, rejected, strict=True) if mark)
        outcomes.update(marked)
    assert outcomes == {True, False}


# Equivalence


def test_tost_and_its_interval_form_agree():
    """Both one-sided tests reject at α' = 0.05 / m exactly when the Welch interval at level
    1 - 2α' lies inside (-bound, bound)."""
    rng = random.Random(1)
    outcomes = set()
    for _ in range(60):
        a, b = random_groups(rng)
        m, bound = rng.randint(1, 4), rng.uniform(0.2, 6)
        result = tost(a, b, bound)
        interval = welch_interval(a, b, 2 * 0.05 / m)
        inside = -bound < interval.low and interval.high < bound
        assert (result.p_value < 0.05 / m) == inside
        assert result.p_value == max(result.p_lower, result.p_upper)
        outcomes.add(inside)
    assert outcomes == {True, False}


def test_tost_against_scipy_and_a_required_positive_bound():
    """Difference 2/3, SE √(35/18), ν 40/11, bound 5: scipy's t.sf((2/3 + 5)/SE, 40/11) and
    t.sf((5 - 2/3)/SE, 40/11)."""
    result = tost(A, B, 5.0)
    assert result.p_lower == pytest.approx(0.009253493748617782, rel=1e-11)
    assert result.p_upper == pytest.approx(0.020450069104807476, rel=1e-11)
    assert result.p_value == result.p_upper
    with pytest.raises(ValueError, match="positive"):
        tost(A, B, 0.0)


# Blinded pooled standard deviation


def test_the_blinded_pooled_sd_takes_one_flat_sequence():
    values = [1.0, 2.0, 4.0, 7.0, 2.0, 3.0, 3.5]
    result = blinded_pooled_sd(values)
    assert result.value == sample_std(values) and result.runs == 7
    with pytest.raises(ValueError):
        blinded_pooled_sd([1.0])
    with pytest.raises(TypeError):
        blinded_pooled_sd(A, B)  # no labels, no second group


# Noncentral t and power


SCIPY_NCT = [
    (2.0, 8, 1.5, 0.651853872894671),
    (-1.0, 4, 0.5, 0.08614956903656276),
    (2.776, 8, 3.162, 0.346062895591994),
    (0.5, 20.0, -1.0, 0.9317853082284865),
    (2.306, 8, 1.58, 0.7144101553736268),
    (-2.5, 6.5, 2.0, 8.416788159281222e-05),
]
SCIPY_POWER = [
    (1.0, 5, 0.05, 0.28629549338059784),
    (1.0, 17, 0.05, 0.8070367151472199),
    (2.02, 5, 0.05, 0.7983016391990349),
    (1.5, 8, 0.00625, 0.44835529162669796),
    (0.5, 30, 0.0125, 0.2699306075490639),
    (3.0, 4, 0.05, 0.9389357455090207),
]


@pytest.mark.parametrize(("t", "df", "delta", "value"), SCIPY_NCT)
def test_the_noncentral_t_distribution_function_against_scipy(t, df, delta, value):
    assert noncentral_t_cdf(t, df, delta) == pytest.approx(value, rel=1e-9, abs=1e-13)


def test_the_noncentral_t_at_noncentrality_0_is_the_central_t():
    for t, df in ((1.3, 5.0), (-2.0, 3.5), (0.0, 9.0)):
        assert noncentral_t_cdf(t, df, 0.0) == pytest.approx(student_t_cdf(t, df), abs=1e-13)


@pytest.mark.parametrize(("d", "n", "alpha", "value"), SCIPY_POWER)
def test_power_against_scipy(d, n, alpha, value):
    assert power_welch(d, n, alpha) == pytest.approx(value, rel=1e-9)


def test_the_tables_of_method_md_section_24():
    """Every entry of the two tables of 24.1 and of the table of 24.2, at its printed precision."""
    detectable = {
        5: (2.02, 2.33, 2.64, 2.97),
        8: (1.51, 1.70, 1.88, 2.07),
        10: (1.32, 1.48, 1.64, 1.79),
    }
    for n, row in detectable.items():
        assert tuple(round(detectable_effect(n, m, 0.8), 2) for m in (1, 2, 4, 8)) == row
    seeds = {1: (17, 0.29, 0.46, 0.56), 2: (21, 0.18, 0.34, 0.44),
             4: (24, 0.11, 0.24, 0.33), 8: (28, 0.07, 0.16, 0.23)}  # fmt: skip
    for m, (n, *powers) in seeds.items():
        assert seeds_for_power(1.0, m, 0.8, 60).n == n
        assert [round(power_welch(1.0, k, 0.05 / m), 2) for k in (5, 8, 10)] == powers
    break_even = {5: (0.28, 0.50), 8: (0.15, 0.29), 10: (0.12, 0.22)}
    for n, row in break_even.items():
        assert tuple(round(break_even_correlation(n, m, 0.8), 2) for m in (1, 8)) == row


def test_the_search_refuses_a_root_at_or_below_its_lower_end():
    with pytest.raises(ValueError, match="already at the lower end"):
        increasing_root(lambda x: x, 0.5, 1.0, 2.0)
    with pytest.raises(ValueError, match="already at the lower end"):
        increasing_root(lambda x: x, 1.0, 1.0, 2.0)
    assert increasing_root(lambda x: x, 3.0, 1.0, 2.0) == pytest.approx(3.0, abs=1e-15)


def test_the_search_stops_at_its_largest_allowed_value():
    """Without `largest` the bracket doubles past it; with it the search ends there."""
    assert increasing_root(lambda x: x, 1.5, -1.0, 0.99) == pytest.approx(1.5, abs=1e-15)
    with pytest.raises(ValueError, match=r"up to the largest value 0\.99"):
        increasing_root(lambda x: x, 1.5, -1.0, 0.99, largest=0.99)
    assert increasing_root(lambda x: x, 0.9, -1.0, 0.5, largest=0.99) == pytest.approx(0.9)
    # The doubling from 0.5 is clamped to 0.99, where the function is still below the target.
    with pytest.raises(ValueError, match=r"up to the largest value 0\.99"):
        increasing_root(lambda x: x, 0.995, 0.0, 0.5, largest=0.99)


def test_the_search_refuses_an_unbounded_or_undefined_function():
    with pytest.raises(ValueError, match=r"stays below 1\.5"):
        increasing_root(math.tanh, 1.5, 0.0, 1.0)
    with pytest.raises(ValueError, match="not finite"):
        increasing_root(lambda x: math.nan, 0.5, 0.0, 1.0)
    with pytest.raises(ValueError, match="not finite"):
        increasing_root(lambda x: x if x < 4 else math.nan, 5.0, 0.0, 1.0)
    for low, high in ((0.0, 0.0), (1.0, 0.5), (-1.0, -0.5), (0.0, math.inf), (0.0, math.nan)):
        with pytest.raises(ValueError, match="upper end"):
            increasing_root(lambda x: x, 0.5, low, high)


def test_the_break_even_correlation_is_never_searched_beyond_0_99(monkeypatch):
    calls = []

    def recording(function, target, low, high, largest=None):
        calls.append((low, high, largest))
        return 0.5

    monkeypatch.setattr(power_module, "increasing_root", recording)
    monkeypatch.setattr(power_module, "detectable_effect", lambda n, m, power: 1.0)
    break_even_correlation(5, 1, 0.8)
    assert calls == [(-0.99, 0.99, 0.99)]


def test_the_detectable_effect_searches_from_0_at_any_power():
    """Below one half the power is reached between 0 and the critical value; at or below the
    size of the test no effect reaches it."""
    for n, m, power in ((5, 1, 0.3), (5, 1, 0.5), (5, 1, 0.8), (2, 1, 0.51), (3, 1, 0.52)):
        d = detectable_effect(n, m, power)
        assert power_welch(d, n, 0.05 / m) == pytest.approx(power, abs=1e-12)
    with pytest.raises(ValueError, match="already at the lower end"):
        detectable_effect(5, 1, 0.04)


def test_seeds_for_power_when_the_cap_binds():
    plan = seeds_for_power(1.0, 1, 0.8, 10)
    assert (plan.n, plan.cap_binds) == (10, True)
    assert round(plan.power, 2) == 0.56 and round(plan.detectable_effect, 2) == 1.32
    free = seeds_for_power(1.0, 1, 0.8, 30)
    assert (free.n, free.cap_binds, free.detectable_effect) == (17, False, None)
    assert free.power >= 0.8 > power_welch(1.0, 16, 0.05)


BENTON_KRISHNAMOORTHY = [
    # (t, df, delta, P(T ≤ t)): Table 2 of Benton and Krishnamoorthy (2003), Algorithm 7.2; AS 243
    # returns 0 for the sixth and the last.
    (2.34, 3, 1, 0.801888999613917),
    (-4.33, 126, -2, 1.252846196792878e-2),
    (23, 20, 23, 0.460134400391924),
    (34, 20, 33, 0.532008386378725),
    (39, 12, 38, 0.495868184917805),
    (39, 12, 39, 0.446304024668836),
    (39, 200, 38, 0.666194209961795),
    (40, 200, 42, 0.179292265426085),
]


@pytest.mark.parametrize(("t", "df", "delta", "value"), BENTON_KRISHNAMOORTHY)
def test_the_noncentral_t_at_large_noncentralities_against_the_published_table(t, df, delta, value):
    assert noncentral_t_cdf(t, df, delta) == pytest.approx(value, abs=1e-12)


PAIRED_REFERENCE = [
    # (d, n, alpha, correlation, power): mpmath 1.3.0 quadrature at 40 digits of
    # E[Φ(δ - c √(V/ν)) + Φ(-δ - c √(V/ν))] over V chi-square with ν = n - 1 degrees of freedom,
    # δ = d √n / √(2 (1 - ρ)) and c = t_{1-α/2, ν}; the 40-digit AS 243 series gives the same.
    # δ is 37.39 and 37.42 (δ²/2 = 700.0): at ν = 1 the critical value is 76.4.
    (13.89, 2, 0.05 / 6, 0.862, 0.3754613783179968),
    (13.890005179303671, 2, 0.05 / 6, 0.8621912543706551, 0.3757017952208313),
]


@pytest.mark.parametrize(("d", "n", "alpha", "rho", "value"), PAIRED_REFERENCE)
def test_the_power_at_a_large_noncentrality_and_one_degree_of_freedom(d, n, alpha, rho, value):
    """δ²/2 near 700 with df = 1 lies well below the critical value: the power is far from 1."""
    assert power_module.power_paired(d, n, alpha, rho) == pytest.approx(value, abs=1e-12)


def test_the_break_even_correlation_at_two_pairs():
    assert break_even_correlation(2, 6, 0.8) == pytest.approx(0.97987, abs=1e-5)


def test_the_power_is_1_only_where_the_bound_proves_it():
    """δ = 40 at df = 14: the bound proves the power within 1e-15 of 1. δ = 40 at df = 1, with the
    critical value 76.4, is not near 1, and the distribution function takes it."""
    assert power_welch(20.0, 8, 0.05) == 1.0
    critical = student_t_ppf(0.975, 14)
    assert power_module.power_one_bound(14, 20.0 * math.sqrt(4.0), critical) <= 1e-15
    assert 0.3 < power_module.power_paired(13.89, 2, 0.05 / 6, 0.862) < 0.4
    assert noncentral_t_cdf(1.0, 10.0, 40.0) == pytest.approx(0.0, abs=1e-300)
    assert power_welch(0.0, 8, 0.05) == pytest.approx(0.05, abs=1e-12)
    # δ = 400 at df = 1: P(Z ≤ -δ/2) vanishes but the chi-square tail does not, so the bound
    # (0.14) does not prove 1; 1 - power = 1.64237759933453e-7 by mpmath quadrature as above.
    one_minus = 1.0 - power_module.two_sided_t_power(1, 400.0, 0.05 / 6)
    assert one_minus == pytest.approx(1.64237759933453e-7, abs=1e-13)


# Practical floors and the minimum effect


def test_the_practical_floors_reproduce_the_table_of_design_md_section_4_5():
    """design.md section 4.5: BPC 0.01 (C1, C5); generation divergences by rule (C2); best-of-N
    selection fraction 2 percentage points (C3); out-of-distribution BPC ratio 0.01 (C4); latency
    and throughput 10% relative (C6); learning-rate robustness 0.02 BPC (C7)."""
    table = {f.questions: (f.metric, f.value, f.scale) for f in PRACTICAL_FLOORS}
    assert table == {
        "C1, C5": ("bits per character", 0.01, Scale.ABSOLUTE),
        "C2": ("generation divergences", None, Scale.ABSOLUTE),
        "C3": ("best-of-N selection fraction", 0.02, Scale.ABSOLUTE),
        "C4": ("out-of-distribution BPC ratio", 0.01, Scale.ABSOLUTE),
        "C6": ("latency and throughput", math.log(1.1), Scale.LOG),
        "C7": ("learning-rate robustness", 0.02, Scale.ABSOLUTE),
    }
    # rule (a) 10% of the gap from held-out text, rule (b) twice the SD of the held-out divergence
    assert divergence_floor(0.3, 0.004) == pytest.approx(0.03)
    assert divergence_floor(0.05, 0.004) == pytest.approx(0.008)
    # the hand case of M12 at n = 8: the judge model at 0.404 and held-out text at 0.366 give a
    # gap of 0.038, so (a) 0.0038; an SD of 0.0009 gives (b) 0.0018; the floor 0.0038. The old
    # reading of (a), 10% of 0.404, gave 0.040, and the old (b), twice 0.366, gave 0.73
    assert divergence_floor(0.404 - 0.366, 0.0009) == pytest.approx(0.0038)
    assert divergence_floor(0.01, 0.0012) == pytest.approx(0.0024)
    with pytest.raises(ValueError, match=r"negative model_gap.*closer to the reference"):
        divergence_floor(-0.001, 0.0012)
    with pytest.raises(ValueError, match="standard deviation is non-negative"):
        divergence_floor(0.1, -0.001)
    assert selection_floor(0.013) == 0.02 and selection_floor(0.05) == 0.05


def test_the_minimum_effect_is_the_larger_of_the_floor_and_1_times_the_pooled_sd():
    absolute = {"floor_scale": Scale.ABSOLUTE, "sd_scale": Scale.ABSOLUTE}
    assert minimum_effect(0.01, 0.004, **absolute) == 0.01
    assert minimum_effect(0.01, 0.025, **absolute) == 0.025
    with pytest.raises(ValueError):
        minimum_effect(-0.01, 0.02, **absolute)


def test_the_minimum_effect_refuses_a_floor_and_a_spread_on_different_scales():
    """C6: the 10% floor is ln(1.1) on the log of the time; a spread of raw times is refused."""
    log_floor = math.log(1.1)
    assert minimum_effect(log_floor, 0.2, floor_scale=Scale.LOG, sd_scale=Scale.LOG) == 0.2
    with pytest.raises(ValueError, match="on the log scale and the standard deviation"):
        minimum_effect(log_floor, 0.2, floor_scale=Scale.LOG, sd_scale=Scale.ABSOLUTE)


# The contrast of independent groups, the one-sample test and the per-seed summaries
# (design.md section 4.9, items 17, 29, 30 and 31; owner, 2026-11-29)

GROUPS = ([1.0, 1.2, 1.4], [2.0, 2.1], [0.5, 0.9, 1.0, 1.4], [1.1, 1.3, 1.6])
FOUR = (1.0, -1.0, -1.0, 1.0)
"""The coefficients of (a − b) − (c − d), a contrast of four groups."""


def direct_contrast(groups, coefficients):
    """The contrast written out: L = Σ c mean, SE² = Σ c² s² / n, ν by Satterthwaite."""
    means = [sum(g) / len(g) for g in groups]
    variances = [
        sum((x - m) ** 2 for x in g) / (len(g) - 1) for g, m in zip(groups, means, strict=True)
    ]
    shares = [c * c * v / len(g) for c, v, g in zip(coefficients, variances, groups, strict=True)]
    estimate = sum(c * m for c, m in zip(coefficients, means, strict=True))
    se = math.sqrt(sum(shares))
    df = sum(shares) ** 2 / sum(q * q / (len(g) - 1) for q, g in zip(shares, groups, strict=True))
    p = 2 * (1 - student_t_cdf(abs(estimate / se), df))
    return estimate, se, df, p


def test_a_four_group_contrast_is_the_direct_computation_with_satterthwaite_df():
    """(a − b) − (c − d) of four independent groups: L, SE, ν and p against the formulas
    written out; by hand L = (1.2 − 2.05) − (0.95 − 1.3333…) = −0.466667."""
    found = contrast.linear_contrast(GROUPS, FOUR)
    estimate, se, df, p = direct_contrast(GROUPS, FOUR)
    assert found.estimate == pytest.approx((1.2 - 2.05) - (0.95 - 4.0 / 3), rel=1e-15)
    assert found.estimate == pytest.approx(estimate, rel=1e-15)
    assert found.standard_error == pytest.approx(se, rel=1e-14)
    assert found.degrees_of_freedom == pytest.approx(df, rel=1e-14)
    assert found.p_value == pytest.approx(p, rel=1e-10)
    # ν lies between the smallest group's n − 1 and the sum of every n − 1 (Satterthwaite)
    assert 1 <= found.degrees_of_freedom <= sum(len(g) - 1 for g in GROUPS)
    interval = contrast.contrast_interval(GROUPS, FOUR, 0.05)
    half = student_t_ppf(0.975, found.degrees_of_freedom) * found.standard_error
    assert (interval.low, interval.high) == pytest.approx((estimate - half, estimate + half))
    assert contrast.bonferroni_contrast_interval(GROUPS, FOUR, 4).level == (1 - 0.05 / 4)


def test_the_contrast_of_two_groups_is_welchs_and_of_one_the_one_sample_test():
    a, b = GROUPS[0], GROUPS[3]
    two, welch = contrast.linear_contrast([a, b], (1.0, -1.0)), welch_difference(a, b)
    assert (two.estimate, two.standard_error, two.degrees_of_freedom, two.p_value) == (
        pytest.approx((welch.difference, welch.standard_error, welch.degrees_of_freedom,
                       welch.p_value), rel=1e-14)
    )  # fmt: skip
    x = [0.1, 0.3, -0.05, 0.2]
    one = contrast.linear_contrast([x], contrast.ONE_SAMPLE)
    mean, sd = sum(x) / 4, sample_std(x)
    assert one.estimate == pytest.approx(0.1375, rel=1e-15)
    assert one.standard_error == pytest.approx(sd / 2, rel=1e-15)
    assert one.degrees_of_freedom == pytest.approx(3, rel=1e-14)  # n − 1
    assert one.p_value == pytest.approx(2 * student_t_cdf(-mean / (sd / 2), 3), rel=1e-10)
    constant = contrast.linear_contrast([[1.0, 1.0]], contrast.ONE_SAMPLE)
    assert constant.p_value is None and constant.degrees_of_freedom is None
    for bad in (([x], (1.0, -1.0)), ([x], (0.0,)), ([[1.0]], contrast.ONE_SAMPLE)):
        with pytest.raises(ValueError):
            contrast.linear_contrast(*bad)


def test_the_contrast_tost_is_its_interval_inside_the_bounds():
    """Both one-sided tests reject at α exactly when the interval at 1 − 2α lies inside ± B."""
    x = [0.01, -0.02, 0.015, 0.0, -0.005, 0.01]
    for bound in (0.01, 0.02, 0.05):
        test = contrast.contrast_tost([x], contrast.ONE_SAMPLE, bound)
        interval = contrast.contrast_interval([x], contrast.ONE_SAMPLE, 0.10)
        assert (test.p_value <= 0.05) == (-bound < interval.low and interval.high < bound)
    with pytest.raises(ValueError, match="positive"):
        contrast.contrast_tost([x], contrast.ONE_SAMPLE, 0.0)


def test_the_contrast_power_reduces_to_welchs_and_the_one_sample_test():
    for d, n in ((1.0, 5), (0.6, 10), (2.0, 3)):
        assert contrast.power_contrast(d, n, 0.05, (1.0, -1.0)) == pytest.approx(
            power_welch(d, n, 0.05), rel=1e-15
        )
        assert contrast.power_contrast(d, n, 0.05, contrast.ONE_SAMPLE) == pytest.approx(
            power_module.two_sided_t_power(n - 1, d * math.sqrt(n), 0.05), rel=1e-15
        )
    # four groups of n: ν = 4 (n − 1) and δ = d √n / 2
    assert contrast.power_contrast(1.0, 6, 0.05, FOUR) == pytest.approx(
        power_module.two_sided_t_power(20, math.sqrt(6) / 2, 0.05), rel=1e-15
    )
    d = contrast.detectable_contrast(5, 2, 0.8, contrast.ONE_SAMPLE)
    assert contrast.power_contrast(d, 5, 0.025, contrast.ONE_SAMPLE) == pytest.approx(0.8)
    assert detectable_effect(5, 2, 0.8) == pytest.approx(
        contrast.detectable_contrast(5, 2, 0.8, (1.0, -1.0)), rel=1e-12
    )


def test_the_learning_rate_sensitivity_counts_a_diverged_run_as_the_initial_loss():
    """[Wortsman] section 2.2 on a grid of five: the run at 4× diverged and contributes
    ℓ0 = 4.75; ℓ* = 1.2, so the mean of (0.3, 0.1, 0, 0.2, 3.55) is 0.83."""
    assert summaries.lr_sensitivity([1.5, 1.3, 1.2, 1.4, None], 4.75) == pytest.approx(0.83)
    assert summaries.lr_sensitivity([1.5, 1.3, 1.2, 1.4], 4.75) == pytest.approx(0.6 / 4)
    # a loss above ℓ0 is clipped at ℓ0: (min(5, 4) − 1, 0) / 2
    assert summaries.lr_sensitivity([5.0, 1.0], 4.0) == pytest.approx(1.5)
    # every run diverged: no sensitivity (ℓ* = ℓ0 would score it 0, the best value)
    assert summaries.lr_sensitivity([None, None], 4.0) is None
    for losses, initial in (([], 1.0), ([1.0], math.inf), ([math.nan], 1.0)):
        with pytest.raises(ValueError):
            summaries.lr_sensitivity(losses, initial)


def test_the_normalized_area_integrates_the_piecewise_linear_curve():
    """Points (0, 1), (1, 3), (3, 1) on [0.5, 2]: 0.5 · (2 + 3) / 2 + 1 · (3 + 2) / 2 = 3.75 over
    a width of 1.5, so 2.5; on the whole range [0, 3] (2 + 4) / 3 = 2."""
    points = [(1.0, 3.0), (0.0, 1.0), (3.0, 1.0)]  # any order
    assert summaries.normalized_area(points, 0.5, 2.0) == pytest.approx(2.5, rel=1e-15)
    assert summaries.normalized_area(points, 0.0, 3.0) == pytest.approx(2.0, rel=1e-15)
    assert summaries.normalized_area([(0.0, 7.0), (1.0, 7.0)], 0.2, 0.9) == pytest.approx(7.0)
    for low, high in ((-0.1, 2.0), (0.5, 3.1), (2.0, 2.0)):  # no extrapolation, low < high
        with pytest.raises(ValueError):
            summaries.normalized_area(points, low, high)
    with pytest.raises(ValueError, match="share one x"):
        summaries.normalized_area([(0.0, 1.0), (0.0, 2.0), (1.0, 1.0)], 0.0, 1.0)
    curves = [[(0.0, 1.0), (3.0, 2.0)], [(1.0, 5.0), (2.0, 4.0), (4.0, 1.0)]]
    assert summaries.common_range(curves) == (1.0, 3.0)
    assert summaries.common_range([[(0.0, 1.0), (1.0, 1.0)], [(2.0, 1.0), (3.0, 1.0)]]) is None
    assert summaries.common_range([]) is None


def test_the_perplexity_improvement_is_the_relative_fall_of_two_to_the_bpc():
    """From 2.0 to 1.5 BPC the perplexity falls from 4 to 2^1.5: 1 − 2^-0.5 = 0.292893…"""
    assert summaries.perplexity_improvement(2.0, 1.5) == pytest.approx(0.2928932188134524)
    assert summaries.perplexity_improvement(2.0, 1.5) == pytest.approx(1 - 2**1.5 / 4)
    assert summaries.perplexity_improvement(1.3, 1.3) == 0.0
    assert summaries.perplexity_improvement(1.0, 1.1) == pytest.approx(1 - 2**0.1)  # worse: < 0


@pytest.mark.parametrize("effect", [-0.01, float("nan")])
def test_the_selection_floor_refuses_a_negative_or_nan_detectable_effect(effect):
    """As the other floors refuse impossible inputs; `max(0.02, nan)` would give 0.02 silently."""
    with pytest.raises(ValueError, match="non-negative"):
        selection_floor(effect)
