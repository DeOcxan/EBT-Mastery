"""Statistics: the mean and interval over seeds of v1.0 (`seeds.py`, `student_t.py`, unchanged)
and the comparisons of v1.1 (method.md section 24; design.md section 4.5): Student's t for real
degrees of freedom, Welch's test and its intervals, Holm's correction, equivalence, the blinded
pooled standard deviation of the pilot, and power and seeds."""

from equipoise.statistics.equivalence import Equivalence, tost
from equipoise.statistics.floors import (
    PRACTICAL_FLOORS,
    PracticalFloor,
    Scale,
    divergence_floor,
    minimum_effect,
    selection_floor,
)
from equipoise.statistics.multiplicity import Holm, holm
from equipoise.statistics.pooled import BlindedPooledSd, blinded_pooled_sd
from equipoise.statistics.power import (
    SeedPlan,
    break_even_correlation,
    detectable_effect,
    noncentral_t_cdf,
    power_paired,
    power_welch,
    seeds_for_power,
)
from equipoise.statistics.seeds import mean, mean_interval, sample_std, sample_variance
from equipoise.statistics.student_t import (
    incomplete_beta,
    student_t_cdf,
    student_t_ppf,
    student_t_quantile,
    student_t_sf,
)
from equipoise.statistics.welch import (
    Interval,
    WelchDifference,
    bonferroni_interval,
    welch_difference,
    welch_interval,
)

__all__ = [
    "PRACTICAL_FLOORS",
    "BlindedPooledSd",
    "Equivalence",
    "Holm",
    "Interval",
    "PracticalFloor",
    "Scale",
    "SeedPlan",
    "WelchDifference",
    "blinded_pooled_sd",
    "bonferroni_interval",
    "break_even_correlation",
    "detectable_effect",
    "divergence_floor",
    "holm",
    "incomplete_beta",
    "mean",
    "mean_interval",
    "minimum_effect",
    "noncentral_t_cdf",
    "power_paired",
    "power_welch",
    "sample_std",
    "sample_variance",
    "seeds_for_power",
    "selection_floor",
    "student_t_cdf",
    "student_t_ppf",
    "student_t_quantile",
    "student_t_sf",
    "tost",
    "welch_difference",
    "welch_interval",
]  # fmt: skip
