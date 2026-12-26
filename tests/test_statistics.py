"""Student t quantiles and intervals (questions.md: intervals over seeds)."""

import math
from statistics import NormalDist

import pytest

from equipoise.statistics import mean_interval, student_t_quantile


def test_large_degrees_of_freedom_approach_the_normal_quantile():
    """At ν = 10 000 the t quantile is within 1e-3 of the normal quantile 1.959964."""
    normal = NormalDist().inv_cdf(0.975)
    assert student_t_quantile(0.975, 10_000) == pytest.approx(normal, abs=1e-3)


def test_interval_of_five_values():
    mean, half = mean_interval([1.0, 2.0, 3.0, 4.0, 5.0])
    assert mean == 3.0
    assert half == pytest.approx(student_t_quantile(0.975, 4) * math.sqrt(2.5 / 5))
