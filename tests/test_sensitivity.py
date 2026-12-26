"""The interpolation in log FLOPs and the tipping point of the C1 sensitivity (method.md section
22.5), against values computed by hand."""

import math

import pytest

from equipoise.statistics.sensitivity import Change, log_flop_interpolation, tipping_point


def test_the_interpolation_is_linear_in_log_flops_between_neighbouring_marks():
    marks, values = [100.0, 1000.0, 10_000.0], [3.0, 2.0, 1.5]
    # ln(316.227766) is halfway between ln 100 and ln 1000: the mean of 3 and 2.
    assert log_flop_interpolation(marks, values, math.sqrt(100 * 1000)) == pytest.approx(2.5)
    # A quarter of the way from 1000 to 10 000 in log: 2 − 0.5 / 4.
    assert log_flop_interpolation(marks, values, 1000 * 10**0.25) == pytest.approx(1.875)
    # At a mark: its value exactly; at the ends, the end values.
    assert log_flop_interpolation(marks, values, 1000.0) == 2.0
    assert log_flop_interpolation(marks, values, 100.0) == 3.0
    assert log_flop_interpolation(marks, values, 10_000.0) == 1.5
    # Linear in log, not in FLOPs: at 550, halfway in FLOPs, the value is not 2.5.
    assert log_flop_interpolation(marks, values, 550.0) == pytest.approx(
        3.0 - math.log(5.5) / math.log(10)
    )


def test_no_value_is_extrapolated_beyond_the_endpoints():
    marks, values = [100.0, 1000.0], [3.0, 2.0]
    assert log_flop_interpolation(marks, values, 99.999) is None
    assert log_flop_interpolation(marks, values, 1000.001) is None
    assert log_flop_interpolation([100.0], [3.0], 100.0) == 3.0
    assert log_flop_interpolation([100.0], [3.0], 101.0) is None


@pytest.mark.parametrize(
    ("marks", "values", "flops", "message"),
    [
        ([100.0, 1000.0], [3.0], 500.0, "2 marks and 1 values"),
        ([], [], 500.0, "no mark"),
        ([1000.0, 100.0], [2.0, 3.0], 500.0, "not strictly increasing"),
        ([100.0, 100.0], [2.0, 3.0], 100.0, "not strictly increasing"),
        ([0.0, 100.0], [2.0, 3.0], 50.0, "positive and finite"),
        ([10.0, 100.0], [2.0, 3.0], -5.0, "positive and finite"),
        ([10.0, 100.0], [2.0, math.nan], 50.0, "not finite"),
    ],
)
def test_the_interpolation_refuses_inconsistent_inputs(marks, values, flops, message):
    with pytest.raises(ValueError, match=message):
        log_flop_interpolation(marks, values, flops)


GRID = (0.5, 0.75, 1.0, 1.33, 2.0)


def test_the_tipping_point_is_bisected_between_the_bracketing_grid_multipliers():
    """The conclusion changes at 0.6 below 1 and at 1.5 above it: the walk finds the brackets
    (0.5, 0.75) and (1.33, 2), and the bisection the change within its resolution."""
    calls = []

    def compare(multiplier):
        calls.append(multiplier)
        return "low" if multiplier < 0.6 else "high" if multiplier >= 1.5 else "same"

    point = tipping_point(compare, GRID, resolution=1e-4)
    assert point.conclusions == {0.5: "low", 0.75: "same", 1.0: "same", 1.33: "same", 2.0: "high"}
    assert point.below.at == pytest.approx(0.6, rel=1e-4) and point.below.at < 0.6
    assert point.above.at == pytest.approx(1.5, rel=1e-4) and point.above.at >= 1.5
    assert point.below.measured_to is None and point.above.measured_to is None
    assert len(calls) > len(GRID)  # each bisection step is a full recomputation


def test_a_conclusion_that_does_not_change_on_the_grid_has_no_tipping_point():
    point = tipping_point(lambda m: "same" if m > 0.6 else "other", GRID)
    assert point.above == Change(None, None) and point.below.at is not None
    assert tipping_point(lambda m: "same", GRID).below == Change(None, None)


def test_the_walk_goes_outward_and_stops_at_the_first_change():
    """The conclusion differs at 0.75 and is back to that at 1 at 0.5: the change is the one
    between 0.75 and 1, not none (a walk that compared the ends only would find none)."""
    point = tipping_point(lambda m: "other" if 0.7 <= m < 0.9 else "same", GRID, 1e-4)
    assert point.conclusions[0.5] == point.conclusions[1.0] == "same"
    assert point.below.at == pytest.approx(0.9, rel=1e-4) and point.below.at < 0.9


def test_an_undefined_conclusion_is_no_change_and_stops_the_walk():
    """Undefined (None) at 0.75 and 2: measured only up to 1 below and 1.33 above, though 0.5
    has another conclusion; an undefined bisection point stops the bisection, between the last
    multiplier with the conclusion at 1 and the nearest one known to differ."""
    point = tipping_point(
        lambda m: None if m in (0.75, 2.0) else "other" if m < 0.6 else "same", GRID
    )
    assert point.below == Change(None, 1.0) and point.above == Change(None, 1.33)
    # Defined and different at 2, undefined between 1.4 and 1.6.
    point = tipping_point(
        lambda m: "other" if m >= 1.6 else None if m > 1.4 else "same", GRID, 1e-6
    )
    assert point.above.at >= 1.6 and 1.33 <= point.above.measured_to <= 1.4
    with pytest.raises(ValueError, match="at the multiplier 1 is undefined"):
        tipping_point(lambda m: None if m == 1 else "same", GRID)


@pytest.mark.parametrize(
    ("grid", "message"),
    [
        ((0.5, 0.75, 1.33), "do not contain 1"),
        ((0.5, -1.0, 1.0), "positive and finite"),
        ((1.0, 0.5, 2.0), "sorted without duplicates"),
        ((0.5, 1.0, 1.0, 2.0), "sorted without duplicates"),
    ],
)
def test_the_tipping_point_refuses_a_grid_that_breaks_its_conditions(grid, message):
    with pytest.raises(ValueError, match=message):
        tipping_point(lambda m: m, grid)
    with pytest.raises(ValueError, match="resolution must be positive"):
        tipping_point(lambda m: m, GRID, resolution=0)
