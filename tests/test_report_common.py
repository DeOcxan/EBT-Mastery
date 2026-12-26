"""The shared report functions, the number format of the v1.1 reports and the display names."""

import math

import pytest

from tools.report_common import (
    DISPLAY_NAMES,
    KINDS,
    NOT_APPLICABLE,
    NOT_APPLIES,
    UNDEFINED,
    candidate_settings,
    chosen,
    interval,
    number,
    passes,
)


@pytest.mark.parametrize(
    ("value", "kind", "expected"),
    [
        (0, "count", "0"),
        (999, "count", "999"),
        (1_000, "count", "1 000"),
        (6_328_641, "count", "6 328 641"),
        (-12_345, "count", "−12 345"),
        (2.33184, "metric", "2.3318"),
        (-0.00954, "metric", "−0.0095"),
        (12_345.6789, "metric", "12 345.6789"),
        (0.0, "metric", "0.0000"),
        (0.4495, "fraction", "0.450"),
        (-2.0491, "fraction", "−2.049"),
        (1.0, "fraction", "1.000"),
        (95.0, "percent", "95.00%"),
        (-0.5, "percent", "−0.50%"),
    ],
)
def test_numbers_have_the_decimals_of_their_kind_a_space_for_thousands_and_u2212(
    value, kind, expected
):
    assert number(value, kind) == expected


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_a_missing_value_is_undefined_or_not_applicable_for_every_kind(kind):
    for undefined in (None, math.nan, math.inf, -math.inf):
        assert number(undefined, kind) == UNDEFINED == "undefined"
    assert number(NOT_APPLIES, kind) == NOT_APPLICABLE == "n/a"


def test_an_unknown_kind_raises():
    with pytest.raises(KeyError):
        number(1.0, "ratio")


def test_display_names_label_models_and_metrics():
    assert DISPLAY_NAMES["ebt_mse"] == "(b)" and DISPLAY_NAMES["ired"] == "(c5)"
    assert DISPLAY_NAMES["psnr"] == "PSNR" and DISPLAY_NAMES["bpc"] == "BPC"
    assert len(set(DISPLAY_NAMES.values())) == len(DISPLAY_NAMES)


def test_interval_and_its_one_seed_form():
    assert interval([1.0, 3.0], 2) == "2.00 ± 12.71"
    assert interval([2.5], 1, one_seed=True) == "2.5 (one seed)"
    with pytest.raises(ValueError):
        interval([2.5], 1)


def test_passes_and_settings():
    assert passes({"forward": 10, "backward": 10, "second_order": 2}, 4) == "2.5 / 2.5 / 0.5"
    settings = {"model": "ebt", "step_size": 30.0, "learning_rate": 0.001, "components": None}
    assert candidate_settings(settings) == "learning_rate 0.001, step_size 30.0"


def test_chosen_lists_every_tried_configuration_or_the_chosen_one():
    first, second = {"model": "m", "learning_rate": 0.1}, {"model": "m", "learning_rate": 0.2}
    search = {
        "models": {
            "m": {
                "tried": [
                    {"candidate": first, "selection_value": 2.0},
                    {"candidate": second, "selection_value": 1.0},
                ],
                "chosen": second,
            }
        }
    }

    def line(label, settings, entry, is_chosen):
        return f"{label}|{settings}|{entry['selection_value']}|{is_chosen}"

    every = chosen(search, {"m": "M"}, "H", every_tried=True, line=line)
    assert every == ["H", "", "M|learning_rate 0.1|2.0|False", "M|learning_rate 0.2|1.0|True"]
    only = chosen(search, {"m": "M"}, "H", every_tried=False, line=line)
    assert only == ["H", "", "M|learning_rate 0.2|1.0|True"]
