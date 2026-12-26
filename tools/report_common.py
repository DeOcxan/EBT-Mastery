"""Functions shared by the report tools, the number format of the v1.1 reports and the display
names of code names.

The v1.0 report tools (mnist_report, text_report, regression_g2_report, g5_report) use the shared
functions with the behaviour of their v1.0 tables, so that those tables stay unchanged; they do
not use `number`. The v1.1 reports format every number with `number` and name models and metrics
with `DISPLAY_NAMES`.
"""

import math
from collections.abc import Callable, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from equipoise.results import RunResult, read_result
from equipoise.statistics import mean_interval
from tools.palette import GRID, SURFACE, TEXT

PASS_KINDS = ("forward", "backward", "second_order")
"""The kinds of pass of a cost record, in the order the tables show them."""


def load(directory: Path, models: Sequence[str]) -> dict[str, list[RunResult]]:
    """The per-seed result files of `directory`, by model in the order of `models`, each list
    sorted by seed; models without a file are left out."""
    runs: dict[str, list[RunResult]] = {model: [] for model in models}
    for path in sorted(directory.glob("*-seed*.json")):
        result = read_result(path)
        runs[result.model].append(result)
    return {model: sorted(found, key=lambda r: r.seed) for model, found in runs.items() if found}


def interval(values: Sequence[float], digits: int = 3, one_seed: bool = False) -> str:
    """Mean ± half-width of the 95% t-interval with `digits` decimals. With `one_seed`, a single
    value is shown as "<value> (one seed)" instead of needing two or more."""
    if one_seed and len(values) < 2:
        return f"{values[0]:.{digits}f} (one seed)"
    mean, half = mean_interval(values)
    return f"{mean:.{digits}f} ± {half:.{digits}f}"


def passes(counts: dict, examples: int = 1) -> str:
    """Passes per example, forward / first-order backward / second-order."""
    return " / ".join(f"{counts[key] / examples:g}" for key in PASS_KINDS)


def candidate_settings(candidate: dict) -> str:
    """The settings of a search configuration other than the model, sorted by name."""
    return ", ".join(
        f"{key} {value}"
        for key, value in sorted(candidate.items())
        if key != "model" and value is not None
    )


def chosen(
    search: dict,
    labels: dict[str, str],
    header: str,
    every_tried: bool,
    line: Callable[[str, str, dict, bool], str],
) -> list[str]:
    """Lines listing the search of each model: `header`, a blank line, then one line per
    configuration, `line(label, settings, entry, is_chosen)`, for every configuration tried
    (`every_tried`) or for the chosen one only."""
    lines = [header, ""]
    for model, record in search["models"].items():
        best = record["chosen"]
        if every_tried:
            entries = record["tried"]
        else:
            entries = [next(e for e in record["tried"] if e["candidate"] == best)]
        for entry in entries:
            settings = candidate_settings(entry["candidate"])
            lines.append(line(labels[model], settings, entry, entry["candidate"] == best))
    return lines


def style(axis) -> None:
    """The axis style of every plot."""
    axis.set_facecolor(SURFACE)
    axis.grid(color=GRID, linewidth=0.6)
    axis.set_axisbelow(True)
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)


def plot_validation(
    runs: dict[str, list[RunResult]],
    path: Path,
    panels: Sequence[tuple[str, str]],
    colors: dict[str, str],
    labels: dict[str, str],
    title: str,
    figsize: tuple[float, float],
    log_panels: Sequence[int] = (),
) -> None:
    """Validation curves against the training step, one thin line per seed: one panel per
    (history key, y-axis label) of `panels`, with a log y-axis on the panels of `log_panels`."""
    figure, axes = plt.subplots(1, len(panels), figsize=figsize, facecolor=SURFACE, squeeze=False)
    for index, (axis, (key, ylabel)) in enumerate(zip(axes[0], panels, strict=True)):
        style(axis)
        for model, results in runs.items():
            for i, r in enumerate(results):
                axis.plot(
                    r.history["validation_steps"],
                    r.history[key],
                    color=colors[model],
                    linewidth=1.5,
                    label=labels[model] if i == 0 else None,
                )
        axis.set_xlabel("training step")
        axis.set_ylabel(ylabel)
        axis.legend(frameon=False, fontsize=9)
        if index in log_panels:
            axis.set_yscale("log")
    figure.suptitle(title, color=TEXT)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


# The number format of the v1.1 reports

THOUSANDS = " "
"""The thousands separator, a plain space (U+0020), as in the docs."""
MINUS = "\N{MINUS SIGN}"
"""The minus sign of the tables, U+2212."""
NOT_APPLICABLE = "n/a"
"""The mark of a metric that does not apply to the model, for example an energy metric of a model
without an energy."""
UNDEFINED = "undefined"
"""The mark of a metric that applies but has no defined value: a non-finite value, or fewer than
two defined seeds for an interval."""
NOT_APPLIES = object()
"""Passed to `number` as the value of a metric that does not apply to the model."""
KINDS = {"count": 0, "metric": 4, "fraction": 3, "percent": 2}
"""The decimals of each kind of number; a percent is followed by "%"."""


def number(value: float | int | object | None, kind: str) -> str:
    """`value` in the format of the v1.1 reports: `KINDS[kind]` decimals, thousands separated
    by THOUSANDS, negative numbers with MINUS; NOT_APPLICABLE for NOT_APPLIES, UNDEFINED for
    None or a non-finite value. Raises KeyError for an unknown kind."""
    decimals = KINDS[kind]
    if value is NOT_APPLIES:
        return NOT_APPLICABLE
    if value is None or not math.isfinite(value):
        return UNDEFINED
    text = f"{value:,.{decimals}f}".replace(",", THOUSANDS).replace("-", MINUS)
    return text + "%" if kind == "percent" else text


DISPLAY_NAMES = {
    "regressor": "(a)",
    "mdn": "(a2)",
    "ebt_mse": "(b)",
    "ebt_contrastive": "(c1)",
    "ebt_combined": "(c2)",
    "ebt_regularized": "(c3)",
    "ibc": "(c4)",
    "ired": "(c5)",
    "ebt": "EBT",
    "transformer": "causal transformer",
    "denoiser": "one-pass denoiser",
    "psnr": "PSNR",
    "bpc": "BPC",
    "branch_distance": "branch distance r",
    "smooth_l1": "Smooth L1",
    "mse": "MSE",
    "nll": "NLL",
    "autoregressive": "autoregressive",
    "test_bpc": "test BPC",
    "validation_bpc": "validation BPC",
    "ngram_divergence": "n-gram divergence",
    "ncd": "NCD",
    "fraction": "selection fraction",
    "ratio": "OOD BPC ratio",
    "median_seconds": "median time",
    "p90_seconds": "90th-percentile time",
    "time_to_first_character": "time to first character",
    "throughput": "throughput",
    "judge_error": "judge error",
    "entropy": "entropy",
}
"""The label of each code name in the v1.1 reports (glossary.md)."""
