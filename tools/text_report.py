"""Table, samples and validation plot of the text task, generated from saved result files only.

usage: python -m tools.text_report RESULTS_DIR

Reads the per-seed result files of RESULTS_DIR (results/text/lm/full for v1.0) and its
search.json, if present.

Outputs in RESULTS_DIR: table.md, samples.md and validation.png.
"""

import argparse
import math
from functools import partial
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from equipoise.experiments.cli import require_repository_root
from equipoise.experiments.text_lm import MODELS
from equipoise.results import RunResult, read_json
from tools import report_common
from tools.palette import COLORS as TASK_COLORS

LABELS = {"ebt": "EBT, S2, 4 inference steps", "transformer": "Causal transformer"}
COLORS = TASK_COLORS["text"]


load = partial(report_common.load, models=MODELS)
"""The per-seed result files of a directory, by model."""


def interval(values: list[float], digits: int = 3) -> str:
    """`report_common.interval` with the one-seed form of the text tables."""
    return report_common.interval(values, digits, one_seed=True)


def training_passes(results: list[RunResult]) -> str:
    """Training passes per fresh window: for each kind the mean over the seeds and, where the
    seeds differ, the per-seed range (the EBT's step count varies with its seed)."""
    cells = []
    for key in report_common.PASS_KINDS:
        values = [
            r.cost["train_total_example_passes"][key] / r.cost["train_examples"] for r in results
        ]
        mean = sum(values) / len(values)
        if min(values) == max(values):
            cells.append(f"{values[0]:g}")
        else:
            cells.append(f"{mean:.5f} ({min(values):.5f} to {max(values):.5f})")
    return " / ".join(cells)


def metric(results: list[RunResult], split: str) -> str:
    values = [r.metrics[split]["bpc"] for r in results if split in r.metrics]
    return interval(values) if values else "n/a"


def table(runs: dict[str, list[RunResult]], search: dict | None) -> str:
    seeds = sorted({len(results) for results in runs.values()})
    first = next(iter(runs.values()))[0]
    vocabulary = first.config["model"]["vocabulary"]
    lines = [
        f"Bits per character at each run's best checkpoint (lowest validation BPC); mean over "
        f"{', '.join(map(str, seeds))} seeds ± half-width of the 95% t-interval. Uniform "
        f"prediction: log2 {vocabulary} = {math.log2(vocabulary):.3f}. Passes per window: "
        "forward / first-order backward / second-order (method.md section 18.6); training "
        "passes per fresh window, the EBT's replayed rows included, as the mean over seeds with "
        "the per-seed range where the seeds differ.",
        "",
        "| Model | test BPC | out-of-distribution BPC | validation BPC | best step | "
        "parameters | training passes | inference passes |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for model, results in runs.items():
        head = results[0]
        best_steps = ", ".join(str(r.history["best_step"]) for r in results)
        lines.append(
            f"| {LABELS[model]} | {metric(results, 'test')} | {metric(results, 'ood')} | "
            f"{metric(results, 'validation')} | {best_steps} | "
            f"{head.parameters['trainable']:,} | "
            f"{training_passes(results)} | "
            f"{report_common.passes(head.cost['inference_example_passes_per_example'])} |"
        )
    ood = first.config["ood_text"]
    lines += [
        "",
        f"Out-of-distribution text: {ood['block_characters']:,} characters of Pride and "
        f"Prejudice after the rule of method.md section 18.1; "
        f"{ood['dropped']:,} of {ood['novel_characters']:,} characters of the novel "
        f"({100 * ood['dropped_fraction']:.2f}%) lay outside the vocabulary and were "
        "dropped.",
    ]
    if search is not None:
        lines += ["", *chosen(search)]
    return "\n".join(lines) + "\n"


def chosen(search: dict) -> list[str]:
    def line(label: str, settings: str, entry: dict, is_chosen: bool) -> str:
        value = entry["selection_value"]
        shown = "undefined" if value is None else f"{value:.4f}"
        return f"- {label}: {settings}; {shown}{' (chosen)' if is_chosen else ''}"

    return report_common.chosen(
        search,
        LABELS,
        "Search (seed 100, validation BPC at the best checkpoint), in grid order:",
        every_tried=True,
        line=line,
    )


def samples(runs: dict[str, list[RunResult]]) -> str:
    lines = ["Generated text, seed 0, temperature 1 (illustration, not a metric).", ""]
    for model, results in runs.items():
        artifacts = results[0].artifacts["samples"]  # the lowest seed present, as in v1.0
        lines += [f"## {LABELS[model]}", "", "Prompt:", "", "```", artifacts["prompt"], "```"]
        for i, text in enumerate(artifacts["texts"]):
            lines += ["", f"Sample {i + 1}:", "", "```", text, "```"]
        lines.append("")
    return "\n".join(lines)


def plot_validation(runs: dict[str, list[RunResult]], path: Path) -> None:
    """Validation BPC against the training step, one thin line per seed."""
    report_common.plot_validation(
        runs,
        path,
        panels=(("validation_bpc", "validation bits per character"),),
        colors=COLORS,
        labels=LABELS,
        title="Validation curves, one line per seed",
        figsize=(7, 4.5),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    require_repository_root()
    runs = load(directory)
    summary = directory / "search.json"
    text = table(runs, read_json(summary) if summary.exists() else None)
    (directory / "table.md").write_text(text)
    (directory / "samples.md").write_text(samples(runs))
    print(text)
    plot_validation(runs, directory / "validation.png")


if __name__ == "__main__":
    main()
