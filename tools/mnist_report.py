"""Table and plots of the MNIST denoising task, generated from saved result files only.

usage: python -m tools.mnist_report RESULTS_DIR

Reads the per-seed result files of RESULTS_DIR (results/mnist/denoising/full for v1.0).

Outputs in RESULTS_DIR: table.md, examples.png and validation.png.
"""

import argparse
from functools import partial
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from equipoise.experiments.cli import require_repository_root
from equipoise.experiments.mnist_denoising import MODELS
from equipoise.results import RunResult, read_json
from tools import report_common
from tools.palette import COLORS as TASK_COLORS
from tools.palette import SURFACE, TEXT

LABELS = {"ebt": "EBT, S1, 2 inference steps", "denoiser": "Feed-forward denoiser"}
COLORS = TASK_COLORS["mnist"]
TAIL_STEPS = 2_000
"""Length of the end of training over which the validation curve's change is reported."""


load = partial(report_common.load, models=MODELS)
"""The per-seed result files of a directory, by model."""


def table(runs: dict[str, list[RunResult]], search: dict | None) -> str:
    seeds = sorted({len(results) for results in runs.values()})
    lines = [
        f"Test split, 10 000 images, noise level 0.1; mean over {', '.join(map(str, seeds))} "
        "seeds ± half-width of the 95% t-interval. PSNR from one MSE over all test pixels "
        "(method.md section 17.6). Passes per example: forward / first-order backward / "
        "second-order.",
        "",
        "| Model | test PSNR (dB) | test Smooth L1 | test MSE | parameters | training passes | "
        "inference passes |",
        "|---|---|---|---|---|---|---|",
    ]
    for model, results in runs.items():
        first = results[0]
        test = [r.metrics["test"] for r in results]
        cost = first.cost
        training = report_common.passes(cost["train_total_example_passes"], cost["train_examples"])
        lines.append(
            f"| {LABELS[model]} | {report_common.interval([m['psnr'] for m in test], 2)} | "
            f"{report_common.interval([m['smooth_l1'] for m in test], 5)} | "
            f"{report_common.interval([m['mse'] for m in test], 5)} | "
            f"{first.parameters['trainable']:,} | "
            f"{training} | "
            f"{report_common.passes(cost['inference_example_passes_per_example'])} |"
        )
    noisy = next(iter(runs.values()))[0].metrics["test"]["noisy_input_psnr"]
    lines.append(f"| Noisy input | {noisy:.2f} (fixed noise, no spread) | | | | | |")

    if "ebt" in runs:
        alphas = [r.history["final_step_size"] for r in runs["ebt"]]
        lines += [
            "",
            f"EBT step size α at the end of training: {report_common.interval(alphas, 1)}.",
        ]
    lines += ["", *curve_summary(runs)]
    if search is not None:
        lines += ["", *chosen(search)]
    return "\n".join(lines) + "\n"


def curve_summary(runs: dict[str, list[RunResult]]) -> list[str]:
    """Whether the validation loss was still falling at the end of training, per model."""
    lines = [
        f"Change of the validation Smooth L1 over the last {TAIL_STEPS} training steps and",
        "between the last two evaluations (negative: still falling):",
        "",
        "| Model | last steps | last two evaluations | seeds still falling |",
        "|---|---|---|---|",
    ]
    for model, results in runs.items():
        tail, last = [], []
        for r in results:
            steps, values = r.history["validation_steps"], r.history["validation_smooth_l1"]
            start = next(i for i, step in enumerate(steps) if step >= steps[-1] - TAIL_STEPS)
            tail.append(values[-1] - values[start])
            last.append(values[-1] - values[-2])
        falling = sum(change < 0 for change in last)
        tail_change, last_change = report_common.interval(tail, 6), report_common.interval(last, 6)
        lines.append(
            f"| {LABELS[model]} | {tail_change} | {last_change} | {falling} of {len(results)} |"
        )
    return lines


def chosen(search: dict) -> list[str]:
    return report_common.chosen(
        search,
        LABELS,
        "Chosen configurations (search seed 100, validation Smooth L1 after inference):",
        every_tried=False,
        line=lambda label, settings, entry, is_chosen: (
            f"- {label}: {settings}; validation Smooth L1 {entry['selection_value']:.6f}."
        ),
    )


def plot_validation(runs: dict[str, list[RunResult]], path: Path) -> None:
    """Validation PSNR and Smooth L1 against the training step, one thin line per seed."""
    report_common.plot_validation(
        runs,
        path,
        panels=(("validation_psnr", "validation PSNR (dB)"),
                ("validation_smooth_l1", "validation Smooth L1")),
        colors=COLORS,
        labels=LABELS,
        title="Validation curves, every 500 steps, one line per seed",
        figsize=(13, 4.5),
        log_panels=(1,),
    )  # fmt: skip


def plot_examples(runs: dict[str, list[RunResult]], path: Path) -> None:
    """Clean, noisy and denoised test images of seed 0: one row each, one column per image."""
    first = next(iter(runs.values()))[0].artifacts["examples"]
    rows = [("clean", first["clean"]), ("noisy input", first["noisy"])]
    for model, results in runs.items():
        outputs = results[0].artifacts["examples"]["outputs"]
        if len(outputs) == 1:
            rows.append((LABELS[model], outputs[0]))
        else:
            rows += [(f"EBT after step {i + 1}", images) for i, images in enumerate(outputs)]
    columns = len(first["clean"])
    figure, axes = plt.subplots(
        len(rows), columns, figsize=(1.4 * columns + 1.6, 1.45 * len(rows)), facecolor=SURFACE
    )
    for row, (label, images) in zip(axes, rows, strict=True):
        for axis, image in zip(row, images, strict=True):
            pixels = np.clip(np.asarray(image) * 0.5 + 0.5, 0, 1)
            axis.imshow(pixels, cmap="gray", vmin=0, vmax=1)
            axis.set_xticks([])
            axis.set_yticks([])
        row[0].set_ylabel(label, rotation=0, ha="right", va="center", fontsize=9, color=TEXT)
    figure.suptitle("Test images, seed 0", color=TEXT)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    require_repository_root()
    runs = load(directory)
    summary = directory / "search.json"
    text = table(runs, read_json(summary) if summary.exists() else None)
    (directory / "table.md").write_text(text)
    print(text)
    plot_validation(runs, directory / "validation.png")
    plot_examples(runs, directory / "examples.png")


if __name__ == "__main__":
    main()
