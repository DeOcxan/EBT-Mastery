"""Question G5 on the saved final checkpoints: G3 out of distribution (method.md 20).

    python -u -m equipoise.experiments.inference_g5 --task regression --tier full --device cpu
    python -u -m equipoise.experiments.inference_g5 --task mnist --tier full --device mps
    python -u -m equipoise.experiments.inference_g5 --task text --tier full --device mps

Loads the final checkpoints of the EBTs of one task and never trains. For every checkpoint it
measures the G3 curve of method.md 19.2 (the error after 1 to 64 inference steps from the same
initial candidates, with no noise) on out-of-distribution data:

- regression: the out-of-distribution split of method.md 16.1 (x in [4, 9));
- MNIST: the test images noised at the levels of MNIST_LEVELS (method.md 20.3);
- text: the out-of-distribution block of method.md 18.1.

No G4 value is computed. The in-distribution side of G5 is the existing G3 results of
`inference_g3_g4`; tools/g5_report.py compares the two.

The split a curve is measured on is chosen by name through `split_of`, which returns the rows of
that split of a task's data as an `EvaluationSplit`; no data object is changed. Each task uses
the `g3_curve` of its task module on those rows, the function its G3 uses on the test split;
MNIST on the test images noised by `mnist_denoising.fixed_noise` at a given level.

This module imports the three task modules of method.md 19, so its code fingerprint changes
with any of them and with this module; the fingerprints of the G3 and G4 results do not change
with this module. Results: one file per checkpoint, written as soon as it is finished, in
results/<task>/g5/<tier>/ (MNIST: one subdirectory noise-<level> per level), with summary.json.
A rerun skips a current result and stops at a stale one unless --reuse-stale, as in
`inference_g3_g4`.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch

from equipoise.config import Tier
from equipoise.data.batch import Batch
from equipoise.experiments import (
    cli,
    inference_mnist,
    inference_regression,
    inference_text,
    mnist_denoising,
    regression_g2,
    text_lm,
)
from equipoise.experiments import inference_g3_g4 as core
from equipoise.results import write_json
from equipoise.runtime.device import select_device
from equipoise.tasks.regression import make_data as make_regression_data

EXPERIMENT = "inference_g5"
SPLITS = ("test", "ood")
"""Names of the splits `split_of` can return."""
MNIST_LEVELS = {0.15: 40_002, 0.2: 40_003, 0.3: 40_004}
"""Out-of-distribution noise levels of MNIST and the seed of the fixed noise of each
(method.md 20.3); training and the in-distribution results use level 0.1 with seed 40 001."""
PRIMARY_LEVEL = 0.2
"""The MNIST level of the G5 decision (method.md 20.3)."""


# The split adapter


@dataclass(frozen=True)
class EvaluationSplit:
    """The rows a G3 curve is measured on and the name of the split they come from."""

    name: str
    rows: Batch

    def first(self, rows: int | None) -> "EvaluationSplit":
        """The first `rows` rows (all of them for None), under the same name."""
        if rows is None:
            return self
        return EvaluationSplit(self.name, self.rows.rows(slice(0, rows)))


def split_of(data, name: str) -> EvaluationSplit:
    """The split `name` ("test" or "ood") of a task's data (`RegressionData` or `TextData`, both
    of which always hold both splits). Raises if the name is unknown."""
    if name not in SPLITS:
        raise ValueError(f"unknown split {name!r}; expected one of {SPLITS}")
    return EvaluationSplit(name, {"test": data.test, "ood": data.ood}[name])


# G3 curves of one checkpoint


def envelope(saved: dict, error: str, split: dict, g3: dict, **extra) -> dict:
    """The result of one G5 curve: the error measured, the split, any task-specific fields
    `extra`, the G3 curve, and the thinking and inference settings the checkpoint `saved` was
    trained with."""
    config = saved["run"]["config"]
    return {
        "error": error,
        "split": split,
        **extra,
        "g3": g3,
        "trained_thinking": config["thinking"],
        "trained_inference": config["inference"],
    }


def regression_curve(path: Path, device: torch.device, split_name: str, rows: int | None) -> dict:
    """G3 of one regression EBT checkpoint on the split `split_name` of its own data, with the
    G3 function of `inference_regression` (initial candidates N(0, s²), s of the training split,
    from the g3_initial seed)."""
    setup, saved = regression_g2.restore(path, device)
    settings = regression_g2.TIERS[Tier(saved["run"]["tier"])]
    data = make_regression_data(settings.data, saved["run"]["config"]["data_seed"])
    split = split_of(data, split_name).first(rows)
    x = split.rows.context
    g3 = inference_regression.g3_curve(
        setup, split.rows, data.init_std, saved["run"]["seed"], device
    )
    return envelope(
        saved, "branch_distance", {"name": split.name, "rows": len(split.rows)}, g3,
        x_range=[x.min().item(), x.max().item()],
    )  # fmt: skip


def text_curve(path: Path, device: torch.device, data, split_name: str, rows: int | None) -> dict:
    """G3 of one text EBT checkpoint on the split `split_name` of `data`, with the number of
    positions it covers."""
    model, loop, saved = text_lm.restore(path, device)
    settings = text_lm.TIERS[Tier(saved["run"]["tier"])]
    split = split_of(data, split_name).first(rows)
    seed = saved["run"]["seed"]
    g3 = inference_text.g3_curve(model, loop, split.rows, settings.eval_batch, seed, device)
    return envelope(
        saved,
        "bits per character of each position",
        {"name": split.name, "rows": len(split.rows)},
        {**g3, "positions": split.rows.target.numel()},
    )


def mnist_curve(
    path: Path, device: torch.device, data, level: float, noise_seed: int, rows: int | None
) -> dict:
    """G3 of one MNIST EBT checkpoint on the test images noised at `level` with `noise_seed`."""
    model, loop, saved = mnist_denoising.restore(path, device)
    settings = mnist_denoising.TIERS[Tier(saved["run"]["tier"])]
    clean = data.test.target if rows is None else data.test.target[:rows]
    noisy = mnist_denoising.fixed_noise(data.test.target, noise_seed, level)[: len(clean)]
    g3 = inference_mnist.g3_curve(model, loop, clean, noisy, settings.eval_batch, device)
    split = {"name": "test", "rows": len(clean), "noise_level": level, "noise_seed": noise_seed}
    return envelope(saved, "pixel MSE over every pixel (PSNR)", split, g3)


# Tasks and files


@dataclass(frozen=True)
class G5Job:
    """One evaluation of G5: the curve of a checkpoint, the settings of its split and the output
    directory of its results."""

    evaluate: Callable[[Path], dict]
    split: dict
    output: Path


def ood_split(level: float | None) -> dict:
    """The split of a regression or text G5 result: the out-of-distribution split."""
    return {"name": "ood"}


def mnist_split(level: float | None) -> dict:
    """The split of an MNIST G5 result at noise `level`: the test images with that level's seed."""
    return {"name": "test", "noise_level": level, "noise_seed": MNIST_LEVELS[level]}


def level_directory(output: Path, level: float) -> Path:
    return output / f"noise-{level:g}"


def regression_jobs(tier, device, data_directory, rows, levels, output) -> list[G5Job]:
    """The out-of-distribution split of each checkpoint's own data."""

    def evaluate(path: Path) -> dict:
        return regression_curve(path, device, "ood", rows)

    return [G5Job(evaluate, ood_split(None), output)]


def mnist_jobs(tier, device, data_directory, rows, levels, output) -> list[G5Job]:
    """The test images at each out-of-distribution level, one output directory per level."""
    data = inference_mnist.load(tier, data_directory)
    jobs = []
    for level in levels or sorted(MNIST_LEVELS):
        split = mnist_split(level)

        def evaluate(path: Path, level=level, seed=split["noise_seed"]) -> dict:
            return mnist_curve(path, device, data, level, seed, rows)

        jobs.append(G5Job(evaluate, split, level_directory(output, level)))
    return jobs


def text_jobs(tier, device, data_directory, rows, levels, output) -> list[G5Job]:
    """The out-of-distribution block."""
    data = inference_text.load(tier, data_directory)

    def evaluate(path: Path) -> dict:
        return text_curve(path, device, data, "ood", rows)

    return [G5Job(evaluate, ood_split(None), output)]


@dataclass(frozen=True)
class G5Task:
    """What G5 needs of a task: the models and seeds, the G3 metric and its direction for
    `inference_g3_g4.summarize`, the default results directory, and `jobs(tier, device,
    data_directory, rows, levels, output)`, the evaluations of its splits (`levels` are those of
    MNIST)."""

    name: str
    experiment: str
    """The training experiment, whose code fingerprint the checkpoints must carry."""
    models: tuple[str, ...]
    report_seeds: tuple[int, ...]
    metric: str
    lower_is_better: bool
    results: str
    jobs: Callable[..., list[G5Job]]
    split: Callable[[float | None], dict]
    """The settings of the split of a result at an MNIST level (None for the other tasks), as
    recorded in its result files and summary and checked by tools/g5_report.py."""


TASKS = {
    "regression": G5Task(
        name="regression", experiment=regression_g2.EXPERIMENT,
        models=tuple(inference_regression.G3_MODELS),
        report_seeds=tuple(regression_g2.REPORT_SEEDS), metric="branch_distance",
        lower_is_better=True, results="results/regression", jobs=regression_jobs,
        split=ood_split,
    ),
    "mnist": G5Task(
        name="mnist", experiment=mnist_denoising.EXPERIMENT, models=("ebt",),
        report_seeds=tuple(mnist_denoising.REPORT_SEEDS), metric="psnr", lower_is_better=False,
        results="results/mnist", jobs=mnist_jobs, split=mnist_split,
    ),
    "text": G5Task(
        name="text", experiment=text_lm.EXPERIMENT, models=("ebt",),
        report_seeds=tuple(text_lm.REPORT_SEEDS), metric="bpc", lower_is_better=True,
        results="results/text", jobs=text_jobs, split=ood_split,
    ),
}  # fmt: skip
"""The G5 settings of each task; the results carry the code fingerprint of this module."""


def evaluation_of(task: G5Task, split: dict) -> core.Evaluation:
    """The G5 evaluation of `task` on the data `split` describes."""
    return core.Evaluation(
        EXPERIMENT, EXPERIMENT, task.experiment, task,
        fields={"question": "G5"}, match={"settings": split},
    )  # fmt: skip


def execute(
    task: G5Task,
    evaluate: Callable[[Path], dict],
    split: dict,
    models: Sequence[str],
    seeds: Sequence[int],
    checkpoints: Path,
    output: Path,
    device: torch.device,
    reuse_stale: bool,
    rows: int | None = None,
    replace_other_code: bool = False,
    checked: core.Checked | None = None,
) -> dict:
    """Evaluate `evaluate(path)` for every checkpoint of `models` x `seeds` and write the
    summary (`inference_g3_g4.evaluate_checkpoints`, given `checked` if the caller checked the
    jobs already). `split` describes the data; it is recorded as `settings` and is part of what
    a current result must match, with the code, the checkpoint and the row limit."""
    summary = core.evaluate_checkpoints(
        evaluation_of(task, split), evaluate, models, seeds, checkpoints, output, device,
        reuse_stale, rows, replace_other_code, checked,
    )  # fmt: skip
    # The key order of v1.0: the summary's own fields, the settings, then the provenance.
    provenance = ("reused_stale_files", "code_fingerprint", "fingerprint_module")
    summary = {
        **{key: value for key, value in summary.items() if key not in provenance},
        "settings": split,
        **{key: summary[key] for key in provenance},
    }
    write_json(output / "summary.json", summary)
    return summary


def run_task(
    name: str,
    tier: Tier,
    device: torch.device,
    checkpoints: Path,
    output: Path,
    models: Sequence[str] | None = None,
    seeds: Sequence[int] | None = None,
    data_directory: Path | None = None,
    reuse_stale: bool = False,
    rows: int | None = None,
    levels: Sequence[float] | None = None,
    replace_other_code: bool = False,
) -> dict:
    """Run G5 for one task, reading the checkpoints from `checkpoints` and writing to `output`
    (both from cli.run_paths on the command line); returns the summary of each output directory
    by its path. Every output directory (for MNIST, every noise level) is checked
    (`inference_g3_g4.check_jobs`) before any is evaluated."""
    task = TASKS[name]
    models = list(models or task.models)
    seeds = list(seeds or task.report_seeds)
    jobs = task.jobs(tier, device, data_directory, rows, levels, output)
    checked = [
        core.check_jobs(
            evaluation_of(task, job.split), models, seeds, checkpoints, job.output, reuse_stale,
            rows, replace_other_code,
        )
        for job in jobs
    ]  # fmt: skip
    return {
        str(job.output): execute(
            task, job.evaluate, job.split, models, seeds, checkpoints, job.output, device,
            reuse_stale, rows, replace_other_code, checks,
        )
        for job, checks in zip(jobs, checked, strict=True)
    }  # fmt: skip


def main() -> None:
    parser = cli.experiment_parser(EXPERIMENT, __doc__.splitlines()[0])
    parser.add_argument("--task", choices=list(TASKS), required=True)
    parser.add_argument("--levels", nargs="+", type=float, default=None,
                        help=f"MNIST noise levels, a subset of {sorted(MNIST_LEVELS)}")  # fmt: skip
    parser.add_argument("--rows", type=int, default=None, help="evaluate the first rows only")
    args = parser.parse_args()
    if args.levels is not None and args.task != "mnist":
        parser.error(f"--levels applies to the task mnist only, not {args.task}")
    unknown = sorted(set(args.levels or ()) - set(MNIST_LEVELS))
    if unknown:
        parser.error(f"unknown noise levels {unknown}; expected a subset of {sorted(MNIST_LEVELS)}")
    cli.require_repository_root()
    task, device = TASKS[args.task], select_device(args.device)
    paths = cli.run_paths(args, task.experiment, Path(task.results) / "g5")
    run_task(args.task, Tier(args.tier), device, paths.checkpoints, paths.results, args.models,
             args.seeds, args.data, args.reuse_stale, args.rows, args.levels,
             args.replace_other_code)  # fmt: skip


if __name__ == "__main__":
    main()
