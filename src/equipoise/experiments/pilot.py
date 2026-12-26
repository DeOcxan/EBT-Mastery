"""The list-fixing pilot of `text8_pilot` (design.md section 4.9, item 28; the Stage 1
measurements M2, M3 and M4), run after tuning on each family's tuned configuration at the
smallest mark.

- Data: `TrainingSplits` only, training and validation, so that no code path here can reach
  the test split.
- Run set: every family with every pilot seed of the evaluation configuration (the PILOT range
  of `seeds_v11`, disjoint from the confirmatory and tuning seeds), never a part of it chosen on
  the command line. An invocation may run any part of the set within `--max-hours`: the runs
  accumulate in the same sealed directory, and the outputs are computed only once every run of
  the set is finished; each invocation reports only how many runs are done, and how many of them
  diverged only once the whole set is finished (the runs are ordered family by family, so a count
  before the end would tell which family diverges), never which.
- Sealed directory: every run directory, log and checkpoint goes into a directory given on the
  command line, outside the repository and the results (`sealed_directory`). Nothing per run or
  per family is written anywhere else, and the status lines carry no metric
  (`units.progress_line`) and name each run by an index. The index does not hide the family (the
  run order and the FLOPs per step identify it), so no line names a run that diverged.
- Outputs, all pooled over every run of both families without labels, computed here before the
  sealed directory is packed (`report`): per metric the blinded pooled standard deviation (M2);
  per curve kind and window the blinded pooled standard deviation of the statistic of the "not
  converged" rule (M3, `training/convergence.py: late_curve_noise`); per temperature of the
  grid the mean and the blinded pooled standard deviation of the entropy and of each sample
  metric (M4). No per-family mean or standard deviation is computed anywhere.
- The archive: when every run is finished, each run's log (its run record is the first line)
  and its result record are packed into one deterministic tar archive beside the sealed
  directory (`pack`), whose SHA-256 goes into `pilot.json`; it is not opened until the
  confirmatory analysis. The working directory, with its resumable states and checkpoints, is
  deleted by the owner without opening it; the code deletes nothing.
"""

import dataclasses
import functools
import hashlib
import io
import math
import os
import tarfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch

from equipoise.config import Family
from equipoise.experiments.evaluation_config import EvaluationConfig
from equipoise.experiments.protocol_config import ProtocolConfig
from equipoise.experiments.records_pilot import PilotReport, PilotRun
from equipoise.experiments.records_v11 import (
    ParameterCheck,
    checked_record,
    read_record,
    require_same_run,
    write_record,
)
from equipoise.experiments.sample_quality import (
    SAMPLE_METRICS,
    reference_windows,
    sample_metric,
    sample_metrics,
)
from equipoise.experiments.text8_common import Choices
from equipoise.experiments.text8_setup import (
    RunSpec,
    StageContext,
    execute_run,
    largest_step_flops,
    load_mark,
    run_wall_seconds,
    runtime,
    training_validation_windows,
)
from equipoise.inference.temperature import (
    Request,
    SearchOutcome,
    draw,
    entropy_curve,
    entropy_target,
    temperature_on_curve,
)
from equipoise.runtime.files import write_atomically
from equipoise.statistics import blinded_pooled_sd
from equipoise.tasks.characters import Vocabulary
from equipoise.tasks.families import ADAPTERS, Built
from equipoise.tasks.sampling_adapters import SAMPLING
from equipoise.training.convergence import late_curve_noise, validation_value
from equipoise.training.log import Phase, RunLog

SEALED_WARNING = (
    "The archive must not be opened until the confirmatory analysis (design.md section 4.9, "
    "item 28)."
)
RUN_FILE = "pilot_run.json"
EXPERIMENT = "text8_pilot"


def inside(path: Path, directory: Path) -> bool:
    """Whether `path` is `directory` or lies inside it: each existing ancestor of the resolved
    path is compared with the directory by `os.path.samefile` (which a different spelling of the
    same directory, a symbolic link or a case-insensitive file system does not fool), and the
    resolved paths are compared as well for a directory that does not exist yet."""
    resolved, target = path.resolve(), directory.resolve()
    if resolved.is_relative_to(target):
        return True
    if not target.exists():
        return False
    return any(
        ancestor.exists() and os.path.samefile(ancestor, target)
        for ancestor in (resolved, *resolved.parents)
    )


def sealed_directory(path: Path, repository: Path, results: Sequence[Path] = ()) -> Path:
    """The resolved sealed directory; ValueError for a path inside the repository (results/
    included) or inside any directory of `results` (the --output results directory)."""
    resolved = path.resolve()
    if inside(resolved, repository):
        where = " under results/" if inside(resolved, repository / "results") else ""
        raise ValueError(
            f"the sealed directory {resolved} lies inside the repository{where}; give a "
            "directory outside it"
        )
    for directory in results:
        if inside(resolved, directory):
            raise ValueError(
                f"the sealed directory {resolved} lies inside the results directory "
                f"{directory.resolve()}; give a directory outside it"
            )
    return resolved


def archive_path(sealed: Path) -> Path:
    """The archive of the sealed directory, beside it: <directory>.tar."""
    return sealed.parent / f"{sealed.name}.tar"


def run_name(family: Family, seed: int) -> str:
    return f"{family}-seed{seed}"


def pack(sealed: Path, names: Sequence[str], archive: Path) -> tuple[str, int]:
    """Pack each run's log and result record into a deterministic tar archive (members sorted
    by path, mtime 0, owner and group 0 without names, mode 0644, no compression), written
    atomically; its SHA-256 and size. An archive already at `archive` (a finish interrupted after
    packing) is kept if packing again gives the same bytes; otherwise ValueError, and nothing is
    written."""
    members = sorted(f"runs/{name}/{file}" for name in names for file in ("log.jsonl", RUN_FILE))
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.USTAR_FORMAT) as archive_file:
        for member in members:
            data = (sealed / member).read_bytes()
            info = tarfile.TarInfo(member)
            info.size, info.mtime, info.mode = len(data), 0, 0o644
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            archive_file.addfile(info, io.BytesIO(data))
    payload = buffer.getvalue()
    sha256 = hashlib.sha256(payload).hexdigest()
    if archive.exists():
        existing = hashlib.sha256(archive.read_bytes()).hexdigest()
        if existing != sha256:
            raise ValueError(
                f"{archive} exists with other contents (SHA-256 {existing}, the runs pack to "
                f"{sha256}): the pilot was packed already from other runs"
            )
        return sha256, len(payload)
    write_atomically(archive, lambda file: file.write(payload))
    return sha256, len(payload)


def curves(log: RunLog, windows: int, batch: int) -> tuple[list, list]:
    """The trunk's validation curve (without the cool-down) and the curve ending at the
    cooled-down endpoint: the trunk's validations up to the start of the branch, then the
    branch's validation at the mark."""
    validations = [record for record in log.records() if record.kind == "validation"]
    points = [
        (record.phase, [record.flops, validation_value(record.chunk_losses, windows, batch)])
        for record in validations
    ]
    trunk = [point for phase, point in points if phase == Phase.TRUNK]
    branch = [point for phase, point in points if phase == Phase.BRANCH]
    return trunk, trunk + branch[-1:]


def check_late_curve_windows(protocol: ProtocolConfig, evaluation: EvaluationConfig) -> None:
    """Before any training: every late-curve window has a validation point at or before its
    start on both curves of every run (`training.convergence.late_change`), under the
    validation cadence, for each family's largest step cost C. The first validation, after
    `validate_every` = v steps, comes at most v · C FLOPs in; the last trunk validation at least
    (1 - c) · m - (v + 1) · C, with m the smallest mark and c the cool-down fraction (the trunk
    point lies within one step below (1 - c) · m, the last validation within v steps of it). A
    window w needs v · C ≤ (1 - w) · ((1 - c) · m - (v + 1) · C); the curve ending at the
    cooled-down endpoint, whose last point is at least m - C, then has one too. ValueError
    naming the window otherwise, so that the report cannot fail after the runs."""
    every, mark = protocol.validate_every, protocol.marks[0]
    if every < 1:
        raise ValueError("the pilot's late curves need validations during training")
    for family in Family:
        cost = largest_step_flops(protocol, family)
        first = every * cost
        last_trunk = (1 - protocol.cooldown_fraction) * mark - (every + 1) * cost
        for window in evaluation.late_curve_windows:
            if not 0 < window < 1 or first > (1 - window) * last_trunk:
                raise ValueError(
                    f"the late-curve window {window} may have no validation at or before its "
                    f"start: the first validation may come at {first} FLOPs, the last trunk "
                    f"validation as early as {last_trunk:.0f} FLOPs ({family}, validation every "
                    f"{every} steps, smallest mark {mark})"
                )


class PilotEvaluation:
    """The evaluation of one cooled-down pilot checkpoint: its BPC and its samples."""

    def __init__(
        self,
        context: StageContext,
        evaluation: EvaluationConfig,
        family: Family,
        built: Built,
        validation_windows,
        validation_tokens: torch.Tensor,
        evaluation_seed: int,
        sample_seed: int,
    ) -> None:
        protocol = context.protocol
        self.protocol, self.evaluation, self.built = protocol, evaluation, built
        self.adapter = ADAPTERS[family]
        self.characters: Vocabulary = context.vocabulary
        self.vocabulary = protocol.model.vocabulary
        self.validation_windows, self.device = validation_windows, context.device
        self.evaluation_seed = evaluation_seed
        length = evaluation.sample_length
        prompt = context.vocabulary.encode(evaluation.prompt)
        self.request = Request(
            prompt, evaluation.sample_count, length, evaluation.pilot_knob, sample_seed
        )
        # the pilot never reads the test split: its windows are the validation split's (item 8)
        # as many windows as samples (item 8)
        (self.reference,) = reference_windows(validation_tokens, evaluation.sample_count, length)
        self.target = entropy_target(validation_tokens, length, self.vocabulary).mean
        self.sampler = SAMPLING[family].sampler(built, protocol.context_length)

    def validation_bpc(self) -> float:
        return self.adapter.primary_bpc(
            self.built, self.validation_windows, self.evaluation_seed,
            self.protocol.evaluation_batch, self.device,
        ).value  # fmt: skip

    def sample_metric(self, name: str, sequences: torch.Tensor) -> float:
        return sample_metric(
            name, self.evaluation, self.characters, self.vocabulary, sequences, self.reference
        )

    @functools.cached_property
    def curve(self) -> list:
        """The samples and their entropy at every temperature of the grid."""
        return entropy_curve(
            self.sampler, self.evaluation.temperature_grid, self.request, self.vocabulary
        )

    @functools.cached_property
    def at_target(self) -> torch.Tensor | None:
        """The samples at the temperature whose entropy matches held-out text, by bisection
        between the neighbouring grid points that bracket it (design.md section 4.9, item 11);
        None if the search does not find it."""
        search = temperature_on_curve(
            self.sampler, self.target, self.request, self.vocabulary, self.curve,
            tolerance=self.evaluation.temperature_tolerance,
            max_iterations=self.evaluation.temperature_iterations,
        )  # fmt: skip
        if search.outcome is not SearchOutcome.FOUND:
            return None
        return draw(self.sampler, self.request, search.temperature).sequences

    def metric(self, name: str) -> float | None:
        """The value of the pilot metric `name`: the validation BPC, or a sample metric of the
        samples at the entropy target (one search for every sample metric)."""
        if name == "validation_bpc":
            return self.validation_bpc()
        return None if self.at_target is None else self.sample_metric(name, self.at_target)

    def entropy_curve(self, names: Sequence[str]) -> list[dict]:
        """At every temperature of the grid: the entropy of the samples and each sample metric
        (M4)."""
        return [
            {
                "temperature": point.temperature,
                "entropy": point.entropy,
                **sample_metrics(
                    names,
                    self.evaluation,
                    self.characters,
                    self.vocabulary,
                    point.samples.sequences,
                    self.reference,
                ),
            }
            for point in self.curve
        ]


METRICS = ("validation_bpc", *SAMPLE_METRICS)
"""The metrics the pilot can compute: the validation BPC and the sample metrics of
`sample_quality`, also computed along the quality-entropy curve (M4);
`EvaluationConfig.pilot_metrics` lists those it reports."""
LATE_CURVES = (("without_cooldown", "trunk_curve"), ("with_cooldown", "cooled_curve"))
"""The late-curve kinds of `pilot.json` and the curve of each run they are computed from."""


def pooled(values: Sequence[float | None]) -> dict:
    """The mean and the blinded pooled standard deviation of the defined values of every run,
    with their count; null below 2 defined values."""
    defined = [value for value in values if value is not None]
    if len(defined) < 2:
        return {"mean": None, "pooled_sd": None, "runs": len(defined)}
    return {
        "mean": math.fsum(defined) / len(defined),
        "pooled_sd": blinded_pooled_sd(defined).value,
        "runs": len(defined),
    }


def report(evaluation: EvaluationConfig, runs: Sequence[PilotRun]) -> dict:
    """The pooled outputs of every run of both families, without labels: per metric the blinded
    pooled standard deviation (M2), the late-curve noise (M3) and the quality-entropy curve
    (M4)."""
    metrics = {}
    for name in evaluation.pilot_metrics:
        summary = pooled([run.metrics[name] for run in runs])
        metrics[name] = {"pooled_sd": summary["pooled_sd"], "runs": summary["runs"]}
    windows = evaluation.late_curve_windows
    noise = {
        kind: [
            {"window": item.window, "pooled_sd": item.pooled.value, "runs": item.pooled.runs}
            for item in late_curve_noise(
                [getattr(run, curve) for run in runs if getattr(run, curve)], windows
            )
        ]
        for kind, curve in LATE_CURVES
    }
    quantities = ("entropy", *(m for m in SAMPLE_METRICS if m in evaluation.pilot_metrics))
    curve = [
        {
            "temperature": temperature,
            **{q: pooled([run.entropy_curve[i][q] for run in runs]) for q in quantities},
        }
        for i, temperature in enumerate(evaluation.temperature_grid)
    ]
    return {"metrics": metrics, "late_curve_noise": noise, "entropy_curve": curve}


@dataclass(frozen=True)
class RunSet:
    """The pilot's run set: every family with every pilot seed, in that order."""

    families: tuple
    seeds: tuple

    @property
    def runs(self) -> list[tuple[Family, int]]:
        return [(family, seed) for family in self.families for seed in self.seeds]

    @property
    def names(self) -> list[str]:
        return [run_name(family, seed) for family, seed in self.runs]


def read_runs(sealed: Path, names: Sequence[str]) -> list[PilotRun]:
    return [read_record(sealed / "runs" / name / RUN_FILE, PilotRun) for name in names]


def write_report(
    path: Path,
    evaluation: EvaluationConfig,
    sealed: Path,
    run_set: RunSet,
    script_sha256: str,
    parameters: ParameterCheck,
    choices: Choices,
    ran_on: dict,
) -> PilotReport:
    """Compute the pooled outputs, pack the archive and write `pilot.json` to `path`, with the
    run set (the pilot seeds and the families), the parameter counts of both families
    (design.md section 4.1), the tuned choices the pilot ran on: their training fingerprint
    and each family's candidate (design.md section 4.9, item 28, the D-order), and the platform
    it ran on (`ran_on`, its `text8_setup.runtime`)."""
    outputs = report(evaluation, read_runs(sealed, run_set.names))
    sha256, size = pack(sealed, run_set.names, archive_path(sealed))
    counts = {
        key: value
        for key, value in dataclasses.asdict(parameters).items()
        if key not in ("code_fingerprint", "data_sha256", "protocol", "protocol_sha256")
    }
    result = PilotReport(
        len(run_set.names), list(run_set.seeds), [str(f) for f in run_set.families],
        outputs["metrics"], outputs["late_curve_noise"], outputs["entropy_curve"], counts,
        sha256, size, script_sha256, choices.fingerprint,
        {str(family): candidate for family, candidate in choices.candidates.items()}, ran_on,
        parameters.code_fingerprint,
        parameters.data_sha256,
        parameters.protocol, parameters.protocol_sha256,
    )  # fmt: skip
    write_record(path, result)
    return result


def run_pilot(
    context: StageContext,
    evaluation: EvaluationConfig,
    run_set: RunSet,
    sealed: Path,
    candidates: dict[Family, dict],
    train: str,
) -> tuple[int, int]:
    """Train and evaluate the runs of `run_set` into the sealed directory, in order, skipping
    those already recorded there, until every run is recorded or the time runs out (the run that
    is cut is resumable, and no later run starts); the number of runs recorded and how many of
    them diverged. A diverged run keeps its record with every value null and no curve. A run
    recorded with other protocol values than the current ones is refused, naming each field."""
    protocol = context.protocol
    unknown = sorted(set(evaluation.pilot_metrics) - set(METRICS))
    if unknown:
        raise ValueError(f"no pilot metric {unknown}; the pilot computes {list(METRICS)}")
    validation_windows = context.windows(context.validation)
    validation_tokens = context.vocabulary.encode(context.validation)
    curve_rows = len(training_validation_windows(protocol, context.vocabulary, context.validation))
    names = [m for m in SAMPLE_METRICS if m in evaluation.pilot_metrics]
    done = diverged = 0
    then = "the pilot's runs must all be of one protocol; give a new sealed directory"
    for index, (family, seed) in enumerate(run_set.runs, start=1):
        directory = sealed / "runs" / run_name(family, seed)
        stored = checked_record(directory / RUN_FILE, context.stamp, then)
        if stored is not None:
            require_same_run(
                directory / RUN_FILE,
                stored,
                context.data_sha256,
                context.identity,
                candidates[family],
            )
            done += 1
            diverged += stored.diverged
            continue
        spec = RunSpec(
            "pilot", family, candidates[family], seed, directory, protocol.marks[:1], train,
            context.warmup, experiment=EXPERIMENT, label=f"run {index}",
        )  # fmt: skip
        outcome, built, run_seeds = execute_run(context, spec)
        if outcome is not None and not outcome.finished:
            return done, diverged
        if outcome is None:
            values, trunk, cooled = dict.fromkeys(evaluation.pilot_metrics), [], []
            curve = [
                {"temperature": t, "entropy": None, **dict.fromkeys(names)}
                for t in evaluation.temperature_grid
            ]
        else:
            load_mark(built, outcome.marks[0])
            pilot_evaluation = PilotEvaluation(
                context, evaluation, family, built, validation_windows, validation_tokens,
                run_seeds["validation"], run_seeds["samples"],
            )  # fmt: skip
            values = {name: pilot_evaluation.metric(name) for name in evaluation.pilot_metrics}
            curve = pilot_evaluation.entropy_curve(names)
            log = RunLog(directory / "log.jsonl")
            trunk, cooled = curves(log, curve_rows, protocol.evaluation_batch)
        run = PilotRun(
            str(family), seed, outcome is None, values, trunk, cooled, curve, candidates[family],
            runtime(context.device, run_wall_seconds(directory)), *context.stamp.fields(),
        )  # fmt: skip
        write_record(directory / RUN_FILE, run)
        done += 1
        diverged += outcome is None
    return done, diverged
