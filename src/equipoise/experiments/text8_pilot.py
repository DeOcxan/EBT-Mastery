"""The list-fixing pilot on text8 (design.md section 4.9, item 28; method.md section 23.7).

It runs after `tune` of `text8_lm`, on each family's tuned configuration, and refuses tuned choices
of other training code (they carry the fingerprint of `text8_lm`) or made with other values than
tuning uses now (`text8_common.read_choices`), and an evaluation configuration of another tier than
the training configuration's. Its run set is every family with every pilot seed of the evaluation
configuration: neither --models nor --seeds is accepted. An invocation may run any part of the set
within --max-hours, and ends with one line about the runs: how many of them are done, and, once
every run is finished, how many diverged, never which (the runs are ordered family by family, so a
count before the end would tell which family diverges); `pilot.json` and the archive are written
only once every run is finished. Its
own code fingerprint and the SHA-256 of this file are what `pilot.json` records. The machinery (the
sealed directory, the metrics, the pooled outputs and the archive) is `pilot.py`.
"""

import hashlib
import time
from collections.abc import Callable
from pathlib import Path

import torch

from equipoise.config import Family
from equipoise.experiments import cli
from equipoise.experiments.evaluation_config import EVALUATION_TIERS, EvaluationConfig
from equipoise.experiments.pilot import (
    EXPERIMENT,
    SEALED_WARNING,
    RunSet,
    archive_path,
    check_late_curve_windows,
    run_pilot,
    sealed_directory,
    write_report,
)
from equipoise.experiments.protocol_config import TIERS, ProtocolConfig
from equipoise.experiments.records_v11 import Stamp
from equipoise.experiments.report_config import REPORT_TIERS, check_minimum_effect_sources
from equipoise.experiments.runner import status
from equipoise.experiments.text8_common import (
    RESULTS,
    TRAINING_EXPERIMENT,
    checked_seeds,
    load,
    parser,
    read_choices,
    stage_values,
    today,
)
from equipoise.experiments.text8_setup import (
    StageContext,
    check_parameters,
    runtime,
    warmup_decision,
)
from equipoise.experiments.units import Deadline
from equipoise.fingerprint import code_fingerprint
from equipoise.runtime.device import select_device
from equipoise.tasks.text8 import TrainingSplits

PILOT_REPORTS = Path("results/v1.1-stage1")


def script_sha256() -> str:
    """The SHA-256 of this file, recorded in pilot.json with the code fingerprint (design.md
    section 4.9, item 28)."""
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def default_report(tier: str) -> Path:
    """`pilot.json` without --output: results/v1.1-stage1/<date>/<tier>/pilot.json."""
    return PILOT_REPORTS / today() / tier / "pilot.json"


def execute(
    protocol: ProtocolConfig,
    evaluation: EvaluationConfig,
    data: TrainingSplits,
    device: torch.device,
    paths: cli.RunPaths,
    sealed: Path,
    pilot_report: Path,
    repository: Path,
    max_hours: float | None = None,
    reuse_stale: bool = False,
    clock: Callable[[], float] = time.monotonic,
) -> bool:
    """The pilot's runs into `sealed`, then, once every run of the set is finished, its pooled
    outputs to `pilot_report` and the archive beside `sealed`; True when complete, False when
    `max_hours` ran out first (the same call continues it). Every check runs before any work:
    the sealed directory lies outside `repository` and outside the results directory
    (`paths.results`, the --output directory when one is given), and every minimum-effect source
    of the tier's rule configuration is a pilot metric measured at the knob it assumes."""
    if hasattr(data, "test"):
        raise TypeError("the pilot reads TrainingSplits only, never the test split")
    seeds = checked_seeds("pilot", protocol, None, evaluation)
    sealed = sealed_directory(sealed, repository, (paths.results,))
    run_set = RunSet(tuple(Family), tuple(seeds))
    fingerprint = code_fingerprint(EXPERIMENT)
    values, sha256 = stage_values("pilot", protocol, evaluation)
    stamp = Stamp(fingerprint, data.sha256, values, sha256)
    parameters = check_parameters(protocol, stamp)
    warmup = warmup_decision(protocol)
    training = code_fingerprint(TRAINING_EXPERIMENT)
    context = StageContext(
        protocol, data.vocabulary, data.validation, data.sha256, fingerprint, device,
        Deadline(max_hours, clock), clock, warmup, values, sha256,
    )  # fmt: skip
    choices = read_choices(
        paths.results, run_set.families, protocol, warmup, training, reuse_stale, data.sha256,
        context.identity,
    )  # fmt: skip
    check_late_curve_windows(protocol, evaluation)
    # The minimum effects the report reads from the pilot (design.md section 4.9, item 1).
    check_minimum_effect_sources(REPORT_TIERS[evaluation.tier], evaluation.pilot_metrics,
                                 evaluation.pilot_knob)  # fmt: skip
    done, diverged = run_pilot(context, evaluation, run_set, sealed, choices.candidates, data.train)
    total = len(run_set.runs)
    # The only line about the runs: how many are done. How many diverged is a pooled output,
    # reported once the whole set is finished: the runs are ordered family by family, so a
    # count after an invocation cut inside the set would tell which family diverges.
    if done < total:
        status(f"pilot: {done} of {total} runs done")
        return False
    status(f"pilot: {done} of {total} runs done, {diverged} diverged")
    report = write_report(
        pilot_report, evaluation, sealed, run_set, script_sha256(), parameters, choices,
        runtime(context.device, None),
    )  # fmt: skip
    status(f"pilot: archive {archive_path(sealed)}, SHA-256 {report.archive_sha256}; pooled "
           f"outputs in {pilot_report}")  # fmt: skip
    status(SEALED_WARNING)
    status(f"Delete the working directory {sealed} without opening it; the code deletes nothing.")
    return True


def main() -> None:
    built = parser(EXPERIMENT, __doc__.splitlines()[0], ("pilot",))
    built.add_argument(
        "--sealed",
        type=Path,
        required=True,
        help="the pilot's sealed working directory, outside the repository",
    )
    args = built.parse_args()
    if args.models is not None or args.seeds is not None:
        built.error("the pilot runs every family with the pilot seeds: no --models, no --seeds")
    repository = cli.require_repository_root()
    report = default_report(args.tier) if args.output is None else args.output / "pilot.json"
    done = execute(
        TIERS[args.tier], EVALUATION_TIERS[args.tier], load(args, splits_only=True),
        select_device(args.device), cli.run_paths(args, TRAINING_EXPERIMENT, RESULTS), args.sealed,
        report, repository, args.max_hours, args.reuse_stale,
    )  # fmt: skip
    raise SystemExit(0 if done else 3)


if __name__ == "__main__":
    main()
