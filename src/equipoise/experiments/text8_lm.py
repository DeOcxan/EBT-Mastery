"""The v1.1 training runs on text8 (method.md sections 21 to 23).

Stages: `tune` (item 7), `final` (C1, and the checkpoints of the evaluation stages),
`warmup-robustness` (W / 2 and 2 W at the smallest mark, item 7), `c5`, `c7` and `w5`
(`training_stages.py`). The pilot is `text8_pilot` and the evaluation stages are `text8_eval`; this
module imports neither, so its code fingerprint, which every checkpoint and tuned choice carries,
covers training code only. Each stage checks, before any work, that the protocol configuration holds
every value it needs, that its seeds lie in its range, the equal parameters of design.md section
4.1, the common warm-up (`training/warmup.py`) and the marks fixed after it, that no record of other
code or of other protocol values would be replaced, and that the tuned choices were made with the
values tuning uses now (`text8_common.read_choices`). Each accepts `--max-hours` and stops at a
resumable point; the same command continues it.
"""

import time
from collections.abc import Callable, Sequence
from pathlib import Path

import torch

from equipoise.config import Family
from equipoise.experiments import cli, runner, training_stages
from equipoise.experiments.protocol_config import TIERS, ProtocolConfig
from equipoise.experiments.records_v11 import Stamp, check_other_code, write_record
from equipoise.experiments.text8_common import (
    RESULTS,
    TRAINING_EXPERIMENT,
    check_pilot_report,
    checked_seeds,
    families_of,
    finish,
    load,
    parser,
    read_choices,
    stage_values,
)
from equipoise.experiments.text8_setup import StageContext, check_parameters, warmup_decision
from equipoise.experiments.tuning import check_budget, tune_family
from equipoise.experiments.units import Deadline
from equipoise.fingerprint import code_fingerprint
from equipoise.runtime.device import select_device
from equipoise.tasks.families import ADAPTERS
from equipoise.tasks.text8 import Text8Data, TrainingSplits

EXPERIMENT = TRAINING_EXPERIMENT
TRAINING_STAGES = {
    "final": training_stages.final_stage,
    "warmup-robustness": training_stages.robustness_stage,
    "c5": training_stages.c5_stage,
    "c7": training_stages.c7_stage,
    "w5": training_stages.w5_stage,
}
"""The confirmatory training stages, which read the tuned choices."""
STAGES = ("tune", *TRAINING_STAGES)


def trial_spaces(protocol: ProtocolConfig) -> dict[Family, list[dict]]:
    """Every family's declared trials (`FamilyAdapter.trial_space`), computed once per
    invocation and checked for the equal budget (`check_budget`)."""
    spaces = {
        family: ADAPTERS[family].trial_space(axes) for family, axes in protocol.trial_axes.items()
    }
    check_budget(spaces, protocol.trial_total, protocol.trial_reserve)
    return spaces


def tune_stage(
    context: StageContext,
    families: Sequence[Family],
    seeds: Sequence[int],
    spaces: dict[Family, list[dict]],
    results,
    checkpoints,
    train: str,
) -> bool:
    """Tune every family in turn on its declared `spaces` with the trial `seeds`; False if the
    time ran out."""
    for family in families:
        choice = tune_family(
            context, family, spaces[family], seeds, results / "tune", checkpoints / "tune", train
        )
        if choice is None:
            return False
        write_record(results / "tune" / str(family) / "choice.json", choice)
    return True


def execute(
    stage: str,
    protocol: ProtocolConfig,
    data: Text8Data | TrainingSplits,
    device: torch.device,
    families: Sequence[Family],
    seeds: Sequence[int] | None,
    paths: cli.RunPaths,
    max_hours: float | None = None,
    reuse_stale: bool = False,
    replace_other_code: bool = False,
    clock: Callable[[], float] = time.monotonic,
    pilot_report: Path | None = None,
) -> bool:
    """Run the training stage `stage`; True when it is complete, False when `max_hours` ran out
    first (the same call continues it). Every check runs before any work: every stage but `tune`
    reads the test split, and runs only after the pilot of its training code and values
    (`pilot_report`, `check_pilot_report`)."""
    seeds = checked_seeds(stage, protocol, seeds)
    fingerprint = code_fingerprint(EXPERIMENT)
    values, sha256 = stage_values(stage, protocol)
    # The equal parameters of design.md section 4.1, once per protocol, before any training.
    parameters = check_parameters(protocol, Stamp(fingerprint, data.sha256, values, sha256))
    warmup = warmup_decision(protocol)
    training_stages.check_stage(protocol, stage, warmup)
    context = StageContext(
        protocol, data.vocabulary, data.validation, data.sha256, fingerprint, device,
        Deadline(max_hours, clock), clock, warmup, values, sha256,
    )  # fmt: skip
    spaces = trial_spaces(protocol) if stage == "tune" else {}
    provenance = runner.Provenance(fingerprint, reuse_stale, replace_other_code)
    results, checkpoints = paths.results, paths.checkpoints
    check_other_code(results / stage, provenance, values)
    choices = (
        None
        if stage == "tune"
        else read_choices(
            results, families, protocol, context.warmup, fingerprint, reuse_stale,
            context.data_sha256, context.identity,
        )
    )  # fmt: skip
    if choices is not None:  # the last check: every other one names a more specific cause first
        check_pilot_report(pilot_report, stage, choices, values, context.identity)
    write_record(results / stage / "parameters.json", parameters)
    if stage == "tune":
        done = tune_stage(context, families, seeds, spaces, results, checkpoints, data.train)
    else:
        done = TRAINING_STAGES[stage](
            context, families, seeds, results, checkpoints, data, choices.candidates
        )
    return finish(stage, done)


def main() -> None:
    args = parser(EXPERIMENT, __doc__.splitlines()[0], STAGES).parse_args()
    cli.require_repository_root()
    data = load(args, splits_only=args.stage == "tune")
    done = execute(
        args.stage, TIERS[args.tier], data, select_device(args.device), families_of(args),
        args.seeds, cli.run_paths(args, EXPERIMENT, RESULTS), args.max_hours, args.reuse_stale,
        args.replace_other_code, pilot_report=args.pilot_report,
    )  # fmt: skip
    raise SystemExit(0 if done else 3)


if __name__ == "__main__":
    main()
