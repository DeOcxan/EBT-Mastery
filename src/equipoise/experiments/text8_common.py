"""What the three v1.1 text8 entry modules share: `text8_lm` (training), `text8_pilot` (the
list-fixing pilot) and `text8_eval` (evaluation), as v1.0 splits `text_lm` from
`inference_g3_g4`. Each module records its own code fingerprint; the trained checkpoints and the
tuned choices are checked against the fingerprint of `text8_lm`, so a change of the evaluation
or the pilot code makes only their own results stale (method.md section 23.7).

Nothing here imports an evaluation or a pilot module, nor their records: the records of the
training stages are in `records_v11`, those of the evaluation stages in `records_evaluation` and
those of the pilot in `records_pilot`, which `text8_lm` never imports. So the fingerprint of
`text8_lm` covers training code only, and a change of an evaluation or a pilot record leaves it
and the checkpoints current (`tests/test_text8_lm.py` asserts the file set).
"""

import argparse
import dataclasses
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from equipoise.config import Family, Tier
from equipoise.experiments import cli, runner
from equipoise.experiments.protocol_config import ProtocolConfig
from equipoise.experiments.records_v11 import (
    TuningChoice,
    read_record,
    require_same_run,
    require_values,
    runtime_identity,
)
from equipoise.experiments.seeds_v11 import STAGE_RANGES, require_range
from equipoise.results import read_json
from equipoise.runtime.device import platform_differences
from equipoise.tasks.text8 import (
    TEXT8_FILE,
    Text8Data,
    TrainingSplits,
    load_text8,
    load_training_splits,
)
from equipoise.training.warmup import WarmupDecision

TRAINING_EXPERIMENT = "text8_lm"
"""The module whose fingerprint the checkpoints and the tuned choices carry, and whose name the
checkpoint directory takes (checkpoints/text8_lm/<tier>/)."""
RESULTS = Path("results/text8/lm")
DATA = Path("data/text8")
NOVEL = Path("data/text/raw")
SEED_COUNTS = {
    "final": "confirmatory_seeds",
    "warmup-robustness": "robustness_seeds",
    "c5": "confirmatory_seeds",
    "c7": "c7_seeds",
    "w5": "w5_runs",
    **dict.fromkeys(("c2", "c3", "c4", "c6", "t25", "step-sweep"), "confirmatory_seeds"),
}
"""The training configuration's field that gives each stage's default number of seeds per
family; the seeds of `tune` and of `pilot` are fixed by their configurations."""


def stage_seeds(
    stage: str, protocol: ProtocolConfig, given: Sequence[int] | None, evaluation=None
) -> list[int]:
    """The seeds of `stage`: those given, or the first of its range. `tune` takes the seeds per
    trial from the protocol and the pilot its pilot seeds (`evaluation.pilot_seeds`), and no
    others: the pilot's run set is every family with those seeds."""
    fixed = {"tune": protocol.seeds_per_trial}
    if stage == "pilot":
        fixed["pilot"] = evaluation.pilot_seeds
    if stage in fixed:
        if given is not None:
            raise ValueError(
                f"{stage} runs the first seeds of its range, as configured; no --seeds"
            )
        start = STAGE_RANGES[stage].start
        return list(range(start, start + fixed[stage]))
    if given is not None:
        return list(given)
    start = STAGE_RANGES[stage].start
    return list(range(start, start + getattr(protocol, SEED_COUNTS[stage])))


def checked_seeds(
    stage: str, protocol: ProtocolConfig, given: Sequence[int] | None, evaluation=None
) -> list[int]:
    """Before any work: the evaluation configuration, for the pilot and the evaluation stages
    (`experiments/evaluation_config.py`, passed in so that this module does not import it), is of
    the training configuration's tier; every value the stage needs is set in both, naming every
    open field; no seed is given twice; and the seeds lie in the stage's range."""
    if evaluation is not None and evaluation.tier != protocol.tier:
        raise ValueError(
            f"the training configuration is of the {protocol.tier} tier and the evaluation "
            f"configuration of the {evaluation.tier} tier; a stage reads both of one tier"
        )
    unset = protocol.unset(stage) + ([] if evaluation is None else evaluation.unset(stage))
    if unset:
        raise ValueError(
            f"the stage {stage} needs values still open at the {protocol.tier} tier: "
            + "; ".join(unset)
        )
    if given is not None and len(set(given)) != len(given):
        repeated = sorted({seed for seed in given if list(given).count(seed) > 1})
        raise ValueError(f"the seeds {repeated} are given more than once")
    seeds = stage_seeds(stage, protocol, given, evaluation)
    require_range(stage, seeds)
    return seeds


def stage_values(stage: str, protocol: ProtocolConfig, evaluation=None) -> tuple[dict, dict]:
    """The protocol values the records of `stage` depend on and carry, those of the evaluation
    configuration included for the pilot and the evaluation stages, and the SHA-256 of each
    protocol data file they come from."""
    values, sha256 = protocol.values(stage), {"training": protocol.source_sha256()}
    if evaluation is not None:
        values |= evaluation.values(stage)
        sha256["evaluation"] = evaluation.source_sha256()
    return values, sha256


PILOT_KIND = "pilot_report"
"""The kind of `pilot.json` (`records_pilot.PilotReport`), which this module reads as JSON so that
the training fingerprint does not cover the pilot's records."""


@dataclass(frozen=True)
class Choices:
    """The tuned candidate of each family (`read_choices`) and the code fingerprint of the `tune`
    records they come from (with --reuse-stale possibly not the current training code's)."""

    candidates: dict
    """By family."""
    fingerprint: str


def check_pilot_report(
    path: Path | None, stage: str, choices: Choices, values: dict, identity: dict
) -> None:
    """Before any work of `stage`, a stage that reads the test split: ValueError unless `path` is
    the pilot's pooled report (`pilot.json`) of the same tuned choices, their training
    fingerprint and every family's candidate (`choices`), made on this stage's platform
    (`identity`, compared by `runtime.device.platform_differences`), and of the same values in
    every protocol field the pilot and the stage share. The D-order of design.md section 4.9,
    item 28, in code: the test split is not read before the pilot, run on these choices, has
    fixed the list's items; and one platform across every stage ("Completely reproducible
    results are not guaranteed across PyTorch releases, individual commits, or different
    platforms", PyTorch 2.15 Reproducibility notes)."""
    then = (
        f"{stage} reads the test split, which is read only after the pilot (design.md section "
        "4.9, item 28): run the pilot first and give its pooled report with --pilot-report"
    )
    if path is None or not path.exists():
        raise ValueError(f"the pilot's pooled report is missing ({path}); {then}")
    payload = read_json(path)
    if payload.get("kind") != PILOT_KIND:
        raise ValueError(f"{path} is not the pilot's pooled report; {then}")
    if payload["training_fingerprint"] != choices.fingerprint:
        raise ValueError(
            f"{path} is the pilot of choices of other training code "
            f"({payload['training_fingerprint']}, current {choices.fingerprint}); {then}"
        )
    for family, candidate in choices.candidates.items():
        ran = payload["candidates"].get(str(family))
        if ran != candidate:
            raise ValueError(
                f"{path} is the pilot of another {family} candidate ({ran}, current "
                f"{candidate}); {then}"
            )
    ran_on = runtime_identity(payload.get("runtime"))
    differing = platform_differences(ran_on, identity)
    if differing:
        listed = "; ".join(f"{n}: pilot {ran_on.get(n)}, current {identity[n]}" for n in differing)
        raise ValueError(f"{path} is the pilot of another platform ({listed}); {then}")
    recorded = payload["protocol"]
    shared = {name: values[name] for name in values if name in recorded}
    require_values(path, {name: recorded[name] for name in shared}, shared, then)


def read_choices(
    results: Path,
    families: Sequence[Family],
    protocol: ProtocolConfig,
    warmup: WarmupDecision,
    training_fingerprint: str,
    reuse_stale: bool,
    data_sha256: str,
    identity: dict,
) -> Choices:
    """The tuned candidate of every family, checked before any work: ValueError while `tune`
    is not complete; StaleResultsError for a choice of other training code unless
    `reuse_stale`, and for nothing else; ValueError naming each field whose value tuning used
    (the values the choice carries, `ProtocolConfig.values("tune")`) differs from the current
    one, for a choice whose W or the marks it was decided over differ from the current decision
    `warmup` (a stage never decides W over other marks than tuning did), for a choice made from
    other data than `data_sha256` or on another platform than `identity`, naming each field
    (`records_v11.require_same_run`: one platform across every stage), and for choices of more
    than one code fingerprint. A value tuning did not use is no value of a choice: filling it
    leaves the choice current."""
    values = protocol.values("tune")
    decision = {"warmup": dataclasses.asdict(warmup), "warmup_marks": list(protocol.warmup_marks())}
    choices, fingerprints = {}, set()
    for family in families:
        path = results / "tune" / str(family) / "choice.json"
        if not path.exists():
            raise ValueError(f"tune is not complete for {family} ({path}); run --stage tune")
        choice = read_record(path, TuningChoice)
        if choice.code_fingerprint != training_fingerprint and not reuse_stale:
            runner.raise_stale([str(path)], "tuning choices of other training code")
        then = "run tune again: the choice was made with the recorded values"
        require_values(path, choice.protocol, values, then)
        recorded = {"warmup": choice.warmup, "warmup_marks": choice.warmup_marks}
        require_values(path, recorded, decision, "the common W was decided otherwise; " + then)
        require_same_run(path, choice, data_sha256, identity, None)
        choices[family] = choice.chosen
        fingerprints.add(choice.code_fingerprint)
    if len(fingerprints) > 1:
        raise ValueError(f"the tuned choices carry more than one code fingerprint: "
                         f"{sorted(fingerprints)}; run tune again")  # fmt: skip
    return Choices(choices, fingerprints.pop() if fingerprints else training_fingerprint)


def parser(name: str, description: str, stages: Sequence[str]) -> argparse.ArgumentParser:
    """The command line of an entry module: the shared options, its stages and --max-hours."""
    built = cli.experiment_parser(name, description, [str(f) for f in Family], cli.V1_1_DEVICES)
    cli.add_stage(built, stages, default=None)
    cli.add_max_hours(built)
    built.add_argument(
        "--pilot-report",
        type=Path,
        default=None,
        help="the pilot's pooled report (pilot.json), required by every stage that reads the "
        "test split",
    )
    return built


def load(args: argparse.Namespace, splits_only: bool) -> Text8Data | TrainingSplits:
    """The data of a stage from --data and --tier: `TrainingSplits` (no test split) when
    `splits_only`, else `Text8Data`."""
    directory = args.data or DATA
    if not (directory / TEXT8_FILE).exists():
        raise SystemExit(f"{directory / TEXT8_FILE} is missing (docs/reproducing.md, Data)")
    fast = args.tier == Tier.FAST
    return (
        load_training_splits(directory, fast) if splits_only else load_text8(directory, NOVEL, fast)
    )


def families_of(args: argparse.Namespace) -> list[Family]:
    return [Family(model) for model in (args.models or [str(f) for f in Family])]


def finish(stage: str, done: bool) -> bool:
    """Report a stage stopped by --max-hours; `done`."""
    if not done:
        runner.status(f"{stage}: stopped at a resumable point; run the same command to continue")
    return done


def today() -> str:
    return time.strftime("%Y-%m-%d")
