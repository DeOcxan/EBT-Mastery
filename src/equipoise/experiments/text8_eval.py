"""The v1.1 evaluation stages on text8 (method.md section 23.7): `c2` (C2 and W3) and `c6`
(`generation_v11.py`), `c3` (C3 and W4, `selection_v11.py`), `c4`, `t25` and `step-sweep`
(`evaluation_v11.py`), on the cooled-down checkpoints of `final` of `text8_lm`.

Each checkpoint is checked against the fingerprint of the training code (`text8_lm`), as
`inference_g3_g4` checks its checkpoints against the training experiment, and its `final` record
against the protocol values `final` depends on; each record carries the fingerprint of this module
and the values it depends on, so a change of the evaluation code (`text8_pilot` and this module
alone import `experiments/evaluation_config.py`) or of an evaluation value makes only the evaluation
records stale that depend on it. Each stage checks, before any work, that the training and
evaluation configurations are of one tier and hold every value it needs, that its seeds and its
checkpoints' seeds are confirmatory, and that no record of other evaluation code or values would be
replaced. It works in atomic items, skips current ones and honours `--max-hours` between items.
"""

import time
from collections.abc import Callable, Sequence
from pathlib import Path

import torch

from equipoise.config import Family
from equipoise.experiments import cli, evaluation_v11, generation_v11, runner, selection_v11
from equipoise.experiments.evaluation_config import EVALUATION_TIERS, EvaluationConfig
from equipoise.experiments.protocol_config import TIERS, ProtocolConfig
from equipoise.experiments.records_v11 import check_other_code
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
from equipoise.experiments.text8_setup import StageContext, warmup_decision
from equipoise.experiments.units import Deadline
from equipoise.fingerprint import code_fingerprint
from equipoise.runtime.device import select_device
from equipoise.tasks.text8 import Text8Data

EXPERIMENT = "text8_eval"
EVALUATION_STAGES = {
    "c2": generation_v11.c2_items,
    "c3": selection_v11.c3_items,
    "c4": evaluation_v11.c4_items,
    "c6": generation_v11.c6_items,
    "t25": evaluation_v11.t25_items,
    "step-sweep": evaluation_v11.sweep_items,
}
"""The evaluation stages, each the work items over the checkpoints of `final`."""


def execute(
    stage: str,
    protocol: ProtocolConfig,
    evaluation: EvaluationConfig,
    data: Text8Data,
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
    """Run the evaluation stage `stage`; True when it is complete, False when `max_hours` ran
    out first (the same call continues it). Every check runs before any work: every evaluation
    stage reads the test split, and runs only after the pilot of the training code and values
    (`pilot_report`, `check_pilot_report`)."""
    seeds = checked_seeds(stage, protocol, seeds, evaluation)
    fingerprint = code_fingerprint(EXPERIMENT)
    values, sha256 = stage_values(stage, protocol, evaluation)
    provenance = runner.Provenance(fingerprint, reuse_stale, replace_other_code)
    results = paths.results
    check_other_code(results / stage, provenance, values)
    context = StageContext(
        protocol, data.vocabulary, data.validation, data.sha256, fingerprint, device,
        Deadline(max_hours, clock), clock, None, values, sha256,
    )  # fmt: skip
    training = code_fingerprint(TRAINING_EXPERIMENT)
    # The pilot gate before anything is written (design.md section 4.9, item 28, the D-order):
    # `final_checkpoints` writes the EvaluationExcluded records of diverged runs.
    choices = read_choices(
        results, families, protocol, warmup_decision(protocol), training, reuse_stale,
        context.data_sha256, context.identity,
    )  # fmt: skip
    check_pilot_report(pilot_report, stage, choices, values, context.identity)
    found = evaluation_v11.final_checkpoints(
        context, evaluation, stage, families, seeds, results, paths.checkpoints, training,
        replace_other_code, choices.candidates,
    )  # fmt: skip
    items = EVALUATION_STAGES[stage](context, evaluation, found, results, data)
    return finish(stage, evaluation_v11.run_items(context, items))


def main() -> None:
    args = parser(EXPERIMENT, __doc__.splitlines()[0], tuple(EVALUATION_STAGES)).parse_args()
    cli.require_repository_root()
    done = execute(
        args.stage, TIERS[args.tier], EVALUATION_TIERS[args.tier], load(args, splits_only=False),
        select_device(args.device), families_of(args), args.seeds,
        cli.run_paths(args, TRAINING_EXPERIMENT, RESULTS), args.max_hours, args.reuse_stale,
        args.replace_other_code, pilot_report=args.pilot_report,
    )  # fmt: skip
    raise SystemExit(0 if done else 3)


if __name__ == "__main__":
    main()
