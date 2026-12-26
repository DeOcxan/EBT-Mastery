"""The evaluation stages of text8_eval, and what they share (method.md section 23.7).

Every evaluation stage reads cooled-down checkpoints of `final` only and never writes to them
(`final_checkpoints`): each needs its `final` record, written with the protocol values `final`
depends on now, a seed in the CONFIRMATORY range, and the code fingerprint of the current
training code (`text8_lm`) unless `--replace-other-code`; a
checkpoint that does not exist because its `final` run diverged before the mark is recorded as
`EvaluationExcluded` and skipped. Its records carry the fingerprint of the evaluation code
(`text8_eval`), and its settings come from the evaluation configuration
(`experiments/evaluation_config.py`). Its work is a sequence of
atomic items, one record each (`run_items`): an item whose current record exists is skipped, and
`--max-hours` is honoured between items, an item starting only if the time left exceeds the
longest item so far.

Here are also the BPC stages: `c4` (C4, the test split against the out-of-distribution text),
`t25` (design.md section 4.9, item 25: the EBT at 1, 2 and 4 steps) and `step-sweep` (item 10's
secondary step counts, with their FLOPs).
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from equipoise.config import Family
from equipoise.experiments import runner
from equipoise.experiments.evaluation_config import EvaluationConfig
from equipoise.experiments.protocol_config import ProtocolConfig
from equipoise.experiments.records_evaluation import (
    EvaluationExcluded,
    OodResult,
    StepCountResult,
    SweepResult,
)
from equipoise.experiments.records_v11 import (
    DivergedRun,
    MarkResult,
    ResultRecord,
    read_record,
    require_same_run,
    require_values,
    reusable,
    write_record,
)
from equipoise.experiments.seeds_v11 import CONFIRMATORY
from equipoise.experiments.text8_setup import (
    SOURCES,
    StageContext,
    family_config,
    load_mark,
    runtime,
)
from equipoise.runtime.seeding import run_seeds
from equipoise.tasks.families import ADAPTERS, Built, evaluated_steps
from equipoise.tasks.text8 import Text8Data
from equipoise.training.engine import mark_path, read_state


def t25_steps(protocol: ProtocolConfig) -> tuple[int, ...]:
    """The small step counts of item 25: 1, 2 and the evaluated count, the EBT's largest trained
    step count (`families.evaluated_steps`; 4 in S2), in increasing order."""
    return tuple(sorted({1, 2, evaluated_steps(protocol.thinking)}))


DISTANCE_POINTS: dict[str, Callable[[Text8Data], str]] = {
    "ood": lambda data: data.ood.text,
}
"""The out-of-distribution texts item 25 can evaluate at, by name (item 25 chooses)."""


@dataclass(frozen=True)
class Checkpoint:
    """A cooled-down checkpoint of `final` and its record."""

    family: Family
    seed: int
    mark: int
    path: Path
    record: MarkResult

    def directory(self, results: Path, stage: str) -> Path:
        return results / stage / str(self.family) / f"seed{self.seed}" / f"mark-{self.mark}"


def final_checkpoints(
    context: StageContext,
    evaluation: EvaluationConfig,
    stage: str,
    families: Sequence[Family],
    seeds: Sequence[int],
    results: Path,
    checkpoints: Path,
    training_fingerprint: str,
    replace_other_code: bool,
    candidates: dict,
) -> list[Checkpoint]:
    """The checkpoints of `final` that `stage` evaluates (the marks of
    `evaluation_marks[stage]`), checked before any work: each needs its `final` record and a
    seed in CONFIRMATORY; a checkpoint written by other training code than
    `training_fingerprint` (that of `text8_lm`, not of the evaluation code) is refused unless
    `replace_other_code`, as `inference_g3_g4` checks its checkpoints against the training
    experiment. A mark without a record whose `final` run diverged (its `DivergedRun`) is not
    evaluated: once every check has passed, an `EvaluationExcluded` record is written where its
    records would be (`excluded_path`); the marks the run reached are evaluated as usual. ValueError
    for a mark with neither a record nor a `DivergedRun`, and for a `final` record or
    `DivergedRun` written with other protocol values than those `final` depends on now
    (`ProtocolConfig.values("final")`), naming each differing field: the checkpoint was trained
    under another protocol. ValueError too for a `final` record or `DivergedRun` of another
    candidate than the family's current tuned choice (`candidates`, by family) or made on
    another platform than this evaluation's, or from other data (`records_v11.require_same_run`):
    one platform and one candidate across every stage ("Completely reproducible results are not
    guaranteed across PyTorch releases, individual commits, or different platforms", PyTorch 2.15
    Reproducibility notes)."""
    expected = context.protocol.values("final")
    identity = context.identity
    then = "run final again: its checkpoints were trained with the recorded values"
    found, other, excluded = [], [], []
    for family in families:
        for seed in seeds:
            run = f"{family}/seed{seed}"
            if seed not in CONFIRMATORY:
                raise ValueError(
                    f"seed {seed} is not a confirmatory seed ({CONFIRMATORY}); an evaluation "
                    "stage reads confirmatory checkpoints only"
                )
            diverged_path = results / "final" / run / "diverged.json"
            for mark in evaluation.evaluation_marks[stage]:
                record_path = results / "final" / run / f"mark-{mark}.json"
                if not record_path.exists():
                    if not diverged_path.exists():
                        raise ValueError(f"{record_path} is missing: run final first")
                    diverged = read_record(diverged_path, DivergedRun)
                    require_values(diverged_path, diverged.protocol, expected, then)
                    require_same_run(diverged_path, diverged, context.data_sha256, identity,
                                     candidates[family])  # fmt: skip
                    if diverged.code_fingerprint != training_fingerprint:
                        other.append(f"{diverged_path} (code {diverged.code_fingerprint})")
                    excluded.append((family, seed, mark, diverged, diverged_path))
                    continue
                record = read_record(record_path, MarkResult)
                require_values(record_path, record.protocol, expected, then)
                require_same_run(record_path, record, context.data_sha256, identity,
                                 candidates[family])  # fmt: skip
                if record.seed not in CONFIRMATORY:
                    raise ValueError(
                        f"{record_path}: seed {record.seed} is not a confirmatory seed "
                        f"({CONFIRMATORY}); an evaluation stage reads confirmatory checkpoints only"
                    )
                path = mark_path(checkpoints / "final" / run, mark)
                if not path.exists():
                    raise FileNotFoundError(f"{path} is missing")
                written_by = read_state(path)["provenance"]["code_fingerprint"]
                if written_by != training_fingerprint:
                    other.append(f"{path} (code {written_by})")
                found.append(Checkpoint(family, seed, mark, path, record))
    if other and not replace_other_code:
        runner.raise_other_code_checkpoints(other)
    for family, seed, mark, diverged, diverged_path in excluded:
        record = EvaluationExcluded(
            stage, str(family), seed, mark, diverged.reason,
            diverged_path.relative_to(results).as_posix(), diverged.code_fingerprint,
            diverged.candidate, runtime(context.device, None), *context.stamp.fields(),
        )  # fmt: skip
        write_record(excluded_path(results, stage, family, seed, mark), record)
    return found


def excluded_path(results: Path, stage: str, family: Family, seed: int, mark: int) -> Path:
    """Where the `EvaluationExcluded` record of a checkpoint goes: beside its records."""
    return results / stage / str(family) / f"seed{seed}" / f"mark-{mark}.excluded.json"


def load(context: StageContext, checkpoint: Checkpoint) -> tuple[Built, dict]:
    """The family of `checkpoint` built afresh with its record's candidate and the checkpoint
    loaded (read only), with the seeds of the run's random sources."""
    adapter = ADAPTERS[checkpoint.family]
    config = family_config(context.protocol, checkpoint.family, checkpoint.record.candidate)
    built = adapter.build(config, 0, context.device)
    load_mark(built, checkpoint.path)
    return built, run_seeds(SOURCES, checkpoint.seed)


Item = tuple[Path, Callable[[], ResultRecord], Checkpoint]
"""An evaluation item: where its record goes, how to make it, and the checkpoint it evaluates."""


def evaluated(context: StageContext, checkpoint: Checkpoint) -> tuple[str, dict, dict]:
    """What every evaluation record carries before its stamp: the training fingerprint and the
    candidate of the checkpoint (its `final` record's) and the runtime it was evaluated on."""
    return (checkpoint.record.code_fingerprint, checkpoint.record.candidate,
            runtime(context.device, None))  # fmt: skip


def run_items(context: StageContext, items: Sequence[Item]) -> bool:
    """Evaluate and write each item's record in turn, skipping one that is reusable
    (`records_v11.reusable`: the same code, values, data, platform and checkpoint candidate) and
    evaluates the same checkpoint training (its `training_fingerprint`); ValueError for a record
    of another platform, candidate or checkpoint training, which is never reused (owner,
    2026-12-03). False if the time left fell below the longest item so far (the same command
    continues)."""
    longest = 0.0
    for path, evaluate, checkpoint in items:
        stored = reusable(path, context.stamp, context.identity, checkpoint.record.candidate)
        if stored is not None:
            if stored.training_fingerprint != checkpoint.record.code_fingerprint:
                raise ValueError(
                    f"{path} evaluated a checkpoint of other training code "
                    f"({stored.training_fingerprint}, current "
                    f"{checkpoint.record.code_fingerprint}); move it aside"
                )
            continue
        remaining = context.deadline.remaining()
        if remaining is not None and remaining <= longest:
            return False
        start = context.clock()
        record = evaluate()
        longest = max(longest, context.clock() - start)
        write_record(path, record)
    return True


def c4_items(
    context: StageContext,
    evaluation: EvaluationConfig,
    checkpoints: Sequence[Checkpoint],
    results: Path,
    data: Text8Data,
) -> list[Item]:
    """C4: the BPC on the test split and on the out-of-distribution text, and their ratio."""
    protocol = context.protocol
    test, ood = context.windows(data.test), context.windows(data.ood.text)

    def evaluate(checkpoint: Checkpoint) -> OodResult:
        built, seeds = load(context, checkpoint)
        adapter = ADAPTERS[checkpoint.family]
        on_test, on_ood = (
            adapter.primary_bpc(
                built, windows, seeds["validation"], protocol.evaluation_batch, context.device
            )
            for windows in (test, ood)
        )
        return OodResult(
            str(checkpoint.family), checkpoint.seed, checkpoint.mark, on_test.value,
            on_ood.value, on_ood.value / on_test.value, on_test.label,
            *evaluated(context, checkpoint), *context.stamp.fields(),
        )  # fmt: skip

    return [
        (
            checkpoint.directory(results, "c4").with_suffix(".json"),
            lambda c=checkpoint: evaluate(c),
            checkpoint,
        )
        for checkpoint in checkpoints
    ]


def ebt_only(checkpoints: Sequence[Checkpoint]) -> list[Checkpoint]:
    return [checkpoint for checkpoint in checkpoints if checkpoint.family is Family.EBT]


def t25_items(
    context: StageContext,
    evaluation: EvaluationConfig,
    checkpoints: Sequence[Checkpoint],
    results: Path,
    data: Text8Data,
) -> list[Item]:
    """Item 25: the EBT's BPC at 1, 2 and 4 steps on the test split and at each distance point."""
    protocol = context.protocol
    unknown = sorted(set(evaluation.distance_points) - set(DISTANCE_POINTS))
    if unknown:
        raise ValueError(f"no distance point {unknown}; available: {list(DISTANCE_POINTS)}")
    splits = {"test": data.test} | {
        name: DISTANCE_POINTS[name](data) for name in evaluation.distance_points
    }
    windows = {name: context.windows(text) for name, text in splits.items()}

    def evaluate(checkpoint: Checkpoint, split: str, steps: int) -> StepCountResult:
        built, seeds = load(context, checkpoint)
        bpc = ADAPTERS[Family.EBT].bpc(
            built, windows[split], seeds["validation"], protocol.evaluation_batch,
            context.device, steps,
        )  # fmt: skip
        return StepCountResult(
            checkpoint.seed, checkpoint.mark, split, steps, bpc.value, bpc.label,
            *evaluated(context, checkpoint), *context.stamp.fields(),
        )  # fmt: skip

    return [
        (
            checkpoint.directory(results, "t25") / f"{split}-steps-{steps}.json",
            lambda c=checkpoint, s=split, k=steps: evaluate(c, s, k),
            checkpoint,
        )
        for checkpoint in ebt_only(checkpoints)
        for split in splits
        for steps in t25_steps(protocol)
    ]


def sweep_items(
    context: StageContext,
    evaluation: EvaluationConfig,
    checkpoints: Sequence[Checkpoint],
    results: Path,
    data: Text8Data,
) -> list[Item]:
    """Item 10's secondary sweep: the EBT's test BPC at each declared step count
    (`step_sweep_counts`, [1, 2, 3, 4, 8, 16], owner, 2026-12-03), with the FLOPs of the
    evaluation at that count; descriptive only, no test, no Holm family, no verdict (design.md
    section 4.9, item 10). [EBT] measures thinking longer in optimization steps ("Thinking Longer
    denotes more optimization steps", Table 2) and trained with two or three (Appendix A.2:
    "we were unable to successfully increase past two or three steps"); the counts beyond this
    project's trained k = 2 to 4 ask whether thinking longer than trained still lowers BPC."""
    protocol = context.protocol
    test = context.windows(data.test)
    adapter = ADAPTERS[Family.EBT]

    def evaluate(checkpoint: Checkpoint, steps: int) -> SweepResult:
        built, seeds = load(context, checkpoint)
        bpc = adapter.bpc(
            built, test, seeds["validation"], protocol.evaluation_batch, context.device, steps
        )
        flops = adapter.evaluation_flops(built.config, len(test), protocol.context_length, steps)
        return SweepResult(
            checkpoint.seed, checkpoint.mark, steps, bpc.value, bpc.label, flops,
            *evaluated(context, checkpoint), *context.stamp.fields(),
        )  # fmt: skip

    return [
        (
            checkpoint.directory(results, "step-sweep") / f"steps-{steps}.json",
            lambda c=checkpoint, k=steps: evaluate(c, k),
            checkpoint,
        )
        for checkpoint in ebt_only(checkpoints)
        for steps in evaluation.step_sweep_counts
    ]
