"""The confirmatory training stages of text8_lm: `final`, `warmup-robustness`, `c5`, `c7` and
`w5` (method.md section 23.7).

Each trains engine runs (`text8_setup.execute_run`) and evaluates every cooled-down checkpoint
on the validation and test splits at the evaluated inference. A run that diverges leaves a
typed record where its results would be: `DivergedRun` (C7 keeps its divergence in its own
`C7Result`), with the marks it reached evaluated and listed, so a report counts it. A diverged
run is not trained again: the engine refuses it, and its record stands.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from equipoise.compute.flops import Branch, total_flops
from equipoise.config import Family
from equipoise.experiments.ablations import COMPONENTS, check_components, trained
from equipoise.experiments.protocol_config import ProtocolConfig
from equipoise.experiments.records_v11 import (
    AblationResult,
    C7Initial,
    C7Result,
    DivergedRun,
    MarkResult,
    RobustnessResult,
    Stamp,
    SubsetResult,
    checked_record,
    require_same_run,
    reusable,
    write_record,
)
from equipoise.experiments.text8_setup import (
    RunSpec,
    StageContext,
    build_run,
    check_robustness_warmups,
    execute_run,
    largest_step_flops,
    load_mark,
    run_wall_seconds,
    runtime,
    training_validation_windows,
    warmup_decision,
)
from equipoise.tasks.families import ADAPTERS
from equipoise.tasks.text8 import Text8Data, subset
from equipoise.training import engine
from equipoise.training.convergence import validation_value
from equipoise.training.engine import check_warmup_fits
from equipoise.training.log import DivergenceRecord, Phase, RunLog
from equipoise.training.warmup import WarmupDecision, smallest_admissible_mark

ROBUSTNESS_FACTORS = (0.5, 2.0)
"""The warm-up robustness runs at W / 2 and 2 W (design.md section 4.9, item 7)."""
C7_MULTIPLIERS = (0.25, 0.5, 1.0, 2.0, 4.0)
"""C7's learning-rate grid relative to the tuned rate (design.md section 5; item 17)."""
DIVERGENCE_RULES = {
    "non_finite": "a non-finite loss, energy, gradient norm or validation loss (the engine's "
    "divergence, method.md section 23.4)",
}
"""What can count as a diverged C7 run (item 17)."""


def robustness_steps(protocol: ProtocolConfig) -> list[int]:
    """The warm-ups of the robustness runs: ⌊factor · W⌋ steps for each factor."""
    return [int(protocol.warmup_steps * factor) for factor in ROBUSTNESS_FACTORS]


LATER_MARKS: dict[str, Callable[[ProtocolConfig], list[int]]] = {
    "c5": lambda protocol: sorted({m for marks in protocol.c5_subsets.values() for m in marks}),
    "c7": lambda protocol: [protocol.c7_mark],
    "w5": lambda protocol: [protocol.w5_mark],
}
"""The marks of the stages fixed after W (design.md section 4.9, item 7; owner, 2026-11-28)."""


def check_later_marks(protocol: ProtocolConfig, stage: str, warmup: WarmupDecision) -> None:
    """Before any work of C5, C7 or W5: each of the stage's marks is one the common W admits,
    at or above `smallest_admissible_mark`; W is fixed with item 5 and never moves, so a mark
    fixed after it must be compatible with it. ValueError naming the mark otherwise."""
    smallest = smallest_admissible_mark(warmup)
    for mark in LATER_MARKS.get(stage, lambda protocol: [])(protocol):
        if mark < smallest:
            raise ValueError(
                f"the {stage} mark of {mark} FLOPs is too small for the common W of "
                f"{warmup.warmup_steps} steps: the smallest mark it admits is {smallest} FLOPs "
                "(design.md section 4.9, item 7: a mark fixed after W must be compatible with it)"
            )


def check_w5_warmups(protocol: ProtocolConfig) -> None:
    """Before any run of `w5`: the common W ends before the first cool-down of W5's mark for
    every family and component, the reference included, by the arithmetic of
    `engine.check_warmup_fits` with the largest step cost of the family with the component
    changed, as `check_robustness_warmups` checks the robustness warm-ups."""
    for family, names in protocol.w5_components.items():
        for name in trained(names):
            component = COMPONENTS[name]
            changed = replace(protocol, **component.overrides)
            cost = largest_step_flops(changed, family, component.adjust)
            check_warmup_fits(
                protocol.warmup_steps, cost, protocol.w5_mark, protocol.cooldown_fraction
            )


def check_stage(protocol: ProtocolConfig, stage: str, warmup: WarmupDecision) -> None:
    """The checks of a stage's own settings, before any work: C7's divergence rule, W5's
    components with the same run budget for every family and the warm-up's fit for each of them
    (`check_w5_warmups`), that the robustness warm-ups end before the first cool-down for both
    families (`check_robustness_warmups`), and that the marks of C5, C7 and W5 admit the common
    W (`check_later_marks`)."""
    if stage == "c7" and protocol.c7_divergence_rule not in DIVERGENCE_RULES:
        raise ValueError(f"no C7 divergence rule {protocol.c7_divergence_rule!r}")
    if stage == "w5":
        check_components(protocol.w5_components, protocol.w5_runs)
    if stage == "warmup-robustness":
        check_robustness_warmups(protocol, robustness_steps(protocol))
    check_later_marks(protocol, stage, warmup)
    if stage == "w5":
        check_w5_warmups(protocol)


@dataclass(frozen=True)
class EvaluatedMark:
    mark: int
    state: engine.EngineState
    validation: float
    test: float
    label: str
    machine_flops: int
    """The run's machine FLOPs up to this mark (`machine_flops`)."""


def machine_flops(states: Sequence[engine.EngineState]) -> list[int]:
    """For each cooled-down state of a run, in mark order, the run's machine FLOPs up to it: the
    trunk to its trunk point plus every branch so far (`compute.flops.total_flops`), each branch's
    FLOPs from its cooled-down state, which keeps the trunk point it started from
    (`EngineState.cooldown`)."""
    branches, totals = [], []
    for state in states:
        start = state.cooldown[0]
        branches.append(Branch(start, state.position.flops - start))
        totals.append(total_flops(start, branches))
    return totals


@dataclass(frozen=True)
class RunEnd:
    """How a run of a stage ended: stopped by the time limit, finished, or diverged (with its
    divergence record); the cooled-down marks it reached, evaluated."""

    stopped: bool
    divergence: DivergenceRecord | None
    marks: list[EvaluatedMark]


def train_and_evaluate(context: StageContext, spec: RunSpec, data: Text8Data) -> RunEnd:
    """Train or continue the run of `spec`, then evaluate every cooled-down checkpoint it
    reached (all of them, or those before a divergence) on the validation and test splits."""
    outcome, built, seeds = execute_run(context, spec)
    if outcome is not None and not outcome.finished:
        return RunEnd(True, None, [])
    divergence = None
    if outcome is None:
        records = RunLog(spec.directory / "log.jsonl").records()
        divergence = [record for record in records if record.kind == "divergence"][-1]
    adapter = ADAPTERS[spec.family]
    batch = context.protocol.evaluation_batch
    found = []
    for path in outcome.marks if outcome is not None else engine.reached_marks(spec.directory):
        state = load_mark(built, path)
        validation, test = (
            adapter.primary_bpc(
                built, context.windows(text), seeds["validation"], batch, context.device
            )
            for text in (data.validation, data.test)
        )
        mark = int(path.stem.split("-")[1])
        found.append((mark, state, validation.value, test.value, validation.label))
    totals = machine_flops([state for _, state, *_ in found])
    evaluated = [EvaluatedMark(*mark, total) for mark, total in zip(found, totals, strict=True)]
    return RunEnd(False, divergence, evaluated)


def initial_bpc(context: StageContext, spec: RunSpec, data: Text8Data) -> tuple[float, float, str]:
    """The validation and test BPC, and their label, of the model of `spec` as its run
    initializes it (`text8_setup.build_run`, the same seeds), before any step, evaluated as
    `train_and_evaluate` evaluates a cooled-down checkpoint. Nothing is trained or written."""
    setup, built = build_run(
        context.protocol, spec, context.vocabulary, context.validation, context.data_sha256,
        context.fingerprint, context.device, context.clock, lambda *progress: None,
    )  # fmt: skip
    built.objective.module.eval()
    adapter = ADAPTERS[spec.family]
    seeds = setup.run_record.seeds
    validation, test = (
        adapter.primary_bpc(
            built,
            context.windows(text),
            seeds["validation"],
            context.protocol.evaluation_batch,
            context.device,
        )
        for text in (data.validation, data.test)
    )
    return validation.value, test.value, validation.label


def write_diverged(
    context: StageContext,
    path: Path,
    spec: RunSpec,
    setting: dict,
    divergence: DivergenceRecord,
    marks: Sequence[Path],
    results: Path,
) -> None:
    record = DivergedRun(
        spec.stage, str(spec.family), spec.seed, setting, divergence.step, divergence.flops,
        divergence.reason, [p.relative_to(results).as_posix() for p in marks], spec.candidate,
        runtime(context.device, run_wall_seconds(spec.directory)), *context.stamp.fields(),
    )  # fmt: skip
    write_record(path, record)


def mark_stage(
    context: StageContext,
    data: Text8Data,
    results: Path,
    runs: Sequence[tuple[RunSpec, Path, dict, object]],
    write_mark: Callable[[RunSpec, object, EvaluatedMark], Path],
) -> bool:
    """Train and record each run of `runs` (its spec, the path of its divergence record, its
    setting, and what `write_mark` needs to write its records), skipping one whose divergence
    record is current; False if the time ran out."""
    for spec, diverged, setting, info in runs:
        if reusable(diverged, context.stamp, context.identity, spec.candidate) is not None:
            continue
        end = train_and_evaluate(context, spec, data)
        if end.stopped:
            return False
        written = [write_mark(spec, info, mark) for mark in end.marks]
        if end.divergence is not None:
            write_diverged(context, diverged, spec, setting, end.divergence, written, results)
    return True


def mark_curve(context: StageContext, spec: RunSpec, mark: int) -> list:
    """The validation curve of the run of `spec` ending at the cooled-down endpoint of `mark`:
    the trunk's validations at or before the mark's trunk point, (1 − c) times its FLOPs, then
    the last validation of its branch, each [FLOPs, BPC] with its chunks weighted by their
    windows as the pilot weights them (`training.convergence.validation_value`)."""
    protocol = context.protocol
    windows = len(training_validation_windows(protocol, context.vocabulary, context.validation))
    start = (1 - protocol.cooldown_fraction) * protocol.marks[mark]
    found = [r for r in RunLog(spec.directory / "log.jsonl").records() if r.kind == "validation"]

    def point(record) -> list:
        return [record.flops, validation_value(record.chunk_losses, windows,
                                               protocol.evaluation_batch)]  # fmt: skip

    trunk = [point(r) for r in found if r.phase == Phase.TRUNK and r.flops <= start]
    branch = [point(r) for r in found if r.phase == Phase.BRANCH and r.mark == mark]
    return trunk + branch[-1:]


def final_stage(
    context: StageContext,
    families: Sequence[Family],
    seeds: Sequence[int],
    results: Path,
    checkpoints: Path,
    data: Text8Data,
    choices: dict[Family, dict],
) -> bool:
    """Every family and seed to every mark, each cooled-down checkpoint recorded."""
    protocol = context.protocol
    runs = []
    for family in families:
        for seed in seeds:
            directory = results / "final" / str(family) / f"seed{seed}"
            paths = [directory / f"mark-{m}.json" for m in range(len(protocol.marks))]
            if all(reusable(p, context.stamp, context.identity, choices[family]) for p in paths):
                continue
            spec = RunSpec(
                "final", family, choices[family], seed,
                checkpoints / "final" / str(family) / f"seed{seed}", tuple(protocol.marks),
                data.train, context.warmup,
            )  # fmt: skip
            runs.append((spec, directory / "diverged.json", dict(choices[family]), directory))

    def write(spec: RunSpec, directory: Path, mark: EvaluatedMark) -> Path:
        path = directory / f"mark-{mark.mark}.json"
        record = MarkResult(
            str(spec.family), spec.seed, spec.candidate, mark.mark, protocol.marks[mark.mark],
            mark.state.position.flops, mark.machine_flops, mark.state.position.steps,
            mark.state.fresh_characters,
            mark.state.fresh_flops, mark.state.replayed_characters, mark.validation, mark.test,
            mark.label, mark_curve(context, spec, mark.mark),
            runtime(context.device, run_wall_seconds(spec.directory)), *context.stamp.fields(),
        )  # fmt: skip
        write_record(path, record)
        return path

    return mark_stage(context, data, results, runs, write)


def robustness_stage(
    context: StageContext,
    families: Sequence[Family],
    seeds: Sequence[int],
    results: Path,
    checkpoints: Path,
    data: Text8Data,
    choices: dict[Family, dict],
) -> bool:
    """Every family and seed with W / 2 and 2 W to the smallest mark, exempt from the warm-up
    rule."""
    protocol = context.protocol
    runs = []
    for factor, steps in zip(ROBUSTNESS_FACTORS, robustness_steps(protocol), strict=True):
        decision = warmup_decision(protocol, steps, exempt=True)
        for family in families:
            for seed in seeds:
                name = Path("warmup-robustness") / f"warmup-{steps}" / str(family)
                path = results / name / f"seed{seed}.json"
                spec = RunSpec(
                    "warmup-robustness", family, choices[family], seed,
                    checkpoints / name / f"seed{seed}", tuple(protocol.marks[:1]), data.train,
                    decision,
                )  # fmt: skip
                setting = {**choices[family], "warmup_steps": steps}
                runs.append((spec, path, setting, (steps, factor, path)))

    def write(spec: RunSpec, info: tuple, mark: EvaluatedMark) -> Path:
        steps, factor, path = info
        record = RobustnessResult(
            str(spec.family), spec.seed, steps, factor, protocol.warmup_steps, protocol.marks[0],
            mark.state.position.flops, mark.validation, mark.test, mark.label, spec.candidate,
            runtime(context.device, run_wall_seconds(spec.directory)), *context.stamp.fields(),
        )  # fmt: skip
        write_record(path, record)
        return path

    return mark_stage(context, data, results, runs, write)


def c5_stage(
    context: StageContext,
    families: Sequence[Family],
    seeds: Sequence[int],
    results: Path,
    checkpoints: Path,
    data: Text8Data,
    choices: dict[Family, dict],
) -> bool:
    """C5: every family and seed on each prefix of the training split to its marks. The prefix of
    the whole split is the `final` runs: their records are read and nothing is trained; every
    family's are checked before any is written (`copy_final`)."""
    protocol = context.protocol
    whole = len(data.train)
    if whole in protocol.c5_subsets:
        copy_final(context, families, seeds, whole, protocol.c5_subsets[whole], results,
                   choices)  # fmt: skip
    runs = []
    for size, marks in protocol.c5_subsets.items():
        if size == whole:
            continue
        for family in families:
            for seed in seeds:
                directory = results / "c5" / f"size-{size}" / str(family) / f"seed{seed}"
                paths = [directory / f"mark-{m}.json" for m in range(len(marks))]
                if all(reusable(p, context.stamp, context.identity, choices[family])
                       for p in paths):  # fmt: skip
                    continue
                spec = RunSpec(
                    "c5", family, choices[family], seed,
                    checkpoints / "c5" / f"size-{size}" / str(family) / f"seed{seed}",
                    tuple(marks), subset(data.train, size), context.warmup,
                )  # fmt: skip
                setting = {**choices[family], "size": size}
                runs.append((spec, directory / "diverged.json", setting, (size, marks, directory)))

    def write(spec: RunSpec, info: tuple, mark: EvaluatedMark) -> Path:
        size, marks, directory = info
        path = directory / f"mark-{mark.mark}.json"
        source = spec.directory.relative_to(checkpoints).as_posix()
        record = SubsetResult(
            str(spec.family), spec.seed, size, marks[mark.mark], mark.state.position.flops,
            mark.machine_flops, mark.validation, mark.test, mark.label, source, spec.candidate,
            runtime(context.device, run_wall_seconds(spec.directory)), *context.stamp.fields(),
        )  # fmt: skip
        write_record(path, record)
        return path

    return mark_stage(context, data, results, runs, write)


def final_stamp(context: StageContext) -> Stamp:
    """The stamp of the `final` records as the current code and protocol would write them: the
    code fingerprint of the training and the values `final` depends on."""
    values = context.protocol.values("final")
    return replace(context.stamp, protocol=values)


def copy_final(
    context: StageContext,
    families: Sequence[Family],
    seeds: Sequence[int],
    size: int,
    marks: Sequence[int],
    results: Path,
    choices: dict[Family, dict],
) -> None:
    """The C5 records of the whole training split, from the `final` records of the same
    families, seeds and marks; a `final` run that diverged before a mark gives the marks it
    reached and its `DivergedRun`, stamped as C5's. Every family and seed is checked before
    anything is written: ValueError while `final` has not recorded them all, for a `final`
    record written with other protocol values than those `final` depends on now (each differing
    field named), and for one made on another platform or with another candidate than the
    family's current choice (`records_v11.require_same_run`; owner, 2026-12-03)."""
    protocol = context.protocol
    expected = final_stamp(context)
    then = "run final again (C5 reads its records at the full size)"
    writes = []
    for family in families:
        for seed in seeds:
            final = results / "final" / str(family) / f"seed{seed}"
            directory = results / "c5" / f"size-{size}" / str(family) / f"seed{seed}"
            diverged = checked_record(final / "diverged.json", expected, then)
            if diverged is not None:
                require_same_run(final / "diverged.json", diverged, context.data_sha256,
                                 context.identity, choices[family])  # fmt: skip
            for index, flops in enumerate(marks):
                if flops not in protocol.marks:
                    raise ValueError(f"C5's mark {flops} at the full size is not a mark of final")
                source = final / f"mark-{protocol.marks.index(flops)}.json"
                record = checked_record(source, expected, then)
                if record is not None:
                    require_same_run(
                        source, record, context.data_sha256, context.identity, choices[family]
                    )
                if record is None:
                    if diverged is None:
                        raise ValueError(
                            f"{source} is missing: run final first (C5 reads its full size)"
                        )
                    copied = replace(diverged, protocol=context.values,
                                     protocol_sha256=context.protocol_sha256)  # fmt: skip
                    writes.append((directory / "diverged.json", copied))
                    break
                copied = SubsetResult(
                    str(family), seed, size, flops, record.flops_reached, record.machine_flops,
                    record.validation_bpc, record.test_bpc, record.bpc_label,
                    source.relative_to(results).as_posix(), record.candidate,
                    record.runtime, *context.stamp.fields(),
                )  # fmt: skip
                writes.append((directory / f"mark-{index}.json", copied))
    for path, record in writes:
        write_record(path, record)


def c7_stage(
    context: StageContext,
    families: Sequence[Family],
    seeds: Sequence[int],
    results: Path,
    checkpoints: Path,
    data: Text8Data,
    choices: dict[Family, dict],
) -> bool:
    """C7: every family at 1/4, 1/2, 1, 2 and 4 times its tuned learning rate, at C7's mark and
    data size, with the first seeds of `final`; a divergence is recorded in the C7Result. First,
    each family's model at each seed as initialized is evaluated once (`C7Initial`, ℓ0 of the
    learning-rate sensitivity, item 17)."""
    protocol = context.protocol
    train = subset(data.train, protocol.c7_characters)
    for family in families:
        for seed in seeds:
            name = Path("c7") / "initial" / str(family) / f"seed{seed}"
            path = results / f"{name}.json"
            if reusable(path, context.stamp, context.identity, choices[family]) is not None:
                continue
            spec = RunSpec(
                "c7", family, choices[family], seed, checkpoints / name, (protocol.c7_mark,),
                train, context.warmup,
            )  # fmt: skip
            validation, test, label = initial_bpc(context, spec, data)
            write_record(path, C7Initial(str(family), seed, validation, test, label,
                                         choices[family], runtime(context.device, None),
                                         *context.stamp.fields()))  # fmt: skip
    for multiplier in C7_MULTIPLIERS:
        for family in families:
            for seed in seeds:
                name = Path("c7") / f"lr-x{multiplier:g}" / str(family) / f"seed{seed}"
                path = results / f"{name}.json"
                rate = choices[family]["learning_rate"] * multiplier
                candidate = {**choices[family], "learning_rate": rate}
                if reusable(path, context.stamp, context.identity, candidate) is not None:
                    continue
                spec = RunSpec(
                    "c7", family, candidate, seed, checkpoints / name, (protocol.c7_mark,), train,
                    context.warmup,
                )  # fmt: skip
                end = train_and_evaluate(context, spec, data)
                if end.stopped:
                    return False
                mark = end.marks[0] if end.marks else None
                divergence = end.divergence
                record = C7Result(
                    str(family), seed, multiplier, rate, protocol.c7_mark,
                    None if mark is None else mark.state.position.flops,
                    divergence is not None,
                    None if divergence is None else divergence.step,
                    None if divergence is None else divergence.flops,
                    None if divergence is None else divergence.reason,
                    None if mark is None else mark.validation,
                    None if mark is None else mark.test,
                    None if mark is None else mark.label, candidate,
                    runtime(context.device, run_wall_seconds(spec.directory)),
                    *context.stamp.fields(),
                )  # fmt: skip
                write_record(path, record)
    return True


def w5_stage(
    context: StageContext,
    families: Sequence[Family],
    seeds: Sequence[int],
    results: Path,
    checkpoints: Path,
    data: Text8Data,
    choices: dict[Family, dict],
) -> bool:
    """W5: every family's unablated reference and the family with each of its declared
    components changed, per seed, the same run budget for every family, the reference included
    (asserted before any run), at W5's mark and data size."""
    protocol = context.protocol
    train = subset(data.train, protocol.w5_characters)
    runs = []
    for family in families:
        for name in trained(protocol.w5_components[family]):
            component = COMPONENTS[name]
            for seed in seeds:
                where = Path("w5") / name / str(family) / f"seed{seed}"
                spec = RunSpec(
                    "w5", family, choices[family], seed, checkpoints / where, (protocol.w5_mark,),
                    train, context.warmup, component.adjust, component.overrides,
                )  # fmt: skip
                path = results / f"{where}.json"
                runs.append((spec, path, {**choices[family], "component": name}, (name, path)))

    def write(spec: RunSpec, info: tuple, mark: EvaluatedMark) -> Path:
        name, path = info
        record = AblationResult(
            str(spec.family), name, spec.seed, protocol.w5_mark, mark.state.position.flops,
            mark.validation, mark.test, mark.label, spec.candidate,
            runtime(context.device, run_wall_seconds(spec.directory)), *context.stamp.fields(),
        )  # fmt: skip
        write_record(path, record)
        return path

    return mark_stage(context, data, results, runs, write)
