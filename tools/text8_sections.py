"""The candidate comparisons of every section of the v1.1 report, one function per section
(method.md section 24.6; the rules of design.md section 4.9, items 1, 8, 9, 17, 19, 25 and 29 to
31, fixed 2026-11-29).

Each function takes the report's inputs (`Inputs`: the records of the stages, the pilot's
pooled outputs and the tier's protocol) and the section's rules, and returns its candidates
(`tools/comparisons.Candidate`) with its descriptive tables. The comparisons are enumerated from
the protocol (the marks, knobs, batch sizes, subsets, components, step counts and splits it
declares), never from the records present: a comparison without data is still one of its
section's family, undefined, and counted in m. While a value the enumeration needs is open, the
section has no comparison of it and says so.

A declared seed is never dropped. The seeds of a stage's comparisons are every seed of the family
that a record of the stage names and the protocol declares for the stage (its count of seeds, the
first of its range; `stage_seeds`): a seed whose run diverged before a mark, or whose checkpoint
an evaluation stage excluded, is None in that comparison (counted by `comparisons` as excluded),
and every `DivergedRun`, `EvaluationExcluded` and diverged `C7Result` of the section's stages is
listed (`counted`). A declared seed with no record of any kind there is missing (`missing`): the
section says that the stage is incomplete. A recorded seed the protocol does not declare for the
stage is listed (`undeclared`), enters no comparison and no count, and the section says so. Either
way none of the section's comparisons has a verdict (`Section.blocked`): no verdict on fewer or
other seeds than declared.

Between the families a is the EBT and b the autoregressive model; C5's groups are the
families' per-seed differences between its two sizes. Within a family (W2 to W5) a comparison
is one group of per-seed values tested against 0: a per-seed statistic (W2, W4) or a per-seed
difference on the same checkpoint or seed (the largest knob minus knob 1, a component minus the
unablated reference). Item 25, item 10's sweep and the warm-up robustness are descriptive:
tables, no test. The practical floors are those of design.md section 4.5 (`statistics.floors`)
where it fixes one; elsewhere the floor is open (None), with the item that fixes it.
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from operator import attrgetter
from pathlib import Path

from equipoise.config import Family
from equipoise.experiments.ablations import REFERENCE
from equipoise.experiments.evaluation_config import EvaluationConfig
from equipoise.experiments.evaluation_v11 import t25_steps
from equipoise.experiments.protocol_config import ProtocolConfig
from equipoise.experiments.protocol_files import Open
from equipoise.experiments.records_evaluation import (
    EvaluationExcluded,
    GenerationPoint,
    LatencyResult,
    OodResult,
    SelectionResult,
    StepCountResult,
    SweepResult,
)
from equipoise.experiments.records_pilot import PilotReport
from equipoise.experiments.records_v11 import (
    AblationResult,
    C7Initial,
    C7Result,
    DivergedRun,
    MarkResult,
    ParameterCheck,
    ResultRecord,
    RobustnessResult,
    SubsetResult,
)
from equipoise.experiments.report_config import C7_STATISTICS, DIVERGENCE_INPUTS, QuestionRules
from equipoise.experiments.text8_common import SEED_COUNTS
from equipoise.experiments.text8_common import stage_seeds as declared_seeds
from equipoise.experiments.training_stages import C7_MULTIPLIERS, ROBUSTNESS_FACTORS
from equipoise.statistics import Scale, divergence_floor, selection_floor
from equipoise.statistics.floors import (
    BPC_FLOOR,
    LATENCY_RELATIVE_FLOOR,
    LEARNING_RATE_FLOOR,
    OOD_RATIO_FLOOR,
)
from equipoise.statistics.summaries import (
    common_range,
    lr_sensitivity,
    normalized_area,
    perplexity_improvement,
)
from equipoise.tasks.families import evaluated_steps
from tools.comparisons import PAIRED_DIFFERENCE_SD, Candidate

EBT, AUTOREGRESSIVE = "ebt", "autoregressive"
FAMILIES = (AUTOREGRESSIVE, EBT)
SAMPLE_METRICS = ("ngram_divergence", "ncd")
C6_MEASURES = ("time_to_first_character", "throughput")
C6_STATISTICS = ("median_seconds", "p90_seconds")
C6_POINTS = (1, 2)
"""C6's points: knob 1, and the knob at which a family reaches the common quality level
(`generation_v11.latency_items`)."""
EBT_ONLY = (StepCountResult, SweepResult)
"""The record kinds of the EBT alone (item 25, item 10), which name no family."""
EBT_STAGES = ("t25", "step-sweep")
"""The stages of the EBT alone."""
SEEDED = (
    MarkResult, RobustnessResult, DivergedRun, EvaluationExcluded, SubsetResult, C7Result,
    C7Initial, AblationResult, GenerationPoint, SelectionResult, OodResult, LatencyResult,
    StepCountResult, SweepResult,
)  # fmt: skip
"""The record kinds of one seed."""


@dataclass(frozen=True)
class Inputs:
    """The records of every stage under the tier's results, with their paths, the pilot's
    pooled outputs, and the tier's training and evaluation configurations."""

    stages: dict
    """By stage name, every stage the report reads: [(path, record)], empty where the stage
    has none."""
    pilot: PilotReport
    parameters: ParameterCheck
    protocol: ProtocolConfig
    evaluation: EvaluationConfig

    def of(self, stage: str, kind: type[ResultRecord]) -> list[ResultRecord]:
        """The records of `kind` of `stage`, of the seeds the protocol declares for it."""
        return [record for _, record in self.stages[stage]
                if isinstance(record, kind) and declared(self, stage, record)]  # fmt: skip


@dataclass
class Section:
    candidates: list = field(default_factory=list)
    tables: dict = field(default_factory=dict)
    """Descriptive tables, by title: rows of plain values."""
    notes: list = field(default_factory=list)
    """Statements about what is open or not measured."""
    counted: list = field(default_factory=list)
    """Every diverged run and excluded checkpoint of the section's stages."""
    missing: list = field(default_factory=list)
    """Every seed the protocol declares for one of the section's stages with no record of any
    kind there (no result, no diverged run, no excluded checkpoint), and every point at which a
    seed has no record that nothing explains (`gap`); rows of `missing_row`."""
    undeclared: list = field(default_factory=list)
    """Every seed a record of one of the section's stages names that the protocol does not
    declare for it; such records enter no comparison."""

    def blocked(self) -> list[str]:
        """Why none of the section's comparisons has a verdict, from its seeds: each stage with a
        missing seed, and each with an undeclared one; no verdict on fewer or other seeds than
        declared."""
        return [
            f"stage {stage} incomplete" for stage in sorted({r["stage"] for r in self.missing})
        ] + [
            f"stage {stage} has undeclared seeds"
            for stage in sorted({r["stage"] for r in self.undeclared})
        ]


def opened(inputs: Inputs, stages: Sequence[str]) -> Section:
    """A section over `stages`, with their counted records and their missing and undeclared
    seeds."""
    section = Section(
        counted=counted_records(inputs, stages), missing=missing_seeds(inputs, stages),
        undeclared=undeclared_seeds(inputs, stages),
    )  # fmt: skip
    for stage in sorted({row["stage"] for row in section.missing}):
        section.notes.append(
            f"the stage {stage} is incomplete: a seed the protocol declares has no record; "
            "no verdict on fewer seeds"
        )
    for stage in sorted({row["stage"] for row in section.undeclared}):
        section.notes.append(
            f"the stage {stage} has a seed the protocol does not declare: its records are listed "
            "and enter no comparison; no verdict on other seeds than declared"
        )
    return section


def declared(inputs: Inputs, stage: str, record: ResultRecord) -> bool:
    """False for a record of one seed whose seed the protocol does not declare for `stage`
    (`text8_common.stage_seeds`); True for any other record, and while the stage's count of
    seeds is open."""
    if not isinstance(record, SEEDED) or stage not in SEED_COUNTS:
        return True
    if isinstance(getattr(inputs.protocol, SEED_COUNTS[stage]), Open):
        return True
    return record.seed in declared_seeds(stage, inputs.protocol, None)


def undeclared_seeds(inputs: Inputs, stages: Sequence[str]) -> list[dict]:
    """Per stage and family, each seed that a record of the stage names and the protocol does
    not declare for it."""
    rows = []
    for stage in stages:
        found = {(family_of(r), r.seed) for _, r in inputs.stages[stage]
                 if not declared(inputs, stage, r)}  # fmt: skip
        rows += [{"stage": stage, "family": family, "seed": seed}
                 for family, seed in sorted(found)]  # fmt: skip
    return rows


def missing_seeds(inputs: Inputs, stages: Sequence[str]) -> list[dict]:
    """Per stage and family, each seed of the protocol's count for the stage
    (`text8_common.stage_seeds`, the first of its range) that no record of the stage names; none
    while the count is open, since no record of the stage can exist then."""
    rows = []
    for stage in stages:
        if isinstance(getattr(inputs.protocol, SEED_COUNTS[stage]), Open):
            continue
        declared = declared_seeds(stage, inputs.protocol, None)
        for family in (EBT,) if stage in EBT_STAGES else FAMILIES:
            recorded = set(stage_seeds(inputs, stage, family))
            rows += [missing_row(stage, family, seed, None, None)
                     for seed in declared if seed not in recorded]  # fmt: skip
    return rows


def missing_row(stage: str, family: str, seed: int, mark: int | None, run: str | None) -> dict:
    """A row of `Section.missing`, every row with the same columns, so that the report's table
    shows them all: the mark of `final` and the run (C5's size, W5's component) where the gap
    is at a point (`gap`), both None for a seed with no record at all in the stage."""
    return {"stage": stage, "family": family, "seed": seed, "mark": mark, "run": run}


def family_of(record: ResultRecord) -> str:
    return EBT if isinstance(record, EBT_ONLY) else record.family


def stage_seeds(inputs: Inputs, stage: str, family: str) -> list[int]:
    """Every seed of `family` that a record of `stage` names, results, diverged runs and
    excluded checkpoints alike, and that the protocol declares for the stage, sorted: the seeds
    of each of the stage's comparisons."""
    return sorted(
        {
            r.seed
            for _, r in inputs.stages[stage]
            if isinstance(r, SEEDED) and family_of(r) == family and declared(inputs, stage, r)
        }
    )


@dataclass(frozen=True)
class Point:
    """Where the values of a group come from: the section, its stage and the mark of `final`
    (None for a point of a run's own schedule, as C5's and W5's, which `run` and `run_mark`
    name instead)."""

    inputs: "Inputs"
    section: "Section"
    stage: str
    mark: int | None = None
    run: str | None = None
    """For a point without a mark: the directory of the runs under the stage, which names their
    setting (C5's "size-N", W5's component)."""
    run_mark: int | None = None
    """For a point without a mark: the index of the run's mark the point is (its record
    "mark-<index>.json"); None for a run of one mark (W5)."""


def run_of(path: Path, stage: str) -> str | None:
    """The directory under `stage` that a record at `path` lies in (C5's size, W5's
    component)."""
    parts = path.parts
    if stage not in parts:
        return None
    at = len(parts) - 1 - parts[::-1].index(stage)
    return parts[at + 1] if at + 1 < len(parts) - 1 else None


def reached(record: DivergedRun, point: Point) -> bool:
    """Whether the diverged run had reached `point` (a record of it among `marks_reached`): the
    mark of `final` `point.mark`, or for a point without one its run's mark `point.run_mark`
    (any mark for a run of one)."""
    index = point.mark if point.mark is not None else point.run_mark
    if index is None:
        return bool(record.marks_reached)
    return any(path.endswith(f"/mark-{index}.json") for path in record.marks_reached)


def explained(point: Point, family: str, seed: int) -> bool:
    """Whether a record explains that `seed` of `family` has no record at `point`: a
    `DivergedRun` of the stage that diverged before reaching the point (`reached`) and, for a
    point without a mark of `final`, of the same run (C5's size, W5's component: `run_of`), or
    an `EvaluationExcluded` of the mark. A diverged C7 run has its record, with null values. A
    divergence at another size or of another component explains nothing here: "no verdict rests
    on fewer seeds than declared" (method.md section 24.6)."""
    for path, record in point.inputs.stages[point.stage]:
        if (
            getattr(record, "seed", None) != seed
            or not isinstance(record, DivergedRun | EvaluationExcluded)
            or family_of(record) != family
        ):
            continue
        if isinstance(record, DivergedRun):
            same_run = point.mark is not None or run_of(Path(path), point.stage) == point.run
            if same_run and not reached(record, point):
                return True
        elif point.mark is None or record.mark == point.mark:
            return True
    return False


def group(
    records: Sequence,
    family: str,
    value: Callable,
    seeds: Sequence[int],
    point: Point | None,
) -> list[float | None]:
    """The value of each of `seeds` among `records` (those of one point) of `family`, in order:
    None for an undefined value, or for a seed with no record there that a diverged run or an
    excluded checkpoint explains (`explained`). A seed with no record there and nothing that
    explains it makes the stage incomplete (`Section.missing`), so that none of the section's
    comparisons has a verdict: a missing value never passes as excluded ("no verdict rests on
    fewer seeds than declared", method.md section 24.6). `point` is None while the point itself is
    open or undefined (no record can exist yet). ValueError for a seed with two records at one
    point, or a record of a seed not among `seeds`."""
    found = dict.fromkeys(seeds)
    seen = set()
    for record in records:
        if family_of(record) != family:
            continue
        if record.seed in seen or record.seed not in found:
            raise ValueError(f"the {family} seed {record.seed} has two records at one point, or "
                             "is not one of the stage's seeds")  # fmt: skip
        seen.add(record.seed)
        found[record.seed] = value(record)
    if point is not None:
        for seed in seeds:
            if seed not in seen and not explained(point, family, seed):
                gap(point, family, seed)
    return [found[seed] for seed in seeds]


def gap(point: Point, family: str, seed: int) -> None:
    """Record in `point.section` that `seed` of `family` has no record at the point and nothing
    explains it: the stage is incomplete. The row names the point's mark of `final` and its run
    (`Point.run`: C5's size, W5's component), so that two gaps of one seed at two runs are two
    rows, each naming its run."""
    row = missing_row(point.stage, family, seed, point.mark, point.run)
    if row in point.section.missing:
        return
    point.section.missing.append(row)
    note = (
        f"the stage {point.stage} is incomplete: a declared seed has no record at a point and "
        "no diverged run or excluded checkpoint explains it; no verdict on fewer seeds"
    )
    if note not in point.section.notes:
        point.section.notes.append(note)


def is_open(section: Section, value, what: str) -> bool:
    """Whether `value` is open; if so, the section says that it has no comparison of it."""
    if isinstance(value, Open):
        section.notes.append(f"{what} open (item {value.item}): no comparison of them yet")
        return True
    return False


def evaluated_marks(inputs: Inputs, section: Section, stage: str) -> list[int]:
    """The indices of the marks `stage` evaluates, none while they are open."""
    marks = inputs.evaluation.evaluation_marks
    if is_open(section, marks, f"the marks of {stage}"):
        return []
    return list(marks[stage])


def counted_records(inputs: Inputs, stages: Sequence[str]) -> list[dict]:
    """Every DivergedRun, EvaluationExcluded and diverged C7Result of `stages`."""
    rows = []
    for stage in stages:
        for path, record in inputs.stages[stage]:
            if not declared(inputs, stage, record):
                continue
            if isinstance(record, DivergedRun):
                rows.append(
                    {
                        "stage": stage,
                        "kind": "diverged run",
                        "family": record.family,
                        "seed": record.seed,
                        "where": path.parent.as_posix(),
                        "reason": record.reason,
                    }
                )
            elif isinstance(record, EvaluationExcluded):
                rows.append(
                    {
                        "stage": stage,
                        "kind": "excluded",
                        "family": record.family,
                        "seed": record.seed,
                        "where": f"mark {record.mark}",
                        "reason": record.reason,
                    }
                )
            elif isinstance(record, C7Result) and record.diverged:
                rows.append(
                    {
                        "stage": stage,
                        "kind": "diverged run",
                        "family": record.family,
                        "seed": record.seed,
                        "where": f"lr x{record.lr_multiplier:g}",
                        "reason": record.divergence_reason,
                    }
                )
    return rows


def divergence_floors(rules: QuestionRules) -> tuple[dict, list]:
    """The C2 floor of each sample metric from the rules' divergence-floor inputs
    (`statistics.divergence_floor`), None while they are open, with the note naming the item
    that keeps them open (item 12: they are measured at its sample size)."""
    if isinstance(rules.parameters, Open):
        note = f"divergence floors open (item {rules.parameters.item})"
        return dict.fromkeys(SAMPLE_METRICS), [note]
    inputs = rules.parameters["divergence_floor"]
    floors = {}
    for metric in SAMPLE_METRICS:
        given = inputs[metric]
        if set(given) != DIVERGENCE_INPUTS:
            raise ValueError(f"the divergence floor of {metric} takes {sorted(DIVERGENCE_INPUTS)}")
        floors[metric] = divergence_floor(given["model_gap"], given["held_out_sd"])
    return floors, []


def between_families(
    inputs: Inputs, stage: str, records: Sequence, value: Callable, point: Point | None
) -> list[list[float | None]]:
    """The groups a (the EBT) and b (the autoregressive model) of one point of `stage`
    (`group`)."""
    return [
        group(records, f, value, stage_seeds(inputs, stage, f), point)
        for f in (EBT, AUTOREGRESSIVE)
    ]


# The questions between the families


def largest_mark(inputs: Inputs, section: Section, stage: str) -> int | None:
    """The largest mark `stage` evaluates, at which C2, C3, C4, C6 and W2 to W4 compare (owner,
    2026-11-29); None while the marks are open."""
    marks = evaluated_marks(inputs, section, stage)
    return max(marks) if marks else None


def at_mark(records: Sequence, mark: int | None) -> list:
    """The records of one mark; none while the mark is open."""
    return [] if mark is None else [r for r in records if r.mark == mark]


def c1(inputs: Inputs, rules: QuestionRules) -> Section:
    """C1 (item 9): the test BPC at each mark of `final`, one comparison per mark."""
    section = opened(inputs, ("final",))
    marks = inputs.protocol.marks
    if not is_open(section, marks, "the compute marks"):
        records = inputs.of("final", MarkResult)
        for index in range(len(marks)):
            at = [r for r in records if r.mark == index]
            section.candidates.append(
                Candidate(
                    f"test_bpc mark {index}",
                    "test_bpc",
                    *between_families(
                        inputs,
                        "final",
                        at,
                        attrgetter("test_bpc"),
                        Point(inputs, section, "final", index),
                    ),
                    BPC_FLOOR,
                    mark=index,
                )
            )
    return section


def c1_profile(inputs: Inputs, rules: QuestionRules) -> Section:
    """C1's secondary family: the sample-quality profile at matched entropy (C2's records at
    knob 1) at each evaluated mark of `c2`, not used for C1's verdict (item 9)."""
    section = opened(inputs, ("c2",))
    floors, notes = divergence_floors(rules)
    section.notes += notes
    marks = evaluated_marks(inputs, section, "c2")
    section.candidates += sample_quality(inputs, section, floors, 1, marks)
    return section


def sample_quality(
    inputs: Inputs, section: Section, floors: dict, knob: int, marks: list[int]
) -> list[Candidate]:
    """At each of `marks` of `c2`, each sample metric at the entropy target at `knob`, between
    the families; an excluded checkpoint or a search that missed its target is None."""
    points = [r for r in inputs.of("c2", GenerationPoint) if r.knob == knob]
    candidates = []
    for index in marks:
        at = [r for r in points if r.mark == index]
        for metric in SAMPLE_METRICS:
            candidates.append(
                Candidate(
                    f"{metric} knob {knob} mark {index}",
                    metric,
                    *between_families(
                        inputs, "c2", at, attrgetter(metric), Point(inputs, section, "c2", index)
                    ),
                    floors[metric],
                    mark=index,
                )
            )
    return candidates


def log_flop_curve(points: Sequence[GenerationPoint], metric: str) -> list[tuple[float, float]]:
    """One seed's curve of `metric` against the natural log of the generation FLOPs per
    character, one point per knob whose value is defined."""
    return [
        (math.log(r.generation_flops_per_character), getattr(r, metric))
        for r in sorted(points, key=attrgetter("knob"))
        if getattr(r, metric) is not None
    ]


def c2(inputs: Inputs, rules: QuestionRules) -> Section:
    """C2 (item 30): per seed and sample metric, the normalized area of quality over the log of
    the generation FLOPs per character at the largest evaluated mark
    (`statistics.summaries.normalized_area`), over the range common to every curve of both
    families; undefined, and still in m, where they have no common range. The FLOPs per
    character of every knob are tabled."""
    section = opened(inputs, ("c2",))
    floors, notes = divergence_floors(rules)
    section.notes += notes  # after the notes of `opened`, never in their place
    mark = largest_mark(inputs, section, "c2")
    points = at_mark(inputs.of("c2", GenerationPoint), mark)
    for metric in SAMPLE_METRICS:
        curves = {
            family: [
                log_flop_curve([r for r in points if (r.family, r.seed) == (family, seed)], metric)
                for seed in stage_seeds(inputs, "c2", family)
            ]
            for family in (EBT, AUTOREGRESSIVE)
        }
        usable = [curve for found in curves.values() for curve in found if len(curve) >= 2]
        common = common_range(usable)
        if common is None and mark is not None:
            section.notes.append(f"{metric}: no FLOP range common to both families; undefined")

        def area(curve, common=common):
            return None if common is None or len(curve) < 2 else normalized_area(curve, *common)

        section.candidates.append(
            Candidate(
                f"{metric} area",
                metric,
                [area(curve) for curve in curves[EBT]],
                [area(curve) for curve in curves[AUTOREGRESSIVE]],
                floors[metric],
                mark=mark,
            )
        )
        section.tables[f"{metric}: the common range of ln FLOPs per character"] = [
            {"mark": mark, "low": None if common is None else common[0],
             "high": None if common is None else common[1]}
        ]  # fmt: skip
    knobs = inputs.evaluation.c2_knobs
    rows = []
    for family in FAMILIES:
        for knob in knobs:
            at = [
                r for r in inputs.of("c2", GenerationPoint) if (r.family, r.knob) == (family, knob)
            ]
            rows.append(
                {
                    "family": family,
                    "knob": knob,
                    "points": len(at),
                    "generation_flops_per_character": mean_of(
                        r.generation_flops_per_character for r in at
                    ),
                    "own_score_flops_per_character": mean_of(
                        r.own_score_flops_per_character for r in at
                    ),
                    "uncached_flops_per_character": mean_of(
                        r.uncached_flops_per_character for r in at
                    ),
                    "search_missed": sum(r.search_outcome != "found" for r in at),
                }
            )
    section.tables["generation FLOPs per character (item 16)"] = rows
    return section


def mean_of(values) -> float | None:
    found = [value for value in values if value is not None]
    return math.fsum(found) / len(found) if found else None


def c3(inputs: Inputs, rules: QuestionRules) -> Section:
    """C3: the selection fraction at the largest evaluated mark; its floor needs the detectable
    effect of the rules (`selection_floor`), open while they are."""
    section = opened(inputs, ("c3",))
    if isinstance(rules.parameters, Open):
        floor = None
        section.notes.append(
            f"the detectable effect of the C3 floor is open (item {rules.parameters.item})"
        )
    else:
        floor = selection_floor(rules.parameters["detectable_effect"])
    mark = largest_mark(inputs, section, "c3")
    records = at_mark(inputs.of("c3", SelectionResult), mark)
    section.candidates.append(
        Candidate(
            "fraction at the largest mark",
            "fraction",
            *between_families(
                inputs,
                "c3",
                records,
                attrgetter("fraction"),
                None if mark is None else Point(inputs, section, "c3", mark),
            ),
            floor,
            mark=mark,
        )
    )
    section.tables["own-score time (a cost of C3), median seconds"] = [
        {
            "family": r.family,
            "seed": r.seed,
            "mark": r.mark,
            "median_seconds": r.own_score_seconds["median_seconds"],
        }
        for r in inputs.of("c3", SelectionResult)
    ]
    return section


def c4(inputs: Inputs, rules: QuestionRules) -> Section:
    """C4: the ratio of the out-of-distribution BPC to the test BPC at the largest evaluated
    mark."""
    section = opened(inputs, ("c4",))
    mark = largest_mark(inputs, section, "c4")
    records = at_mark(inputs.of("c4", OodResult), mark)
    section.candidates.append(
        Candidate(
            "ratio at the largest mark",
            "ratio",
            *between_families(
                inputs,
                "c4",
                records,
                attrgetter("ratio"),
                None if mark is None else Point(inputs, section, "c4", mark),
            ),
            OOD_RATIO_FLOOR,
            mark=mark,
        )
    )
    return section


def c5_points(inputs: Inputs, section: Section) -> Callable | None:
    """The records of C5 at one subset size and mark FLOPs; None while the subsets are open."""
    subsets = inputs.protocol.c5_subsets
    if is_open(section, subsets, "the C5 subsets"):
        return None
    records = inputs.of("c5", SubsetResult)

    def at(size: int, flops: int) -> list[SubsetResult]:
        return [r for r in records if (r.subset_size, r.mark_flops) == (size, flops)]

    return at


def final_mark(inputs: Inputs, size: int, flops: int) -> int | None:
    """The mark of `final` that C5's group at `size` and `flops` is, for the whole training
    split, whose records are `final`'s (copied, `source` under final/); None for a prefix, whose
    runs are C5's own. Item 18 then covers that group: "no comparison at a mark of final has a
    verdict" while the not-converged rule is open (design.md section 4.9, item 18)."""
    whole = {r.subset_size for r in inputs.of("c5", SubsetResult) if r.source.startswith("final/")}
    marks = inputs.protocol.marks
    if size not in whole or isinstance(marks, Open) or flops not in marks:
        return None
    return list(marks).index(flops)


def c5_point(inputs: Inputs, section: Section, size: int, flops: int) -> Point:
    """C5's point at `size` and `flops`: the runs of that size (`size-<size>`), at the index of the
    mark in their records, that of `final`'s marks at the whole training split, whose runs and
    divergences are `final`'s (`final_mark`), that of the size's own marks for a prefix."""
    mark = final_mark(inputs, size, flops)
    index = mark if mark is not None else list(inputs.protocol.c5_subsets[size]).index(flops)
    return Point(inputs, section, "c5", run=f"size-{size}", run_mark=index)


def c5(inputs: Inputs, rules: QuestionRules) -> Section:
    """C5 (item 31): the interaction, tested exactly with each seed's runs paired within its
    family: per seed, the test BPC at the first size of the rules minus that at the second, at
    the largest mark both sizes reach; the per-seed differences of the EBT against those of the
    autoregressive model by Welch's test, with TOST at ± the BPC floor (owner, 2026-11-29). A
    seed missing either run is excluded and counted. Undefined, and still in m, while the
    subsets or the sizes are open or the sizes have no common mark."""
    section = opened(inputs, ("c5",))
    at = c5_points(inputs, section)
    labels = ("ebt first − second", "autoregressive first − second")
    empty = Candidate("interaction", "test_bpc", [], [], BPC_FLOOR, groups=labels)
    if isinstance(rules.parameters, Open):
        section.notes.append(
            f"the two sizes of the contrast are open (item {rules.parameters.item})"
        )
    if at is None or isinstance(rules.parameters, Open):
        section.candidates.append(empty)
        return section
    subsets = inputs.protocol.c5_subsets
    first, second = rules.parameters["sizes"]
    for size in (first, second):
        if size not in subsets:
            raise ValueError(f"the C5 contrast's size {size} is not one of the C5 subsets")
    common = sorted(set(subsets[first]) & set(subsets[second]))
    if not common:
        section.notes.append(f"the sizes {first} and {second} reach no common mark; undefined")
        section.candidates.append(empty)
        return section
    flops = common[-1]
    value = attrgetter("test_bpc")
    differences = []
    for family in (EBT, AUTOREGRESSIVE):
        seeds = stage_seeds(inputs, "c5", family)
        small, large = (group(at(size, flops), family, value, seeds,
                              c5_point(inputs, section, size, flops))
                        for size in (first, second))  # fmt: skip
        differences.append(per_seed(lambda x, y: x - y, small, large))
    marks = [m for m in (final_mark(inputs, size, flops) for size in (first, second))
             if m is not None]  # fmt: skip
    section.candidates.append(
        Candidate("interaction", "test_bpc", *differences, BPC_FLOOR,
                  groups=(f"ebt {first} − {second}", f"autoregressive {first} − {second}"),
                  mark=marks[0] if marks else None,
                  # a per-seed difference of two runs (owner, 2026-12-03; Faul et al. 2007)
                  sd_factor=PAIRED_DIFFERENCE_SD)
    )  # fmt: skip
    section.tables["the contrast's mark"] = [
        {"first": first, "second": second, "mark_flops": flops}
    ]
    return section


def c5_prefixes(inputs: Inputs, rules: QuestionRules) -> Section:
    """C5's secondary family: the test BPC between the families at each subset size and its
    marks."""
    section = opened(inputs, ("c5",))
    at = c5_points(inputs, section)
    if at is None:
        return section
    subsets = inputs.protocol.c5_subsets
    for size in sorted(subsets):
        for index, flops in enumerate(subsets[size]):
            section.candidates.append(
                Candidate(
                    f"test_bpc size {size} mark {index}",
                    "test_bpc",
                    *between_families(
                        inputs,
                        "c5",
                        at(size, flops),
                        attrgetter("test_bpc"),
                        c5_point(inputs, section, size, flops),
                    ),
                    BPC_FLOOR,
                    mark=final_mark(inputs, size, flops),
                )
            )
    return section


def c6_candidates(inputs: Inputs, section: Section, statistic: str) -> list[Candidate]:
    """At the largest evaluated mark and both points, the log of `statistic` of the time to
    first character at batch 1 and of the throughput at the largest batch of the protocol,
    between the families; a point 2 a family does not reach is None, and every comparison is
    undefined while the batch sizes or the marks are open."""
    records = inputs.of("c6", LatencyResult)
    mark = largest_mark(inputs, section, "c6")
    batches = inputs.evaluation.c6_batch_sizes
    open_batches = is_open(section, batches, "C6's batch sizes")
    floor = math.log(1 + LATENCY_RELATIVE_FLOOR)
    candidates = []
    for point in C6_POINTS:
        for measure, batch, label in (
            ("time_to_first_character", 1, "batch 1"),
            ("throughput", None if open_batches else max(batches), "largest batch"),
        ):
            at = [] if mark is None or open_batches else [
                r for r in records if (r.mark, r.point, r.batch_size) == (mark, point, batch)
            ]  # fmt: skip

            def log_time(r, measure=measure):
                timing = getattr(r, measure)
                return None if timing is None else math.log(timing[statistic])

            candidates.append(
                Candidate(
                    f"{measure} {statistic} point {point} {label}",
                    statistic,
                    *between_families(
                        inputs,
                        "c6",
                        at,
                        log_time,
                        None
                        if mark is None or open_batches
                        else Point(inputs, section, "c6", mark),
                    ),
                    floor,
                    Scale.LOG,
                    mark=mark,
                )
            )
    return candidates


def c6(inputs: Inputs, rules: QuestionRules) -> Section:
    """C6: the medians (C6's primary family), on the log of the time."""
    section = opened(inputs, ("c6",))
    section.candidates = c6_candidates(inputs, section, "median_seconds")
    section.tables["point 2 knob"] = [
        {
            "family": r.family,
            "seed": r.seed,
            "mark": r.mark,
            "batch_size": r.batch_size,
            "knob": r.knob,
        }
        for r in inputs.of("c6", LatencyResult)
        if r.point == 2
    ]
    return section


def c6_p90(inputs: Inputs, rules: QuestionRules) -> Section:
    """C6's secondary family: the 90th percentiles, on the log of the time."""
    section = opened(inputs, ("c6",))
    section.candidates = c6_candidates(inputs, section, "p90_seconds")
    return section


def c7(inputs: Inputs, rules: QuestionRules) -> Section:
    """C7 (item 17): per seed, the learning-rate sensitivity over the grid on the rules' split
    (`statistics.summaries.lr_sensitivity`), ℓ0 the BPC of the seed's model as initialized
    (`C7Initial`); a diverged run contributes ℓ0. A seed whose every run diverged has no
    sensitivity (ℓ* = ℓ0 would score it 0, the best value): it is undefined, excluded and
    counted, and named (owner, 2026-11-29). A seed with a multiplier's run or its `C7Initial`
    missing (C7 stopped midway through it) is a gap (`gap`): the section has no verdict, since
    no verdict rests on fewer seeds than declared (method.md section 24.6). The diverged
    fraction per family and multiplier, and per family the seeds whose every run diverged, are
    reported beside it, not tested."""
    section = opened(inputs, ("c7",))
    records = inputs.of("c7", C7Result)
    section.tables["diverged fraction"] = [
        {
            "family": f,
            "lr_multiplier": x,
            "diverged": sum(r.diverged for r in records if r.family == f and r.lr_multiplier == x),
            "runs": sum(1 for r in records if r.family == f and r.lr_multiplier == x),
        }
        for f in FAMILIES
        for x in C7_MULTIPLIERS
    ]
    if isinstance(rules.parameters, Open):
        section.notes.append(f"C7's statistic is open (item {rules.parameters.item})")
        return section
    statistic, split = rules.parameters["statistic"], rules.parameters["split"]
    if statistic not in C7_STATISTICS or split not in ("test", "validation"):
        raise ValueError(f"C7's statistic is one of {C7_STATISTICS} on test or validation")
    initial = {(r.family, r.seed): getattr(r, f"{split}_bpc") for r in inputs.of("c7", C7Initial)}
    groups, rows = [], []
    every_diverged = {f: [] for f in FAMILIES}
    for family in (EBT, AUTOREGRESSIVE):
        values = []
        for seed in stage_seeds(inputs, "c7", family):
            runs = {r.lr_multiplier: r for r in records if (r.family, r.seed) == (family, seed)}
            start = initial.get((family, seed))
            complete = start is not None and set(runs) == set(C7_MULTIPLIERS)
            if not complete:
                gap(Point(inputs, section, "c7"), family, seed)
            losses = [
                None if runs[x].diverged else getattr(runs[x], f"{split}_bpc")
                for x in C7_MULTIPLIERS
            ] if complete else None  # fmt: skip
            value = None if losses is None else lr_sensitivity(losses, start)
            every = complete and all(loss is None for loss in losses)
            if every:
                every_diverged[family].append(seed)
                section.notes.append(f"every run of the {family} seed {seed} diverged: no "
                                     "sensitivity; excluded and counted")  # fmt: skip
            values.append(value)
            rows.append({"family": family, "seed": seed, "initial_bpc": start,
                         "multipliers": len(runs),
                         "diverged": sum(r.diverged for r in runs.values()),
                         "lr_sensitivity": value})  # fmt: skip
        groups.append(values)
    section.tables["diverged fraction"] += [
        {"family": f, "lr_multiplier": "every run of a seed", "diverged": len(every_diverged[f]),
         "runs": len(stage_seeds(inputs, "c7", f))}
        for f in FAMILIES
    ]  # fmt: skip
    section.candidates.append(
        Candidate(f"{statistic} {split}_bpc", statistic, *groups, LEARNING_RATE_FLOOR)
    )
    section.tables["per seed: ℓ0 and the sensitivity"] = rows
    return section


# The family's own questions and the declared extras


def t25_bpc(
    inputs: Inputs, section: Section | None, mark: int | None, split: str, steps: int
) -> list[float | None]:
    """The EBT's BPC of each `t25` seed at `mark`, `split` and `steps`; a seed missing there
    without a reason makes the stage incomplete in `section` (`group`; None: not checked, for a
    point that is not declared)."""
    chosen = [
        r for r in at_mark(inputs.of("t25", StepCountResult), mark)
        if (r.split, r.steps) == (split, steps)
    ]  # fmt: skip
    where = None if section is None or mark is None else Point(inputs, section, "t25", mark)
    return group(chosen, EBT, attrgetter("bpc"), stage_seeds(inputs, "t25", EBT), where)


def per_seed(function: Callable, *groups: Sequence[float | None]) -> list[float | None]:
    """`function` of each seed's values across `groups`, None where one of them is None."""
    return [None if None in values else function(*values) for values in zip(*groups, strict=True)]


PAPER_IMPROVEMENT = 0.29
"""[EBT] v1, Figure 6(a) and the abstract: "29% more than the Transformer++ on language tasks"."""


def w2(inputs: Inputs, rules: QuestionRules) -> Section:
    """W2 (items 25 and 29), the EBT at the largest evaluated mark of `t25`, per seed, each a
    one-sample test against 0: (a) the perplexity improvement from 1 to 4 steps on the
    out-of-distribution text, 1 − 2^(bpc at k − bpc at 1), k the evaluated count (4 in S2), its mean
    beside the paper's 29%;
    (b) (bpc at 1 − bpc at k) out of distribution minus the same on the test split, on the same
    checkpoint. The floor of (a) is the rules' `perplexity_floor`, the BPC floor carried to
    perplexity, 1 − 2^(−0.01) (owner, 2026-11-29); None while the rules' parameters are open."""
    section = opened(inputs, ("t25",))
    if isinstance(rules.parameters, Open):
        floor = None
        section.notes.append(f"the floor of (a) is open (item {rules.parameters.item})")
    else:
        floor = rules.parameters["perplexity_floor"]
    mark = largest_mark(inputs, section, "t25")
    ood = "ood"
    if not isinstance(inputs.evaluation.distance_points, Open) and (
        ood not in inputs.evaluation.distance_points
    ):
        section.notes.append("the out-of-distribution text is not a distance point; undefined")
    evaluated = evaluated_steps(inputs.protocol.thinking)
    declared = not isinstance(inputs.evaluation.distance_points, Open) and (
        ood in inputs.evaluation.distance_points
    )
    one, four = (t25_bpc(inputs, section if declared else None, mark, ood, s)
                 for s in (1, evaluated))  # fmt: skip
    test_one, test_four = (t25_bpc(inputs, section, mark, "test", s) for s in (1, evaluated))
    improvement = per_seed(perplexity_improvement, one, four)
    gain = per_seed(lambda o1, o4, t1, t4: (o1 - o4) - (t1 - t4), one, four, test_one, test_four)
    section.candidates += [
        Candidate("perplexity_improvement ood", "perplexity_improvement", improvement, None,
                  floor, groups=("1 − 2^(BPC4 − BPC1)",), mark=mark),
        Candidate("distance_gain ood", "distance_gain", gain, None, BPC_FLOOR,
                  groups=("gain ood − gain test",), mark=mark),
    ]  # fmt: skip
    section.tables["the perplexity improvement against the paper's 29%"] = [
        {"mark": mark, "mean": mean_of(improvement), "paper": PAPER_IMPROVEMENT,
         "note": "the paper's models are token-level, on other data"}
    ]  # fmt: skip
    return section


def w3(family: str) -> Callable[[Inputs, QuestionRules], Section]:
    """W3 of `family`: per seed, the n-gram divergence at the largest knob of C2 minus at knob 1
    on the same checkpoint, at the largest evaluated mark of `c2`, against 0."""

    def section_of(inputs: Inputs, rules: QuestionRules) -> Section:
        section = opened(inputs, ("c2",))
        floors, notes = divergence_floors(rules)
        section.notes += notes  # after the notes of `opened`, never in their place
        mark = largest_mark(inputs, section, "c2")
        points = at_mark(inputs.of("c2", GenerationPoint), mark)
        seeds = stage_seeds(inputs, "c2", family)
        value = attrgetter("ngram_divergence")
        largest = max(inputs.evaluation.c2_knobs)
        where = None if mark is None else Point(inputs, section, "c2", mark)
        top, base = (group([r for r in points if r.knob == k], family, value, seeds, where)
                     for k in (largest, 1))  # fmt: skip
        section.candidates.append(
            Candidate(
                "ngram_divergence largest knob minus knob 1",
                "ngram_divergence",
                per_seed(lambda x, y: x - y, top, base),
                None,
                floors["ngram_divergence"],
                groups=(f"knob {largest} − knob 1",),
                mark=mark,
            )
        )
        return section

    return section_of


def w4(family: str) -> Callable[[Inputs, QuestionRules], Section]:
    """W4 of `family`: the selection fraction of each seed at the largest evaluated mark of
    `c3`, against 0 (the own score against a random candidate); the judge's errors of the
    chosen, a random and the oracle candidate are tabled."""

    def section_of(inputs: Inputs, rules: QuestionRules) -> Section:
        section = opened(inputs, ("c3",))
        if isinstance(rules.parameters, Open):
            floor = None
            section.notes.append(
                f"the detectable effect of the W4 floor is open (item {rules.parameters.item})"
            )
        else:  # C3's rule: 2 points, never below the detectable effect (owner, 2026-11-29)
            floor = selection_floor(rules.parameters["detectable_effect"])
        mark = largest_mark(inputs, section, "c3")
        records = at_mark(inputs.of("c3", SelectionResult), mark)
        seeds = stage_seeds(inputs, "c3", family)
        section.candidates.append(
            Candidate(
                "fraction against 0",
                "fraction",
                group(
                    records,
                    family,
                    attrgetter("fraction"),
                    seeds,
                    None if mark is None else Point(inputs, section, "c3", mark),
                ),
                None,
                floor,
                groups=("fraction",),
                mark=mark,
            )
        )
        section.tables["judge errors"] = [
            {"seed": r.seed, "mark": r.mark, "chosen": r.chosen_error, "random": r.random_error,
             "oracle": r.oracle_error}
            for r in records if r.family == family
        ]  # fmt: skip
        return section

    return section_of


def w5(family: str) -> Callable[[Inputs, QuestionRules], Section]:
    """W5 of `family`: per declared component, the test BPC minus that of the unablated
    reference (`ablations.REFERENCE`) trained by `w5` at the same mark, data size and seeds,
    paired by seed, against 0; Holm within the family's W5 (item 21; owner, 2026-11-28)."""

    def section_of(inputs: Inputs, rules: QuestionRules) -> Section:
        section = opened(inputs, ("w5",))
        components = inputs.protocol.w5_components
        if is_open(section, components, "the W5 components"):
            return section
        records = inputs.of("w5", AblationResult)
        value = attrgetter("test_bpc")
        seeds = stage_seeds(inputs, "w5", family)
        chosen = [r for r in records if r.component == REFERENCE]
        reference = group(chosen, family, value, seeds,
                          Point(inputs, section, "w5", run=REFERENCE))  # fmt: skip
        for component in components[Family(family)]:
            chosen = [r for r in records if r.component == component]
            ablated = group(chosen, family, value, seeds,
                            Point(inputs, section, "w5", run=component))  # fmt: skip
            section.candidates.append(
                Candidate(
                    f"{component} minus {REFERENCE}",
                    "test_bpc",
                    per_seed(lambda x, y: x - y, ablated, reference),
                    None,
                    BPC_FLOOR,
                    groups=(f"{component} − {REFERENCE}",),
                    # a per-seed difference of two runs (owner, 2026-11-29; Faul et al. 2007)
                    sd_factor=PAIRED_DIFFERENCE_SD,
                )
            )
        return section

    return section_of


def item25(inputs: Inputs, rules: QuestionRules) -> Section:
    """Item 25, descriptive: the EBT's mean BPC at 1, 2 and 4 steps per split and evaluated
    mark; its confirmatory test is W2 (b)."""
    section = opened(inputs, ("t25",))
    marks, splits = evaluated_marks(inputs, section, "t25"), t25_splits(inputs, section)
    section.tables["mean BPC by step count"] = [
        {"mark": mark, "split": split, "steps": steps,
         "seeds": sum(v is not None for v in t25_bpc(inputs, section, mark, split, steps)),
         "bpc": mean_of(t25_bpc(inputs, section, mark, split, steps))}
        for mark in marks for split in splits for steps in t25_steps(inputs.protocol)
    ]  # fmt: skip
    section.notes.append("descriptive; the confirmatory test of item 25 is W2 (b)")
    return section


def t25_splits(inputs: Inputs, section: Section) -> list[str]:
    """The splits of `t25`: the test split and item 25's distance points, the test split alone
    while they are open."""
    points = inputs.evaluation.distance_points
    return ["test"] + (
        [] if is_open(section, points, "item 25's distance points") else list(points)
    )


def item10(inputs: Inputs, rules: QuestionRules) -> Section:
    """Item 10's secondary sweep, descriptive: the EBT's mean test BPC and evaluation FLOPs at
    each declared step count, beside the evaluated count (`families.evaluated_steps`, 4 in S2;
    `final`'s test BPC); no test, no Holm family, no verdict (design.md section 4.9, item 10;
    owner, 2026-12-03)."""
    section = opened(inputs, ("step-sweep", "final"))
    records = inputs.of("step-sweep", SweepResult)
    counts = inputs.evaluation.step_sweep_counts
    marks = (
        []
        if is_open(section, counts, "item 10's step counts")
        else evaluated_marks(inputs, section, "step-sweep")
    )
    finals = inputs.of("final", MarkResult)
    rows = []
    for mark in marks:
        for steps in counts:
            at = [r for r in records if (r.mark, r.steps) == (mark, steps)]
            rows.append({"mark": mark, "steps": steps, "seeds": len(at),
                         "bpc": mean_of(r.bpc for r in at),
                         "evaluation_flops": mean_of(r.evaluation_flops for r in at)})  # fmt: skip
        four = [r for r in finals if r.family == EBT and r.mark == mark]
        bpc = mean_of(r.test_bpc for r in four)
        rows.append({"mark": mark, "steps": evaluated_steps(inputs.protocol.thinking),
                     "seeds": len(four), "bpc": bpc, "evaluation_flops": None})  # fmt: skip
    section.tables["mean test BPC and evaluation FLOPs by step count"] = rows
    section.notes.append("descriptive: no test (item 10)")
    return section


def robustness(inputs: Inputs, rules: QuestionRules) -> Section:
    """The warm-up robustness, descriptive: at the smallest mark, the order of the families'
    mean test BPC at W / 2 and 2 W beside the common W (C1's first mark), and whether it is the
    order at W; no test (item 7)."""
    section = opened(inputs, ("warmup-robustness",))
    records = inputs.of("warmup-robustness", RobustnessResult)
    common = [r for r in inputs.of("final", MarkResult) if r.mark == 0]
    rows = []
    for label, at in (
        ("W", common),
        *((f"x{x:g}", [r for r in records if r.warmup_factor == x]) for x in ROBUSTNESS_FACTORS),
    ):
        means = {f: mean_of(r.test_bpc for r in at if r.family == f) for f in FAMILIES}
        order = (
            None
            if None in means.values()
            else " < ".join(sorted(FAMILIES, key=lambda f: means[f]))
            if means[EBT] != means[AUTOREGRESSIVE]
            else " = ".join(FAMILIES)
        )
        rows.append(
            {"warmup": label, **{f"{f}_test_bpc": means[f] for f in FAMILIES}, "order": order}
        )
    at_w = rows[0]["order"]
    for row in rows:
        row["same_order_as_w"] = (
            None if row["order"] is None or at_w is None else row["order"] == at_w
        )
    section.tables["order of the families"] = rows
    section.notes.append("descriptive: no test (item 7)")
    return section


SECTIONS = {
    "c1": c1,
    "c1_profile": c1_profile,
    "c2": c2,
    "c3": c3,
    "c4": c4,
    "c5": c5,
    "c5_prefixes": c5_prefixes,
    "c6": c6,
    "c6_p90": c6_p90,
    "c7": c7,
    "w2": w2,
    **{f"w3_{family}": w3(family) for family in (EBT, AUTOREGRESSIVE)},
    **{f"w4_{family}": w4(family) for family in (EBT, AUTOREGRESSIVE)},
    **{f"w5_{family}": w5(family) for family in (EBT, AUTOREGRESSIVE)},
    "item25": item25,
    "item10": item10,
    "robustness": robustness,
}
"""Every section of the report, by its key of `report_config.QUESTIONS`."""
