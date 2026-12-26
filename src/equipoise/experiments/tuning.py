"""The `tune` stage of text8_lm: an equal trial budget for every family, the edge rule from a
reserve inside it, and the choice by validation BPC (design.md sections 4.3 and 4.9, item 7).

Each family declares its trial space through its adapter (`FamilyAdapter.trial_space`): the
values of each of its axes, in its declared order. Every family has the same total of trials,
the edge-rule reserve included, and each declared space holds exactly total - reserve trials, so
the budgets are equal by construction; `check_budget` asserts it before any trial, and no trial
beyond the total is ever run. A trial trains each of its seeds (the TUNING range of
`seeds_v11`) on a prefix of the training split to the scoring mark and is scored by the mean
validation BPC of its cooled-down checkpoints at the evaluated inference, as in v1.0 (method.md
section 18.5). Edge rule: once the declared trials are scored, for each axis on whose edge the
best trial lies, in the declared axis order, one value beyond that edge is tried, while the
reserve lasts; the axis's declared spacing (`tasks.families.Spacing`) gives the value: the ratio
of its two outermost values at that edge on a geometric axis, their difference on a linear one.
The lowest score is chosen (`runner.choose`); when every trial diverged there is no choice, and
the stage refuses to make one.
"""

import dataclasses
import math
from pathlib import Path

from equipoise.config import Family
from equipoise.experiments import runner
from equipoise.experiments.records_v11 import (
    TrialResult,
    TuningChoice,
    reusable,
    write_record,
)
from equipoise.experiments.text8_setup import (
    RunSpec,
    StageContext,
    execute_run,
    load_mark,
    run_wall_seconds,
    runtime,
)
from equipoise.tasks.families import ADAPTERS, Spacing
from equipoise.tasks.text8 import subset


def check_budget(spaces: dict[Family, list[dict]], total: int, reserve: int) -> None:
    """ValueError unless every family's declared space holds exactly total - reserve trials,
    with 0 <= reserve < total: the same budget for every family, the edge rule included."""
    if not 0 <= reserve < total:
        raise ValueError(f"a reserve of {reserve} in a total of {total} trials")
    unequal = {str(f): len(s) for f, s in spaces.items() if len(s) != total - reserve}
    if unequal:
        raise ValueError(
            f"every family declares total - reserve = {total - reserve} trials; declared: {unequal}"
        )


def beyond(values: list[float], value: float, spacing: Spacing) -> float | None:
    """One value beyond the edge of the tried `values` on which `value` lies, at the axis's
    spacing there (the ratio of the two outermost values on a geometric axis, their difference
    on a linear one); None if `value` is not on an edge or the axis has a single value."""
    ordered = sorted(set(values))
    if len(ordered) < 2:
        return None
    if value == ordered[-1]:
        edge, inner = ordered[-1], ordered[-2]
    elif value == ordered[0]:
        edge, inner = ordered[0], ordered[1]
    else:
        return None
    if spacing is Spacing.GEOMETRIC:
        return edge * edge / inner
    return edge + (edge - inner)


def best_trial(scores: list) -> int:
    """The index of the lowest score by `runner.choose`: exact comparison, the first among
    equal scores, an undefined score last. ValueError when every score is undefined: every
    trial diverged, and no choice can be made."""
    if all(score is None for score in scores):
        raise ValueError(
            f"every one of the {len(scores)} trials diverged (each score is null): tuning makes "
            "no choice; the trial space or the protocol must change"
        )
    entries = [{"selection_value": score, "trial": index} for index, score in enumerate(scores)]
    return runner.choose(entries)["trial"]


def edge_trials(axes: dict[str, Spacing], tried: list[dict], scores: list) -> list[dict]:
    """The edge-rule candidates after `tried`: for each axis on whose edge the best trial lies,
    in the declared order, the best trial with that axis one value beyond the edge; candidates
    already tried are left out."""
    best = tried[best_trial(scores)]
    candidates = []
    for axis, spacing in axes.items():
        value = beyond([trial[axis] for trial in tried], best[axis], spacing)
        if value is not None:
            candidate = {**best, axis: value}
            if candidate not in tried and candidate not in candidates:
                candidates.append(candidate)
    return candidates


def tune_family(
    context: StageContext,
    family: Family,
    declared: list[dict],
    seeds: list[int],
    results: Path,
    checkpoints: Path,
    train: str,
) -> TuningChoice | None:
    """Run the trials of `family`, its `declared` space then the edge rule's, in order, each
    with the trial `seeds`, skipping those already recorded; its choice, or None if the time ran
    out first (the trial's run is resumable)."""
    protocol = context.protocol
    adapter = ADAPTERS[family]
    total, reserve = protocol.trial_total, protocol.trial_reserve
    data = subset(train, protocol.tuning_characters)
    windows = context.windows(context.validation)
    tried, scores, edge = [], [], 0
    queue = list(declared)
    while queue:
        candidate = queue.pop(0)
        if len(tried) >= total:
            raise AssertionError(f"{family}: a trial beyond the budget of {total}")
        index, is_edge = len(tried), len(tried) >= len(declared)
        trial = run_trial(
            context, family, index, candidate, is_edge, seeds, data, windows, results, checkpoints
        )  # fmt: skip
        if trial is None:
            return None
        tried.append(candidate)
        scores.append(trial.score)
        edge += is_edge
        if not queue and len(tried) < total:
            queue = edge_trials(adapter.trial_axes, tried, scores)[: total - len(tried)]
    chosen = best_trial(scores)
    return TuningChoice(
        str(family), total, reserve, len(tried), edge, tried[chosen], chosen, scores,
        dataclasses.asdict(context.warmup), list(protocol.warmup_marks()),
        runtime(context.device, None), *context.stamp.fields(),
    )  # fmt: skip


def run_trial(
    context: StageContext,
    family: Family,
    index: int,
    candidate: dict,
    is_edge: bool,
    seeds: list[int],
    data: str,
    windows,
    results: Path,
    checkpoints: Path,
) -> TrialResult | None:
    """The recorded trial `index` if it is reusable (`records_v11.reusable`: the same code,
    values, platform and `candidate`), else its runs and its record; None if the time ran out."""
    path = results / str(family) / f"trial-{index}.json"
    stored = reusable(path, context.stamp, context.identity, candidate, TrialResult)
    if stored is not None:
        return stored
    protocol = context.protocol
    marks = (protocol.scoring_mark,)
    values, reached, walls = [], [], []
    for seed in seeds:
        directory = checkpoints / str(family) / f"trial-{index}" / f"seed{seed}"
        spec = RunSpec("tune", family, candidate, seed, directory, marks, data, context.warmup)
        outcome, built, run_seeds = execute_run(context, spec)
        if outcome is not None and not outcome.finished:
            return None
        walls.append(run_wall_seconds(directory))
        if outcome is None:
            values.append(None)
            reached.append(None)
            continue
        state = load_mark(built, outcome.marks[0])
        adapter = ADAPTERS[family]
        bpc = adapter.primary_bpc(
            built, windows, run_seeds["validation"], protocol.evaluation_batch, context.device
        )
        values.append(bpc.value)
        reached.append(state.position.flops)
    defined = [value for value in values if value is not None]
    score = math.fsum(defined) / len(defined) if len(defined) == len(values) else None
    trial = TrialResult(
        str(family), index, candidate, is_edge, seeds, values, score, reached,
        runtime(context.device, walls), *context.stamp.fields(),
    )  # fmt: skip
    write_record(path, trial)
    return trial
