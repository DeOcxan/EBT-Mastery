"""The sensitivity of C1 to the FLOP rule (method.md section 22.5; design.md section 4.9, item
4), from the records of `final` only.

The EBT's cooled-down endpoints are positioned, per seed, at their nominal marks and recounted:

- `x<c>`: the multipliers 0.5, 0.75, 1, 1.33 and 2 on this project's count, c · `mark_flops`;
- `D.5`: the literal convention of [EBT] Appendix D.5, F + B + B = 20N per observed token per
  thinking step, so 20N × k per observed token per training call of k steps
  (`compute.flops.paper_convention` on the thinking tokens), with N the EBT's non-embedding
  parameters (`ParameterCheck`) and the replayed rows included;
- `no replay`: this project's count without the replayed rows, `flops_without_replay`;

the last two times `mark_flops / flops_reached`. Each run stops at the step that reaches a mark's
FLOPs from below, so `flops_reached` falls short of `mark_flops` by less than one step (under
1e-4 in ln FLOPs at the full tier, far below the floors); positioning every endpoint at its mark
makes the multiplier 1 reproduce C1 exactly. The report prints the largest
ln(`mark_flops` / `flops_reached`) of the records, and says when a family's common W was taken
at its floor over its ceiling (`training/warmup.py`), where the runs are short.

The thinking tokens, Σ over the counted steps of rows × k × the context, come from the record's
own count: the EBT's step cost is per row and affine in k (one second-order step and k − 1
input-gradient-only steps in S2, `flops.training_call_flops`), so `flops_reached` = a · rows +
b · Σ rows · k exactly, with a and b from the family's step counter (`thinking_rows`).

The autoregressive model keeps its count. At each mark the EBT's test BPC at the mark's nominal
FLOPs comes from `statistics.sensitivity.log_flop_interpolation` on the seed's recounted endpoints,
None (not measured) outside them; the comparison of the mark is then recomputed with the whole C1
family (`tools/comparisons.compare_family`), so that its Holm correction and its verdict are those
of the recounted data. The tipping point of each C1 test-BPC comparison
(`statistics.sensitivity.tipping_point`) is computed only where C1's comparisons, minimum-effect
sources and verdict table are fixed, `final` has a record of every declared seed, the comparison's
floor and minimum effect are known, and it has a conclusion at the multiplier 1; otherwise the
report says why. An undefined conclusion on the way out from 1 is no change: the conclusion is then
measured only up to the multiplier before it.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace

from equipoise.compute.flops import paper_convention
from equipoise.config import Family
from equipoise.experiments.protocol_config import ProtocolConfig
from equipoise.experiments.records_v11 import MarkResult, TuningChoice
from equipoise.experiments.report_config import QuestionRules
from equipoise.experiments.text8_setup import family_config
from equipoise.statistics.sensitivity import log_flop_interpolation, tipping_point
from equipoise.tasks.families import ADAPTERS
from tools.comparisons import Candidate, blocking, compare_family
from tools.text8_sections import EBT, Inputs, stage_seeds

MULTIPLIERS = (0.5, 0.75, 1.0, 1.33, 2.0)
"""The grid of method.md section 22.5."""
CONVENTIONS = (*MULTIPLIERS, "D.5", "no replay")


def setting(convention: str | float) -> str:
    return f"x{convention:g}" if isinstance(convention, float) else convention


def affine_cost(counter, steps: range) -> tuple[int, int]:
    """(a, b) with counter(rows, k) = rows · (a + b · k) at every k of `steps`; ValueError if the
    step cost is not of that form."""
    one, two = counter(1, 1), counter(1, 2)
    slope, intercept = two - one, 2 * one - two
    for k in steps:
        for rows in (1, 2):
            if counter(rows, k) != rows * (intercept + slope * k):
                raise ValueError(f"the EBT's step cost is not per row and affine in k at k = {k}")
    return intercept, slope


def thinking_rows(record: MarkResult, protocol: ProtocolConfig) -> int:
    """Σ over the steps counted up to `record`'s endpoint of rows × thinking steps (replayed rows
    included), from its `flops_reached` and the EBT's step counter; ValueError if the counts do
    not divide exactly."""
    config = family_config(protocol, Family.EBT, record.candidate)
    counter = ADAPTERS[Family.EBT].step_counter(config, protocol.context_length)
    thinking = config.thinking
    intercept, slope = affine_cost(counter, range(thinking.steps_min, thinking.steps_max + 1))
    rows, left = divmod(record.fresh_characters + record.replayed_characters,
                        protocol.context_length)  # fmt: skip
    thinking_total, rest = divmod(record.flops_reached - intercept * rows, slope)
    if left or rest:
        raise ValueError(f"the counts of the EBT's seed {record.seed} at mark {record.mark} do not "
                         "divide into rows and thinking steps")  # fmt: skip
    return thinking_total


def recounted(
    record: MarkResult, convention: str | float, parameters: int, protocol: ProtocolConfig
) -> float:
    """The EBT's training FLOPs at a cooled-down endpoint under `convention` (a multiplier, "D.5"
    or "no replay"), positioned at its nominal mark."""
    if isinstance(convention, float):
        return convention * record.mark_flops
    scale = record.mark_flops / record.flops_reached
    if convention == "D.5":
        tokens = thinking_rows(record, protocol) * protocol.context_length
        return paper_convention(parameters, tokens) * scale
    if convention == "no replay":
        return record.flops_without_replay * scale
    raise ValueError(f"no FLOP convention {convention!r}")


def ebt_at(
    marks: Sequence[MarkResult],
    seeds: Sequence[int],
    convention,
    parameters: int,
    protocol: ProtocolConfig,
    flops: int,
) -> list[float | None]:
    """Each of the EBT's `seeds`' test BPC at `flops` under `convention`, interpolated in log
    FLOPs between its recounted endpoints; None outside them, or for a seed without one."""
    values = []
    for seed in seeds:
        own = sorted((r for r in marks if r.family == EBT and r.seed == seed), key=lambda r: r.mark)
        xs = [recounted(r, convention, parameters, protocol) for r in own]
        values.append(log_flop_interpolation(xs, [r.test_bpc for r in own], flops) if own else None)
    return values


def recomputed(
    candidates: Sequence[Candidate],
    inputs: Inputs,
    convention,
    rules: QuestionRules,
    pilot_sds: Mapping,
    seeds_cap,
    blocked: Sequence[str] = (),
) -> dict:
    """The C1 family with the EBT's test BPC of every mark recounted under `convention`, over
    the EBT's seeds of `final` (those that diverged before a mark included, None there)."""
    marks = inputs.of("final", MarkResult)
    seeds = stage_seeds(inputs, "final", EBT)
    parameters = inputs.parameters.ebt_non_embedding_parameters
    changed = []
    for candidate in candidates:
        if candidate.mark is None:
            changed.append(candidate)
            continue
        nominal = inputs.protocol.marks[candidate.mark]
        at = ebt_at(marks, seeds, convention, parameters, inputs.protocol, nominal)
        changed.append(replace(candidate, a=at))
    return compare_family(changed, rules, pilot_sds, seeds_cap, blocked)


def sensitivity(
    candidates: Sequence[Candidate],
    inputs: Inputs,
    rules: QuestionRules,
    pilot_sds: Mapping,
    seeds_cap,
    blocked: Sequence[str] = (),
) -> dict:
    """Every C1 test-BPC comparison under every convention, the largest shortfall of an
    endpoint below its mark, and the tipping points where a verdict can be given."""
    settings = {}
    for convention in CONVENTIONS:
        family = recomputed(candidates, inputs, convention, rules, pilot_sds, seeds_cap, blocked)
        settings[setting(convention)] = [r for r in family["comparisons"] if r["mark"] is not None]
    marks = inputs.of("final", MarkResult)
    result = {
        "settings": settings,
        "largest_log_shortfall": max(
            (math.log(r.mark_flops / r.flops_reached) for r in marks), default=None
        ),
        "warmup_floor_over_ceiling": sorted(
            c.family for c in inputs.of("tune", TuningChoice) if c.warmup["floor_over_ceiling"]
        ),
        "tipping_points": None,
        "tipping_points_open": blocking(rules, blocked),
    }
    if result["tipping_points_open"]:
        return result
    tipping = {}
    for at_one in settings["x1"]:
        name = at_one["name"]
        why = (
            "undefined at the multiplier 1 (fewer than 2 defined seeds in a group)"
            if not at_one["defined"]
            else "no verdict: " + ", ".join(at_one["no_verdict"])
            if at_one["no_verdict"]
            else "no row of the verdict table matches at the multiplier 1"
            if at_one["verdict"] is None
            else None
        )
        if why is not None:
            tipping[name] = {"below": None, "above": None, "resolution": None, "undefined": why}
            continue

        def conclusion(multiplier: float, name: str = name) -> str | None:
            family = recomputed(
                candidates, inputs, multiplier, rules, pilot_sds, seeds_cap, blocked
            )
            (found,) = [r for r in family["comparisons"] if r["name"] == name]
            return found["verdict"]

        point = tipping_point(conclusion, MULTIPLIERS)
        tipping[name] = {
            "below": {"at": point.below.at, "measured_to": point.below.measured_to},
            "above": {"at": point.above.at, "measured_to": point.above.measured_to},
            "resolution": point.resolution,
            "undefined": None,
        }
    result["tipping_points"] = tipping
    return result
