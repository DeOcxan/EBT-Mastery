"""The comparisons of one question of the v1.1 report and their Holm family (design.md section
4.5; method.md section 24), generic over the questions.

A question gives its candidate comparisons (`Candidate`: groups of per-seed values, None for a
seed excluded from the comparison, such as a run that diverged before the mark, with the metric's
practical floor and its scale) in one of two forms: two groups a and b, D = mean(a) − mean(b)
(between the families a is the EBT and b the autoregressive model; C5's groups are per-seed
differences); or one group a, D = mean(a) against 0 (within a family: a per-seed difference or a
per-seed statistic, W2 to W5). Its rules
(`report_config.QuestionRules`) give the comparisons that form its Holm family, the source of
each metric's minimum effect and the verdict table. Per comparison of the family (`compare_family`):

- D and its p-value, for two groups Welch's (`statistics.welch_difference`), for one the
  one-sample t-test (`statistics.contrast.linear_contrast` with one coefficient), and its
  Bonferroni interval at 1 − 0.05 / m;
- the equivalence test within ± the practical floor (`tost`, `contrast_tost`), where the floor
  is known;
- the minimum effect, the larger of the floor and 1 × the blinded pooled standard deviation of
  the pilot metric the rules name, or the floor alone (`minimum_effect`);
- n per group, the standardized effect detectable at 80% power at that n (`detectable_effect`,
  or `detectable_contrast` for one group), and with a pilot standard deviation the achieved power
  at the minimum effect (`power_welch`, `power_contrast`), planned at the candidate's
  `sd_factor` times that standard deviation, and, for two groups, the seeds for 80% power within
  the cap (`seeds_for_power`);
- Holm's correction over the m superiority p-values and, separately, over the m equivalence
  p-values (`holm`); a comparison with fewer than 2 defined seeds in a group, or with an
  undefined p-value, is shown as undefined with its counts and still counted in m (as p = 1 in
  the correction, which leaves the adjustment of the others that of a family of m);
- its verdict from the verdict table (`tools/verdicts.py`), only where the question's
  comparisons, its minimum-effect sources and its verdict table are fixed and the comparison's
  floor and minimum effect are known; otherwise no verdict, with the open fields named
  (`no_verdict`).

While a question's comparisons are open, its family is provisional: every candidate comparison
it computes, in their order. Every candidate comes from the protocol, not from the records
present, so a comparison without data is still one of the family, undefined.
"""

import functools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from equipoise.experiments.protocol_files import Open
from equipoise.experiments.report_config import FLOOR_ONLY, QuestionRules
from equipoise.statistics import (
    Scale,
    bonferroni_interval,
    detectable_effect,
    holm,
    minimum_effect,
    power_welch,
    seeds_for_power,
    tost,
    welch_difference,
)
from equipoise.statistics.contrast import (
    ONE_SAMPLE,
    bonferroni_contrast_interval,
    contrast_tost,
    detectable_contrast,
    linear_contrast,
    power_contrast,
)
from equipoise.statistics.multiplicity import FAMILY_ALPHA
from tools.verdicts import verdict

TARGET_POWER = 0.8
DETECTABLE, POWER, SEEDS = (
    functools.cache(f) for f in (detectable_effect, power_welch, seeds_for_power)
)
"""The power functions, each computed once per argument: a family is recomputed many times by
the FLOP sensitivity, with the same n, m and effect."""
CONTRAST_DETECTABLE = functools.cache(detectable_contrast)
STATISTICS = (
    "difference", "standard_error", "degrees_of_freedom", "t", "p_value", "interval",
    "interval_level", "equivalence_p_value", "detectable_effect", "achieved_power",
    "seeds_for_power",
)  # fmt: skip
"""The quantities of a comparison, None while it is undefined."""


PAIRED_DIFFERENCE_SD = math.sqrt(2.0)
"""The planning standard deviation of a per-seed difference of two runs, over one run's σ
(W5 since 2026-11-29; C5 from 2026-12-03, owner; design.md section 4.9, items 29 and 31). For
matched pairs the effect size dz uses the standard deviation of the difference, "σ_{x−y} =
√(σx² + σy² − 2ρσxσy)" (Faul, Erdfelder, Lang & Buchner 2007, G*Power 3, Behavior Research
Methods 39(2), Table 3); with σx = σy = σ it is σ·√(2(1 − ρ)), √2 σ at ρ = 0 and smaller for
ρ > 0. A seed's two runs share their initialization, so ρ ≥ 0 is expected, and the pilot
measures σ of one run, not ρ: √2 σ is the upper bound, so the achieved power is not
overstated."""


@dataclass(frozen=True)
class Candidate:
    name: str
    metric: str
    a: Sequence[float | None]
    b: Sequence[float | None] | None
    """None for a one-sample comparison of a against 0."""
    floor: float | None
    """The practical floor, also the equivalence bound; None where it is open."""
    scale: Scale = Scale.ABSOLUTE
    groups: tuple[str, ...] = ("ebt", "autoregressive")
    """The names of the groups, one per group given."""
    mark: int | None = None
    """The index of the compute mark of `final` whose checkpoints the comparison reads (C1's
    test BPC, which the FLOP sensitivity recounts, the evaluation stages' comparisons and C5's
    at the whole training split, `final`'s runs), for the "not converged" flag; None for a
    comparison of other runs (C5's prefixes, C7, W5)."""
    sd_factor: float = 1.0
    """The planning standard deviation of a value over the pilot's: `PAIRED_DIFFERENCE_SD` for a
    per-seed difference of two runs (W5, C5), 1 otherwise. It changes stated power only, never a
    verdict."""

    def __post_init__(self) -> None:
        if len(self.groups) != len(self.samples()):
            raise ValueError(f"{self.name}: one group name per group")

    def samples(self) -> dict[str, Sequence[float | None]]:
        """The groups given, by letter."""
        given = {"a": self.a, "b": self.b}
        return {letter: values for letter, values in given.items() if values is not None}


def defined(values: Sequence[float | None]) -> list[float]:
    return [value for value in values if value is not None]


def minimum_effect_of(
    candidate: Candidate, rules: QuestionRules, pilot_sds: Mapping[str, float | None]
) -> tuple[float | None, float | None, str]:
    """The minimum effect, the pilot standard deviation it uses and its source: undefined while
    the source or the floor is open, or while the pilot metric has no standard deviation."""
    if isinstance(rules.minimum_effect, Open):
        return None, None, f"open (item {rules.minimum_effect.item})"
    if candidate.metric not in rules.minimum_effect:
        raise ValueError(f"the rules give no minimum-effect source for {candidate.metric!r}")
    source = rules.minimum_effect[candidate.metric]
    if candidate.floor is None:
        return None, None, "floor open"
    if source == FLOOR_ONLY:
        return candidate.floor, None, FLOOR_ONLY
    if source not in pilot_sds:
        raise ValueError(f"the minimum-effect source {source!r} is not a pilot metric")
    sd = pilot_sds[source]
    if sd is None:
        return None, None, f"pilot {source}: no pooled standard deviation"
    effect = minimum_effect(
        candidate.floor, sd, floor_scale=candidate.scale, sd_scale=Scale.ABSOLUTE
    )
    return effect, sd, f"pilot {source}"


def comparison(
    candidate: Candidate,
    m: int,
    rules: QuestionRules,
    pilot_sds: Mapping[str, float | None],
    seeds_cap: int | Open,
) -> dict:
    """The quantities of one comparison of a family of m, before Holm's correction."""
    given = candidate.samples()
    found = {letter: defined(values) for letter, values in given.items()}
    counts = {letter: len(values) for letter, values in found.items()} | {
        f"{letter}_excluded": len(given[letter]) - len(values) for letter, values in found.items()
    }
    effect, sd, source = minimum_effect_of(candidate, rules, pilot_sds)
    result = {
        "name": candidate.name,
        "metric": candidate.metric,
        "scale": str(candidate.scale),
        "groups": list(candidate.groups),
        "mark": candidate.mark,
        "floor": candidate.floor,
        "minimum_effect": effect,
        "minimum_effect_source": source,
        "counts": counts,
        "defined": all(len(values) >= 2 for values in found.values()),
        **dict.fromkeys(STATISTICS),
    }
    if not result["defined"]:
        return result
    samples = list(found.values())
    n = min(len(values) for values in samples)
    if len(samples) == 2:  # Welch's test, as before the contrasts
        test = welch_difference(*samples)
        interval = bonferroni_interval(*samples, m)
        difference = test.difference
        equivalence = None if candidate.floor is None else tost(*samples, candidate.floor)
        detectable = DETECTABLE(n, m, TARGET_POWER)
    else:
        coefficients = ONE_SAMPLE
        test = linear_contrast(samples, coefficients)
        interval = bonferroni_contrast_interval(samples, coefficients, m)
        difference = test.estimate
        equivalence = (
            None if candidate.floor is None
            else contrast_tost(samples, coefficients, candidate.floor)
        )  # fmt: skip
        detectable = CONTRAST_DETECTABLE(n, m, TARGET_POWER, coefficients)
    result |= {
        "difference": difference,
        "standard_error": test.standard_error,
        "degrees_of_freedom": test.degrees_of_freedom,
        "t": test.t,
        "p_value": test.p_value,
        "interval": [interval.low, interval.high],
        "interval_level": interval.level,
        "equivalence_p_value": None if equivalence is None else equivalence.p_value,
        "detectable_effect": detectable,
        "achieved_power": None,
        "seeds_for_power": None,
    }
    if effect is not None and sd:
        d = effect / (candidate.sd_factor * sd)
        if len(samples) != 2:
            result["achieved_power"] = power_contrast(d, n, FAMILY_ALPHA / m, coefficients)
            return result
        result["achieved_power"] = POWER(d, n, FAMILY_ALPHA / m)
        if not isinstance(seeds_cap, Open):
            plan = SEEDS(d, m, TARGET_POWER, seeds_cap)
            result["seeds_for_power"] = {
                "n": plan.n,
                "power": plan.power,
                "cap_binds": plan.cap_binds,
            }
    return result


def direction(difference: float) -> str:
    return "positive" if difference > 0 else "negative" if difference < 0 else "zero"


def compare_family(
    candidates: Sequence[Candidate],
    rules: QuestionRules,
    pilot_sds: Mapping[str, float | None],
    seeds_cap: int | Open,
    blocked: Sequence[str] = (),
) -> dict:
    """The family of a question: its comparisons with Holm's corrections and verdicts, none
    while a reason of `blocked` stands (a stage of the section that lacks a declared seed or holds
    an undeclared one, `text8_sections.Section.blocked`). ValueError for a comparison of the rules
    that the question does not compute."""
    by_name = {candidate.name: candidate for candidate in candidates}
    if len(by_name) != len(candidates):
        raise ValueError("two candidate comparisons share a name")
    provisional = isinstance(rules.comparisons, Open)
    names = list(by_name) if provisional else list(rules.comparisons)
    unknown = [name for name in names if name not in by_name]
    if unknown:
        raise ValueError(f"the rules name comparisons this question does not compute: {unknown}")
    m = len(names)
    results = [comparison(by_name[name], m, rules, pilot_sds, seeds_cap) for name in names]
    for key, adjusted_key in (
        ("p_value", "holm_p_value"),
        ("equivalence_p_value", "holm_equivalence_p_value"),
    ):
        corrected = holm([1.0 if r[key] is None else r[key] for r in results]) if results else None
        for index, result in enumerate(results):
            result[adjusted_key] = None if result[key] is None else corrected.adjusted[index]
    open_fields = blocking(rules, blocked)
    for result in results:
        result["primary"] = (
            None
            if isinstance(rules.primary_metric, Open)
            else result["metric"] in rules.primary_metric
        )
        result["no_verdict"] = open_fields + comparison_open(result, rules)
        decided = result["defined"] and not result["no_verdict"]
        result["verdict"] = verdict(rules.verdicts, conditions(result)) if decided else None
    return {
        "m": m,
        "provisional": provisional,
        "comparisons_open": rules.comparisons.item if provisional else None,
        "verdicts_open": rules.verdicts.item if isinstance(rules.verdicts, Open) else None,
        "no_verdict": open_fields,
        "comparisons": results,
    }


def question_open(rules: QuestionRules) -> list[str]:
    """The fields of a question's rules a verdict needs that are open, with their items: its
    comparisons (and so m), its minimum-effect sources and its verdict table."""
    fields = {
        "comparisons": rules.comparisons,
        "minimum effect": rules.minimum_effect,
        "verdicts": rules.verdicts,
    }
    return [f"{name} open (item {value.item})" for name, value in fields.items()
            if isinstance(value, Open)]  # fmt: skip


def blocking(rules: QuestionRules, blocked: Sequence[str]) -> list[str]:
    """Why no comparison of a question has a verdict: its open rules (`question_open`) and the
    reasons of its seeds, `blocked` (`text8_sections.Section.blocked`)."""
    return question_open(rules) + list(blocked)


def comparison_open(result: dict, rules: QuestionRules) -> list[str]:
    """What a comparison's verdict needs that is unknown: its floor, and its minimum effect
    where the floor is known and the question's sources are fixed (a pilot metric without a
    pooled standard deviation)."""
    if result["floor"] is None:
        return ["floor open"]
    if result["minimum_effect"] is None and not isinstance(rules.minimum_effect, Open):
        return [f"minimum effect undefined ({result['minimum_effect_source']})"]
    return []


def conditions(result: dict) -> dict:
    """The quantities the verdict table reads, None where undefined."""
    holm_p, holm_equivalence = result["holm_p_value"], result["holm_equivalence_p_value"]
    difference, effect = result["difference"], result["minimum_effect"]
    return {
        "superiority": None if holm_p is None else holm_p <= FAMILY_ALPHA,
        "direction": None if difference is None else direction(difference),
        "beyond_minimum_effect": None
        if difference is None or effect is None
        else abs(difference) >= effect,
        "equivalence": None if holm_equivalence is None else holm_equivalence <= FAMILY_ALPHA,
    }
