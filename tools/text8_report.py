"""The v1.1 report on text8: C1 to C7 with their secondary families, W2, each family's W3 to W5,
and the descriptive item 25, item 10's sweep and warm-up robustness, each a section with its own
Holm family (method.md section 24.6).

usage: python -m tools.text8_report --pilot PILOT_JSON [--tier full] [--results results/text8/lm]

Reads the records of every stage under <results>/<tier>/ (`records_v11.listed_records`), the
choices of `tune` among them, and the pilot's pooled outputs (`pilot.json`, a `PilotReport`),
and refuses, before writing anything:

- records of one experiment module carrying more than one code fingerprint or data SHA-256, any
  protocol field with two values or any protocol file with two SHA-256 among all the records and
  pilot.json, or a record of other protocol values than the tier's configurations, from which
  every comparison is enumerated, or records made on more than one platform
  (`tools/report_records.check_sources`);
- a `final` record trained with another candidate than the pilot ran on
  (`tools/report_records.check_final_candidates`);
- a pilot.json inside the pilot's sealed working directory (`tools.pilot.check_outside_sealed`):
  the report reads pooled numbers only, never a run of the pilot;
- a rule configuration (`experiments/report_config.py`) of another tier, or one naming a
  comparison the report does not compute.

Writes <results>/<tier>/report/report.json (every statistic), report.md (the tables) and, when `c2`
has records, the C2 figures in report/figures/ (`tools.c2_figure`). Every section lists its diverged
runs and excluded checkpoints. Verdicts come only from the rule configuration's verdict tables, and
only where a question's comparisons, minimum-effect sources and verdict table are fixed, the
not-converged rule is fixed for a section that compares at a mark of `final` (item 18), its stages
have a record of every seed the protocol declares (a seed without one is listed as missing) and
none of a seed it does not declare (such a seed is listed and enters no comparison) and a
comparison's floor and minimum effect are known; otherwise the section prints its statistics with
"no verdict" and the open fields. While a question's comparisons are open its Holm family is
provisional (every comparison it computes). The output is byte-identical for the same records.

After the sections, from the records only (ML Reproducibility Checklist, Pineau et al. 2021): per
family, the hyperparameter search of `tune` (the trial space, every trial's score, the edge-rule
trials and the chosen values; `tuning`), and the runtime and infrastructure of the training runs
(each environment the records name, and the wall-clock time per run of each stage, mean and
total; `runtime`).
"""

import argparse
import hashlib
import math
import sys
from pathlib import Path

from equipoise.experiments.evaluation_config import EVALUATION_TIERS
from equipoise.experiments.protocol_config import TIERS
from equipoise.experiments.protocol_files import Open
from equipoise.experiments.records_pilot import PilotReport
from equipoise.experiments.records_v11 import (
    AblationResult,
    C7Result,
    DivergedRun,
    MarkResult,
    ParameterCheck,
    RobustnessResult,
    SubsetResult,
    TrialResult,
    TuningChoice,
    listed_records,
    read_record,
)
from equipoise.experiments.report_config import QUESTIONS, REPORT_SHA256, REPORT_TIERS
from equipoise.results import write_json
from equipoise.runtime.files import write_atomically
from equipoise.training.convergence import late_change
from tools import c2_figure
from tools.comparisons import compare_family
from tools.flop_sensitivity import sensitivity
from tools.pilot import check_outside_sealed
from tools.report_common import DISPLAY_NAMES, number
from tools.report_records import check_final_candidates, check_sources
from tools.text8_sections import SECTIONS, Inputs

TRAINING_STAGES = ("tune", "final", "warmup-robustness", "c5", "c7", "w5")
EVALUATION_STAGES = ("c2", "c3", "c4", "c6", "t25", "step-sweep")
TITLES = {
    "c1": "C1. Quality at equal training compute",
    "c1_profile": "C1, secondary: the sample-quality profile at matched entropy",
    "c2": "C2. Quality against inference-time compute",
    "c3": "C3. Self-scoring",
    "c4": "C4. Out of distribution",
    "c5": "C5. Unique data: the interaction contrast",
    "c5_prefixes": "C5, secondary: the difference at each prefix",
    "c6": "C6. Cost at inference: the medians",
    "c6_p90": "C6, secondary: the 90th percentiles",
    "c7": "C7. Training stability and sensitivity to the learning rate",
    "w2": "W2. The EBT paper's claims",
    "w3_ebt": "W3. The EBT's inference-time knob",
    "w3_autoregressive": "W3. The autoregressive model's inference-time knob",
    "w4_ebt": "W4. The EBT's own scoring",
    "w4_autoregressive": "W4. The autoregressive model's own scoring",
    "w5_ebt": "W5. The EBT's training-component ablations",
    "w5_autoregressive": "W5. The autoregressive model's training-component ablations",
    "item25": "Item 25. Thinking at small step counts against distance",
    "item10": "Item 10. The secondary step-count sweep",
    "robustness": "The warm-up robustness",
}


def load(tier_results: Path, pilot_path: Path, tier: str) -> Inputs:
    """The records of every stage, the pilot's pooled outputs and the tier's configurations,
    after the checks of the records (`check_sources`)."""
    check_outside_sealed(pilot_path)
    pilot = read_record(pilot_path, PilotReport)
    stages = {
        stage: listed_records(tier_results / stage) if (tier_results / stage).is_dir() else []
        for stage in (*TRAINING_STAGES, *EVALUATION_STAGES)
    }
    protocol, evaluation = TIERS[tier], EVALUATION_TIERS[tier]
    check_sources(
        {
            "text8_lm": [item for s in TRAINING_STAGES for item in stages[s]],
            "text8_eval": [item for s in EVALUATION_STAGES for item in stages[s]],
            "text8_pilot": [(pilot_path, pilot)],
        },
        protocol,
        evaluation,
    )
    check_final_candidates(stages["final"], pilot_path, pilot)
    parameters = read_record(tier_results / "final" / "parameters.json", ParameterCheck)
    return Inputs(stages, pilot, parameters, protocol, evaluation)


CONDITIONAL_NOTE = (
    "a conclusion at a mark reported as not converged is conditional on that non-convergence "
    "(design.md section 4.9, item 32): the conditional column flags it"
)


def convergence(inputs: Inputs, rule) -> dict | None:
    """Per mark of `final` and family, the "not converged" rule on the runs' validation curves
    ending at that mark (`MarkResult.validation_curve`, `training.convergence.late_change`): the
    family's late change is the mean over its seeds, and the family is not converged where it
    exceeds δ (design.md section 4.9, item 18). None while δ and the window are open; a mark and
    family with no curve, or a curve with no point before the window, is undefined (None)."""
    if isinstance(rule, Open):
        return None
    changes: dict = {}
    for record in inputs.of("final", MarkResult):
        try:
            change = late_change(
                [tuple(point) for point in record.validation_curve], rule["window"]
            )
        except ValueError:
            change = None
        changes.setdefault((record.mark, record.family), []).append(change)
    found = {}
    for (mark, family), values in sorted(changes.items()):
        mean = None if None in values else math.fsum(values) / len(values)
        found.setdefault(mark, {})[family] = {
            "seeds": len(values),
            "late_change": mean,
            "not_converged": None if mean is None else mean > rule["delta"],
        }
    return found


def report_open(rules, candidates) -> list[str]:
    """The report-wide rules a section's verdicts need that are open, named as `question_open`
    names a question's: the not-converged rule (item 18), which decides whether a verdict at a
    mark of `final` is conditional. While it is open, a section that compares at a mark of
    `final` has no verdict, as with any other open rule: C5's comparisons at the whole training
    split included, whose runs are `final`'s (`text8_sections.final_mark`; design.md section
    4.9, item 18: "no comparison at a mark of final has a verdict"); C5's prefixes, C7 and W5
    compare other runs, which the rule does not concern."""
    rule = rules.not_converged
    at_marks = any(candidate.mark is not None for candidate in candidates)
    return [f"not converged open (item {rule.item})"] if isinstance(rule, Open) and at_marks else []


def flag_conditional(family: dict, families: tuple, states: dict | None, rule) -> None:
    """Each comparison's "conditional" flag beside its verdict: True where a family it compares
    is not converged at its mark of `final`, False where none is, None with the reason where it
    is not computed. The verdict's words are unchanged."""
    for c in family["comparisons"]:
        if isinstance(rule, Open):
            c["conditional"], c["conditional_note"] = None, f"not computed: item {rule.item} open"
        elif c["mark"] is None:
            c["conditional"], c["conditional_note"] = None, "not a mark of final"
        else:
            at = [
                (states or {}).get(c["mark"], {}).get(f, {}).get("not_converged") for f in families
            ]
            if None in at:
                c["conditional"] = None
                c["conditional_note"] = f"not computed: no curve at mark {c['mark']}"
            else:
                c["conditional"], c["conditional_note"] = any(at), None


def tuning(inputs: Inputs) -> dict:
    """Per family, from the records of `tune`: the trial space (each axis and the values its
    declared trials take), every trial with its values, edge-rule flag and score, the edge-rule
    trials, and the chosen values with the budget (`TuningChoice`; None before the choice)."""
    trials = inputs.of("tune", TrialResult)
    choices = {c.family: c for c in inputs.of("tune", TuningChoice)}
    found = {}
    for family in sorted({t.family for t in trials} | set(choices)):
        own = sorted((t for t in trials if t.family == family), key=lambda t: t.trial)
        axes = list(dict.fromkeys(axis for t in own for axis in t.candidate))
        declared = [t for t in own if not t.edge_rule]
        choice = choices.get(family)
        found[family] = {
            "space": {
                a: sorted({t.candidate[a] for t in declared if a in t.candidate}) for a in axes
            },
            "trials": [
                {
                    "trial": t.trial,
                    **{a: t.candidate.get(a) for a in axes},
                    "edge_rule": t.edge_rule,
                    "score": t.score,
                }
                for t in own
            ],
            "edge_rule_trials": [t.trial for t in own if t.edge_rule],
            "chosen": None if choice is None else {"trial": choice.chosen_trial, **choice.chosen},
            "budget": None
            if choice is None
            else {
                "trials": choice.budget,
                "reserve": choice.reserve,
                "spent": choice.trials_spent,
                "edge_rule_spent": choice.edge_trials_spent,
            },
        }
    return found


RUN_RECORDS = (
    TrialResult,
    MarkResult,
    RobustnessResult,
    SubsetResult,
    C7Result,
    AblationResult,
    DivergedRun,
)
"""The records a training run writes, each with its `runtime`."""
ENVIRONMENT = ("machine", "platform", "device", "python", "torch", "numpy")
"""The fields of a runtime that name its environment: the machine, the OS, the device and the
Python, torch and NumPy versions."""


def machine_flops(inputs: Inputs) -> dict:
    """Per stage with several marks per run (`final`, and `c5` without its copies of `final`)
    and per family: the runs, and the total and mean of their machine FLOPs, a run's being that
    of its last recorded mark, the trunk and all its branches (`machine_flops` of its records;
    design.md section 4.9, item 4: the machine cost reported apart from each mark's FLOPs)."""
    found = {}
    for stage, kind in (("final", MarkResult), ("c5", SubsetResult)):
        runs: dict = {}
        for record in inputs.of(stage, kind):
            if stage == "c5" and record.source.startswith("final/"):
                continue  # a copy of a `final` record, counted there
            key = (record.family, record.seed, getattr(record, "subset_size", None))
            runs[key] = max(runs.get(key, 0), record.machine_flops)
        by_family: dict = {}
        for (family, _, _), total in sorted(runs.items()):
            by_family.setdefault(family, []).append(total)
        found[stage] = {
            family: {"runs": len(totals), "total": sum(totals),
                     "mean_per_run": sum(totals) / len(totals)}
            for family, totals in by_family.items()
        }  # fmt: skip
    return found


def runtime(inputs: Inputs) -> dict:
    """The runtime and infrastructure of the training runs, from their records: every
    environment the records name, with how many records name it, and per stage the wall-clock
    seconds of its runs, mean and total. A run is one seed of a trial of `tune`, or the records
    of one run directory (a seed's marks and divergence) or file of the other stages; C5's
    records of the whole split are `final`'s runs, counted there only."""
    environments: dict = {}
    stages = {}
    for stage in TRAINING_STAGES:
        walls: dict = {}
        for path, record in inputs.stages[stage]:
            if not isinstance(record, RUN_RECORDS):
                continue
            if stage == "c5" and (
                getattr(record, "source", "").startswith("final/")
                or getattr(record, "stage", "c5") == "final"
            ):
                continue  # a copy of a `final` record
            key = tuple(str(record.runtime.get(f)) for f in ENVIRONMENT)
            environments[key] = environments.get(key, 0) + 1
            wall = record.runtime["wall_seconds"]
            if isinstance(record, TrialResult):
                for seed, seconds in zip(record.seeds, wall, strict=True):
                    walls[(path.as_posix(), seed)] = seconds
            else:
                run = path.parent if path.parent.name.startswith("seed") else path
                walls[run.as_posix()] = max(
                    (wall, walls.get(run.as_posix())), key=lambda w: -1 if w is None else w
                )
        known = [w for w in walls.values() if w is not None]
        total = math.fsum(known) if known else None
        stages[stage] = {
            "runs": len(walls),
            "runs_without_wall_time": len(walls) - len(known),
            "mean_seconds": None if not known else total / len(known),
            "total_seconds": total,
        }
    return {
        "environments": [
            {**dict(zip(ENVIRONMENT, key, strict=True)), "records": count}
            for key, count in sorted(environments.items())
        ],
        "stages": stages,
    }


SECTION_FAMILIES = {"w2": ("ebt",), **{f"w{k}_{f}": (f,) for k in (3, 4, 5)
                                       for f in ("ebt", "autoregressive")}}  # fmt: skip
"""The families a section's comparisons involve; both families elsewhere."""


def build(tier_results: Path, pilot_path: Path, tier: str) -> dict:
    """The report of every section."""
    rules = REPORT_TIERS[tier]
    if rules.tier != tier:
        raise ValueError(f"the rule configuration is of the {rules.tier} tier, not {tier}")
    inputs = load(tier_results, pilot_path, tier)
    pilot_sds = {name: value["pooled_sd"] for name, value in inputs.pilot.metrics.items()}
    report = {
        "tier": tier,
        "pilot": {
            "path": pilot_path.as_posix(),
            "sha256": hashlib.sha256(pilot_path.read_bytes()).hexdigest(),
        },
        "rules_sha256": REPORT_SHA256[tier],
        "sections": {},
        "seeds_cap_open": rules.seeds_cap.item if isinstance(rules.seeds_cap, Open) else None,
    }
    states = convergence(inputs, rules.not_converged)
    report["not_converged"] = (
        {"open": rules.not_converged.item} if states is None
        else {"rule": rules.not_converged, "marks": {str(m): v for m, v in states.items()}}
    )  # fmt: skip
    for key in QUESTIONS:
        question = rules.questions[key]
        section = SECTIONS[key](inputs, question)
        blocked = section.blocked() + report_open(rules, section.candidates)
        family = compare_family(section.candidates, question, pilot_sds, rules.seeds_cap, blocked)
        families = SECTION_FAMILIES.get(key, ("ebt", "autoregressive"))
        flag_conditional(family, families, states, rules.not_converged)
        if family["comparisons"]:
            section.notes.append(CONDITIONAL_NOTE)
        entry = {
            "title": TITLES[key],
            "family": family,
            "tables": section.tables,
            "notes": section.notes,
            "counted": section.counted,
            "missing": section.missing,
            "undeclared": section.undeclared,
        }
        if key == "c1":
            entry["sensitivity"] = sensitivity(
                section.candidates, inputs, question, pilot_sds, rules.seeds_cap, blocked
            )
        report["sections"][key] = entry
    report["tuning"] = tuning(inputs)
    report["runtime"] = runtime(inputs)
    report["machine_flops"] = machine_flops(inputs)
    return report


def shown(value) -> str:
    """A table cell: an integer as a count, a float as a metric, None as undefined."""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return number(value, "count")
    if isinstance(value, float) or value is None:
        return number(value, "metric")
    return DISPLAY_NAMES.get(str(value), str(value))


def table(header: list[str], rows: list[list[str]]) -> list[str]:
    return [
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
        *("| " + " | ".join(row) + " |" for row in rows),
    ]


FAMILY_COLUMNS = [
    "comparison",
    "groups",
    "n (excluded)",
    "D",
    "interval",
    "p",
    "Holm p",
    "TOST p",
    "Holm TOST p",
    "minimum effect",
    "detectable d",
    "power",
    "verdict",
    "conditional",
]


def verdict_cell(c: dict) -> str:
    """A comparison's verdict, or why it has none."""
    if not c["defined"]:
        return "undefined"
    if c["no_verdict"]:
        return "no verdict: " + ", ".join(c["no_verdict"])
    return c["verdict"] if c["verdict"] is not None else "no verdict: no row of the table matches"


def family_rows(family: dict) -> list[list[str]]:
    rows = []
    for c in family["comparisons"]:
        counts = c["counts"]
        letters = "abcd"[: len(c["groups"])]
        n = " / ".join(f"{counts[x]} ({counts[f'{x}_excluded']})" for x in letters)
        interval = (
            number(None, "metric")
            if c["interval"] is None
            else f"[{shown(c['interval'][0])}, {shown(c['interval'][1])}]"
        )
        effect = f"{shown(c['minimum_effect'])} ({c['minimum_effect_source']})"
        name = c["name"] + (" (primary)" if c["primary"] else "")
        rows.append(
            [
                name,
                " / ".join(shown(g) for g in c["groups"]),
                n,
                shown(c["difference"]),
                interval,
                shown(c["p_value"]),
                shown(c["holm_p_value"]),
                shown(c["equivalence_p_value"]),
                shown(c["holm_equivalence_p_value"]),
                effect,
                shown(c["detectable_effect"]),
                shown(c["achieved_power"]),
                verdict_cell(c),
                conditional_cell(c),
            ]
        )
    return rows


def conditional_cell(c: dict) -> str:
    """The conditional flag of a comparison, or why it is not computed."""
    if c["conditional"] is None:
        return c["conditional_note"]
    return "yes" if c["conditional"] else "no"


def plain_table(rows: list[dict]) -> list[str]:
    if not rows:
        return ["(none)"]
    header = list(rows[0])
    return table(header, [[shown(row[key]) for key in header] for row in rows])


def markdown(report: dict) -> str:
    lines = [f"# The v1.1 report on text8 ({report['tier']} tier)", ""]
    if report["seeds_cap_open"] is not None:
        lines += [
            f"The machine-time cap is open (item {report['seeds_cap_open']}): the seeds for 80% "
            "power within it are not computed.",
            "",
        ]
    for entry in report["sections"].values():
        family = entry["family"]
        if not family["provisional"] and family["m"] == 0:
            lines += [f"## {entry['title']}", "", "Descriptive: no test.", ""]
        else:
            lines += [f"## {entry['title']}", "", *holm_line(family)]
        lines += [f"- {note}" for note in entry["notes"]]
        if entry["notes"]:
            lines.append("")
        if family["comparisons"]:
            lines += [*table(FAMILY_COLUMNS, family_rows(family)), ""]
        for title, rows in entry["tables"].items():
            lines += [f"### {title}", "", *plain_table(rows), ""]
        lines += [
            "### Diverged runs and excluded checkpoints",
            "",
            *plain_table(entry["counted"]),
            "",
        ]
        if entry["missing"]:
            lines += ["### Missing seeds (no record of any kind)", "",
                      *plain_table(entry["missing"]), ""]  # fmt: skip
        if entry["undeclared"]:
            lines += ["### Seeds the protocol does not declare (in no comparison)", "",
                      *plain_table(entry["undeclared"]), ""]  # fmt: skip
        if "sensitivity" in entry:
            lines += sensitivity_lines(entry["sensitivity"])
    lines += machine_flops_lines(report["machine_flops"])
    lines += tuning_lines(report["tuning"]) + runtime_lines(report["runtime"])
    return "\n".join(lines)


def tuning_lines(found: dict) -> list[str]:
    lines = ["## Hyperparameters: the search of tune", ""]
    if not found:
        return [*lines, "(no record of tune)", ""]
    for family, entry in found.items():
        lines += [f"### {DISPLAY_NAMES.get(family, family)}", ""]
        space = [{"axis": a, "values": ", ".join(shown(v) for v in values)}
                 for a, values in entry["space"].items()]  # fmt: skip
        lines += [*plain_table(space), "", *plain_table(entry["trials"]), ""]
        edge = entry["edge_rule_trials"]
        lines.append("Edge-rule trials: " + (", ".join(str(t) for t in edge) if edge else "none"))
        if entry["chosen"] is None:
            lines.append("Chosen: no choice recorded.")
        else:
            chosen = ", ".join(f"{k} = {shown(v)}" for k, v in entry["chosen"].items())
            budget = entry["budget"]
            lines.append(f"Chosen: {chosen}; {budget['spent']} of {budget['trials']} trials "
                         f"spent, {budget['edge_rule_spent']} of the reserve of "
                         f"{budget['reserve']}.")  # fmt: skip
        lines.append("")
    return lines


def machine_flops_lines(found: dict) -> list[str]:
    rows = [
        {"stage": stage, "family": family, **values}
        for stage, families in found.items()
        for family, values in families.items()
    ]
    return [
        "## Machine FLOPs (trunk and all branches)", "",
        "Each run's trunk and every cool-down branch, apart from the FLOPs of each mark (a mark's "
        "own trunk and branch, as if a standalone run; design.md section 4.9, item 4).", "",
        *plain_table(rows), "",
    ]  # fmt: skip


def runtime_lines(found: dict) -> list[str]:
    stages = [{"stage": stage, **values} for stage, values in found["stages"].items()]
    return [
        "## Runtime and infrastructure", "",
        "### Environments of the training runs' records", "",
        *plain_table(found["environments"]), "",
        "### Wall-clock time per run, by stage (seconds)", "",
        *plain_table(stages), "",
    ]  # fmt: skip


def holm_line(family: dict) -> list[str]:
    """The line of a section's Holm family: its m, whether it is provisional, and why it has no
    verdict."""
    return [
        f"Holm family: m = {family['m']}"
        + (
            f", provisional: the comparisons are open (item {family['comparisons_open']})"
            if family["provisional"]
            else ""
        )
        + ". "
        + (
            "No verdict while " + ", ".join(family["no_verdict"]) + ": statistics only."
            if family["no_verdict"]
            else ""
        ),
        "",
    ]


def change_cell(change: dict | None) -> str:
    """One direction of a tipping point: the multiplier, where the conclusion was measured to,
    or both when an undefined conclusion stopped the bisection."""
    if change is None:
        return number(None, "metric")
    at, measured_to = change["at"], change["measured_to"]
    if at is None:
        return "no change" if measured_to is None else f"measured only up to {shown(measured_to)}"
    if measured_to is None:
        return shown(at)
    return f"between {shown(measured_to)} and {shown(at)} (undefined between)"


def sensitivity_lines(result: dict) -> list[str]:
    lines = ["### Sensitivity to the FLOP rule (method.md section 22.5)", ""]
    rows = []
    for setting, comparisons in result["settings"].items():
        for c in comparisons:
            rows.append(
                [
                    setting,
                    c["name"],
                    f"{c['counts']['a']} ({c['counts']['a_excluded']} not measured)",
                    shown(c["difference"]),
                    shown(c["holm_p_value"]),
                    verdict_cell(c),
                ]
            )
    lines += [*table(["EBT cost", "comparison", "EBT seeds", "D", "Holm p", "verdict"], rows), ""]
    lines += [
        "Every cooled-down endpoint is positioned at its nominal mark; the largest "
        "ln(mark FLOPs / FLOPs reached) of the records is "
        f"{shown(result['largest_log_shortfall'])}.",
        "",
    ]
    if result["warmup_floor_over_ceiling"]:
        families = ", ".join(DISPLAY_NAMES[f] for f in result["warmup_floor_over_ceiling"])
        lines += [
            f"The common W was taken at its floor over its ceiling for {families} "
            "(training/warmup.py): the runs at the smallest mark take few steps, so the "
            "shortfall above need not be small.",
            "",
        ]
    if result["tipping_points"] is None:
        lines += [
            "Tipping points: not computed while " + ", ".join(result["tipping_points_open"]) + ".",
            "",
        ]
    else:
        lines += [
            *table(
                ["comparison", "below 1", "above 1", "note"],
                [
                    [
                        name,
                        change_cell(point["below"]),
                        change_cell(point["above"]),
                        point["undefined"] or "",
                    ]
                    for name, point in result["tipping_points"].items()
                ],
            ),
            "",
        ]
    return lines


def write(
    tier_results: Path, pilot_path: Path, tier: str, directory: Path | None = None
) -> list[Path]:
    """Build and write the report and the C2 figures into `directory` (by default
    <tier_results>/report); their paths."""
    report = build(tier_results, pilot_path, tier)
    directory = tier_results / "report" if directory is None else directory
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "report.json", report)
    text = markdown(report)
    write_atomically(directory / "report.md", lambda file: file.write(text.encode()))
    paths = [directory / "report.json", directory / "report.md"]
    if (tier_results / "c2").is_dir():
        paths += c2_figure.draw(tier_results, tier, directory=directory / "figures")
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tier", default="full", choices=sorted(REPORT_TIERS))
    parser.add_argument("--results", type=Path, default=Path("results/text8/lm"))
    parser.add_argument("--pilot", type=Path, required=True, help="the pilot's pilot.json")
    args = parser.parse_args(argv)
    try:
        for path in write(args.results / args.tier, args.pilot, args.tier):
            print(path)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
