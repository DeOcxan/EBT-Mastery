"""The v1.1 report (tools/text8_report.py, c2_figure.py), its generic parts (comparisons,
verdicts, rule configuration) and the C1 sensitivity, on the records of every fast-tier stage."""

import dataclasses
import json
import math
import shutil
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import matplotlib.axes
import pytest

import test_text8_lm as stages
from equipoise.compute import flops
from equipoise.config import Family, TextTransformerConfig
from equipoise.experiments import protocol_config, report_config, text8_setup
from equipoise.experiments.protocol_config import FAST
from equipoise.experiments.protocol_files import Open, as_data, read_config
from equipoise.experiments.records_evaluation import (
    EvaluationExcluded,
    GenerationPoint,
    StepCountResult,
)
from equipoise.experiments.records_pilot import PilotReport
from equipoise.experiments.records_v11 import (
    AblationResult,
    C7Initial,
    C7Result,
    DivergedRun,
    MarkResult,
    SubsetResult,
    TrialResult,
    TuningChoice,
    read_any,
    read_record,
    write_record,
)
from equipoise.statistics import contrast, holm, power_welch, selection_floor, tost
from equipoise.statistics.floors import BPC_FLOOR
from equipoise.tasks.families import ADAPTERS, evaluated_steps
from equipoise.training.convergence import late_change
from equipoise.training.engine import fresh_share
from equipoise.training.log import RunLog
from tools import c2_figure, flop_sensitivity, text8_report, text8_sections, verdicts
from tools.comparisons import Candidate, compare_family


@pytest.fixture(scope="module")
def recorded(tmp_path_factory) -> Path:
    """Every fast-tier stage run once, in the D-order (the pilot after `tune`, before any stage
    that reads the test split): results/, checkpoints/ and pilot/pilot.json."""
    root = tmp_path_factory.mktemp("report") / "run"
    assert stages.run("tune", root)
    assert stages.run("pilot", root, sealed=root.parent / "sealed",
                      pilot_report=root / "pilot" / "pilot.json")  # fmt: skip
    for stage in ("final", "warmup-robustness", "c5", "c7", "w5"):
        assert stages.run(stage, root), stage
    for stage in ("c2", "c3", "c4", "c6", "t25", "step-sweep"):
        assert stages.run(stage, root), stage
    return root


def copy(recorded: Path, tmp_path: Path) -> Path:
    root = tmp_path / "run"
    shutil.copytree(recorded / "results", root / "results")
    shutil.copytree(recorded / "pilot", root / "pilot")
    return root


def written(root: Path, name: str) -> list[Path]:
    return text8_report.write(root / "results", root / "pilot" / "pilot.json", "fast",
                              root / name)  # fmt: skip


def build(root: Path) -> dict:
    return text8_report.build(root / "results", root / "pilot" / "pilot.json", "fast")


def comparisons(report: dict, section: str) -> dict:
    return {c["name"]: c for c in report["sections"][section]["family"]["comparisons"]}


NOT_CONVERGED = {"delta": 1.0, "window": 0.5}
"""A not-converged rule (item 18) for tests that fix every rule a verdict needs."""


def fix_comparisons(monkeypatch, report: dict, not_converged=NOT_CONVERGED, **changes) -> None:
    """The fast rules with every question's comparisons fixed to those `report` computed, the
    not-converged rule `not_converged` (item 18), and `changes` to every question's rules."""
    rules = report_config.FAST_REPORT
    fixed = {
        name: replace(question, **{"comparisons": tuple(comparisons(report, name)), **changes})
        for name, question in rules.questions.items()
    }
    monkeypatch.setitem(report_config.REPORT_TIERS, "fast",
                        replace(rules, questions=fixed, not_converged=not_converged))  # fmt: skip


def test_the_report_and_its_figures_regenerate_byte_for_byte(recorded, tmp_path):
    root = copy(recorded, tmp_path)
    first, second = written(root, "first"), written(root, "second")
    assert [p.name for p in first] == ["report.json", "report.md", "c2_quality_entropy.png",
                                       "c2_quality_flops.png"]  # fmt: skip
    for a, b in zip(first, second, strict=True):
        assert a.read_bytes() == b.read_bytes(), a.name
    report = build(root)
    assert list(report["sections"]) == list(report_config.QUESTIONS)
    c1 = report["sections"]["c1"]["family"]
    assert {c["metric"] for c in c1["comparisons"]} == {"test_bpc"}  # item 9: test BPC only
    profile = report["sections"]["c1_profile"]["family"]  # C1's secondary family, its own Holm
    assert {c["metric"] for c in profile["comparisons"]} == {"ngram_divergence", "ncd"}
    assert c1["provisional"] and c1["m"] == len(c1["comparisons"])
    settings = report["sections"]["c1"]["sensitivity"]["settings"]
    assert list(settings) == ["x0.5", "x0.75", "x1", "x1.33", "x2", "D.5", "no replay"]
    pilot_sd = read_record(root / "pilot" / "pilot.json", PilotReport).metrics["validation_bpc"]
    for c in c1["comparisons"]:
        if c["metric"] == "test_bpc":  # the floor or 1 × the pilot's pooled SD, the larger
            assert c["minimum_effect"] == max(BPC_FLOOR, pilot_sd["pooled_sd"])
    for png in first[2:]:
        assert b"Software" not in png.read_bytes()  # no software metadata in the figures
    text = (root / "first" / "report.md").read_text()
    assert "| EBT / autoregressive |" in text  # the display names of report_common


def test_a_verdict_needs_the_comparisons_minimum_effects_verdicts_and_floors_fixed(
    recorded, tmp_path, monkeypatch
):
    """With the fast tier's comparisons open no comparison has a verdict and no tipping point is
    computed; with them fixed, every defined comparison with a known floor has one of the table's
    words. Each of the comparisons, the minimum-effect sources and the verdict table open, or a
    floor unknown, gives no verdict and no tipping point, with the open fields named."""
    root = copy(recorded, tmp_path)
    provisional = build(root)
    for key, entry in provisional["sections"].items():
        descriptive = key in ("item25", "item10", "robustness")  # fixed as tables, no test
        at_marks = any(c["mark"] is not None for c in entry["family"]["comparisons"])
        expected = ["comparisons open (item 19)", *["not converged open (item 18)"] * at_marks]
        assert entry["family"]["no_verdict"] == ([] if descriptive else expected)
        assert entry["family"]["m"] > 0 or descriptive
        assert all(c["verdict"] is None for c in entry["family"]["comparisons"])
    sensitivity = provisional["sections"]["c1"]["sensitivity"]
    assert sensitivity["tipping_points"] is None
    assert sensitivity["tipping_points_open"] == [
        "comparisons open (item 19)",
        "not converged open (item 18)",
    ]
    assert "Tipping points: not computed while comparisons open (item 19)" in (
        text8_report.markdown(provisional)
    )
    fix_comparisons(monkeypatch, provisional)
    report = build(root)
    words = {row["verdict"] for row in report_config.FAST_VERDICTS}
    decided = 0
    for entry in report["sections"].values():
        assert not entry["family"]["provisional"]
        for c in entry["family"]["comparisons"]:
            if not c["defined"] or c["floor"] is None:
                assert c["verdict"] is None
                assert c["no_verdict"] == ([] if c["floor"] is not None else ["floor open"])
            else:
                assert c["no_verdict"] == [] and c["verdict"] in words
                decided += 1
    assert decided and report["sections"]["c1"]["sensitivity"]["tipping_points"] is not None
    assert "no verdict: floor open" not in text8_report.markdown(report)  # every floor known
    for field, item, reason in (
        ("comparisons", 19, "comparisons open (item 19)"),
        ("minimum_effect", 1, "minimum effect open (item 1)"),
        ("verdicts", 1, "verdicts open (item 1)"),
    ):
        fix_comparisons(monkeypatch, provisional, **{field: Open(item)})
        report = build(root)
        for entry in report["sections"].values():
            assert reason in entry["family"]["no_verdict"]
            assert all(c["verdict"] is None and reason in c["no_verdict"]
                       for c in entry["family"]["comparisons"])  # fmt: skip
        sensitivity = report["sections"]["c1"]["sensitivity"]
        assert sensitivity["tipping_points"] is None
        assert reason in sensitivity["tipping_points_open"]
        assert f"no verdict: {reason}" in text8_report.markdown(report)
    fix_comparisons(monkeypatch, provisional)
    monkeypatch.setattr(text8_sections, "BPC_FLOOR", None)  # C1's test-BPC floor unknown
    report = build(root)
    for name, c in comparisons(report, "c1").items():
        if c["mark"] is not None:
            assert c["verdict"] is None and c["no_verdict"] == ["floor open"]
            point = report["sections"]["c1"]["sensitivity"]["tipping_points"][name]
            assert point["below"] is None and point["undefined"] == "no verdict: floor open"
    assert "no verdict: floor open" in text8_report.markdown(report)


def test_no_verdict_while_the_not_converged_rule_is_open(recorded, tmp_path, monkeypatch):
    """Item 18 decides whether a verdict at a mark of final is conditional: while its δ and
    window are open, no section that compares there has a verdict and no tipping point is
    computed, as for any other open rule; with them given the verdicts are written."""
    root = copy(recorded, tmp_path)
    provisional = build(root)
    fix_comparisons(monkeypatch, provisional, not_converged=Open(18))
    report = build(root)
    reason = "not converged open (item 18)"
    blocked = set()
    for key, entry in report["sections"].items():
        compared = entry["family"]["comparisons"]
        if any(c["mark"] is not None for c in compared):  # at a mark of final: item 18 decides
            blocked.add(key)
            assert entry["family"]["no_verdict"] == [reason], key
            assert all(c["verdict"] is None and reason in c["no_verdict"] for c in compared)
        else:  # C5's prefixes, C7 and W5 compare other runs, which item 18 does not concern
            assert reason not in entry["family"]["no_verdict"], key
    # C5's whole training split is `final`'s runs at a mark: item 18 covers it (design.md
    # section 4.9, item 18: "no comparison at a mark of final has a verdict").
    assert {"c1", "c2", "c3", "c4", "c6", "w2", "c5", "c5_prefixes"} <= blocked
    interaction = comparisons(report, "c5")["interaction"]
    assert interaction["mark"] is not None and interaction["verdict"] is None
    assert not blocked & {"c7", "w5_ebt", "w5_autoregressive"}
    assert report["sections"]["c1"]["sensitivity"]["tipping_points_open"] == [reason]
    assert f"no verdict: {reason}" in text8_report.markdown(report)
    fix_comparisons(monkeypatch, provisional)
    report = build(root)
    assert any(c["verdict"] is not None for c in comparisons(report, "c1").values())


def test_records_of_two_codes_data_files_or_protocol_values_are_refused_naming_the_files(
    recorded, tmp_path, monkeypatch
):
    root = copy(recorded, tmp_path)
    path = root / "results" / "final" / "ebt" / "seed0" / "mark-0.json"
    record = read_record(path, MarkResult)
    for changed, message in (
        ({"code_fingerprint": "other code"}, "text8_lm records carry more than one code"),
        ({"data_sha256": "synthetic"}, "the records carry more than one data SHA-256"),
        ({"protocol_sha256": {"training": "other"}},
         "more than one SHA-256 of the training protocol file"),
    ):  # fmt: skip
        write_record(path, replace(record, **changed))
        with pytest.raises(ValueError, match=message) as error:
            build(root)
        assert str(path) in str(error.value)
    write_record(path, record)
    # One data SHA-256 across every experiment: a pilot.json of other data is refused.
    pilot_path = root / "pilot" / "pilot.json"
    pilot = read_record(pilot_path, PilotReport)
    write_record(pilot_path, replace(pilot, data_sha256="other data"))
    with pytest.raises(ValueError, match="more than one data SHA-256") as error:
        build(root)
    assert str(pilot_path) in str(error.value) and str(path) in str(error.value)
    write_record(pilot_path, pilot)
    point = sorted((root / "results" / "c2").rglob("knob-*.json"))[0]
    other = read_record(point, GenerationPoint)
    write_record(point, replace(other, protocol={**other.protocol, "sample_count": 99}))
    with pytest.raises(ValueError, match="more than one value of a protocol field: sample_count"):
        build(root)
    write_record(point, other)
    # Every record of other values than the tier's: the comparisons are enumerated from it.
    tier = replace(FAST, weight_decay=0.02)
    monkeypatch.setitem(protocol_config.TIERS, "fast", tier)
    with pytest.raises(ValueError, match="other protocol values than the fast tier's: weight_dec"):
        build(root)
    assert not (root / "results" / "report").exists()


def test_the_report_refuses_a_pilot_json_inside_the_sealed_directory(recorded, tmp_path):
    root = copy(recorded, tmp_path)
    sealed = recorded.parent / "sealed"
    inside = sealed / "copy" / "pilot.json"
    inside.parent.mkdir(exist_ok=True)
    shutil.copy(root / "pilot" / "pilot.json", inside)
    with pytest.raises(ValueError, match="inside the pilot's sealed working directory"):
        text8_report.build(root / "results", inside, "fast")


def diverge(root: Path, family: str, seed: int, before: int = 1) -> None:
    """The `final` run of `family` and `seed` diverged before mark `before`."""
    run = root / "results" / "final" / family / f"seed{seed}"
    mark = read_record(run / "mark-1.json", MarkResult)
    for index in range(before, len(FAST.marks)):
        (run / f"mark-{index}.json").unlink()
    reached = [f"final/{family}/seed{seed}/mark-{index}.json" for index in range(before)]
    write_record(run / "diverged.json", DivergedRun(
        "final", family, seed, mark.candidate, 20, 10**6, "non-finite gradient norm nan",
        reached, mark.candidate, mark.runtime, mark.code_fingerprint, mark.data_sha256,
        mark.protocol, mark.protocol_sha256,
    ))  # fmt: skip


def test_a_diverged_run_is_counted_and_shown_and_stays_in_m(recorded, tmp_path):
    """The EBT's seed 1 diverged before mark 1: its test BPC there is excluded, the comparison
    is undefined with its counts, m is unchanged, and the run is listed."""
    root = copy(recorded, tmp_path)
    before = build(root)["sections"]["c1"]["family"]
    diverge(root, "ebt", 1)
    report = build(root)
    c1 = report["sections"]["c1"]
    assert c1["family"]["m"] == before["m"]
    at_one = comparisons(report, "c1")["test_bpc mark 1"]
    assert at_one["counts"] == {"a": 1, "b": 2, "a_excluded": 1, "b_excluded": 0}
    assert not at_one["defined"] and at_one["verdict"] is None
    (counted,) = c1["counted"]
    assert (counted["kind"], counted["family"], counted["seed"]) == ("diverged run", "ebt", 1)
    assert "non-finite gradient norm" in text8_report.markdown(report)


def test_a_mark_before_which_every_run_diverged_is_still_compared_and_counted_in_m(
    recorded, tmp_path, monkeypatch
):
    """Every run of both families diverged before mark 1, the EBT's seed 1 before mark 0: no
    record of `final` is at mark 1, yet its comparison is enumerated from the protocol's marks,
    undefined with every seed excluded, and counted in m, in the provisional family and with the
    comparisons fixed; a seed with no record but its diverged run is excluded at mark 0 too."""
    root = copy(recorded, tmp_path)
    before = build(root)
    for family in ("ebt", "autoregressive"):
        for seed in (0, 1):
            diverge(root, family, seed, before=0 if (family, seed) == ("ebt", 1) else 1)
    for fixed in (False, True):
        if fixed:
            fix_comparisons(monkeypatch, before)
        report = build(root)
        family = report["sections"]["c1"]["family"]
        assert family["provisional"] is not fixed
        assert family["m"] == before["sections"]["c1"]["family"]["m"]
        at_one = comparisons(report, "c1")["test_bpc mark 1"]
        assert at_one["counts"] == {"a": 0, "b": 0, "a_excluded": 2, "b_excluded": 2}
        assert not at_one["defined"] and at_one["holm_p_value"] is None
        at_zero = comparisons(report, "c1")["test_bpc mark 0"]
        assert at_zero["counts"] == {"a": 1, "b": 2, "a_excluded": 1, "b_excluded": 0}


def test_a_value_of_the_protocol_without_any_record_keeps_its_comparisons_in_m(
    recorded, tmp_path, monkeypatch
):
    """Every record of one value per section removed: a W5 component, a C2 knob, a robustness
    factor, a C5 size, C6's batch and a C7 multiplier. Each comparison is enumerated from the
    protocol, so every one stays, those of the removed values undefined (C2's areas and W3's
    differences need knob 2, C5's contrast its first size, C7's sensitivity every multiplier),
    and every m is unchanged, in the provisional families and with the comparisons fixed."""
    root = copy(recorded, tmp_path)
    before = build(root)
    results = root / "results"
    for directory in ("w5/no_langevin", "warmup-robustness/warmup-8", "c5/size-20000",
                      "c7/lr-x0.25"):  # fmt: skip
        shutil.rmtree(results / directory)
    for pattern in ("knob-2.*", "point-*-batch-1.json"):
        for path in sorted(results.rglob(pattern)):
            path.unlink()
    undefined = {
        "w5_ebt": ["no_langevin minus identity"],
        "c2": ["ngram_divergence area", "ncd area"],
        **{f"w3_{f}": ["ngram_divergence largest knob minus knob 1"]
           for f in ("autoregressive", "ebt")},
        "c5": ["interaction"],
        "c5_prefixes": ["test_bpc size 20000 mark 0"],
        "c6": list(comparisons(before, "c6")),
        "c6_p90": list(comparisons(before, "c6_p90")),
        "c7": ["lr_sensitivity test_bpc"],
    }  # fmt: skip
    for fixed in (False, True):
        if fixed:
            fix_comparisons(monkeypatch, before)
        report = build(root)
        for section, entry in report["sections"].items():
            family, old = entry["family"], before["sections"][section]["family"]
            assert family["m"] == old["m"] and list(comparisons(report, section)) == list(
                comparisons(before, section)
            ), section
            for name in undefined.get(section, []):
                assert not comparisons(report, section)[name]["defined"], (section, name)
        assert {r["lr_multiplier"]: r["runs"] for r in
                report["sections"]["c7"]["tables"]["diverged fraction"]}[0.25] == 0  # fmt: skip


def test_a_stage_with_a_declared_seed_unrecorded_gives_no_verdict(recorded, tmp_path, monkeypatch):
    """`final` stopped with the EBT's seed 1 unrecorded (no result, diverged run or excluded
    checkpoint): the seed is shown as missing, C1 says that the stage is incomplete, and with
    every rule fixed none of its comparisons has a verdict nor a tipping point; a section of a
    complete stage keeps its verdicts."""
    root = copy(recorded, tmp_path)
    fix_comparisons(monkeypatch, build(root))
    shutil.rmtree(root / "results" / "final" / "ebt" / "seed1")
    report = build(root)
    c1 = report["sections"]["c1"]
    assert c1["missing"] == [
        {"stage": "final", "family": "ebt", "seed": 1, "mark": None, "run": None}
    ]
    assert any("the stage final is incomplete" in note for note in c1["notes"])
    assert c1["family"]["no_verdict"] == ["stage final incomplete"]
    for c in c1["family"]["comparisons"]:
        assert c["verdict"] is None and "stage final incomplete" in c["no_verdict"]
    sensitivity = c1["sensitivity"]
    assert sensitivity["tipping_points"] is None
    assert sensitivity["tipping_points_open"] == ["stage final incomplete"]
    assert report["sections"]["c4"]["missing"] == []
    assert any(c["verdict"] is not None for c in report["sections"]["c4"]["family"]["comparisons"])
    assert "### Missing seeds (no record of any kind)" in text8_report.markdown(report)


def test_a_recorded_seed_the_protocol_does_not_declare_is_listed_and_gives_no_verdict(
    recorded, tmp_path, monkeypatch
):
    """`final` holds records of the EBT's seed 7, which the protocol does not declare: the seed is
    listed, C1 says so, and with every rule fixed none of its comparisons has a verdict, since n
    of Welch, TOST and Holm would rest on other seeds than declared; it is not compared."""
    root = copy(recorded, tmp_path)
    report = build(root)
    fix_comparisons(monkeypatch, report)
    counts = comparisons(report, "c1")["test_bpc mark 1"]["counts"]
    source, target = (root / "results" / "final" / "ebt" / name for name in ("seed1", "seed7"))
    target.mkdir()
    for path in sorted(source.glob("*.json")):
        write_record(target / path.name, replace(read_any(path), seed=7))
    report = build(root)
    c1 = report["sections"]["c1"]
    assert c1["undeclared"] == [{"stage": "final", "family": "ebt", "seed": 7}]
    assert any("the stage final has a seed the protocol does not declare" in note
               for note in c1["notes"])  # fmt: skip
    blocked = "stage final has undeclared seeds"
    assert c1["family"]["no_verdict"] == [blocked]
    for c in c1["family"]["comparisons"]:
        assert c["verdict"] is None and blocked in c["no_verdict"]
    assert comparisons(report, "c1")["test_bpc mark 1"]["counts"] == counts  # seed 7 not in n
    assert c1["sensitivity"]["tipping_points_open"] == [blocked]
    assert "### Seeds the protocol does not declare" in text8_report.markdown(report)


def test_w2_w3_w4_count_an_excluded_checkpoint_and_item25_and_item10_list_it(recorded, tmp_path):
    """The EBT's seed 1 excluded at mark 1 in c2, c3, t25 and step-sweep: each one-sample
    comparison of the EBT there counts it as excluded, and the descriptive item 25 and item 10
    list it and table one seed."""
    root = copy(recorded, tmp_path)
    results = root / "results"
    for stage in ("c2", "c3", "t25", "step-sweep"):
        directory = results / stage / "ebt" / "seed1"
        found = sorted(directory.rglob("*.json"))
        stamp = read_any(found[0])
        for path in found:
            path.unlink()
        write_record(directory / "mark-1.excluded.json", EvaluationExcluded(
            stage, "ebt", 1, 1, "non-finite loss", "final/ebt/seed1/diverged.json",
            stamp.training_fingerprint, stamp.candidate, stamp.runtime, stamp.code_fingerprint,
            stamp.data_sha256, stamp.protocol, stamp.protocol_sha256,
        ))  # fmt: skip
    report = build(root)
    for section, name in (
        ("w3_ebt", "ngram_divergence largest knob minus knob 1"),
        ("w4_ebt", "fraction against 0"),
        ("w2", "perplexity_improvement ood"),
        ("w2", "distance_gain ood"),
    ):
        counts = comparisons(report, section)[name]["counts"]
        assert counts == {"a": 1, "a_excluded": 1}, (section, name)
    assert comparisons(report, "w4_autoregressive")["fraction against 0"]["counts"]["a"] == 2
    for section in ("w2", "w3_ebt", "w4_ebt", "item25", "item10"):
        assert any(row["kind"] == "excluded" for row in report["sections"][section]["counted"])
    item25 = report["sections"]["item25"]
    assert {row["seeds"] for row in item25["tables"]["mean BPC by step count"]} == {1}
    assert item25["family"]["m"] == 0
    sweep = report["sections"]["item10"]["tables"][
        "mean test BPC and evaluation FLOPs by step count"
    ]
    assert [row["seeds"] for row in sweep if row["steps"] != 4] == [1, 1]


def test_w5_compares_each_component_with_the_unablated_reference_by_seed(recorded, tmp_path):
    """Per family, its own Holm family: each declared component of the protocol minus W5's
    reference, seed by seed, tested against 0, with the BPC floor."""
    root = copy(recorded, tmp_path)
    inputs = text8_report.load(root / "results", root / "pilot" / "pilot.json", "fast")
    report = build(root)
    for family in ("autoregressive", "ebt"):
        key = f"w5_{family}"
        section = text8_sections.SECTIONS[key](inputs, report_config.FAST_REPORT.questions[key])
        declared = FAST.w5_components[Family(family)]
        assert [c.name for c in section.candidates] == [f"{c} minus identity" for c in declared]
        for component, found in zip(declared, section.candidates, strict=True):
            ablated, reference = (
                read_record(root / "results" / "w5" / name / family / "seed0.json", AblationResult)
                for name in (component, "identity")
            )
            assert list(found.a) == [ablated.test_bpc - reference.test_bpc] and found.b is None
            assert found.groups == (f"{component} − identity",) and found.floor == BPC_FLOOR
        family_report = report["sections"][key]["family"]
        assert family_report["m"] == len(declared)
        assert all(c["no_verdict"] == ["comparisons open (item 19)"]
                   for c in family_report["comparisons"])  # fmt: skip


def test_the_final_records_count_the_flops_without_replay_and_the_replayed_characters(recorded):
    """Recomputed from each run's log: per step, the step's cost on its rows (replayed ones
    included) and on its fresh rows only, summed over the trunk steps before a mark's branch
    (the trunk up to its trunk point) and the branch's own steps."""
    for family in Family:
        for seed in (0, 1):
            log = RunLog(recorded / "checkpoints" / "final" / str(family) / f"seed{seed}"
                         / "log.jsonl")  # fmt: skip
            config = text8_setup.family_config(FAST, family, log.first().config["candidate"])
            cost = ADAPTERS[family].step_counter(config, FAST.context_length)
            for index in range(len(FAST.marks)):
                record = read_record(recorded / "results" / "final" / str(family) / f"seed{seed}"
                                     / f"mark-{index}.json", MarkResult)  # fmt: skip
                own = own_steps(log, index)
                fresh = FAST.effective_batch
                assert record.flops_reached == sum(cost(r.rows, r.thinking_steps) for r in own)
                assert record.flops_without_replay == sum(cost(fresh, r.thinking_steps)
                                                          for r in own)  # fmt: skip
                assert record.replayed_characters == sum(
                    (r.rows - fresh) * FAST.context_length for r in own
                )
                if family is Family.EBT:
                    assert record.flops_without_replay < record.flops_reached
                else:
                    assert record.flops_without_replay == record.flops_reached


def own_steps(log: RunLog, index: int) -> list:
    """The steps counted up to mark `index`: the trunk before its branch, and the branch."""
    steps = [r for r in log.records() if r.kind == "step"]
    branch = [r for r in steps if r.phase == "branch" and r.mark == index]
    start = steps.index(branch[0])
    return [r for r in steps[:start] if r.phase == "trunk"] + branch


def test_the_sensitivity_positions_each_endpoint_at_its_mark_and_recounts_d5_by_k(
    recorded, tmp_path
):
    """Each convention positioned at the nominal mark: c · mark_flops for a multiplier; for D.5,
    20N × k per observed token per call, the thinking tokens summed from the run's log (replayed
    rows included), and for no replay `flops_without_replay`, each times mark / reached. The ×1
    row is C1 exactly, and the report prints the largest shortfall and the warm-up note."""
    n = 100
    log = RunLog(recorded / "checkpoints" / "final" / "ebt" / "seed0" / "log.jsonl")
    mark = read_record(recorded / "results" / "final" / "ebt" / "seed0" / "mark-1.json",
                       MarkResult)  # fmt: skip
    scale = mark.mark_flops / mark.flops_reached
    assert scale > 1  # a run reaches its mark from below
    assert flop_sensitivity.recounted(mark, 1.33, n, FAST) == 1.33 * mark.mark_flops
    assert flop_sensitivity.recounted(mark, "no replay", n, FAST) == (
        mark.flops_without_replay * scale
    )
    thinking = sum(r.rows * r.thinking_steps for r in own_steps(log, 1))
    assert flop_sensitivity.thinking_rows(mark, FAST) == thinking
    assert flop_sensitivity.recounted(mark, "D.5", n, FAST) == (
        flops.paper_convention(n, thinking * FAST.context_length) * scale
    )
    root = copy(recorded, tmp_path)
    report = build(root)
    sensitivity = report["sections"]["c1"]["sensitivity"]
    c1 = [c for c in report["sections"]["c1"]["family"]["comparisons"] if c["mark"] is not None]
    flags = ("conditional", "conditional_note")  # set beside C1's verdicts only, not recounted
    assert sensitivity["settings"]["x1"] == [
        {k: v for k, v in c.items() if k not in flags} for c in c1
    ]
    marks = [read_record(p, MarkResult) for p in sorted(
        (root / "results" / "final").rglob("mark-*.json"))]  # fmt: skip
    assert sensitivity["largest_log_shortfall"] == max(
        math.log(r.mark_flops / r.flops_reached) for r in marks
    )
    choices = [read_record(p, TuningChoice) for p in sorted(
        (root / "results" / "tune").rglob("choice.json"))]  # fmt: skip
    assert all(c.warmup["floor_over_ceiling"] for c in choices)  # the fast tier's path
    assert sensitivity["warmup_floor_over_ceiling"] == ["autoregressive", "ebt"]
    text = text8_report.markdown(report)
    assert "The common W was taken at its floor over its ceiling for autoregressive, EBT" in text


D5_OVER_RULE = {
    (128, 4): (1.379, 1.642, 1.816),
    (256, 6): (1.514, 1.808, 2.003),
    (384, 6): (1.572, 1.878, 2.080),
    (512, 8): (1.594, 1.906, 2.113),
}
"""method.md section 22.4's table: D.5 over this project's count in absolute FLOPs."""


def test_method_22_4_states_d5_over_the_rule_in_absolute_flops_at_the_m1_sizes():
    """20 N k S per row over the EBT's executed count per row, with the adapters (split layout,
    S2 with the energy-scaled step, S = 256, V = 27), at k = 2, 3 and 4; the table of method.md
    22.4 holds these values."""
    table = (stages.ROOT / "docs" / "method.md").read_text()
    for (dim, depth), expected in D5_OVER_RULE.items():
        protocol = replace(FAST, model=TextTransformerConfig(27, dim, depth), context_length=256)
        n = text8_setup.check_parameters(protocol, stages.STAMP).ebt_non_embedding_parameters
        config = text8_setup.family_config(protocol, Family.EBT, {"learning_rate": 1e-3,
                                                                  "step_size": 0.5})  # fmt: skip
        cost = ADAPTERS[Family.EBT].step_counter(config, 256)
        found = tuple(round(flops.paper_convention(n, k * 256) / cost(1, k), 3) for k in (2, 3, 4))
        assert found == expected
        row = f"| {dim} × {depth} | {n:,} | ".replace(",", " ") + " | ".join(
            f"{v:.3f}" for v in expected
        )
        assert row in table


def test_the_d5_convention_costs_the_ebt_more_and_no_replay_less_than_the_rule():
    """At the size 128 × 4 and context 256, one training call of k steps on 4 fresh and 2
    replayed rows: D.5 charges 20N × k per observed token, above this project's count, and the
    count without the replayed rows lies below it, at every k."""
    protocol = replace(FAST, model=TextTransformerConfig(27, 128, 4), context_length=256)
    check = text8_setup.check_parameters(protocol, stages.STAMP)
    candidate = {"learning_rate": 3e-3, "step_size": 0.5}
    config = text8_setup.family_config(protocol, Family.EBT, candidate)
    cost = ADAPTERS[Family.EBT].step_counter(config, 256)
    for k in (2, 3, 4):
        record = MarkResult(
            "ebt", 0, candidate, 0, cost(6, k), cost(6, k), cost(6, k), 1, 4 * 256, cost(4, k),
            2 * 256,
            3.0, 3.0, "bpc", [], {}, *stages.STAMP.fields(),
        )  # fmt: skip
        n = check.ebt_non_embedding_parameters
        assert flop_sensitivity.thinking_rows(record, protocol) == 6 * k
        d5 = flop_sensitivity.recounted(record, "D.5", n, protocol)
        assert d5 == 20 * n * k * 6 * 256
        assert d5 / record.flops_reached > 1
        assert flop_sensitivity.recounted(record, "no replay", n, protocol) < record.flops_reached


def test_the_thinking_tokens_need_a_step_cost_per_row_and_affine_in_k():
    assert flop_sensitivity.affine_cost(lambda rows, k: rows * (7 + 3 * k), range(2, 5)) == (7, 3)
    with pytest.raises(ValueError, match="not per row and affine in k at k = 3"):
        flop_sensitivity.affine_cost(lambda rows, k: rows * k * k, range(2, 5))
    with pytest.raises(ValueError, match="not per row and affine in k"):
        flop_sensitivity.affine_cost(lambda rows, k: rows * k + 1, range(2, 5))


def test_the_tipping_point_stops_where_the_ebt_is_not_measured(recorded, tmp_path, monkeypatch):
    """With C1's verdicts given: the EBT's endpoints span its two marks, so at 1.33 times the
    smallest mark lies below every recounted endpoint and at 0.75 times the largest above
    them, and the comparison there is undefined. An undefined conclusion is no change: the walk
    stops before it, and the report says the conclusion is measured only up to 1."""
    root = copy(recorded, tmp_path)
    fix_comparisons(monkeypatch, build(root))
    report = build(root)
    sensitivity = report["sections"]["c1"]["sensitivity"]
    defined = {name: {c["name"]: c["defined"] for c in row}
               for name, row in sensitivity["settings"].items()}  # fmt: skip
    assert defined["x1"] == {"test_bpc mark 0": True, "test_bpc mark 1": True}
    assert not defined["x0.75"]["test_bpc mark 1"] and not defined["x1.33"]["test_bpc mark 0"]
    tipping = sensitivity["tipping_points"]
    assert tipping["test_bpc mark 1"]["undefined"] is None
    assert tipping["test_bpc mark 1"]["below"] == {"at": None, "measured_to": 1.0}
    assert tipping["test_bpc mark 0"]["above"] == {"at": None, "measured_to": 1.0}
    assert "measured only up to 1.0000" in text8_report.markdown(report)


def test_the_sensitivity_takes_the_mark_from_the_candidates_field(recorded, tmp_path):
    """The candidates renamed: the recount is the same, from each candidate's own mark."""
    root = copy(recorded, tmp_path)
    inputs = text8_report.load(root / "results", root / "pilot" / "pilot.json", "fast")
    rules = report_config.FAST_REPORT.questions["c1"]
    candidates = text8_sections.c1(inputs, rules).candidates
    renamed = [replace(c, name=f"comparison {chr(97 + i)}") for i, c in enumerate(candidates)]
    pilot_sds = {name: value["pooled_sd"] for name, value in inputs.pilot.metrics.items()}
    for convention in ("D.5", 1.33):
        first, second = (
            flop_sensitivity.recomputed(given, inputs, convention, rules, pilot_sds, 10)
            for given in (candidates, renamed)
        )
        assert [c["counts"] for c in first["comparisons"]] == [
            c["counts"] for c in second["comparisons"]
        ]
        assert [c["difference"] for c in first["comparisons"]] == [
            c["difference"] for c in second["comparisons"]
        ]


def test_the_c2_figures_average_over_the_seeds_of_one_mark_never_across_marks(
    tmp_path, monkeypatch
):
    """Two marks with the metric 1 and 3 (mark 0) and 5 and 7 (mark 1) over two seeds: every
    thick line is the mean of one mark, 2 or 6, never 4."""
    points = [
        SimpleNamespace(
            family=family,
            seed=seed,
            mark=mark,
            knob=knob,
            ngram_divergence=value,
            generation_flops_per_character=10.0 * knob,
            uncached_flops_per_character=20.0 * knob,
            curve=[{"temperature": t, "entropy": t, "ngram_divergence": value} for t in (1, 2)],
        )
        for family in ("autoregressive", "ebt")
        for mark, values in ((0, (1.0, 3.0)), (1, (5.0, 7.0)))
        for seed, value in enumerate(values)
        for knob in (1, 2)
    ]
    target = SimpleNamespace(mean=1.5, lower_quartile=1.0, upper_quartile=2.0)
    thick = []
    original = matplotlib.axes.Axes.plot

    def plot(axis, *args, **kwargs):
        if kwargs.get("linewidth") in (1.2, 2.2):
            thick.append(set(args[1]))
        return original(axis, *args, **kwargs)

    monkeypatch.setattr(matplotlib.axes.Axes, "plot", plot)
    for draw in (
        lambda: c2_figure.quality_flops(points, "ngram_divergence", tmp_path / "flops.png"),
        lambda: c2_figure.quality_entropy(
            points, target, "ngram_divergence", tmp_path / "entropy.png"
        ),
    ):
        thick.clear()
        draw()
        # Per family a mean line (and in the FLOPs figure an uncached one) at each mark.
        assert sorted(thick, key=min) == sorted([{2.0}, {6.0}] * (len(thick) // 2), key=min)
        assert {2.0} in thick and {6.0} in thick


# The generic parts


def candidate(name, a, b, floor=0.01):
    return Candidate(name, "test_bpc", a, b, floor)


RULES = replace(
    report_config.FAST_REPORT.questions["c1"], minimum_effect={"test_bpc": "floor only"}
)


def test_a_comparison_with_too_few_seeds_is_undefined_and_counted_in_m():
    family = compare_family(
        [candidate("x", [1.0, 1.1, 1.2], [1.5, 1.6, 1.4]), candidate("y", [1.0], [2.0, 2.1])],
        RULES, {}, 10,
    )  # fmt: skip
    x, y = family["comparisons"]
    assert family["m"] == 2 and not y["defined"] and y["holm_p_value"] is None
    assert y["difference"] is None and y["interval"] is None  # every quantity, undefined
    assert x["holm_p_value"] == holm([x["p_value"], 1.0]).adjusted[0]
    assert x["interval_level"] == 1 - 0.05 / 2


def test_the_equivalence_tests_are_holm_corrected_and_use_the_floor_as_their_bound():
    """Holm over the m TOST p-values (an undefined one as 1), and the TOST bound is ± the floor,
    not the minimum effect, which the pilot's large standard deviation makes 0.5 here."""
    a, b = [1.0, 1.02, 0.99, 1.01], [1.0, 1.01, 1.03, 0.98]
    shifted = [x + 0.02 for x in b]
    candidates = [Candidate("x", "test_bpc", a, b, 0.05),
                  Candidate("y", "test_bpc", a, shifted, 0.05),
                  Candidate("z", "test_bpc", [1.0], b, 0.05)]  # fmt: skip
    rules = replace(RULES, minimum_effect={"test_bpc": "validation_bpc"})
    family = compare_family(candidates, rules, {"validation_bpc": 0.5}, 10)
    x, y, z = family["comparisons"]
    assert x["minimum_effect"] == 0.5
    assert x["equivalence_p_value"] == tost(a, b, 0.05).p_value
    assert x["equivalence_p_value"] != tost(a, b, 0.5).p_value
    p = [x["equivalence_p_value"], y["equivalence_p_value"], 1.0]
    assert [x["holm_equivalence_p_value"], y["holm_equivalence_p_value"]] == list(
        holm(p).adjusted[:2]
    )
    assert z["holm_equivalence_p_value"] is None


def test_no_verdict_without_a_minimum_effect_and_with_one_the_tables_word():
    """Every rule fixed and the floor known: a pilot metric without a pooled standard deviation
    leaves the minimum effect undefined, so no verdict, with why; with it, the table's word."""
    a, b = [1.0, 1.1, 1.2], [1.5, 1.6, 1.4]
    rules = replace(RULES, comparisons=("x",), minimum_effect={"test_bpc": "validation_bpc"})
    (x,) = compare_family([candidate("x", a, b)], rules, {"validation_bpc": None}, 10)[
        "comparisons"
    ]
    assert x["verdict"] is None and x["no_verdict"] == [
        "minimum effect undefined (pilot validation_bpc: no pooled standard deviation)"
    ]
    (x,) = compare_family([candidate("x", a, b)], rules, {"validation_bpc": 0.02}, 10)[
        "comparisons"
    ]
    assert x["no_verdict"] == [] and x["verdict"] == "EBT lower"


def test_the_family_is_the_rules_comparisons_when_they_are_fixed():
    candidates = [candidate("x", [1.0, 1.1], [1.5, 1.6]), candidate("y", [1.0, 1.2], [2.0, 2.1])]
    fixed = replace(RULES, comparisons=("y",))
    family = compare_family(candidates, fixed, {}, 10)
    assert family["m"] == 1 and [c["name"] for c in family["comparisons"]] == ["y"]
    assert not family["provisional"]
    with pytest.raises(ValueError, match="does not compute"):
        compare_family(candidates, replace(RULES, comparisons=("z",)), {}, 10)


def test_the_verdict_table_is_read_first_to_last_on_defined_quantities():
    table = [{"when": {"superiority": True, "direction": "negative"}, "verdict": "first"},
             {"when": {"equivalence": True}, "verdict": "second"},
             {"when": {}, "verdict": "last"}]  # fmt: skip
    quantities = {"superiority": True, "direction": "negative", "equivalence": True,
                  "beyond_minimum_effect": None}  # fmt: skip
    undefined = dict.fromkeys(quantities)
    assert verdicts.verdict(table, quantities) == "first"
    assert verdicts.verdict(table, {**quantities, "direction": "positive"}) == "second"
    assert verdicts.verdict(table, undefined) == "last"
    assert verdicts.verdict(table[:2], undefined) is None
    with pytest.raises(ValueError, match="the quantities are"):
        verdicts.verdict(table, {"superiority": True})
    for row, message in (
        ({"when": {"bigger": True}, "verdict": "x"}, "no condition 'bigger'"),
        ({"when": {"superiority": "yes"}, "verdict": "x"}, "superiority takes a bool"),
        ({"when": {"direction": "up"}, "verdict": "x"}, "direction is one of"),
        ({"when": {}}, "has the keys"),
    ):
        with pytest.raises(ValueError, match=message):
            verdicts.verdict([row], quantities)


def test_the_full_tier_holds_the_rules_of_2026_11_29_and_the_file_reads_back(tmp_path):
    """design.md section 4.9, items 1, 8, 9, 17, 19, 25 and 29 to 31: every tested section has
    the five-outcome table, between the families with "better" by the metric's direction and
    within a family against 0; what depends on an open item names it; the file reads back."""
    full = report_config.FULL_REPORT
    assert full.seeds_cap == Open(1)
    q = full.questions
    assert (q["c1"].comparisons, q["c1"].primary_metric) == (Open(5), ("test_bpc",))
    assert q["c1"].minimum_effect == {"test_bpc": "validation_bpc"}
    assert q["c1_profile"].primary_metric == () and q["c1_profile"].parameters == Open(12)
    assert q["c2"].comparisons == ("ngram_divergence area", "ncd area")
    assert q["c2"].minimum_effect == {"ngram_divergence": "ngram_divergence", "ncd": "ncd"}
    assert q["c3"].comparisons == ("fraction at the largest mark",)
    assert q["c3"].parameters == Open(12)
    assert q["c4"].minimum_effect == {"ratio": "floor only"}
    assert q["c5"].comparisons == ("interaction",)
    assert q["c5"].parameters == {"sizes": [1_000_000, 90_000_000]}
    assert len(q["c6"].comparisons) == len(q["c6_p90"].comparisons) == 4
    assert q["c7"].parameters == {"statistic": "lr_sensitivity", "split": "test"}
    assert q["w2"].comparisons == ("perplexity_improvement ood", "distance_gain ood")
    # W2 (a)'s floor is the BPC floor carried to perplexity (owner, 2026-11-29)
    assert q["w2"].parameters["perplexity_floor"] == pytest.approx(1 - 2**-BPC_FLOOR, rel=1e-15)
    assert q["c1_profile"].minimum_effect == {"ngram_divergence": "ngram_divergence",
                                              "ncd": "ncd"}  # fmt: skip
    for family in ("ebt", "autoregressive"):
        assert q[f"w3_{family}"].comparisons == ("ngram_divergence largest knob minus knob 1",)
        assert q[f"w4_{family}"].comparisons == ("fraction against 0",)
        assert q[f"w5_{family}"].comparisons == Open(21)
        assert q[f"w5_{family}"].minimum_effect == {"test_bpc": "validation_bpc"}
    for name in ("item25", "item10", "robustness"):
        assert (q[name].comparisons, q[name].verdicts) == ((), ())
    words = {name: [row["verdict"] for row in rules.verdicts] for name, rules in q.items()}
    lower = [
        "EBT better",
        "autoregressive better",
        "EBT better, below the minimum meaningful effect",
        "autoregressive better, below the minimum meaningful effect",
        "different but within ± the floor",
        "equivalent within ± the floor",
        "inconclusive",
    ]
    higher = [lower[1], lower[0], lower[3], lower[2], *lower[4:]]
    against = ["less than 0", "greater than 0", "less than 0, below the minimum meaningful effect",
               "greater than 0, below the minimum meaningful effect",
               "different from 0 but within ± the floor", "equivalent to 0 within ± the floor",
               "inconclusive"]  # fmt: skip
    for name in ("c1", "c1_profile", "c2", "c4", "c5", "c5_prefixes", "c6", "c6_p90", "c7"):
        assert words[name] == lower, name
    assert words["c3"] == higher  # a higher selection fraction is better
    for name in ("w2", *(f"w{k}_{f}" for k in (3, 4, 5) for f in ("ebt", "autoregressive"))):
        assert words[name] == against, name
    rows = q["c1"].verdicts
    assert [row["when"] for row in rows[4:]] == [
        {"superiority": True, "equivalence": True}, {"superiority": False, "equivalence": True},
        {"superiority": False, "equivalence": False},
    ]  # fmt: skip
    for rules in q.values():
        verdicts.check_table(rules.verdicts)
    every = {"superiority", "direction", "beyond_minimum_effect", "equivalence"}
    for row in rows[:4]:
        assert set(row["when"]) == every and row["when"]["equivalence"] is False
    # Every combination of the defined conditions has exactly the intended outcome.
    for sup in (True, False):
        for eq in (True, False):
            for beyond in (True, False):
                for sign in ("negative", "positive"):
                    found = verdicts.verdict(rows, {"superiority": sup, "equivalence": eq,
                                                    "beyond_minimum_effect": beyond,
                                                    "direction": sign})  # fmt: skip
                    family = "EBT" if sign == "negative" else "autoregressive"
                    expected = (
                        (f"{family} better" if beyond else
                         f"{family} better, below the minimum meaningful effect")
                        if sup and not eq else "different but within ± the floor" if sup
                        else "equivalent within ± the floor" if eq else "inconclusive"
                    )  # fmt: skip
                    assert found == expected
    text = report_config.REPORT_FILE.read_text()
    path = tmp_path / "rules.toml"
    path.write_text(text.replace('[questions.c1]\n# C1 (item 9): test BPC, one comparison per '
                                 'compute mark (the marks are item 5).\ncomparisons = { open = 5 }',
                                 '[questions.c1]\ncomparisons = ["test_bpc mark 0"]'))  # fmt: skip
    read, _ = read_config(report_config.ReportConfig, path, report_config.CONVERTERS)
    assert read.questions["c1"].comparisons == ("test_bpc mark 0",)
    assert as_data(read.questions["c3"]) == as_data(full.questions["c3"])
    missing = text.replace("[questions.c4]\n", "[questions.c4]\nextra = 1\n")
    path.write_text(missing)
    with pytest.raises(ValueError, match="a question's rules have the fields"):
        read_config(report_config.ReportConfig, path, report_config.CONVERTERS)
    with pytest.raises(ValueError, match="c4 takes no parameter"):
        replace(full, questions={**full.questions, "c4": replace(
            full.questions["c4"], parameters={"sizes": []})})  # fmt: skip


def test_one_sample_comparisons_use_the_contrast_with_one_group():
    """A one-sample comparison is the t-test of the mean against 0: its Bonferroni interval,
    detectable effect and power, no seeds for power, and a verdict from the table of its rules;
    W5's planning standard deviation is √2 times the pilot's."""
    x = [0.031, 0.028, 0.035, 0.03]
    rules = replace(RULES, comparisons=("w", "v"), minimum_effect={"test_bpc": "validation_bpc"},
                    verdicts=report_config.FULL_REPORT.questions["w2"].verdicts)  # fmt: skip
    candidates = [
        Candidate("w", "test_bpc", x, None, 0.01, groups=("difference",)),
        Candidate("v", "test_bpc", x, None, 0.01, groups=("difference",), sd_factor=math.sqrt(2)),
    ]
    one, paired = compare_family(candidates, rules, {"validation_bpc": 0.002}, 10)["comparisons"]
    test = contrast.linear_contrast([x], contrast.ONE_SAMPLE)
    assert (one["difference"], one["p_value"]) == (test.estimate, test.p_value)
    assert one["counts"] == {"a": 4, "a_excluded": 0} and one["seeds_for_power"] is None
    assert one["interval"] == list(
        dataclasses.astuple(contrast.bonferroni_contrast_interval([x], contrast.ONE_SAMPLE, 2))[:2]
    )
    assert one["detectable_effect"] == contrast.detectable_contrast(4, 2, 0.8, contrast.ONE_SAMPLE)
    assert one["achieved_power"] == contrast.power_contrast(0.01 / 0.002, 4, 0.025,
                                                            contrast.ONE_SAMPLE)  # fmt: skip
    # W5: a difference of two runs, planned at √2 σ with no pair correlation
    assert paired["achieved_power"] == contrast.power_contrast(
        0.01 / (math.sqrt(2) * 0.002), 4, 0.025, contrast.ONE_SAMPLE
    )
    assert paired["achieved_power"] < one["achieved_power"]
    assert one["minimum_effect"] == 0.01 and one["verdict"] == "greater than 0"
    with pytest.raises(ValueError, match="one group name per group"):
        Candidate("w", "test_bpc", x, None, 0.01)


def test_the_tost_is_at_the_floor_when_the_pilot_sd_is_above_it():
    """With the pilot's standard deviation 0.05 above the floor 0.01, the minimum effect is 0.05
    but both the one-sample and the two-sample TOST are at ± 0.01."""
    x = [0.004, -0.002, 0.003, 0.001, -0.001]
    a, b = [1.0, 1.004, 0.998, 1.001], [1.002, 0.999, 1.003, 1.0]
    rules = replace(
        RULES, comparisons=("one", "two"), minimum_effect={"test_bpc": "validation_bpc"}
    )
    one, two = compare_family(
        [Candidate("one", "test_bpc", x, None, 0.01, groups=("d",)),
         Candidate("two", "test_bpc", a, b, 0.01)],
        rules, {"validation_bpc": 0.05}, 10,
    )["comparisons"]  # fmt: skip
    assert one["minimum_effect"] == two["minimum_effect"] == 0.05
    at_floor = contrast.contrast_tost([x], contrast.ONE_SAMPLE, 0.01).p_value
    assert one["equivalence_p_value"] == at_floor
    assert at_floor != contrast.contrast_tost([x], contrast.ONE_SAMPLE, 0.05).p_value
    assert two["equivalence_p_value"] == tost(a, b, 0.01).p_value != tost(a, b, 0.05).p_value


def test_a_difference_below_the_minimum_effect_is_row_two():
    """Pilot standard deviation 0.03, floor 0.01, D = −0.02: superiority rejected, equivalence
    not (|D| beyond the floor), |D| below the minimum effect 0.03: "EBT better, below the minimum
    meaningful effect", the second outcome of item 1."""
    a = [1.0, 1.0005, 0.9995, 1.0002, 0.9998]
    b = [x + 0.02 for x in a]
    rules = replace(report_config.FULL_REPORT.questions["c1"], comparisons=("x",))
    (x,) = compare_family([Candidate("x", "test_bpc", a, b, 0.01)], rules,
                          {"validation_bpc": 0.03}, 10)["comparisons"]  # fmt: skip
    assert x["difference"] == pytest.approx(-0.02) and x["minimum_effect"] == 0.03
    assert x["holm_p_value"] <= 0.05 and x["holm_equivalence_p_value"] > 0.05
    assert x["verdict"] == "EBT better, below the minimum meaningful effect"


C5_EBT, C5_AUTOREGRESSIVE = [0.12, 0.15, 0.11, 0.14, 0.13], [0.05, 0.09, 0.02, 0.06]
"""Per-seed differences (BPC at 1M) − (BPC at 90M) of a hand case."""
C5_SCIPY = {
    "difference": 0.07500000000000001,
    "t": 4.666282626286915,
    "p_value": 0.0074764437180311295,
    "degrees_of_freedom": 4.421779141104295,
    "equivalence_p_value": 0.9936467135441006,
}
"""scipy 1.18.1, computed once outside the package: scipy.stats.ttest_ind(equal_var=False) for
t and p, and the larger of the two one-sided scipy.stats.t.sf at ± 0.01 with Welch's ν."""


def test_c5_compares_the_per_seed_differences_by_welch_against_scipy():
    """C5 (owner, 2026-11-29): each seed's 1M − 90M difference within its family, the families'
    differences by Welch's two-sample test with TOST at ± 0.01, against scipy; its achieved power
    through compare_family is Welch's at the pilot's standard deviation."""
    rules = replace(report_config.FULL_REPORT.questions["c5"], comparisons=("interaction",))
    (c5,) = compare_family(
        [Candidate("interaction", "test_bpc", C5_EBT, [*C5_AUTOREGRESSIVE, None], 0.01)],
        rules, {"validation_bpc": 0.02}, 10,
    )["comparisons"]  # fmt: skip
    for key, value in C5_SCIPY.items():
        assert c5[key] == pytest.approx(value, rel=1e-9), key
    assert c5["counts"] == {"a": 5, "b": 4, "a_excluded": 0, "b_excluded": 1}
    assert c5["minimum_effect"] == 0.02
    assert c5["achieved_power"] == power_welch(0.02 / 0.02, 4, 0.05)
    assert c5["verdict"] == "autoregressive better"  # D > 0: the EBT gains less at 1M


def test_the_c5_contrast_c2_area_c7_sensitivity_and_w2_improvement_are_those_of_the_records(
    recorded, tmp_path
):
    """Each section's statistic recomputed by hand from the records: C5's interaction at the
    largest mark both sizes reach; C2's per-seed area over the common log-FLOP range; C7's
    sensitivity with ℓ0 from the seed's initialized model, a diverged run contributing ℓ0; W2's
    perplexity improvement on the out-of-distribution text."""
    root = copy(recorded, tmp_path)
    results = root / "results"
    path = results / "c7" / "lr-x4" / "ebt" / "seed0.json"
    run = read_record(path, C7Result)
    write_record(path, replace(run, diverged=True, validation_bpc=None, test_bpc=None,
                               divergence_reason="non-finite loss"))  # fmt: skip
    report = build(root)
    paths = sorted(p for s in ("c2", "c5", "c7", "t25") for p in (results / s).rglob("*.json"))
    records = [r for r in map(read_any, paths) if hasattr(r, "seed")]

    def of(kind, **fields):
        return [r for r in records if isinstance(r, kind)
                and all(getattr(r, k) == v for k, v in fields.items())]  # fmt: skip

    # C5: per seed (BPC at 20 000) − (BPC at 90 000) at their common mark, paired within a family
    flops = max(set(FAST.c5_subsets[20_000]) & set(FAST.c5_subsets[90_000]))
    inputs = text8_report.load(root / "results", root / "pilot" / "pilot.json", "fast")
    (c5,) = text8_sections.c5(inputs, report_config.FAST_REPORT.questions["c5"]).candidates
    # A per-seed difference of two runs: power planned at √2 σ, as W5 (owner, 2026-12-03; Faul
    # et al. 2007, Table 3, matched pairs at ρ = 0); and the 90 000 runs are `final`'s, so the
    # interaction is at a mark of `final` (item 18).
    assert c5.sd_factor == math.sqrt(2.0) and c5.mark == FAST.marks.index(flops)
    for family, found in (("ebt", c5.a), ("autoregressive", c5.b)):
        expected = []
        for seed in (0, 1):
            (small,) = of(SubsetResult, subset_size=20_000, family=family, seed=seed,
                          mark_flops=flops)  # fmt: skip
            (large,) = of(SubsetResult, subset_size=90_000, family=family, seed=seed,
                          mark_flops=flops)  # fmt: skip
            expected.append(small.test_bpc - large.test_bpc)
        assert list(found) == expected, family
    interaction = comparisons(report, "c5")["interaction"]
    assert interaction["difference"] == pytest.approx(sum(c5.a) / 2 - sum(c5.b) / 2, rel=1e-12)
    assert interaction["counts"] == {"a": 2, "b": 2, "a_excluded": 0, "b_excluded": 0}
    # W4's floor is C3's rule: 2 points, never below the detectable effect (here 0.05)
    for family in ("ebt", "autoregressive"):
        w4 = comparisons(report, f"w4_{family}")["fraction against 0"]
        assert w4["floor"] == selection_floor(0.05) == 0.05
    # C7: (min(ℓ, ℓ0) − ℓ*) averaged over the grid, the diverged 4× run counted as ℓ0
    ebt = report["sections"]["c7"]["tables"]["per seed: ℓ0 and the sensitivity"]
    (row,) = [r for r in ebt if r["family"] == "ebt"]
    (initial,) = of(C7Initial, family="ebt", seed=0)
    losses = [
        initial.test_bpc if r.diverged else r.test_bpc
        for r in sorted(of(C7Result, family="ebt", seed=0), key=lambda r: r.lr_multiplier)
    ]
    assert losses[-1] == initial.test_bpc  # the diverged run contributes ℓ0
    best = min(losses)
    assert row["lr_sensitivity"] == pytest.approx(
        sum(min(v, initial.test_bpc) - best for v in losses) / 5, rel=1e-12
    )
    assert row["initial_bpc"] == initial.test_bpc
    # C2: each seed's curve over ln FLOPs, integrated over the common range by trapezoids
    c2 = comparisons(report, "c2")["ngram_divergence area"]
    (span,) = report["sections"]["c2"]["tables"][
        "ngram_divergence: the common range of ln FLOPs per character"
    ]
    curves = {}
    for r in of(GenerationPoint, mark=1):
        if r.ngram_divergence is not None:
            key = (r.family, r.seed)
            curves.setdefault(key, []).append((math.log(r.generation_flops_per_character),
                                               r.ngram_divergence))  # fmt: skip
    usable = {k: sorted(v) for k, v in curves.items() if len(v) >= 2}
    low = max(v[0][0] for v in usable.values())
    high = min(v[-1][0] for v in usable.values())
    assert (span["low"], span["high"]) == (low, high)

    def by_hand(curve):
        (x0, y0), (x1, y1) = curve  # two knobs at the fast tier

        def at(x):
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)

        return (at(low) + at(high)) / 2  # the mean of a line over [low, high]

    # a seed whose curve has fewer than two defined knob values has no area
    ebt_areas = [by_hand(usable[("ebt", s)]) if ("ebt", s) in usable else None for s in (0, 1)]
    assert any(area is not None for area in ebt_areas)
    assert c2["counts"]["a"] == sum(a is not None for a in ebt_areas)
    assert c2["difference"] is None or c2["counts"]["b"] >= 2
    (area,) = [c for c in text8_sections.c2(inputs, report_config.FAST_REPORT.questions["c2"])
               .candidates if c.name == "ngram_divergence area"]  # fmt: skip
    for found, expected in zip(area.a, ebt_areas, strict=True):
        assert (
            found == expected if expected is None else found == pytest.approx(expected, rel=1e-12)
        )
    # W2 (a): 1 − 2^(BPC at 4 − BPC at 1) per seed on the out-of-distribution text
    w2 = text8_sections.w2(inputs, report_config.FAST_REPORT.questions["w2"]).candidates[0]
    expected = []
    for seed in (0, 1):
        bpc = {r.steps: r.bpc for r in of(StepCountResult, seed=seed, split="ood", mark=1)}
        expected.append(1 - 2 ** bpc[4] / 2 ** bpc[1])
    assert list(w2.a) == pytest.approx(expected, rel=1e-12)
    # W2 (b): per seed (BPC1 − BPC4 out of distribution) − (BPC1 − BPC4 on the test split)
    gains = []
    for seed in (0, 1):
        ood = {r.steps: r.bpc for r in of(StepCountResult, seed=seed, split="ood", mark=1)}
        test = {r.steps: r.bpc for r in of(StepCountResult, seed=seed, split="test", mark=1)}
        gains.append((ood[1] - ood[4]) - (test[1] - test[4]))
    distance = text8_sections.w2(inputs, report_config.FAST_REPORT.questions["w2"]).candidates[1]
    assert distance.name == "distance_gain ood"
    assert list(distance.a) == pytest.approx(gains, rel=1e-12)
    # the sign: a larger gain out of distribution is positive
    assert [a > 0 for a in distance.a] == [g > 0 for g in gains]
    assert w2.floor == report_config.FAST_REPORT.questions["w2"].parameters["perplexity_floor"]
    assert report["sections"]["w2"]["tables"]["the perplexity improvement against the paper's 29%"][
        0
    ]["mean"] == pytest.approx(sum(expected) / 2)


def test_the_fresh_rows_share_of_a_step_is_exact():
    """Every count is per row: 3 rows of 7 FLOPs each, 2 of them fresh, cost 14."""
    assert fresh_share(21, 2, 3) == 14
    with pytest.raises(ValueError, match="not a multiple of a row's"):
        fresh_share(22, 2, 3)


# Not converged → conditional (design.md section 4.9, items 18 and 32; owner, 2026-11-29)


def mark_curves(root: Path) -> dict:
    """Each final record's validation curve, by (family, seed, mark)."""
    return {
        (r.family, r.seed, r.mark): r.validation_curve
        for r in (read_record(path, MarkResult)
                  for path in sorted((root / "results" / "final").rglob("mark-*.json")))
    }  # fmt: skip


def test_each_run_records_its_machine_flops_and_the_report_gives_them_per_family(
    recorded, tmp_path
):
    """Item 4: a mark's FLOPs are its trunk plus its own branch; the machine cost of the trunk and
    all its branches is a separate number. Each `final` mark record holds the run's machine
    FLOPs up to that mark, from its log: the trunk to the mark's trunk point plus every branch so
    far; the report gives each family's runs and their total and mean, the last mark of each run
    being the run's whole cost."""
    expected: dict = {}
    for log_path in sorted((recorded / "checkpoints" / "final").rglob("log.jsonl")):
        found = [r for r in RunLog(log_path).records() if r.kind == "checkpoint"]
        starts = {r.mark: r.flops for r in found if r.reason == "trunk_at_mark"}
        reached = {r.mark: r.flops for r in found if r.reason == "cooled_at_mark"}
        family, seed = log_path.parent.parent.name, log_path.parent.name
        for mark in sorted(reached):
            total = starts[mark] + sum(reached[j] - starts[j] for j in reached if j <= mark)
            path = recorded / "results" / "final" / family / seed / f"mark-{mark}.json"
            assert read_record(path, MarkResult).machine_flops == total
            assert total > read_record(path, MarkResult).flops_reached or mark == 0
        expected.setdefault(family, []).append(total)
    report = build(copy(recorded, tmp_path))
    for family, totals in expected.items():
        assert report["machine_flops"]["final"][family] == {
            "runs": len(totals), "total": sum(totals), "mean_per_run": sum(totals) / len(totals),
        }  # fmt: skip
    assert "## Machine FLOPs (trunk and all branches)" in text8_report.markdown(report)


def test_each_final_record_holds_its_marks_validation_curve(recorded):
    """The trunk's validations at or before the mark's trunk point, (1 − c) times its FLOPs, then
    the branch's last validation at the mark, from the run's log."""
    curves = mark_curves(recorded)
    assert curves
    for (family, seed, mark), curve in curves.items():
        log = RunLog(recorded / "checkpoints" / "final" / family / f"seed{seed}" / "log.jsonl")
        found = [r for r in log.records() if r.kind == "validation"]
        start = (1 - FAST.cooldown_fraction) * FAST.marks[mark]
        trunk = [r.flops for r in found if r.phase == "trunk" and r.flops <= start]
        branch = [r.flops for r in found if r.phase == "branch" and r.mark == mark]
        assert [f for f, _ in curve] == trunk + branch[-1:]
        assert len(curve) >= 2 and all(math.isfinite(v) for _, v in curve)


def test_the_conditional_flag_says_item_18_open_until_delta_and_the_window_are_given(
    recorded, tmp_path, monkeypatch
):
    """Open: every comparison at a mark says "not computed: item 18 open", every section that
    compares carries the note, and the report says so. Given δ and the window, each comparison
    at a mark of final is flagged from the families' mean late change there, by hand; C5, C7 and
    W5 compare other runs and are not flagged; W2 reads the EBT's state only."""
    root = copy(recorded, tmp_path)
    report = build(root)
    assert report["not_converged"] == {"open": 18}
    for key, entry in report["sections"].items():
        compares = bool(entry["family"]["comparisons"])
        assert (text8_report.CONDITIONAL_NOTE in entry["notes"]) == compares, key
        for c in entry["family"]["comparisons"]:
            assert c["conditional"] is None
            assert c["conditional_note"] == "not computed: item 18 open", (key, c["name"])
    assert "| not computed: item 18 open |" in text8_report.markdown(report)
    window = 0.5
    changes = {}
    for (family, _seed, mark), curve in mark_curves(root).items():
        changes.setdefault((family, mark), []).append(
            late_change([tuple(p) for p in curve], window)
        )
    means = {key: sum(v) / len(v) for key, v in changes.items()}
    delta = sorted(means.values())[len(means) // 2]  # some families above δ, some not
    rules = report_config.FAST_REPORT
    given = replace(rules, not_converged={"delta": delta, "window": window})
    monkeypatch.setitem(report_config.REPORT_TIERS, "fast", given)
    report = build(root)
    states = {(f, m): means[(f, m)] > delta for (f, m) in means}
    assert set(states.values()) == {True, False}
    for key, entry in report["sections"].items():
        families = text8_report.SECTION_FAMILIES.get(key, ("ebt", "autoregressive"))
        for c in entry["family"]["comparisons"]:
            if c["mark"] is None:
                assert key in ("c5", "c5_prefixes", "c7", "w5_ebt", "w5_autoregressive"), key
                assert (c["conditional"], c["conditional_note"]) == (None, "not a mark of final")
            else:
                expected = any(states[(f, c["mark"])] for f in families)
                assert (c["conditional"], c["conditional_note"]) == (expected, None), (key, c)
    marks = report["not_converged"]["marks"]
    assert marks["1"]["ebt"]["late_change"] == pytest.approx(means[("ebt", 1)], rel=1e-12)
    assert "| yes |" in text8_report.markdown(report) or "| no |" in text8_report.markdown(report)
    with pytest.raises(ValueError, match="not_converged"):
        replace(rules, not_converged={"delta": 0.1, "window": 1.5})


def test_a_c7_seed_whose_every_run_diverged_has_no_sensitivity(recorded, tmp_path):
    """Every run of the EBT's seed 0 diverged: its sensitivity is undefined (ℓ* = ℓ0 would score
    it 0, the best value), excluded and counted, named in a note and shown in the
    divergence-fraction table."""
    root = copy(recorded, tmp_path)
    for path in sorted((root / "results" / "c7").glob("lr-x*/ebt/seed0.json")):
        run = read_record(path, C7Result)
        write_record(path, replace(run, diverged=True, validation_bpc=None, test_bpc=None,
                                   divergence_reason="non-finite loss"))  # fmt: skip
    report = build(root)
    c7 = report["sections"]["c7"]
    (comparison,) = c7["family"]["comparisons"]
    assert comparison["counts"]["a"] == 0 and comparison["counts"]["a_excluded"] == 1
    (row,) = [r for r in c7["tables"]["per seed: ℓ0 and the sensitivity"] if r["family"] == "ebt"]
    assert row["lr_sensitivity"] is None and row["diverged"] == 5
    assert (
        "every run of the ebt seed 0 diverged: no sensitivity; excluded and counted" in c7["notes"]
    )
    every = {r["family"]: r["diverged"] for r in c7["tables"]["diverged fraction"]
             if r["lr_multiplier"] == "every run of a seed"}  # fmt: skip
    assert every == {"ebt": 1, "autoregressive": 0}


def test_the_report_gives_each_familys_tune_search_from_its_records(recorded, tmp_path):
    """ML Reproducibility Checklist (Pineau et al. 2021), hyperparameters: per family the trial
    space, every trial's score, the edge-rule trials and the chosen values, as the records of
    `tune` hold them, read here by hand."""
    root = copy(recorded, tmp_path)
    report = build(root)
    tune = root / "results" / "tune"
    families = sorted(p.name for p in tune.iterdir() if p.is_dir())
    assert list(report["tuning"]) == families and families
    for family in families:
        trials = sorted((json.loads(p.read_text()) for p in (tune / family).glob("trial-*.json")),
                        key=lambda t: t["trial"])  # fmt: skip
        choice = json.loads((tune / family / "choice.json").read_text())
        entry = report["tuning"][family]
        axes = list(trials[0]["candidate"])
        assert entry["space"] == {
            a: sorted({t["candidate"][a] for t in trials if not t["edge_rule"]}) for a in axes
        }
        assert [(t["trial"], t["score"], t["edge_rule"]) for t in entry["trials"]] == [
            (t["trial"], t["score"], t["edge_rule"]) for t in trials]  # fmt: skip
        assert all({a: t[a] for a in axes} == r["candidate"]
                   for t, r in zip(entry["trials"], trials, strict=True))  # fmt: skip
        assert entry["edge_rule_trials"] == [t["trial"] for t in trials if t["edge_rule"]]
        assert entry["chosen"] == {"trial": choice["chosen_trial"], **choice["chosen"]}
        assert entry["budget"]["trials"] == choice["budget"]
    text = text8_report.markdown(report)
    assert "## Hyperparameters: the search of tune" in text and "Chosen: " in text
    assert "Edge-rule trials: " in text


def run_wall(log: Path) -> float:
    return max(r.wall_seconds for r in RunLog(log).records() if hasattr(r, "wall_seconds"))


def test_the_report_gives_the_environment_and_each_stages_wall_time_per_run(recorded, tmp_path):
    """ML Reproducibility Checklist (Pineau et al. 2021), runtime and infrastructure: the
    machine, OS, device, Python, torch and NumPy of the records, and per stage the wall-clock
    time per run, mean and total, each run's time the last its log records."""
    import platform

    import numpy
    import torch

    root = copy(recorded, tmp_path)
    found = build(root)["runtime"]
    (environment,) = found["environments"]
    assert {k: environment[k] for k in ("platform", "device", "python", "torch", "numpy")} == {
        "platform": platform.platform(), "device": "cpu", "python": platform.python_version(),
        "torch": torch.__version__, "numpy": numpy.__version__}  # fmt: skip
    assert environment["machine"]
    checkpoints = recorded / "checkpoints"
    final_runs = sorted(checkpoints.glob("final/*/seed*"))
    walls = [run_wall(run / "log.jsonl") for run in final_runs]
    assert found["stages"]["final"] == {
        "runs": len(final_runs), "runs_without_wall_time": 0,
        "mean_seconds": pytest.approx(sum(walls) / len(walls)),
        "total_seconds": pytest.approx(sum(walls))}  # fmt: skip
    trial_runs = sorted(checkpoints.glob("tune/*/trial-*/seed*"))
    assert found["stages"]["tune"]["runs"] == len(trial_runs)
    assert found["stages"]["tune"]["total_seconds"] == pytest.approx(
        sum(run_wall(r / "log.jsonl") for r in trial_runs))  # fmt: skip
    c5_runs = sorted(checkpoints.glob("c5/*/*/seed*"))  # the trained prefixes, not final's copies
    assert found["stages"]["c5"]["runs"] == len(c5_runs) > 0
    assert all(found["stages"][s]["runs"] > 0 for s in text8_report.TRAINING_STAGES)
    text = text8_report.markdown(build(root))
    assert "## Runtime and infrastructure" in text and "Wall-clock time per run" in text


def test_each_seed_of_a_tune_trial_is_a_run_with_its_own_wall_time(recorded):
    """A trial of two seeds is two runs of `tune`, each with its wall-clock time; a seed whose
    time is unknown is counted, not averaged."""
    path = sorted((recorded / "results" / "tune").rglob("trial-*.json"))[0]
    trial = read_record(path, TrialResult)
    two = replace(
        trial, seeds=[1, 2, 3], runtime={**trial.runtime, "wall_seconds": [10.0, 20.0, None]}
    )
    stages = {stage: [] for stage in text8_report.TRAINING_STAGES}
    stages["tune"] = [(path, two)]
    found = text8_report.runtime(SimpleNamespace(stages=stages))
    assert found["stages"]["tune"] == {"runs": 3, "runs_without_wall_time": 1,
                                       "mean_seconds": 15.0, "total_seconds": 30.0}  # fmt: skip


def test_a_self_consistent_set_of_records_of_older_code_is_not_reported(recorded, tmp_path):
    """The report accepts only records of the current code (owner, 2026-12-03): every training
    record of one older fingerprint, an evaluation record whose checkpoints older training code
    wrote, and a pilot report of older training code are each refused, naming the file."""
    root = copy(recorded, tmp_path)
    saved = {p: p.read_text() for s in text8_report.TRAINING_STAGES
             for p in sorted((root / "results" / s).rglob("*.json"))}  # fmt: skip
    for path in saved:
        path.write_text(json.dumps({**json.loads(path.read_text()), "code_fingerprint": "older"}))
    with pytest.raises(ValueError, match="written by other code than the current text8_lm"):
        build(root)
    for path, text in saved.items():
        path.write_text(text)
    c4 = sorted((root / "results" / "c4").rglob("*.json"))[0]
    original = c4.read_text()
    c4.write_text(json.dumps({**json.loads(original), "training_fingerprint": "older"}))
    with pytest.raises(ValueError, match=rf"{c4} rests on training of other code"):
        build(root)
    c4.write_text(original)
    pilot_path = root / "pilot" / "pilot.json"
    pilot = read_record(pilot_path, PilotReport)
    write_record(pilot_path, replace(pilot, training_fingerprint="older"))
    with pytest.raises(ValueError, match=r"pilot\.json rests on training of other code"):
        build(root)


def test_a_missing_record_that_nothing_explains_blocks_the_section(recorded, tmp_path, monkeypatch):
    """A seed's record missing at one mark with no DivergedRun or EvaluationExcluded to explain
    it is not counted as excluded: the stage is incomplete and none of the section's comparisons
    has a verdict ("no verdict rests on fewer seeds than declared"); with its DivergedRun the same
    gap is an excluded value and the section is not blocked by it."""
    root = copy(recorded, tmp_path)
    fix_comparisons(monkeypatch, build(root))
    path = root / "results" / "final" / "ebt" / "seed1" / "mark-1.json"
    path.rename(tmp_path / "mark-1.json")  # the record is gone, nothing explains it
    c1 = build(root)["sections"]["c1"]
    assert {"stage": "final", "family": "ebt", "seed": 1, "mark": 1, "run": None} in c1["missing"]
    assert "stage final incomplete" in c1["family"]["no_verdict"]
    assert all(c["verdict"] is None for c in c1["family"]["comparisons"])
    (tmp_path / "mark-1.json").rename(path)
    diverge(root, "ebt", 1)  # now a diverged run explains the missing mark
    c1 = build(root)["sections"]["c1"]
    assert c1["missing"] == [] and "stage final incomplete" not in c1["family"]["no_verdict"]


def test_c2_and_w3_keep_the_incomplete_note_beside_the_open_floors(recorded, tmp_path, monkeypatch):
    """The notes of `opened` (a stage incomplete) are kept, the open divergence floors noted
    after them under item 12, which keeps them open (their inputs are measured at its sample
    size); and item 10's table names the evaluated count from the protocol."""
    rules = report_config.FAST_REPORT
    opened = {key: replace(rules.questions[key], parameters=Open(12)) for key in ("c2", "w3_ebt")}
    monkeypatch.setitem(report_config.REPORT_TIERS, "fast",
                        replace(rules, questions={**rules.questions, **opened}))  # fmt: skip
    root = copy(recorded, tmp_path)
    for path in sorted((root / "results" / "c2" / "ebt" / "seed1").rglob("*")):
        if path.is_file():
            path.rename(tmp_path / path.name)  # the seed has no c2 record at all
    report = build(root)
    for key in ("c2", "w3_ebt"):
        notes = report["sections"][key]["notes"]
        assert any("the stage c2 is incomplete" in n for n in notes), key
        assert "divergence floors open (item 12)" in notes, key
    rows = report["sections"]["item10"]["tables"][
        "mean test BPC and evaluation FLOPs by step count"
    ]
    final_rows = [r for r in rows if r["evaluation_flops"] is None]
    assert final_rows and {r["steps"] for r in final_rows} == {evaluated_steps(FAST.thinking)}


def diverged_from(record, stage: str, family: str, seed: int, setting: dict,
                  reached: list[str]) -> DivergedRun:  # fmt: skip
    """A `DivergedRun` of `stage` with the stamp, candidate and runtime of `record`."""
    return DivergedRun(
        stage, family, seed, {**record.candidate, **setting}, 20, 10**6,
        "non-finite gradient norm nan", reached, record.candidate, record.runtime,
        record.code_fingerprint, record.data_sha256, record.protocol, record.protocol_sha256,
    )  # fmt: skip


def test_a_c7_seed_stopped_midway_is_a_gap_that_blocks_the_section(recorded, tmp_path, monkeypatch):
    """C7 stopped midway through the EBT's seed 0 (one multiplier's run missing), or its
    `C7Initial` missing: a gap, so the stage is incomplete and C7 has no verdict; before, the
    seed was excluded and counted like one whose every run diverged, and C7 kept its verdict.
    A seed whose every run diverged stays excluded and counted, without blocking."""
    root = copy(recorded, tmp_path)
    fix_comparisons(monkeypatch, build(root))
    runs = sorted((root / "results" / "c7").glob("lr-x*/ebt/seed0.json"))
    runs[-1].rename(tmp_path / "missing-run.json")
    c7 = build(root)["sections"]["c7"]
    assert {"stage": "c7", "family": "ebt", "seed": 0, "mark": None, "run": None} in c7["missing"]
    assert "stage c7 incomplete" in c7["family"]["no_verdict"]
    assert all(c["verdict"] is None for c in c7["family"]["comparisons"])
    (tmp_path / "missing-run.json").rename(runs[-1])
    (initial,) = (root / "results" / "c7").glob("initial/ebt/seed0.json")
    initial.rename(tmp_path / "initial.json")
    assert "stage c7 incomplete" in build(root)["sections"]["c7"]["family"]["no_verdict"]
    (tmp_path / "initial.json").rename(initial)
    for path in runs:
        run = read_record(path, C7Result)
        write_record(path, replace(run, diverged=True, validation_bpc=None, test_bpc=None,
                                   divergence_reason="non-finite loss"))  # fmt: skip
    c7 = build(root)["sections"]["c7"]
    assert c7["missing"] == [] and "stage c7 incomplete" not in c7["family"]["no_verdict"]
    assert any("excluded and counted" in note for note in c7["notes"])


def test_a_c5_gap_is_explained_only_by_a_divergence_of_its_size_before_its_mark(
    recorded, tmp_path, monkeypatch
):
    """C5's point at size 20 000 lacks the EBT's seed 1: a `DivergedRun` at another size (90 000)
    does not explain it, nor one of the same size that had reached the point; one of the same
    size before the point does. Before, any `DivergedRun` of the seed in C5 explained a point
    without a mark."""
    root = copy(recorded, tmp_path)
    fix_comparisons(monkeypatch, build(root))
    c5 = root / "results" / "c5"
    point = c5 / "size-20000" / "ebt" / "seed1" / "mark-0.json"
    record = read_record(point, SubsetResult)
    point.unlink()
    other = c5 / "size-90000" / "ebt" / "seed1" / "diverged.json"
    write_record(other, diverged_from(record, "c5", "ebt", 1, {"size": 90_000}, []))
    section = build(root)["sections"]["c5"]
    assert "stage c5 incomplete" in section["family"]["no_verdict"]
    other.unlink()
    same = point.with_name("diverged.json")
    reached = ["c5/size-20000/ebt/seed1/mark-0.json"]
    write_record(same, diverged_from(record, "c5", "ebt", 1, {"size": 20_000}, reached))
    assert "stage c5 incomplete" in build(root)["sections"]["c5"]["family"]["no_verdict"]
    write_record(same, diverged_from(record, "c5", "ebt", 1, {"size": 20_000}, []))
    section = build(root)["sections"]["c5"]
    assert section["missing"] == [] and "stage c5 incomplete" not in section["family"]["no_verdict"]


def test_two_c5_gaps_of_one_seed_at_two_sizes_are_two_rows_naming_their_sizes(
    recorded, tmp_path, monkeypatch
):
    """The EBT's seed 1 lacks its first record at the sizes 20 000 and 90 000, and nothing
    explains either: the section lists two missing rows, one per size, and the report's table
    names both. Before, the row carried no run, both gaps had the same row (C5's points have no
    mark of `final`), and the second was dropped as a repeat of the first."""
    root = copy(recorded, tmp_path)
    fix_comparisons(monkeypatch, build(root))
    c5 = root / "results" / "c5"
    for size in ("size-20000", "size-90000"):
        (c5 / size / "ebt" / "seed1" / "mark-0.json").unlink()
    report = build(root)
    rows = [r for r in report["sections"]["c5"]["missing"] if r["seed"] == 1]
    assert rows == [
        {"stage": "c5", "family": "ebt", "seed": 1, "mark": None, "run": run}
        for run in ("size-20000", "size-90000")
    ]
    text = text8_report.markdown(report)
    assert "size-20000" in text and "size-90000" in text


def test_a_w5_gap_is_explained_only_by_a_divergence_of_its_component(
    recorded, tmp_path, monkeypatch
):
    """W5's unablated reference lacks the EBT's seed 0 while the ablated component's run of that
    seed diverged: the component's `DivergedRun` explains its own gap, not the reference's, so
    the section is blocked; a reference run that diverged before its mark explains it, one that
    had reached its mark does not. Before, any `DivergedRun` of the seed in W5 explained both."""
    root = copy(recorded, tmp_path)
    fix_comparisons(monkeypatch, build(root))
    w5 = root / "results" / "w5"
    reference = next(w5.glob("identity/ebt/seed*.json"))
    seed = int(reference.stem.removeprefix("seed"))
    (component,) = FAST.w5_components[Family.EBT]
    ablated = w5 / component / "ebt" / reference.name
    record = read_record(ablated, AblationResult)
    reference.unlink()
    write_record(ablated, diverged_from(record, "w5", "ebt", seed, {"component": component}, []))
    section = build(root)["sections"]["w5_ebt"]
    assert "stage w5 incomplete" in section["family"]["no_verdict"]
    assert {
        "stage": "w5",
        "family": "ebt",
        "seed": seed,
        "mark": None,
        "run": "identity",
    } in section["missing"]
    reached = [f"w5/identity/ebt/{reference.name}"]
    write_record(reference, diverged_from(record, "w5", "ebt", seed, {"component": "identity"},
                                          reached))  # fmt: skip
    assert "stage w5 incomplete" in build(root)["sections"]["w5_ebt"]["family"]["no_verdict"]
    write_record(reference, diverged_from(record, "w5", "ebt", seed, {"component": "identity"},
                                          []))  # fmt: skip
    section = build(root)["sections"]["w5_ebt"]
    assert section["missing"] == [] and "stage w5 incomplete" not in section["family"]["no_verdict"]


def test_item_10_names_the_evaluated_count_of_the_configuration(recorded, tmp_path):
    """Item 10's table names `families.evaluated_steps` of the configuration the report reads: a
    configuration whose EBT trains up to 3 steps gives 3, not TEXT_STEPS_MAX (4), the value the
    table held before it was taken from the protocol."""
    from equipoise.config import TEXT_STEPS_MAX

    root = copy(recorded, tmp_path)
    inputs = text8_report.load(root / "results", root / "pilot" / "pilot.json", "fast")
    three = replace(FAST, thinking=replace(FAST.thinking, steps_max=3))
    assert evaluated_steps(three.thinking) == 3 != TEXT_STEPS_MAX
    section = text8_sections.item10(replace(inputs, protocol=three),
                                    report_config.FAST_REPORT.questions["item10"])  # fmt: skip
    rows = section.tables["mean test BPC and evaluation FLOPs by step count"]
    final_rows = [r for r in rows if r["evaluation_flops"] is None]
    assert final_rows and {r["steps"] for r in final_rows} == {3}


def test_the_report_refuses_records_of_more_than_one_platform(recorded, tmp_path):
    """One C4 record made on a GPU among records of the CPU: the report refuses the set, naming
    both records (`report_records.check_one_platform`); before, the platforms were not
    compared."""
    root = copy(recorded, tmp_path)
    path = next((root / "results" / "c4").rglob("mark-*.json"))
    payload = json.loads(path.read_text())
    payload["runtime"] = {**payload["runtime"], "device": "cuda",
                          "device_settings": stages.CUDA_SETTINGS}  # fmt: skip
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match=rf"more than one platform \(.*{path.name}"):
        build(root)


def test_the_report_refuses_final_records_of_another_candidate_than_the_pilots(recorded, tmp_path):
    """The pilot ran on other tuned choices than `final` trained with: the report refuses
    (`report_records.check_final_candidates`); before, the pilot's candidates were not read."""
    root = copy(recorded, tmp_path)
    pilot_path = root / "pilot" / "pilot.json"
    payload = json.loads(pilot_path.read_text())
    payload["candidates"]["ebt"] = {**payload["candidates"]["ebt"], "learning_rate": 0.123}
    pilot_path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match=r"final/ebt/seed\d+/.* another ebt candidate"):
        build(root)
