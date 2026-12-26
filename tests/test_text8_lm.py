"""The v1.1 text8 stages on the fast tier on the CPU: tune, final, warmup-robustness and pilot
(method.md section 23; design.md section 4.9, items 7 and 28)."""

import dataclasses
import hashlib
import io
import itertools
import json
import math
import os
import re
import shutil
import sys
import tarfile
import time
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from equipoise.compute import flops as flop_counts
from equipoise.config import Family
from equipoise.experiments import (
    ablations,
    cli,
    pilot,
    report_config,
    selection_v11,
    text8_common,
    text8_eval,
    text8_lm,
    text8_pilot,
    text8_setup,
    training_stages,
    tuning,
)
from equipoise.experiments.evaluation_config import FAST_EVALUATION, FULL_EVALUATION
from equipoise.experiments.protocol_config import FAST, FAST_STEP_FLOPS, FULL
from equipoise.experiments.records_evaluation import (
    EntropyTargetRecord,
    EvaluationExcluded,
    GenerationPoint,
)
from equipoise.experiments.records_pilot import PilotReport, PilotRun
from equipoise.experiments.records_v11 import (
    C7Initial,
    C7Result,
    DivergedRun,
    MarkResult,
    Stamp,
    SubsetResult,
    TrialResult,
    TuningChoice,
    list_records,
    read_any,
    read_record,
    write_record,
)
from equipoise.experiments.runner import StaleResultsError
from equipoise.fingerprint import code_fingerprint, fingerprint_files
from equipoise.inference import sampling
from equipoise.results import write_json
from equipoise.runtime import device as device_module
from equipoise.runtime.seeding import make_generator, seed_everything
from equipoise.tasks import text8
from equipoise.tasks.characters import evaluation_windows
from equipoise.tasks.families import ADAPTERS
from equipoise.training import engine
from equipoise.training.convergence import late_curve_noise
from equipoise.training.log import RunLog
from equipoise.training.warmup import decide_warmup
from support import CPU, fast_text8_splits

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = list(Family)
SPLITS, DATA = fast_text8_splits()
STAMP = Stamp("f", "d", {}, {})


def paths(root: Path) -> cli.RunPaths:
    return cli.RunPaths(root / "results", root / "checkpoints")


def run(stage, root, data=None, protocol=FAST, seeds=None, evaluation=FAST_EVALUATION, **options):
    """`stage` run by its entry module: the pilot by `text8_pilot` (its run set is fixed, so it
    takes no seeds), the evaluation stages by `text8_eval`, the training stages by `text8_lm`."""
    data = data if data is not None else (SPLITS if stage in ("tune", "pilot") else DATA)
    if stage not in ("tune", "pilot"):  # a stage that reads the test split needs the pilot's
        options.setdefault("pilot_report", root / "pilot" / "pilot.json")
    if stage == "pilot":
        assert seeds is None
        return text8_pilot.execute(
            protocol, evaluation, data, CPU, paths(root), repository=ROOT, **options
        )
    if stage in text8_eval.EVALUATION_STAGES:
        return text8_eval.execute(
            stage, protocol, evaluation, data, CPU, FAMILIES, seeds, paths(root), **options
        )
    return text8_lm.execute(stage, protocol, data, CPU, FAMILIES, seeds, paths(root), **options)


@pytest.fixture(scope="module")
def tuned(tmp_path_factory) -> Path:
    """A directory where `tune` and then the pilot (its pooled report in pilot/pilot.json) have
    completed for both families: the D-order, without which no stage reads the test split."""
    root = tmp_path_factory.mktemp("tuned")
    assert run("tune", root)
    assert run("pilot", root, sealed=root.parent / "tuned-sealed",
               pilot_report=root / "pilot" / "pilot.json")  # fmt: skip
    return root


def copy_results(source: Path, root: Path) -> None:
    """The results and the pilot's report of `source` into `root`."""
    shutil.copytree(source / "results", root / "results")
    shutil.copytree(source / "pilot", root / "pilot")


def copy_of(tuned: Path, tmp_path: Path) -> Path:
    root = tmp_path / "run"
    copy_results(tuned, root)
    return root


def restamp_pilot(root: Path, protocol=FAST, evaluation=FAST_EVALUATION) -> None:
    """The pilot's report in `root` as a pilot rerun now would stamp it: of the tuned choices in
    `root` (their training fingerprint and candidates) and of `protocol`'s values, for a test of a
    check that comes after the D-order's."""
    path = root / "pilot" / "pilot.json"
    values, _ = text8_common.stage_values("pilot", protocol, evaluation)
    recorded = read_record(path, PilotReport)
    choices = {f: read_record(root / "results" / "tune" / str(f) / "choice.json", TuningChoice)
               for f in FAMILIES}  # fmt: skip
    training = {choice.code_fingerprint for choice in choices.values()}.pop()
    candidates = {str(f): choice.chosen for f, choice in choices.items()}
    write_record(path, replace(recorded, training_fingerprint=training, candidates=candidates,
                               protocol=values))  # fmt: skip


def files(directory: Path) -> dict[str, bytes]:
    return {
        p.relative_to(directory).as_posix(): p.read_bytes()
        for p in sorted(directory.rglob("*"))
        if p.is_file()
    }


# Every stage on the fast tier


def test_tune_spends_the_same_budget_for_both_families(tuned):
    for family in FAMILIES:
        choice = read_record(tuned / "results" / "tune" / str(family) / "choice.json", TuningChoice)
        assert (choice.budget, choice.reserve) == (FAST.trial_total, FAST.trial_reserve)
        assert choice.trials_spent <= choice.budget
        assert (
            choice.trials_spent - choice.edge_trials_spent == FAST.trial_total - FAST.trial_reserve
        )
        assert choice.scores[choice.chosen_trial] == min(s for s in choice.scores if s is not None)
        trials = [
            read_record(tuned / "results" / "tune" / str(family) / f"trial-{i}.json", TrialResult)
            for i in range(choice.trials_spent)
        ]
        assert [t.edge_rule for t in trials].count(True) == choice.edge_trials_spent
        assert all(t.seeds == [500] for t in trials)  # the TUNING range


def test_final_records_every_cooled_down_mark_with_validation_and_test(tuned, tmp_path):
    root = copy_of(tuned, tmp_path)
    assert run("final", root)
    for family in FAMILIES:
        for seed in (0, 1):
            for mark, flops in enumerate(FAST.marks):
                path = (
                    root / "results" / "final" / str(family) / f"seed{seed}" / f"mark-{mark}.json"
                )
                record = read_record(path, MarkResult)
                assert record.flops_reached <= flops == record.mark_flops
                assert record.validation_bpc > 0 and record.test_bpc > 0
            log = RunLog(root / "checkpoints" / "final" / str(family) / f"seed{seed}" / "log.jsonl")
            first = log.first()
            assert first.warmup_floor_over_ceiling and not first.warmup_exempt
            assert first.warmup_steps == FAST.warmup_steps


def test_the_warmup_robustness_runs_are_exempt_and_say_so(tuned, tmp_path):
    root = copy_of(tuned, tmp_path)
    assert run("warmup-robustness", root)
    for steps in (FAST.warmup_steps // 2, FAST.warmup_steps * 2):
        for family in FAMILIES:
            directory = root / "checkpoints" / "warmup-robustness" / f"warmup-{steps}"
            first = RunLog(directory / str(family) / "seed0" / "log.jsonl").first()
            assert first.warmup_exempt and first.warmup_steps == steps
            assert not first.warmup_floor_over_ceiling


# --max-hours


class Clock:
    """A clock that advances one second at every reading."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        self.now += 1.0
        return self.now


def final_results(root: Path) -> dict:
    """The records of `final` by path, each without its runtime: the wall-clock time of a run
    stopped and resumed differs from that of the same run uninterrupted, every result field
    must not. Each mark record holds its runtime, with a wall time."""
    found = {}
    for path in sorted((root / "results" / "final").rglob("*.json")):
        record = json.loads(path.read_text())
        runtime = record.pop("runtime", None)
        assert runtime["wall_seconds"] > 0 if path.name.startswith("mark-") else runtime is None
        found[path.relative_to(root).as_posix()] = record
    return found


def mark_states(root: Path) -> dict:
    return {
        path.relative_to(root).as_posix(): engine.read_state(path)["module"]
        for path in sorted((root / "checkpoints" / "final").rglob("mark-*.pt"))
    }


def test_max_hours_stops_and_the_same_command_resumes_to_the_uninterrupted_result(tuned, tmp_path):
    whole = copy_of(tuned, tmp_path / "whole")
    assert run("final", whole, clock=Clock())
    parts = copy_of(tuned, tmp_path / "parts")
    calls = 0
    while not run("final", parts, max_hours=150 / 3600, clock=Clock()):
        calls += 1
        assert calls < 50
    assert calls >= 2  # stopped at least twice, inside a run
    assert final_results(parts) == final_results(whole)
    whole_states, part_states = mark_states(whole), mark_states(parts)
    assert whole_states.keys() == part_states.keys()
    for name, state in whole_states.items():
        for key, value in state.items():
            assert torch.equal(value, part_states[name][key]), (name, key)


# The full tier


def test_the_full_tier_refuses_while_a_value_is_open_naming_every_one(tmp_path):
    for stage, fields in (
        (
            "final",
            [
                "model",
                "effective_batch",
                "marks",
                "warmup_steps",
                "confirmatory_seeds",
                "trial_axes",
                "tuning_characters",
            ],
        ),
        ("pilot", ["pilot_seeds", "late_curve_windows", "temperature_grid", "prompt"]),
        ("tune", ["trial_axes", "trial_total", "scoring_mark", "tuning_characters"]),
    ):
        with pytest.raises(ValueError, match="still open at the full tier") as refused:
            pilot = {"sealed": tmp_path / "sealed", "pilot_report": tmp_path / "p.json"}
            run(stage, tmp_path, protocol=FULL, evaluation=FULL_EVALUATION,
                **(pilot if stage == "pilot" else {}))  # fmt: skip
        message = str(refused.value)
        for field in fields:
            assert f"{field} (design.md section 4.9, item" in message
    assert not tmp_path.joinpath("results").exists()


# The pilot


@pytest.fixture(scope="module")
def piloted(tuned, tmp_path_factory):
    """The pilot after `tune`, with its console output and the files outside the sealed
    directory before and after it."""
    root = tmp_path_factory.mktemp("piloted")
    shutil.copytree(tuned / "results", root / "results")
    sealed, report = root / "sealed", root / "report" / "pilot.json"
    before = files(root / "results")
    stream = io.StringIO()
    stdout, sys.stdout = sys.stdout, stream
    try:
        assert run("pilot", root, sealed=sealed, pilot_report=report)
    finally:
        sys.stdout = stdout
    return root, sealed, report, before, stream.getvalue()


def test_the_pilot_writes_only_pooled_numbers_outside_the_sealed_directory(piloted):
    root, sealed, report, before, _ = piloted
    assert files(root / "results") == before
    outside = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    outside = {p for p in outside if not p.startswith(("sealed/", "results/"))}
    assert outside == {"report/pilot.json", "sealed.tar"}
    record = read_record(report, PilotReport)
    assert record.seeds == [900, 901] and record.families == ["autoregressive", "ebt"]
    # Outside the run set, the parameter counts of design.md section 4.1, the protocol values
    # and the tuned candidates the pilot ran on (keyed by family; inputs of the pilot, read from
    # `tune`'s records), which no run determines, nothing names a family.
    payload = json.loads(report.read_text())
    counts = payload.pop("parameters")
    payload.pop("families")
    assert set(payload.pop("candidates")) == {str(f) for f in FAMILIES}
    assert payload.pop("protocol") == FAST.values("pilot") | FAST_EVALUATION.values("pilot")
    assert payload.pop("protocol_sha256") == {"training": None, "evaluation": None}
    text = json.dumps(payload)
    for family in FAMILIES:
        assert str(family) not in text
    check = text8_setup.check_parameters(FAST, STAMP)
    assert counts["ratio"] == check.ratio
    assert counts["ebt_parameters"] == check.ebt_parameters
    assert set(record.metrics) == set(FAST_EVALUATION.pilot_metrics)
    assert all(set(value) == {"pooled_sd", "runs"} for value in record.metrics.values())
    assert record.runs == 2 * FAST_EVALUATION.pilot_seeds
    assert record.script_sha256 == text8_pilot.script_sha256()
    assert record.code_fingerprint == code_fingerprint("text8_pilot")
    # The exact keys of every item of both curves.
    quantities = {"entropy", "ngram_divergence", "ncd"}
    grid = [point["temperature"] for point in record.entropy_curve]
    assert grid == list(FAST_EVALUATION.temperature_grid)
    for point in record.entropy_curve:
        assert set(point) == {"temperature"} | quantities
        assert all(set(point[q]) == {"mean", "pooled_sd", "runs"} for q in quantities)
    assert set(record.late_curve_noise) == {"without_cooldown", "with_cooldown"}
    for items in record.late_curve_noise.values():
        assert [item["window"] for item in items] == list(FAST_EVALUATION.late_curve_windows)
        assert all(set(item) == {"window", "pooled_sd", "runs"} for item in items)
    # Both late-curve kinds recomputed from the sealed run records.
    runs = [read_record(path, PilotRun) for path in sorted(sealed.rglob(pilot.RUN_FILE))]
    assert len(runs) == record.runs
    for kind, curve in (("without_cooldown", "trunk_curve"), ("with_cooldown", "cooled_curve")):
        expected = late_curve_noise(
            [getattr(run, curve) for run in runs], FAST_EVALUATION.late_curve_windows
        )
        assert record.late_curve_noise[kind] == [
            {"window": e.window, "pooled_sd": e.pooled.value, "runs": e.pooled.runs}
            for e in expected
        ]
    assert runs[0].trunk_curve != runs[0].cooled_curve


def test_the_console_of_the_pilot_shows_step_flops_and_time_only(piloted):
    _, sealed, report, _, output = piloted
    allowed = (
        r"\d\d:\d\d:\d\d pilot run [1-4]: step \d+, [0-9.e+]+ training FLOPs, \d+ s",
        r"\d\d:\d\d:\d\d pilot: 4 of 4 runs done, 0 diverged",
        rf"\d\d:\d\d:\d\d pilot: archive {re.escape(str(sealed))}\.tar, SHA-256 "
        rf"[0-9a-f]{{64}}; pooled outputs in {re.escape(str(report))}",
        rf"\d\d:\d\d:\d\d {re.escape(pilot.SEALED_WARNING)}",
        rf"\d\d:\d\d:\d\d Delete the working directory {re.escape(str(sealed))} without "
        r"opening it; the code deletes nothing\.",
    )
    lines = output.strip().splitlines()
    assert lines
    for line in lines:
        assert any(re.fullmatch(pattern, line) for pattern in allowed), line
        assert not any(str(family) in line for family in FAMILIES), line


def test_the_engine_reports_progress_with_step_flops_and_wall_time_only(tmp_path):
    """The progress hook receives exactly the step, the FLOPs and the wall time of each step
    record, so no loss or metric can reach a status line through it."""
    calls = []
    candidate = {"learning_rate": 1e-2, "step_size": 0.5}
    spec = text8_setup.RunSpec(
        "final", Family.EBT, candidate, 0, tmp_path / "run", FAST.marks[:1], SPLITS.train,
        text8_setup.warmup_decision(FAST),
    )  # fmt: skip
    setup, _ = text8_setup.build_run(
        FAST, spec, SPLITS.vocabulary, SPLITS.validation, "d", "f", CPU, Clock(),
        lambda *values: calls.append(values),
    )  # fmt: skip
    settings = replace(text8_setup.engine_settings(FAST, Family.EBT, None), max_steps=3)
    engine.train_to_marks(setup, settings)
    steps = [r for r in setup.log.records() if r.kind == "step"]
    assert len(steps) == 3
    assert calls == [(r.step, r.flops, r.wall_seconds) for r in steps]


def test_the_archive_is_deterministic_and_holds_logs_and_records_only(piloted, tmp_path):
    _, sealed, report, _, _ = piloted
    archive = pilot.archive_path(sealed)
    record = read_record(report, PilotReport)
    names = [p.name for p in sorted((sealed / "runs").iterdir())]
    again = tmp_path / "again.tar"
    assert pilot.pack(sealed, names, again) == (record.archive_sha256, record.archive_bytes)
    assert again.read_bytes() == archive.read_bytes()
    with tarfile.open(archive) as packed:
        members = packed.getmembers()
    assert [m.name for m in members] == sorted(m.name for m in members)
    assert {Path(m.name).name for m in members} == {"log.jsonl", pilot.RUN_FILE}
    assert all((m.mtime, m.uid, m.gid, m.uname, m.gname, m.mode) == (0, 0, 0, "", "", 0o644)
               for m in members)  # fmt: skip
    assert len(members) == 2 * 2 * FAST_EVALUATION.pilot_seeds


def test_the_sealed_directory_lies_outside_the_repository_and_the_results(tmp_path):
    for inside in (ROOT / "results" / "pilot", ROOT / "sealed", ROOT):
        with pytest.raises(ValueError, match="inside the repository"):
            pilot.sealed_directory(inside, ROOT)
    with pytest.raises(ValueError, match="under results/"):
        pilot.sealed_directory(ROOT / "results" / "v1.1-stage1" / "x", ROOT)
    # A results directory reached through a link of the test's own directory.
    results = tmp_path / "out"
    results.mkdir()
    (tmp_path / "link").symlink_to(results, target_is_directory=True)
    for path in (results / "sealed", tmp_path / "link" / "sealed"):
        with pytest.raises(ValueError, match="inside the results directory"):
            pilot.sealed_directory(path, ROOT, (tmp_path / "other", results))
    sealed = pilot.sealed_directory(tmp_path / "sealed", ROOT, (results,))
    assert sealed == (tmp_path / "sealed").resolve()


OTHER_CASE = ROOT.parent / ROOT.name.upper()
CASE_INSENSITIVE = OTHER_CASE.exists() and os.path.samefile(OTHER_CASE, ROOT)
"""Whether the file system of the repository ignores letter case (macOS by default; not Linux)."""


@pytest.mark.skipif(not CASE_INSENSITIVE, reason="the file system is case-sensitive")
def test_the_sealed_directory_is_refused_in_the_repository_spelled_in_other_case():
    """The repository spelled in other letter case, on a case-insensitive file system: the same
    directory by os.path.samefile, though not by its resolved path."""
    assert not OTHER_CASE.resolve().is_relative_to(ROOT)
    with pytest.raises(ValueError, match="inside the repository"):
        pilot.sealed_directory(OTHER_CASE / "sealed", ROOT)


def test_execute_refuses_a_sealed_directory_inside_the_results_before_any_work(tuned, tmp_path):
    root = copy_of(tuned, tmp_path)
    before = files(root)
    with pytest.raises(ValueError, match="inside the results directory"):
        run("pilot", root, sealed=root / "results" / "sealed", pilot_report=tmp_path / "p.json")
    with pytest.raises(ValueError, match="inside the results directory"):
        run("pilot", root, sealed=root / "results" / "tune" / "s", pilot_report=tmp_path / "p.json")
    assert files(root) == before


def test_the_pilot_refuses_minimum_effect_sources_it_does_not_measure_before_any_run(
    tuned, tmp_path
):
    """Item 1 (owner, 2026-11-29): every minimum-effect source of the tier's rule configuration
    is one of the pilot's metrics, measured at the knob it assumes (the divergences at knob 1);
    otherwise the pilot refuses before any run. The full tier's files satisfy it."""
    report_config.check_minimum_effect_sources(
        report_config.FULL_REPORT, FULL_EVALUATION.pilot_metrics, FULL_EVALUATION.pilot_knob
    )
    assert FULL_EVALUATION.pilot_metrics == ("validation_bpc", "ngram_divergence", "ncd")
    assert FULL_EVALUATION.pilot_knob == 1
    root = copy_of(tuned, tmp_path)
    before = files(root)
    sealed = tmp_path / "sealed"
    for changed, message in (
        ({"pilot_metrics": ("validation_bpc", "ngram_divergence")}, "does not measure"),
        ({"pilot_knob": 2}, "measured at knob 2, not at knob 1"),
    ):
        evaluation = replace(FAST_EVALUATION, **changed)
        with pytest.raises(ValueError, match=message):
            run("pilot", root, evaluation=evaluation, sealed=sealed,
                pilot_report=tmp_path / "p.json")  # fmt: skip
        assert files(root) == before
        assert not sealed.exists() or not any(sealed.rglob("*.jsonl"))  # no run started


def test_the_pilot_compares_its_samples_with_windows_of_the_validation_split(
    tuned, tmp_path, monkeypatch
):
    """Item 8: the pilot's held-out rows are random non-overlapping windows of the validation
    split (it never reads the test split), as many as the samples (`sample_count`), of the sample
    length."""
    calls = []
    original = pilot.reference_windows

    def spy(tokens, rows, length, *args, **kwargs):
        calls.append((len(tokens), rows, length))
        return original(tokens, rows, length, *args, **kwargs)

    monkeypatch.setattr(pilot, "reference_windows", spy)
    root = copy_of(tuned, tmp_path)
    assert run("pilot", root, sealed=tmp_path / "sealed", pilot_report=tmp_path / "p.json")
    validation = len(SPLITS.validation)
    rows, length = FAST_EVALUATION.sample_count, FAST_EVALUATION.sample_length
    assert calls and set(calls) == {(validation, rows, length)}


def test_the_pilot_report_goes_under_the_date_and_the_tier():
    assert text8_pilot.default_report("fast") == (
        Path("results/v1.1-stage1") / text8_common.today() / "fast" / "pilot.json"
    )


def test_an_invocation_cut_inside_the_set_does_not_tell_how_many_runs_diverged(
    tuned, tmp_path, monkeypatch
):
    """The runs are ordered family by family, so a divergence count printed before the whole set
    is finished would tell which family diverges: it is reported only with the pooled outputs,
    once every run is done."""
    root, sealed = copy_of(tuned, tmp_path), tmp_path / "sealed"
    first = pilot.RunSet(tuple(Family), (0,)).runs[0][0]  # the family the set starts with
    nan_gradient_where(monkeypatch, lambda s: s.family is first)
    lines = []
    while True:
        stream = io.StringIO()
        stdout, sys.stdout = sys.stdout, stream
        try:
            complete = run("pilot", root, sealed=sealed, pilot_report=tmp_path / "p.json",
                           max_hours=60 / 3600, clock=Clock())  # fmt: skip
        finally:
            sys.stdout = stdout
        lines += [line for line in stream.getvalue().splitlines() if " pilot: " in line]
        if complete:
            break
        (line,) = [line for line in stream.getvalue().splitlines() if " runs done" in line]
        assert "diverged" not in line
        assert len(lines) < 200
    assert any(" 2 of 4 runs done" in line for line in lines)  # cut after the first family
    (last,) = [line for line in lines if " 4 of 4 runs done" in line]
    assert last.endswith(" pilot: 4 of 4 runs done, 2 diverged")


def test_a_pilot_invocation_runs_part_of_the_set_and_the_outputs_wait_for_the_whole_set(
    tuned, tmp_path
):
    """A1: each invocation runs what fits in --max-hours into the same sealed directory and
    reports only how many runs are done; pilot.json and the archive are written once the whole
    set is finished, by a later invocation."""
    root = copy_of(tuned, tmp_path)
    sealed, report = tmp_path / "sealed", tmp_path / "report" / "pilot.json"
    counts = []
    while True:
        stream = io.StringIO()
        stdout, sys.stdout = sys.stdout, stream
        try:
            complete = run("pilot", root, sealed=sealed, pilot_report=report,
                           max_hours=400 / 3600, clock=Clock())  # fmt: skip
        finally:
            sys.stdout = stdout
        if complete:
            break
        assert not report.exists() and not pilot.archive_path(sealed).exists()
        done = len(list(sealed.rglob(pilot.RUN_FILE)))
        # The one line about the runs: how many are done; how many diverged waits for the whole
        # set, since the runs are ordered family by family.
        (line,) = [line for line in stream.getvalue().splitlines() if " pilot: " in line]
        assert line.endswith(f" pilot: {done} of 4 runs done")
        # No run starts after the one that was cut.
        assert len(list((sealed / "runs").iterdir())) <= done + 1
        assert not any(str(family) in stream.getvalue() for family in FAMILIES)
        counts.append(done)
        assert len(counts) < 50
    assert any(0 < done < 4 for done in counts)  # an invocation ended with part of the set
    record = read_record(report, PilotReport)
    assert record.runs == 4
    # The pooled outputs equal those of an uninterrupted pilot (the logs, and so the archive,
    # hold the paths and the times of each run).
    whole = read_record(piloted_report(tuned, tmp_path), PilotReport)
    for name in ("metrics", "late_curve_noise", "entropy_curve", "seeds", "families"):
        assert getattr(record, name) == getattr(whole, name), name


def piloted_report(tuned: Path, tmp_path: Path) -> Path:
    """The pilot.json of an uninterrupted pilot after `tune`."""
    root = copy_of(tuned, tmp_path / "whole")
    report = tmp_path / "whole" / "report" / "pilot.json"
    assert run("pilot", root, sealed=tmp_path / "whole" / "sealed", pilot_report=report)
    return report


def test_the_pilot_refuses_models_and_seeds_before_any_work(tmp_path, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("work started")

    monkeypatch.setattr(text8_pilot, "execute", refuse)
    monkeypatch.setattr(text8_pilot, "load", refuse)
    for option in (["--models", "ebt"], ["--seeds", "900"]):
        monkeypatch.setattr(sys, "argv", [
            "text8_pilot", "--stage", "pilot", "--tier", "fast", "--device", "cpu", "--sealed",
            str(tmp_path / "sealed"), *option,
        ])  # fmt: skip
        with pytest.raises(SystemExit) as exit_code:
            text8_pilot.main()
        assert exit_code.value.code == 2
    assert not (tmp_path / "sealed").exists()


def test_a_finish_interrupted_after_packing_reruns_when_the_archive_is_the_same(piloted, tmp_path):
    """A4: the archive exists and pilot.json does not; packing again gives the same archive, so
    the rerun writes pilot.json. A run record changed since gives another archive: refused."""
    root, _, report, _, _ = piloted
    copy = tmp_path / "copy"
    shutil.copytree(root, copy)
    archive = pilot.archive_path(copy / "sealed")
    packed = archive.read_bytes()
    again = copy / "again" / "pilot.json"
    assert run("pilot", copy, sealed=copy / "sealed", pilot_report=again)
    assert archive.read_bytes() == packed
    assert read_record(again, PilotReport) == read_record(report, PilotReport)
    changed = sorted((copy / "sealed").rglob(pilot.RUN_FILE))[0]
    metrics = dict.fromkeys(FAST_EVALUATION.pilot_metrics, 1.0)
    write_record(changed, replace(read_record(changed, PilotRun), metrics=metrics))
    with pytest.raises(ValueError, match="exists with other contents"):
        run("pilot", copy, sealed=copy / "sealed", pilot_report=copy / "third" / "pilot.json")
    assert archive.read_bytes() == packed and not (copy / "third").exists()


def test_the_pilot_refuses_a_late_curve_window_without_a_validation_before_its_start(
    tuned, tmp_path
):
    """A6: with a validation every 2 steps, the first may come at 2 C FLOPs and the last trunk
    validation as early as 0.75 · 12 C − 3 C = 6 C; a window of 0.9 starts at 0.6 C."""
    root = copy_of(tuned, tmp_path)
    late = replace(FAST_EVALUATION, late_curve_windows=(0.5, 0.9))
    with pytest.raises(ValueError, match=r"late-curve window 0\.9 may have no validation"):
        run("pilot", root, evaluation=late, sealed=tmp_path / "sealed",
            pilot_report=tmp_path / "p.json")  # fmt: skip
    assert not (tmp_path / "sealed").exists()


def test_the_pilot_has_no_test_split_and_never_loads_one(tuned, tmp_path, monkeypatch):
    assert not hasattr(SPLITS, "test")
    assert {f.name for f in text8.TrainingSplits.__dataclass_fields__.values()} == {
        "vocabulary", "train", "validation", "sha256",
    }  # fmt: skip
    with pytest.raises(TypeError, match="never the test split"):
        run("pilot", copy_of(tuned, tmp_path / "a"), data=DATA, sealed=tmp_path / "s1",
            pilot_report=tmp_path / "r1.json")  # fmt: skip
    if not (ROOT / "data" / "text8" / text8.TEXT8_FILE).exists():
        pytest.skip("data/text8 not downloaded: the command line is checked where it is")

    def refuse(*args, **kwargs):
        raise AssertionError("the pilot called the loader that returns the test split")

    monkeypatch.setattr(text8_common, "load_text8", refuse)
    monkeypatch.setattr(text8, "load_text8", refuse)
    output = copy_of(tuned, tmp_path / "b")
    shutil.move(output / "results", output / "out")
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(sys, "argv", [
        "text8_pilot", "--stage", "pilot", "--tier", "fast", "--device", "cpu", "--output",
        str(output / "out"), "--sealed", str(tmp_path / "sealed"),
    ])  # fmt: skip
    with pytest.raises(SystemExit) as exit_code:
        text8_pilot.main()
    assert exit_code.value.code == 0
    assert (output / "out" / "pilot.json").exists()


def test_the_pilot_refuses_before_tuning_is_complete(tmp_path):
    with pytest.raises(ValueError, match="tune is not complete"):
        run("pilot", tmp_path, sealed=tmp_path / "sealed", pilot_report=tmp_path / "p.json")
    assert not (tmp_path / "sealed").exists()


# Seeds


@pytest.mark.parametrize(
    ("stage", "seeds"), [("final", [0, 900]), ("warmup-robustness", [550]), ("c4", [950])]
)
def test_every_stage_refuses_seeds_outside_its_range_before_any_work(tuned, tmp_path, stage, seeds):
    root = copy_of(tuned, tmp_path)
    before = files(root)
    with pytest.raises(ValueError, match=f"the stage {stage} runs seeds in"):
        run(stage, root, seeds=seeds)
    with pytest.raises(ValueError, match=r"the seeds \[1\] are given more than once"):
        run(stage, root, seeds=[0, 1, 1])
    assert files(root) == before
    with pytest.raises(ValueError, match="no --seeds"):
        run("tune", root, seeds=[500])
    with pytest.raises(ValueError, match="no --seeds"):
        text8_common.checked_seeds("pilot", FAST, [900], FAST_EVALUATION)


# The warm-up rule


def test_the_warmup_rule_has_a_floor_a_ceiling_and_records_floor_over_ceiling():
    # floor 2000 (β2 = 0.999); ceiling ⌊0.2 · 100 000 / 10⌋ = 2 000 at a mark of 100 000 FLOPs
    with pytest.raises(ValueError, match="below the floor 2 / \\(1 - β2\\) = 2000"):
        decide_warmup(1999, 0.999, 100_000, 10)
    with pytest.raises(ValueError, match="exceeds the ceiling of 2000 steps"):
        decide_warmup(2001, 0.999, 100_000, 10)
    inside = decide_warmup(2000, 0.999, 100_000, 10)
    assert (inside.floor, inside.ceiling, inside.floor_over_ceiling) == (2000, 2000, False)
    # floor over ceiling: W equal to the floor stands and is recorded; above it is refused
    small = decide_warmup(2000, 0.999, 50_000, 10)
    assert (small.ceiling, small.floor_over_ceiling, small.warmup_steps) == (1000, True, 2000)
    with pytest.raises(ValueError, match="exceeds the ceiling of 1000 steps"):
        decide_warmup(2001, 0.999, 50_000, 10)
    # the ceiling counts the fewest steps the EBT can take: ⌊0.2 · 99 999 / 10⌋ = 1999
    assert decide_warmup(2000, 0.999, 99_999, 10).floor_over_ceiling
    exempt = decide_warmup(1000, 0.999, 100_000, 10, exempt=True)
    assert exempt.exempt and not exempt.floor_over_ceiling


def test_a_stage_refuses_a_warmup_below_the_floor_before_any_work(tuned, tmp_path):
    root = copy_of(tuned, tmp_path)
    before = files(root)
    with pytest.raises(ValueError, match="below the floor"):
        run("final", root, protocol=replace(FAST, warmup_steps=FAST.warmup_steps - 1))
    assert files(root) == before


# The trial budget


def test_unequal_trial_spaces_are_refused_before_any_trial(tmp_path):
    axes = {**FAST.trial_axes, Family.EBT: {"learning_rate": (3e-3, 1e-2), "step_size": (0.5, 1.0)}}
    with pytest.raises(ValueError, match="every family declares total - reserve = 2 trials"):
        run("tune", tmp_path, protocol=replace(FAST, trial_axes=axes))
    assert not (tmp_path / "checkpoints").exists()
    with pytest.raises(ValueError, match="a reserve of 3 in a total of 3"):
        tuning.check_budget({}, 3, 3)


def test_the_edge_rule_spends_the_reserve_and_never_more_than_the_total(tmp_path, monkeypatch):
    """Every trial's score falls with the learning rate and the step size, so the best always
    lies on the upper edge of every axis: the reserve is spent, one value beyond an edge each
    time, in the declared axis order, and the total is never exceeded, even when more axes lie
    on an edge than the reserve holds."""

    def trial(context, family, index, candidate, is_edge, *args):
        score = 1.0 / candidate["learning_rate"] - candidate.get("step_size", 0)
        return TrialResult(str(family), index, candidate, is_edge, [500], [score], score, [0],
                           {}, *STAMP.fields())  # fmt: skip

    monkeypatch.setattr(tuning, "run_trial", trial)
    axes = {Family.AUTOREGRESSIVE: {"learning_rate": (1e-3, 2e-3, 4e-3, 8e-3)},
            Family.EBT: {"learning_rate": (1e-3, 2e-3), "step_size": (0.5, 1.0)}}  # fmt: skip
    for total, reserve, chosen in ((6, 2, 4e-3), (5, 1, 4e-3)):
        protocol = replace(FAST, trial_total=total, trial_reserve=reserve, trial_axes=axes)
        context = text8_setup.StageContext(
            protocol, SPLITS.vocabulary, SPLITS.validation, "d", "f", CPU, None, None,
            text8_setup.warmup_decision(protocol),
        )  # fmt: skip
        for family in FAMILIES:
            declared = ADAPTERS[family].trial_space(axes[family])
            choice = tuning.tune_family(
                context, family, declared, [500], tmp_path, tmp_path, SPLITS.train
            )
            assert (choice.trials_spent, choice.edge_trials_spent) == (total, reserve)
        declared = ADAPTERS[Family.EBT].trial_space(axes[Family.EBT])
        ebt = tuning.tune_family(
            context, Family.EBT, declared, [500], tmp_path, tmp_path, SPLITS.train
        )
        assert ebt.chosen == {"learning_rate": chosen, "step_size": 1.0}


# The pooled late-curve noise


def test_the_late_curve_noise_pools_the_statistic_of_the_rule_without_labels():
    from equipoise.statistics import blinded_pooled_sd
    from equipoise.training.convergence import late_change, not_converged

    curves = [[(1, 3.0), (2, 2.5), (4, 2.0)], [(1, 3.0), (2, 2.0), (4, 1.9)], [(2, 2.2), (4, 2.1)]]
    (noise,) = late_curve_noise(curves, [0.5])
    assert noise.window == 0.5
    changes = [late_change(c, 0.5) for c in curves]
    assert changes == pytest.approx([0.5, 0.1, 0.1])
    assert noise.pooled == blinded_pooled_sd(changes)
    assert not_converged(curves[0], 0.5, 0.4) and not not_converged(curves[1], 0.5, 0.2)


# Records


def test_a_record_with_a_missing_or_extra_field_is_refused(tmp_path):
    record = TrialResult(
        "ebt", 0, {"learning_rate": 1e-3}, False, [500], [1.0], 1.0, [3], {}, *STAMP.fields()
    )
    path = tmp_path / "trial.json"
    write_record(path, record)
    assert read_record(path, TrialResult) == record
    payload = json.loads(path.read_text())
    for changed in ({**payload, "extra": 1}, {k: v for k, v in payload.items() if k != "score"}):
        path.write_text(json.dumps(changed))
        with pytest.raises(ValueError, match="fields differ"):
            read_record(path, TrialResult)
    with pytest.raises(ValueError, match="not a mark record"):
        path.write_text(json.dumps(payload))
        read_record(path, MarkResult)


def test_the_ebt_evaluation_flops_are_those_of_the_passes_predict_makes():
    from equipoise.inference.evaluation import predict_ebt
    from equipoise.tasks.families import ADAPTERS

    windows = text8_setup.evaluation_windows(SPLITS.vocabulary.encode(SPLITS.validation[:100]), 16)
    adapter = ADAPTERS[Family.EBT]
    config = text8_setup.family_config(FAST, Family.EBT, {"learning_rate": 1e-3, "step_size": 0.5})
    built = adapter.build(config, 0, CPU)
    initial = adapter.initial(built, windows, 1)
    cost = predict_ebt(
        built.model, built.loop, windows, initial, config.inference, None, 64, False
    ).cost
    forward, backward, second = flop_counts.ebt_unit_flops(config.model, 16, config.thinking)
    counted = cost.forward * forward + cost.backward * backward + cost.second_order * second
    assert adapter.evaluation_flops(config, len(windows), 16) == counted


# Part 1 fixes: diverged runs, the NCD of the pilot, N and the equal parameters


def nan_gradient_at(monkeypatch, family: Family, seed: int, call: int) -> None:
    """From the `call`-th gradient of the first parameter of the run of `family` and `seed`
    onwards, a NaN in it (a non-finite gradient with a finite loss)."""
    original = text8_setup.build_run

    def build(protocol, spec, *args, **kwargs):
        setup, built = original(protocol, spec, *args, **kwargs)
        if spec.family is family and spec.seed == seed:
            calls = [0]

            def hook(gradient):
                calls[0] += 1
                return gradient * float("nan") if calls[0] >= call else gradient

            next(built.model.parameters()).register_hook(hook)
        return setup, built

    monkeypatch.setattr(text8_setup, "build_run", build)


def test_a_diverged_final_run_leaves_a_typed_record_that_the_listing_counts(
    tuned, tmp_path, monkeypatch
):
    root = copy_of(tuned, tmp_path)
    nan_gradient_at(monkeypatch, Family.EBT, 1, 40)
    assert run("final", root)
    seed1 = root / "results" / "final" / "ebt" / "seed1"
    record = read_record(seed1 / "diverged.json", DivergedRun)
    assert (record.stage, record.family, record.seed) == ("final", "ebt", 1)
    assert "non-finite gradient norm" in record.reason and record.step > 1
    log = RunLog(root / "checkpoints" / "final" / "ebt" / "seed1" / "log.jsonl")
    (divergence,) = [r for r in log.records() if r.kind == "divergence"]
    assert (record.step, record.flops_before) == (divergence.step, divergence.flops)
    assert record.marks_reached == ["final/ebt/seed1/mark-0.json"]
    assert read_record(root / "results" / record.marks_reached[0], MarkResult).mark == 0
    listed = list_records(root / "results" / "final")
    assert sum(isinstance(r, DivergedRun) for r in listed) == 1
    assert sum(isinstance(r, MarkResult) for r in listed) == 2 * 2 * 2 - 1
    before = files(root)
    monkeypatch.undo()
    assert run("final", root)  # the diverged run is not trained again
    assert files(root) == before


FOREIGN_RUNS = {
    "code": lambda first: {**first, "code_fingerprint": "other code"},
    "candidate": lambda first: {**first, "config": {**first["config"], "candidate": "another"}},
    "data": lambda first: {**first, "data_sha256": "other data"},
}
"""How other code, another candidate (another run record) or other data would have left a run:
its log's first line, the run record, differs from the current run's."""
REFUSED_RUN = "move the directory aside"


def nan_gradient_where(monkeypatch, chosen, call: int = 1) -> None:
    """From the `call`-th gradient of its first parameter onwards, a NaN in every run whose spec
    satisfies `chosen` (a non-finite gradient with a finite loss)."""
    original = text8_setup.build_run

    def build(protocol, spec, *args, **kwargs):
        setup, built = original(protocol, spec, *args, **kwargs)
        if chosen(spec):
            calls = [0]

            def hook(gradient):
                calls[0] += 1
                return gradient * float("nan") if calls[0] >= call else gradient

            next(built.model.parameters()).register_hook(hook)
        return setup, built

    monkeypatch.setattr(text8_setup, "build_run", build)


def make_foreign(base: Path, kind: str) -> list[Path]:
    """Every diverged run directory under `base`, its log's first line made foreign
    (`FOREIGN_RUNS`); the directories."""
    directories = sorted(p.parent for p in base.rglob("diverged.json")
                         if (p.parent / "log.jsonl").exists())  # fmt: skip
    for directory in directories:
        log = directory / "log.jsonl"
        first, rest = log.read_text().split("\n", 1)
        log.write_text(json.dumps(FOREIGN_RUNS[kind](json.loads(first))) + "\n" + rest)
    assert directories
    return directories


@pytest.fixture(scope="module")
def diverged_tune(tmp_path_factory) -> Path:
    """`tune` complete, the EBT's trial 0 diverged."""
    root = tmp_path_factory.mktemp("diverged-tune")
    with pytest.MonkeyPatch.context() as patch:
        nan_gradient_where(patch, lambda s: s.family is Family.EBT and
                           s.directory.parent.name == "trial-0")  # fmt: skip
        assert run("tune", root)
    assert (
        read_record(root / "results" / "tune" / "ebt" / "trial-0.json", TrialResult).score is None
    )
    return root


FOREIGN_RECORDS = {
    "code": {"code_fingerprint": "other code"},
    "candidate": {"candidate": {"learning_rate": "another"}},
    "data": {"data_sha256": "other data"},
}
"""The record of a run that other code, another candidate or other data made (`FOREIGN_RUNS`)."""
REFUSED = "move (the directory|it) aside"
"""A refused run (the engine's `check_same_run`) or record (`records_v11.reusable`)."""


def make_records_foreign(paths: list[Path], kind: str) -> None:
    """Each record of `paths` made as other code, another candidate or other data would have
    written it, left in place (`FOREIGN_RECORDS`)."""
    assert paths
    for path in paths:
        payload = json.loads(path.read_text())
        assert set(FOREIGN_RECORDS[kind]) <= set(payload), path
        path.write_text(json.dumps({**payload, **FOREIGN_RECORDS[kind]}))


def refused_in_place(root: Path, stage: str, **options) -> None:
    """`stage` refuses, naming what to move aside, and leaves every file as it was (but the
    parameter check, written before the stage's work)."""
    before = files(root)
    with pytest.raises(ValueError, match=REFUSED):
        run(stage, root, replace_other_code=True, **options)
    after = files(root)
    assert {name for name in after if after[name] != before.get(name)} <= {
        f"results/{stage}/parameters.json"
    }


@pytest.mark.parametrize("kind", sorted(FOREIGN_RUNS))
def test_a_diverged_trial_of_other_code_another_candidate_or_other_data_is_refused(
    diverged_tune, tmp_path, kind
):
    """A diverged run is recorded as diverged only when it is this run: with its record left in
    place, a run and record of other code (replaced only after the engine's check of the run's
    log), another candidate or other data are refused."""
    root = finals_copy(diverged_tune, tmp_path)
    make_foreign(root / "checkpoints" / "tune", kind)
    make_records_foreign([root / "results" / "tune" / "ebt" / "trial-0.json"], kind)
    refused_in_place(root, "tune")


@pytest.mark.parametrize("kind", sorted(FOREIGN_RUNS))
def test_a_diverged_final_run_of_other_code_another_candidate_or_other_data_is_refused(
    diverged_finals, tmp_path, kind
):
    root = finals_copy(diverged_finals, tmp_path)
    make_foreign(root / "checkpoints" / "final", kind)
    make_records_foreign(sorted((root / "results" / "final" / "ebt" / "seed1").glob("*.json")),
                         kind)  # fmt: skip
    refused_in_place(root, "final")


@pytest.mark.parametrize("kind", sorted(FOREIGN_RUNS))
def test_a_diverged_c7_run_of_other_code_another_candidate_or_other_data_is_refused(
    finals, tmp_path, monkeypatch, kind
):
    root = finals_copy(finals, tmp_path)
    nan_gradient_at(monkeypatch, Family.EBT, 0, 5)
    assert run("c7", root)
    monkeypatch.undo()
    make_foreign(root / "checkpoints" / "c7", kind)
    diverged = [p for p in sorted((root / "results" / "c7").rglob("*.json"))
                if json.loads(p.read_text()).get("diverged")]  # fmt: skip
    make_records_foreign(diverged, kind)
    refused_in_place(root, "c7")


@pytest.mark.parametrize("kind", sorted(FOREIGN_RUNS))
def test_a_diverged_pilot_run_of_other_code_another_candidate_or_other_data_is_refused(
    tuned, tmp_path, monkeypatch, kind
):
    root, sealed = copy_of(tuned, tmp_path), tmp_path / "sealed"
    nan_gradient_where(monkeypatch, lambda s: s.family is Family.EBT)
    assert run("pilot", root, sealed=sealed, pilot_report=tmp_path / "p.json")
    monkeypatch.undo()
    directories = make_foreign(sealed / "runs", kind)
    make_records_foreign([d / pilot.RUN_FILE for d in directories], kind)
    pilot.archive_path(sealed).unlink()  # as if the first pilot had not been packed yet
    before = files(sealed)
    with pytest.raises(ValueError, match=REFUSED):
        run("pilot", root, sealed=sealed, pilot_report=tmp_path / "again.json")
    assert files(sealed) == before and not (tmp_path / "again.json").exists()


@pytest.mark.parametrize("stage", ["final", "warmup-robustness", "c4"])
def test_a_stage_that_reads_the_test_split_refuses_to_run_before_the_pilot(finals, tmp_path, stage):
    """The D-order (design.md section 4.9, item 28: the test split is not read before the
    confirmatory runs) in code: a stage that reads the test split refuses, before any work,
    without the pilot's pooled report, with a report of other training code, or with one of
    other protocol values; with the pilot's report of the current code and values it runs."""
    root = finals_copy(finals, tmp_path)
    shutil.rmtree(root / "results" / stage, ignore_errors=True)
    report = root / "pilot" / "pilot.json"
    recorded = read_record(report, PilotReport)
    cases = [
        (None, "the pilot's pooled report"),
        (tmp_path / "absent.json", "the pilot's pooled report"),
        (replace(recorded, training_fingerprint="other code"), "other training code"),
        (
            replace(recorded, candidates={**recorded.candidates, "ebt": {"learning_rate": 1.0}}),
            "another ebt candidate",
        ),
        (replace(recorded, protocol={**recorded.protocol, "marks": [1, 2]}), "marks"),
    ]
    for given, message in cases:
        if isinstance(given, PilotReport):
            write_record(tmp_path / "other.json", given)
            given = tmp_path / "other.json"
        with pytest.raises(ValueError, match=message):
            run(stage, root, pilot_report=given)
        assert not (root / "results" / stage).exists()
    assert run(stage, root, pilot_report=report)


def test_the_pilot_report_names_the_training_code_of_the_choices_it_ran_on(tuned):
    recorded = read_record(tuned / "pilot" / "pilot.json", PilotReport)
    assert recorded.training_fingerprint == code_fingerprint("text8_lm")


def test_the_non_embedding_parameters_follow_kaplan_for_both_families():
    """N = every parameter but the vocabulary maps ([Kaplan] section 2.1): per block 2 RMSNorm
    gains of D, the query, key, value and output maps 4 D², the SwiGLU maps 3 · D · 4D; the final
    RMSNorm D; for the EBT also its energy head D and its RMSNorm over the vocabulary V."""
    d, depth, v = FAST.model.dim, FAST.model.depth, FAST.model.vocabulary
    layers = depth * (2 * d + 4 * d * d + 12 * d * d) + d
    check = text8_setup.check_parameters(FAST, STAMP)
    assert check.autoregressive_non_embedding_parameters == layers
    assert check.ebt_non_embedding_parameters == layers + d + v
    assert check.autoregressive_parameters == layers + 2 * v * d  # embedding table and head
    assert check.ebt_parameters == layers + d + v + 2 * v * d + d  # and the step-index token


def test_families_whose_parameters_differ_by_more_than_5_percent_are_refused(tuned, tmp_path):
    root = copy_of(tuned, tmp_path)
    before = files(root)
    small = replace(FAST, model=replace(FAST.model, dim=2, head_width=2))
    with pytest.raises(ValueError, match=r"differ by more than 5%.*ratio 1\.17"):
        run("final", root, protocol=small)
    assert files(root) == before


# Part 2: the evaluation stages and c5, c7, w5


@pytest.fixture(scope="module")
def finals(tuned, tmp_path_factory) -> Path:
    """A directory where `tune` and `final` are complete."""
    root = tmp_path_factory.mktemp("finals")
    copy_results(tuned, root)
    assert run("final", root)
    return root


def finals_copy(finals: Path, tmp_path: Path) -> Path:
    root = tmp_path / "run"
    shutil.copytree(finals, root)
    return root


@pytest.mark.parametrize(
    ("stage", "kinds"),
    [
        ("c2", {"generation_point", "entropy_target"}),
        ("c3", {"selection"}),
        ("c4", {"ood"}),
        ("t25", {"step_count"}),
        ("step-sweep", {"step_sweep"}),
        ("w5", {"ablation", "parameter_check"}),
    ],
)
def test_each_stage_runs_end_to_end_on_the_fast_tier(finals, tmp_path, stage, kinds):
    root = finals_copy(finals, tmp_path)
    assert run(stage, root)
    records = list_records(root / "results" / stage)
    assert records and {record.KIND for record in records} == kinds


def test_c2_writes_its_samples_with_their_checksum_and_c6_times_generation_only(
    finals, tmp_path, monkeypatch
):
    root = finals_copy(finals, tmp_path)
    with pytest.raises(ValueError, match="c6 needs c2 complete"):
        run("c6", root)
    assert run("c2", root)
    for record in list_records(root / "results" / "c2"):
        if record.KIND == "generation_point":
            samples = (root / "results" / record.samples_file).read_bytes()
            assert hashlib.sha256(samples).hexdigest() == record.samples_sha256
            assert len(record.curve) == len(FAST_EVALUATION.temperature_grid)
    delay = 0.3

    def slow_score(self, prompt, generated, generator):
        time.sleep(delay)
        raise AssertionError("c6 called the own score")

    for sampler in (sampling.AutoregressiveSampler, sampling.EBTSampler):
        monkeypatch.setattr(sampler, "own_score", slow_score)
    assert run("c6", root)
    timings = [r for r in list_records(root / "results" / "c6") if r.knob is not None]
    assert {r.point for r in timings} == {1, 2}
    for record in timings:
        for timing in (record.time_to_first_character, record.throughput):
            assert len(timing["seconds"]) == FAST_EVALUATION.c6_timed_calls
            assert max(timing["seconds"]) < delay and timing["conditions"]["device"] == "cpu"


def test_c3_chooses_by_the_own_score_before_the_judge_is_called(finals, tmp_path, monkeypatch):
    """The judge only evaluates: it raises if it is called before the own score has chosen."""
    root = finals_copy(finals, tmp_path)
    events = []
    original_choose = selection_v11.choose

    def choose(costs):
        events.append("choose")
        return original_choose(costs)

    def judge_factory(context, evaluation, data):
        def judge(candidates):
            if events[-1:] != ["choose"]:
                raise AssertionError("the judge was called inside the selection")
            events.append("judge")
            return torch.zeros(candidates.shape[:2], dtype=torch.float64).uniform_()

        return judge

    monkeypatch.setattr(selection_v11, "choose", choose)
    monkeypatch.setitem(selection_v11.JUDGES, "ngram_bpc", judge_factory)
    assert run("c3", root)
    assert events == ["choose", "judge"] * 4  # two families, two seeds, one mark


def test_c5_trains_nothing_for_the_whole_training_split(finals, tmp_path):
    root = finals_copy(finals, tmp_path)
    assert run("c5", root)
    trained = {p.name for p in (root / "checkpoints" / "c5").iterdir()}
    assert trained == {f"size-{size}" for size in FAST.c5_subsets if size != len(DATA.train)}
    full = root / "results" / "c5" / f"size-{len(DATA.train)}"
    for record in list_records(full):
        source = read_record(root / "results" / record.source, MarkResult)
        assert (record.validation_bpc, record.test_bpc) == (source.validation_bpc, source.test_bpc)


def test_a_c7_divergence_is_a_result(finals, tmp_path, monkeypatch):
    root = finals_copy(finals, tmp_path)
    nan_gradient_at(monkeypatch, Family.EBT, 0, 5)
    assert run("c7", root)
    ebt = [r for r in list_records(root / "results" / "c7") if getattr(r, "family", "") == "ebt"]
    records = [r for r in ebt if r.KIND == "c7"]
    assert len(records) == len(training_stages.C7_MULTIPLIERS)
    assert all(r.diverged and r.validation_bpc is None for r in records)
    assert all("non-finite gradient norm" in r.divergence_reason for r in records)
    assert not any(isinstance(r, DivergedRun) for r in list_records(root / "results" / "c7"))
    (initial,) = [r for r in ebt if r.KIND == "c7_initial"]  # ℓ0 stands whatever the runs do
    assert math.isfinite(initial.test_bpc) and initial.seed == 0


def test_c7_evaluates_each_seeds_initialized_model_once(finals, tmp_path, monkeypatch):
    """Item 17: before its runs, C7 records ℓ0, the validation and test BPC of each family's model
    at each seed as its runs initialize it. Rebuilt from the seeds the run at 1× recorded, with no
    step taken, the model gives the same BPC exactly, and a trained run another one; a rerun does
    not evaluate it again."""
    root = finals_copy(finals, tmp_path)
    assert run("c7", root)
    results = root / "results" / "c7"
    for family in FAMILIES:
        initial = read_record(results / "initial" / str(family) / "seed0.json", C7Initial)
        assert (initial.family, initial.seed) == (str(family), 0)
        log = RunLog(root / "checkpoints" / "c7" / "lr-x1" / str(family) / "seed0" / "log.jsonl")
        record = log.first()
        config = text8_setup.family_config(FAST, family, record.config["candidate"])
        seed_everything(record.seeds["model"])
        built = ADAPTERS[family].build(config, record.seeds["replay"], CPU)
        built.objective.module.eval()
        windows = evaluation_windows(DATA.vocabulary.encode(DATA.test), FAST.context_length)
        rebuilt = ADAPTERS[family].primary_bpc(
            built, windows, record.seeds["validation"], FAST.evaluation_batch, CPU
        )
        assert initial.test_bpc == rebuilt.value and initial.bpc_label == rebuilt.label
        trained = read_record(results / "lr-x1" / str(family) / "seed0.json", C7Result)
        assert trained.test_bpc != initial.test_bpc
    before = files(root / "results")

    def again(*args, **kwargs):
        raise AssertionError("the initialized model was evaluated again")

    monkeypatch.setattr(training_stages, "initial_bpc", again)
    assert run("c7", root)
    assert files(root / "results") == before


def test_an_evaluation_stage_refuses_a_checkpoint_outside_the_confirmatory_seeds(finals, tmp_path):
    root = finals_copy(finals, tmp_path)
    path = root / "results" / "final" / "ebt" / "seed0" / "mark-1.json"
    write_record(path, replace(read_record(path, MarkResult), seed=950))
    before = files(root / "results")
    with pytest.raises(ValueError, match="seed 950 is not a confirmatory seed"):
        run("c4", root)
    assert files(root / "results") == before


def test_an_evaluation_stage_stopped_by_max_hours_resumes_to_the_same_records(finals, tmp_path):
    whole = finals_copy(finals, tmp_path / "whole")
    assert run("t25", whole, clock=Clock())
    parts = finals_copy(finals, tmp_path / "parts")
    calls = 0
    while not run("t25", parts, max_hours=4 / 3600, clock=Clock()):
        calls += 1
        assert calls < 50
    assert calls >= 2
    assert files(parts / "results" / "t25") == files(whole / "results" / "t25")


def test_w5_refuses_unequal_run_budgets_before_any_run(finals, tmp_path):
    root = finals_copy(finals, tmp_path)
    before = files(root)
    unequal = {Family.AUTOREGRESSIVE: ("no_weight_decay",), Family.EBT: ("no_langevin", "s1")}
    with pytest.raises(ValueError, match="the same run budget for every family"):
        run("w5", root, protocol=replace(FAST, w5_components=unequal))
    with pytest.raises(ValueError, match="no W5 component"):
        run("w5", root, protocol=replace(FAST, w5_components={
            Family.AUTOREGRESSIVE: ("no_langevin",), Family.EBT: ("s1",)}))  # fmt: skip
    with pytest.raises(ValueError, match="declares the W5 reference 'identity'"):
        run("w5", root, protocol=replace(FAST, w5_components={
            Family.AUTOREGRESSIVE: ("identity",), Family.EBT: ("s1",)}))  # fmt: skip
    assert files(root) == before


def test_w5_trains_an_unablated_reference_per_family_and_seed_inside_the_equal_budget(
    finals, tmp_path
):
    """W5's reference (owner, 2026-11-28): per family and seed, the tuned configuration with
    nothing changed, at W5's mark, data size and seeds, beside each declared component; the
    budget counts it, so one component for one family and two for the other are refused, as
    the unequal declarations are, and one each runs four runs at one seed."""
    root = finals_copy(finals, tmp_path)
    assert run("w5", root)
    records = [r for r in list_records(root / "results" / "w5") if r.KIND == "ablation"]
    assert sorted((r.family, r.component, r.seed) for r in records) == [
        ("autoregressive", "identity", 0), ("autoregressive", "no_weight_decay", 0),
        ("ebt", "identity", 0), ("ebt", "no_langevin", 0),
    ]  # fmt: skip
    assert {r.mark_flops for r in records} == {FAST.w5_mark}
    logs = sorted((root / "checkpoints" / "w5" / "identity").rglob("log.jsonl"))
    assert len(logs) == 2
    for log in logs:
        first = RunLog(log).first()
        assert first.config["overrides"] == {} and first.subset_size == FAST.w5_characters
    reference = ablations.COMPONENTS[ablations.REFERENCE]
    config = text8_setup.family_config(FAST, Family.EBT)
    assert reference.adjust(config) == config and reference.families == frozenset(Family)
    with pytest.raises(ValueError, match="the same run budget for every family"):
        ablations.check_components(
            {Family.AUTOREGRESSIVE: (), Family.EBT: ("no_langevin",)}, FAST.w5_runs
        )


# Three entry modules: training, pilot and evaluation fingerprints

PACKAGE = ROOT / "src" / "equipoise"
EVALUATION_ONLY = [
    PACKAGE / path
    for path in (
        *(f"experiments/{name}.py" for name in (
            "generation_v11", "selection_v11", "evaluation_v11", "sample_quality", "text8_eval",
            "evaluation_config", "pilot", "text8_pilot", "records_evaluation", "records_pilot",
        )),
        *(f"metrics/{name}.py" for name in (
            "divergence", "compression", "ngram", "selection", "latency",
        )),
        *(f"inference/{name}.py" for name in ("sampling", "kv_cache", "best_of_n", "temperature")),
        "tasks/sampling_adapters.py",
    )
]  # fmt: skip
"""Every module the code fingerprint of `text8_lm` must not cover: those of the evaluation and
of the pilot, the evaluation configuration, the sampling and the latency timing."""


def edited(monkeypatch, path: Path) -> None:
    """The source file `path` read as if it had been edited (a comment appended), without
    touching it."""
    original = Path.read_bytes

    def read_bytes(self):
        data = original(self)
        return data + b"\n# an edit\n" if self == path else data

    monkeypatch.setattr(Path, "read_bytes", read_bytes)


def test_the_training_fingerprint_covers_training_code_only(monkeypatch):
    files = fingerprint_files("text8_lm")
    assert all(path.exists() for path in EVALUATION_ONLY)
    assert sorted(set(EVALUATION_ONLY) & set(files)) == []
    # The memory of the run's log is training code; the timing beside it is not.
    assert PACKAGE / "runtime" / "memory.py" in files
    assert PACKAGE / "experiments" / "protocol_config.py" in files
    for module in ("text8_eval", "text8_pilot"):
        assert set(EVALUATION_ONLY) & set(fingerprint_files(module))
    assert PACKAGE / "experiments" / "training_stages.py" in files
    training, evaluation = code_fingerprint("text8_lm"), code_fingerprint("text8_eval")
    with monkeypatch.context() as patch:
        edited(patch, PACKAGE / "experiments" / "generation_v11.py")
        assert code_fingerprint("text8_lm") == training
        assert code_fingerprint("text8_eval") != evaluation
    with monkeypatch.context() as patch:
        edited(patch, PACKAGE / "experiments" / "training_stages.py")
        assert code_fingerprint("text8_lm") != training


def test_no_evaluation_or_pilot_record_type_is_in_the_training_fingerprint(monkeypatch):
    """The records of the evaluation stages and of the pilot are defined outside every file the
    fingerprint of `text8_lm` covers, so that a change of one changes only the evaluation and
    pilot fingerprints, never the training one or the checkpoints' (method.md section 23.7)."""
    import importlib
    import inspect

    from equipoise.experiments import records_v11

    kinds = {
        "records_evaluation": ("EntropyTargetRecord", "GenerationPoint", "SelectionResult",
                               "OodResult", "LatencyResult", "StepCountResult", "SweepResult",
                               "EvaluationExcluded"),
        "records_pilot": ("PilotRun", "PilotReport"),
    }  # fmt: skip
    files = set(fingerprint_files("text8_lm"))
    for module, names in kinds.items():
        found = importlib.import_module(f"equipoise.experiments.{module}")
        for name in names:
            assert Path(inspect.getsourcefile(getattr(found, name))) not in files, name
            assert not hasattr(records_v11, name), name
    training = code_fingerprint("text8_lm")
    for module in ("records_evaluation", "records_pilot"):
        with monkeypatch.context() as patch:
            edited(patch, PACKAGE / "experiments" / f"{module}.py")
            assert code_fingerprint("text8_lm") == training


def test_an_evaluation_change_keeps_the_checkpoints_and_a_training_change_does_not(
    finals, tmp_path, monkeypatch
):
    evaluation_edit = finals_copy(finals, tmp_path / "evaluation")
    with monkeypatch.context() as patch:
        edited(patch, PACKAGE / "experiments" / "evaluation_v11.py")
        assert run("c4", evaluation_edit)
        records = list_records(evaluation_edit / "results" / "c4")
        assert records
        assert {r.code_fingerprint for r in records} == {code_fingerprint("text8_eval")}
    assert code_fingerprint("text8_eval") not in {r.code_fingerprint for r in records}
    training_edit = finals_copy(finals, tmp_path / "training")
    before = files(training_edit)
    with monkeypatch.context() as patch:
        edited(patch, PACKAGE / "experiments" / "training_stages.py")
        # The pilot gate comes first (design.md section 4.9, item 28): the tuned choices of the
        # old training code are refused before any checkpoint is read or anything written.
        with pytest.raises(StaleResultsError, match="tuning choices of other training code"):
            run("c4", training_edit)
        with pytest.raises(
            StaleResultsError, match="written by other code than the current training"
        ):
            run("c4", training_edit, reuse_stale=True)
        assert files(training_edit) == before
        assert run("c4", training_edit, reuse_stale=True, replace_other_code=True)


def test_the_pilot_refuses_a_tuned_choice_of_other_training_code(tuned, tmp_path):
    root = copy_of(tuned, tmp_path)
    path = root / "results" / "tune" / "ebt" / "choice.json"
    write_record(path, replace(read_record(path, TuningChoice), code_fingerprint="other code"))
    with pytest.raises(StaleResultsError, match="tuning choices of other training code"):
        run("pilot", root, sealed=tmp_path / "sealed", pilot_report=tmp_path / "p.json")
    assert not (tmp_path / "sealed").exists()


# A finished run is never reused unchecked (B2)


def test_a_finished_run_of_other_code_is_refused_in_final_tune_c5_and_the_pilot(
    tuned, finals, piloted, tmp_path, monkeypatch
):
    """With the training code changed, a run directory that holds a finished run is not reused,
    even with --replace-other-code (and the tuned choices of the old code reused): the stage
    stops naming the directory, and nothing is written."""
    only_prefix = replace(FAST, c5_subsets={20_000: FAST.c5_subsets[20_000]})
    trained = finals_copy(finals, tmp_path / "c5")
    assert run("c5", trained, protocol=only_prefix)
    tuned_root = tmp_path / "tune" / "run"
    shutil.copytree(tuned, tuned_root)
    cases = [
        ("final", finals_copy(finals, tmp_path / "final"), {"reuse_stale": True}, "final"),
        ("tune", tuned_root, {}, "tune"),
        ("c5", trained, {"protocol": only_prefix, "reuse_stale": True}, "c5"),
    ]
    for stage, root, options, directory in cases:
        before = files(root)
        with monkeypatch.context() as patch:
            edited(patch, PACKAGE / "experiments" / "training_stages.py")
            if stage != "tune":
                restamp_pilot(root, options.get("protocol", FAST))
                before = files(root)
            with pytest.raises(ValueError, match="holds a finished run that differs") as error:
                run(stage, root, replace_other_code=True, **options)
        message = str(error.value)
        assert "move the directory aside" in message and "code_fingerprint" in message
        assert f"/checkpoints/{directory}/" in message
        # Nothing but the stage's check of the parameters, for the current code, is written.
        after = files(root)
        assert {name for name in after if after[name] != before.get(name)} <= {
            f"results/{stage}/parameters.json"
        }, stage
    copy = tmp_path / "pilot"
    shutil.copytree(piloted[0], copy)
    before = files(copy)
    with monkeypatch.context() as patch:
        edited(patch, PACKAGE / "experiments" / "pilot.py")
        with pytest.raises(ValueError, match="holds a finished run that differs"):
            run("pilot", copy, sealed=copy / "sealed", pilot_report=copy / "r" / "pilot.json")
    assert files(copy) == before


# Diverged runs in the evaluation and in the training stages (C1, C2)


@pytest.fixture(scope="module")
def diverged_finals(tuned, tmp_path_factory) -> Path:
    """`final` complete, the EBT's seed 1 diverged after its first mark."""
    root = tmp_path_factory.mktemp("diverged")
    copy_results(tuned, root)
    with pytest.MonkeyPatch.context() as patch:
        nan_gradient_at(patch, Family.EBT, 1, 40)
        assert run("final", root)
    assert (root / "results" / "final" / "ebt" / "seed1" / "diverged.json").exists()
    return root


def test_an_evaluation_stage_excludes_a_checkpoint_whose_final_run_diverged(
    diverged_finals, tmp_path
):
    root = finals_copy(diverged_finals, tmp_path)
    both = replace(FAST_EVALUATION, evaluation_marks={"c4": (0, 1)})
    assert run("c4", root, evaluation=both)
    records = list_records(root / "results" / "c4")
    (excluded,) = [r for r in records if isinstance(r, EvaluationExcluded)]
    assert (excluded.stage, excluded.family, excluded.seed, excluded.mark) == ("c4", "ebt", 1, 1)
    assert excluded.diverged_run == "final/ebt/seed1/diverged.json"
    assert "non-finite gradient norm" in excluded.reason
    assert excluded.code_fingerprint == code_fingerprint("text8_eval")
    evaluated = {(r.family, r.seed, r.mark) for r in records if r.KIND == "ood"}
    assert evaluated == {(f, s, m) for f in ("autoregressive", "ebt") for s in (0, 1)
                         for m in (0, 1)} - {("ebt", 1, 1)}  # fmt: skip
    # A run with neither a record nor a DivergedRun has not been trained.
    with pytest.raises(ValueError, match=r"seed2/mark-1\.json is missing: run final first"):
        run("c4", finals_copy(diverged_finals, tmp_path / "other"), seeds=[0, 2])


def test_a_diverged_c5_run_and_a_diverged_final_at_the_full_size_leave_diverged_records(
    diverged_finals, tmp_path, monkeypatch
):
    root = finals_copy(diverged_finals, tmp_path)
    nan_gradient_at(monkeypatch, Family.EBT, 0, 5)
    assert run("c5", root)
    prefix = root / "results" / "c5" / "size-20000" / "ebt" / "seed0" / "diverged.json"
    assert read_record(prefix, DivergedRun).stage == "c5"
    whole = root / "results" / "c5" / f"size-{len(DATA.train)}" / "ebt" / "seed1"
    copied = read_record(whole / "diverged.json", DivergedRun)
    final = read_record(root / "results" / "final" / "ebt" / "seed1" / "diverged.json", DivergedRun)
    # The final run's record, stamped with C5's protocol values.
    assert replace(copied, protocol={}) == replace(final, protocol={})
    assert copied.protocol == FAST.values("c5") and final.protocol == FAST.values("final")
    assert read_record(whole / "mark-0.json", SubsetResult).source == (
        "final/ebt/seed1/mark-0.json"
    )
    assert not (whole / "mark-1.json").exists()


@pytest.mark.parametrize(
    ("stage", "path"),
    [
        ("warmup-robustness", "warmup-robustness/warmup-2/ebt/seed0.json"),
        ("w5", "w5/no_langevin/ebt/seed0.json"),
    ],
)
def test_a_diverged_robustness_or_w5_run_leaves_a_diverged_record(
    tuned, tmp_path, monkeypatch, stage, path
):
    root = copy_of(tuned, tmp_path)
    nan_gradient_at(monkeypatch, Family.EBT, 0, 5)
    assert run(stage, root)
    record = read_any(root / "results" / path)
    assert isinstance(record, DivergedRun) and record.stage == stage
    assert record.marks_reached == []
    others = [r for r in list_records(root / "results" / stage) if r.KIND != "parameter_check"]
    # One diverged run of the EBT's seed 0 per setting: two warm-ups; W5's reference and its
    # one component.
    assert sum(isinstance(r, DivergedRun) for r in others) == 2
    assert all(r.family == "ebt" for r in others if isinstance(r, DivergedRun))


# C3 and C6 (D1 to D8)


def test_c3_selects_by_the_own_scores_and_reports_the_judge_errors_at_the_choice(
    finals, tmp_path, monkeypatch
):
    """D2 and D4: the knob of the C3 configuration reaches both the generation and the timing
    of the own score; the recorded choice is `choose` of the own scores, and the chosen error is
    the judge's errors at that choice. The judge stub returns minus the costs, so its oracle
    never agrees with the own choice: a selection of the errors by themselves fails here."""
    root = finals_copy(finals, tmp_path)
    evaluation = replace(FAST_EVALUATION, c3_knob=2, own_score_warmup_calls=1, c6_warmup_calls=0)
    seen = {
        "costs": [],
        "errors": [],
        "knobs": set(),
        "timed": set(),
        "scores": [],
        "warmup": set(),
    }
    original_choose, original_timing = selection_v11.choose, selection_v11.time_own_score
    original_generate = sampling.Sampler.generate
    prompts = len(evaluation.c3_prompts)

    def choose(costs):
        # The costs are the own scores of this checkpoint's prompts, each the mean over its
        # scored characters (item 13, `sampling.sequence_cost`).
        own = torch.stack([values.mean(dim=1) for values in seen["scores"][-prompts:]])
        assert torch.equal(costs, own)
        seen["costs"].append(costs.clone())
        return original_choose(costs)

    for sampler_class in (sampling.AutoregressiveSampler, sampling.EBTSampler):
        original_score = sampler_class.own_score

        def own_score(self, prompt, generated, generator, original_score=original_score):
            score = original_score(self, prompt, generated, generator)
            seen["scores"].append(score.values)
            return score

        monkeypatch.setattr(sampler_class, "own_score", own_score)

    def generate(self, prompt, count, length, temperature, knob, generator):
        seen["knobs"].add(knob)
        return original_generate(self, prompt, count, length, temperature, knob, generator)

    def timing(sampler, prompt, generated, knob, **options):
        seen["timed"].add(knob)
        seen["warmup"].add(options["warmup"])
        return original_timing(sampler, prompt, generated, knob, **options)

    def judge_factory(context, evaluation, data):
        def judge(candidates):
            errors = -seen["costs"][-1]
            seen["errors"].append(errors)
            return errors

        return judge

    monkeypatch.setattr(selection_v11, "choose", choose)
    monkeypatch.setattr(selection_v11, "time_own_score", timing)
    monkeypatch.setattr(sampling.Sampler, "generate", generate)
    monkeypatch.setitem(selection_v11.JUDGES, "ngram_bpc", judge_factory)
    assert run("c3", root, evaluation=evaluation)
    assert seen["knobs"] == {2} and seen["timed"] == {2}
    assert seen["warmup"] == {1}  # the own score's warm-up, not C6's
    records = sorted(list_records(root / "results" / "c3"), key=lambda r: (r.family, r.seed))
    assert len(records) == len(seen["costs"]) == 4
    order = [(f, s) for f in ("autoregressive", "ebt") for s in (0, 1)]
    assert [(r.family, r.seed) for r in records] == order
    assert all(r.own_score_seconds["knob"] == 2 for r in records)  # the knob recorded with it
    for record, costs, errors in zip(records, seen["costs"], seen["errors"], strict=True):
        chosen = original_choose(costs)
        assert record.chosen == chosen.tolist()
        assert record.chosen_error == errors.gather(1, chosen.unsqueeze(1)).mean().item()
        assert record.oracle_error == errors.min(dim=1).values.mean().item()
        assert record.random_error == errors.mean().item()
        assert record.chosen_error > record.oracle_error


def test_the_own_score_moves_the_candidates_to_the_model_device(monkeypatch):
    """D1, with the meta device as a stand-in for MPS: the EBT's own score, the score C3 selects
    by, passes the model tokens on the model's device although the prompt and the generated
    characters are on the CPU. The autoregressive own score is the NLL of the generation, which
    calls no model. The family adapters have no score of their own: there is one path."""
    from equipoise.tasks.families import FamilyAdapter
    from equipoise.tasks.sampling_adapters import SAMPLING

    assert not hasattr(FamilyAdapter, "score") and not hasattr(sampling, "autoregressive_score")
    config = text8_setup.family_config(FAST, Family.EBT, {"step_size": 0.5})
    built = ADAPTERS[Family.EBT].build(config, 0, torch.device("meta"))
    sampler = SAMPLING[Family.EBT].sampler(built, 16)
    devices = []

    def score(model, loop, initial, inference, tokens, generator):
        devices.append(tokens.device)
        return sampling.Score(torch.zeros(tokens.shape[0], tokens.shape[1] - 1), 0)

    monkeypatch.setattr(sampling, "ebt_score", score)
    generated = sampling.Generated(torch.tensor([[3, 4, 5]]), None, 0, 0)
    sampler.own_score(torch.tensor([1, 2]), generated, torch.Generator())
    assert devices == [torch.device("meta")]


@pytest.mark.mps
@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS backend not available")
def test_c3_runs_on_mps_with_the_checkpoints_of_the_cpu(finals, tmp_path):
    """D1: the own score moves the candidates to the model's device, so C3 runs on MPS. The
    checkpoints are the CPU's; their records, the tuned choices and the pilot's report are
    taken as MPS's (`moved_to`), since every stage refuses inputs of another platform."""
    root = finals_copy(finals, tmp_path)
    moved_to(root, {"type": "mps"})
    assert text8_eval.execute(
        "c3",
        FAST,
        FAST_EVALUATION,
        DATA,
        torch.device("mps"),
        FAMILIES,
        None,
        paths(root),
        pilot_report=root / "pilot" / "pilot.json",
    )
    records = list_records(root / "results" / "c3")
    assert len(records) == 4 and all(r.own_score_seconds["conditions"]["device"] == "mps"
                                     for r in records)  # fmt: skip


def test_the_c3_judge_refuses_an_ngram_model_with_a_zero_discount_before_any_work(finals, tmp_path):
    """D3: a training text in which no 2-gram occurs once has a discount of 0 at order 2."""
    root = finals_copy(finals, tmp_path)
    repeated = replace(DATA, train=" ab" * 3000)
    with pytest.raises(ValueError, match=r"discount of 0 at the orders \[2\]"):
        run("c3", root, data=repeated)
    assert not (root / "results" / "c3").exists()
    context = text8_setup.StageContext(
        FAST, SPLITS.vocabulary, SPLITS.validation, "d", "f", CPU, None, None, None
    )
    judge = selection_v11.ngram_judge(context, FAST_EVALUATION, DATA)
    errors = judge(torch.tensor([[[1, 2, 3, 4, 5, 6]]]))
    assert torch.isfinite(errors).all()


@pytest.fixture(scope="module")
def c2_done(finals, tmp_path_factory) -> Path:
    """`final` and `c2` complete."""
    root = tmp_path_factory.mktemp("c2")
    shutil.copytree(finals, root / "run")
    assert run("c2", root / "run")
    return root / "run"


def test_the_c2_entropy_target_comes_from_the_validation_split(c2_done):
    """D8."""
    from equipoise.inference.temperature import entropy_target

    record = read_record(root_c2(c2_done) / "entropy_target.json", EntropyTargetRecord)
    length, symbols = FAST_EVALUATION.sample_length, FAST.model.vocabulary
    validation = entropy_target(DATA.vocabulary.encode(DATA.validation), length, symbols)
    test = entropy_target(DATA.vocabulary.encode(DATA.test), length, symbols)
    assert (record.mean, record.slices) == (validation.mean, validation.slices)
    assert record.mean != test.mean


def root_c2(root: Path) -> Path:
    return root / "results" / "c2"


def test_the_temperature_search_bisects_between_the_neighbouring_grid_points(c2_done, monkeypatch):
    """D6: the bracket is the pair of neighbouring grid points whose entropies bracket the
    target, and with none the outcome is not bracketed, with the curve as the evaluations."""
    from equipoise.inference import temperature

    target = read_record(root_c2(c2_done) / "entropy_target.json", EntropyTargetRecord).mean
    grid = list(FAST_EVALUATION.temperature_grid)
    for record in list_records(root_c2(c2_done)):
        if record.KIND != "generation_point":
            continue
        entropies = [point["entropy"] for point in record.curve]
        pairs = [
            (grid[i], grid[i + 1]) for i in range(len(grid) - 1)
            if min(entropies[i : i + 2]) <= target <= max(entropies[i : i + 2])
        ]  # fmt: skip
        if record.search_outcome == "not_bracketed":
            assert not pairs
            assert record.evaluations == [list(pair) for pair in zip(grid, entropies, strict=True)]
        else:
            assert tuple(t for t, _ in record.evaluations[:2]) == pairs[0]
    points = [temperature.CurvePoint(t, e, None) for t, e in ((0.5, 1.0), (1.0, 2.0), (2.0, 3.0))]
    brackets = []
    monkeypatch.setattr(
        temperature, "temperature_for_entropy",
        lambda sampler, target, request, vocabulary, low, high, **kw: brackets.append((low, high)),
    )  # fmt: skip
    for target, expected in ((2.5, (1.0, 2.0)), (1.2, (0.5, 1.0)), (3.0, (1.0, 2.0))):
        temperature.temperature_on_curve(
            None, target, None, 27, points, tolerance=0.1, max_iterations=3
        )
        assert brackets[-1] == expected
    outside = temperature.temperature_on_curve(
        None, 3.5, None, 27, points, tolerance=0.1, max_iterations=3
    )
    assert outside.outcome is temperature.SearchOutcome.NOT_BRACKETED
    assert outside.bracket == (0.5, 2.0) and len(brackets) == 3


def set_c2_metric(root: Path, values: dict[int, float]) -> None:
    """Every C2 record's n-gram divergence set to `values[knob]` (its fingerprint kept)."""
    for path in sorted(root_c2(root).rglob("knob-*.json")):
        record = read_record(path, GenerationPoint)
        write_record(path, replace(record, ngram_divergence=values[record.knob]))


def test_c6_takes_the_smallest_knob_that_reaches_the_quality_level_or_records_none(
    c2_done, tmp_path
):
    """D5: with knob 1 at 2.0 and knob 2 at 0.5, a level of 1.0 is reached by knob 2 only, and a
    level of 0.1 by no knob; the timings record their temperature."""
    level = {"metric": "ngram_divergence", "value": 1.0}
    for value, knob in ((1.0, 2), (0.1, None)):
        root = finals_copy(c2_done, tmp_path / str(value))
        set_c2_metric(root, {1: 2.0, 2: 0.5})
        evaluation = replace(
            FAST_EVALUATION, quality_level={**level, "value": value}, c6_temperature=0.8
        )
        assert run("c6", root, evaluation=evaluation)
        records = list_records(root / "results" / "c6")
        assert len(records) == 4 * 2 * len(FAST_EVALUATION.c6_batch_sizes)
        assert {r.knob for r in records if r.point == 1} == {1}
        second = [r for r in records if r.point == 2]
        assert {r.knob for r in second} == {knob}
        for record in records:
            timed = (record.time_to_first_character, record.throughput)
            if record.knob is None:
                assert timed == (None, None)
            else:
                assert all(t["conditions"]["temperature"] == 0.8 for t in timed)
    with pytest.raises(ValueError, match="is not a sample metric of C2"):
        run("c6", finals_copy(c2_done, tmp_path / "metric"), evaluation=replace(
            FAST_EVALUATION, quality_level={"metric": "validation_bpc", "value": 1.0}))  # fmt: skip


def test_c6_refuses_while_c2_is_missing_or_stale(finals, c2_done, tmp_path):
    with pytest.raises(ValueError, match="is missing or stale: c6 needs c2 complete"):
        run("c6", finals_copy(finals, tmp_path / "missing"))
    stale = finals_copy(c2_done, tmp_path / "stale")
    path = sorted(root_c2(stale).rglob("knob-*.json"))[0]
    write_record(path, replace(read_record(path, GenerationPoint), code_fingerprint="other"))
    with pytest.raises(ValueError, match="is missing or stale"):
        run("c6", stale, replace_other_code=True)
    # A C2 record of the same code with another value C2 depends on is refused, naming it.
    other = finals_copy(c2_done, tmp_path / "values")
    path = sorted(root_c2(other).rglob("knob-*.json"))[0]
    record = read_record(path, GenerationPoint)
    write_record(path, replace(record, protocol={**record.protocol, "sample_count": 99}))
    with pytest.raises(ValueError, match=r"sample_count \(recorded 99, now 4\); run c2 again"):
        run("c6", other)


def test_each_step_sweep_record_has_the_evaluation_flops_of_its_own_step_count(finals, tmp_path):
    """D7."""
    root = finals_copy(finals, tmp_path)
    assert run("step-sweep", root)
    records = list_records(root / "results" / "step-sweep")
    rows = len(text8_setup.evaluation_windows(DATA.vocabulary.encode(DATA.test), 16))
    adapter = ADAPTERS[Family.EBT]
    for record in records:
        choice = read_record(root / "results" / "tune" / "ebt" / "choice.json", TuningChoice)
        config = text8_setup.family_config(FAST, Family.EBT, choice.chosen)
        assert record.evaluation_flops == adapter.evaluation_flops(config, rows, 16, record.steps)
    by_steps = {r.steps: r.evaluation_flops for r in records if r.seed == 0}
    assert set(by_steps) == set(FAST_EVALUATION.step_sweep_counts)
    assert len(set(by_steps.values())) == len(by_steps)


# The training stages (E1 to E6)


def test_the_warmup_floor_is_exact_and_the_ceiling_takes_the_marks_fixed_with_w():
    """E1: ⌈2 / (1 − β2)⌉ in exact fractions of the decimal β2 (in binary floating point
    2 / (1 − 0.999999999999) is 1.99982e12, not 2e12). The ceiling's mark is the smallest of the
    marks W is decided over, the marks and the scoring mark; a mark fixed after W (C5's, C7's,
    W5's) never moves it (design.md section 4.9, item 7; owner, 2026-11-28)."""
    from equipoise.training.warmup import warmup_floor

    assert [warmup_floor(b) for b in (0.999, 0.5, 0.99, 0.9995)] == [2000, 4, 200, 4000]
    assert warmup_floor(0.999999999999) == 2_000_000_000_000
    assert FAST.warmup_marks() == (*FAST.marks, FAST.scoring_mark)
    smaller = replace(FAST, scoring_mark=10 * FAST_STEP_FLOPS)
    assert text8_setup.warmup_decision(smaller).smallest_mark_flops == 10 * FAST_STEP_FLOPS
    later = [replace(FAST, **{field: 10 * FAST_STEP_FLOPS}) for field in ("c7_mark", "w5_mark")]
    later.append(replace(FAST, c5_subsets={20_000: (11 * FAST_STEP_FLOPS,)}))
    for protocol in later:
        assert text8_setup.warmup_decision(protocol) == text8_setup.warmup_decision(FAST)
    assert text8_setup.warmup_decision(FAST).smallest_mark_flops == 12 * FAST_STEP_FLOPS


def test_the_robustness_warmups_are_checked_before_any_run_and_record_the_common_w(
    tuned, tmp_path, monkeypatch
):
    """E1: W / 2 and 2 W must end before the first cool-down, 0.75 · 12 C = 9 C FLOPs, for both
    families (the EBT's steps cost at most C): 8 steps fit, 10 do not."""
    text8_setup.check_robustness_warmups(FAST, [2, 8])
    with pytest.raises(ValueError, match="the warm-up of 10 steps may need"):
        text8_setup.check_robustness_warmups(FAST, [10])
    root = copy_of(tuned, tmp_path)
    before = files(root)
    monkeypatch.setattr(training_stages, "ROBUSTNESS_FACTORS", (0.5, 2.5))
    with pytest.raises(ValueError, match="the warm-up of 10 steps may need"):
        run("warmup-robustness", root)
    assert files(root) == before
    monkeypatch.undo()
    assert run("warmup-robustness", root)
    records = [r for r in list_records(root / "results" / "warmup-robustness")
               if r.KIND == "warmup_robustness"]  # fmt: skip
    assert {(r.warmup_steps, r.warmup_factor) for r in records} == {(2, 0.5), (8, 2.0)}
    assert {r.common_warmup_steps for r in records} == {FAST.warmup_steps}


def test_a_trial_space_one_short_is_refused_before_parameters_are_written(tmp_path):
    axes = {**FAST.trial_axes, Family.AUTOREGRESSIVE: {"learning_rate": (3e-3,)}}
    with pytest.raises(ValueError, match="every family declares total - reserve = 2 trials"):
        run("tune", tmp_path, protocol=replace(FAST, trial_axes=axes))
    assert not (tmp_path / "results").exists() and not (tmp_path / "checkpoints").exists()


def test_the_edge_rule_extrapolates_by_the_declared_spacing():
    from equipoise.tasks.families import Spacing

    assert tuning.beyond([1e-3, 2e-3, 4e-3], 4e-3, Spacing.GEOMETRIC) == 8e-3
    assert tuning.beyond([1e-3, 2e-3, 4e-3], 1e-3, Spacing.GEOMETRIC) == 5e-4
    assert tuning.beyond([0.25, 0.5, 0.75], 0.75, Spacing.LINEAR) == 1.0
    assert tuning.beyond([0.25, 0.5, 0.75], 0.25, Spacing.LINEAR) == 0.0
    assert tuning.beyond([0.25, 0.5, 0.75], 0.5, Spacing.LINEAR) is None
    assert ADAPTERS[Family.EBT].trial_axes == {
        "learning_rate": Spacing.GEOMETRIC, "step_size": Spacing.GEOMETRIC
    }  # fmt: skip
    with pytest.raises(ValueError, match="is geometric; its values must be positive"):
        ADAPTERS[Family.AUTOREGRESSIVE].trial_space({"learning_rate": (0.0, 1e-3)})


def test_a_trial_with_a_diverged_seed_has_no_score_and_ranks_last(tuned, tmp_path, monkeypatch):
    """E2: with 2 seeds per trial and the second seed of one trial diverged, that trial's score
    is null and it is not chosen; when every trial is null, no choice is made."""
    original = text8_setup.build_run

    def build(protocol, spec, *args, **kwargs):
        setup, built = original(protocol, spec, *args, **kwargs)
        if (
            spec.family is Family.AUTOREGRESSIVE
            and spec.seed == 501
            and (spec.candidate["learning_rate"] == 1e-2)
        ):
            parameter = next(built.model.parameters())
            parameter.register_hook(lambda gradient: gradient * float("nan"))
        return setup, built

    monkeypatch.setattr(text8_setup, "build_run", build)
    root = tmp_path / "run"
    two = replace(FAST, seeds_per_trial=2)
    assert run("tune", root, protocol=two)
    trials = root / "results" / "tune" / "autoregressive"
    diverged = read_record(trials / "trial-1.json", TrialResult)
    assert diverged.candidate == {"learning_rate": 1e-2} and diverged.seeds == [500, 501]
    assert diverged.validation_bpc[0] is not None and diverged.validation_bpc[1] is None
    assert diverged.score is None
    choice = read_record(trials / "choice.json", TuningChoice)
    assert choice.chosen_trial != 1 and choice.scores[1] is None
    assert tuning.best_trial([None, 2.0, 1.0]) == 2 and tuning.best_trial([None, 3.0]) == 1
    with pytest.raises(ValueError, match="every one of the 2 trials diverged"):
        tuning.best_trial([None, None])


def test_an_ebt_more_than_5_percent_smaller_is_refused_too(tuned, tmp_path, monkeypatch):
    """E3: the ±5% condition in the other direction."""
    from equipoise.models.text_transformer import TextEnergy

    def ebt(module) -> bool:
        return any(isinstance(child, TextEnergy) for child in module.modules())

    original = text8_setup.parameter_count
    monkeypatch.setattr(text8_setup, "parameter_count", lambda module: int(
        original(module) * (0.9 if ebt(module) else 1)))  # fmt: skip
    root = copy_of(tuned, tmp_path)
    before = files(root)
    with pytest.raises(ValueError, match=r"differ by more than 5%.*ratio 0\.92"):
        run("final", root)
    assert files(root) == before


def test_c7_records_its_bpc_label_and_w5_its_override_in_the_run_record(finals, tmp_path):
    """E4."""
    root = finals_copy(finals, tmp_path)
    assert run("c7", root)
    records = [r for r in list_records(root / "results" / "c7") if r.KIND == "c7"]
    assert records and all(r.bpc_label is not None for r in records)
    assert {r.bpc_label for r in records if r.family == "autoregressive"} == {"exact"}
    assert run("w5", root)
    checkpoints = root / "checkpoints" / "w5"
    weight_decay = RunLog(checkpoints / "no_weight_decay" / "autoregressive" / "seed0" /
                          "log.jsonl").first()  # fmt: skip
    assert weight_decay.config["overrides"] == {"weight_decay": 0.0}
    langevin = RunLog(checkpoints / "no_langevin" / "ebt" / "seed0" / "log.jsonl").first()
    assert langevin.config["overrides"] == {}
    assert langevin.config["family"]["thinking"]["langevin_std"] == 0.0


def test_c5_checks_every_family_before_it_copies_anything(finals, tmp_path):
    """E5: a missing `final` record of the EBT stops the copy before the autoregressive model's
    records are written."""
    root = finals_copy(finals, tmp_path)
    missing = root / "results" / "final" / "ebt" / "seed1" / "mark-1.json"
    missing.unlink()
    whole = {len(DATA.train): FAST.c5_subsets[len(DATA.train)]}
    with pytest.raises(ValueError, match=r"ebt/seed1/mark-1\.json is missing: run final first"):
        run("c5", root, protocol=replace(FAST, c5_subsets=whole))
    assert not (root / "results" / "c5" / f"size-{len(DATA.train)}").exists()


def test_max_hours_stops_the_ebt_inside_a_branch_with_a_full_replay_buffer_and_resumes(
    tuned, tmp_path, monkeypatch
):
    """E6: every invocation stops each EBT run after a fixed number of optimizer steps, the
    first time at the first step of its first cool-down branch, with the replay buffer full
    (3 optimizer steps of 4 fresh rows); the resumed runs equal the uninterrupted ones bit for
    bit."""
    whole = copy_of(tuned, tmp_path / "whole")
    assert run("final", whole)
    log = RunLog(whole / "checkpoints" / "final" / "ebt" / "seed0" / "log.jsonl")
    branch = [r.step for r in log.records() if r.kind == "step" and r.phase == "branch"]
    stop = branch[0]
    capacity = 3 * FAST.effective_batch
    assert stop > 3
    original = text8_setup.engine_settings

    def settings(protocol, family, remaining):
        made = original(protocol, family, remaining)
        return replace(made, max_steps=stop) if family is Family.EBT else made

    monkeypatch.setattr(text8_setup, "engine_settings", settings)
    parts = copy_of(tuned, tmp_path / "parts")
    assert not run("final", parts)
    state = engine.read_state(parts / "checkpoints" / "final" / "ebt" / "seed0" / "resume.pt")
    assert (state["engine"]["phase"], state["engine"]["steps"]) == ("branch", stop)
    assert len(state["draws"]["objective"]["replay"]["rows"]) == capacity
    calls = 1
    while not run("final", parts):
        calls += 1
        assert calls < 50
    assert final_results(parts) == final_results(whole)
    whole_states, part_states = mark_states(whole), mark_states(parts)
    assert whole_states.keys() == part_states.keys()
    for name, value in whole_states.items():
        for key, tensor in value.items():
            assert torch.equal(tensor, part_states[name][key]), (name, key)


def test_a_diverged_pilot_run_is_counted_not_named_and_its_record_has_no_values(
    tuned, tmp_path, monkeypatch
):
    """The EBT's first pilot run, the third of the set, diverges. No line names it (the run order
    and the FLOPs per step would identify its family): the invocation ends with how many runs are
    done and how many diverged. Its record has no values; the pooled validation BPC pools the 3
    other runs, and each sample metric pools the non-null values of the sealed run records (a
    sample metric is null where the temperature search misses its target)."""
    root = copy_of(tuned, tmp_path)
    nan_gradient_at(monkeypatch, Family.EBT, 900, 5)
    stream = io.StringIO()
    stdout, sys.stdout = sys.stdout, stream
    try:
        assert run("pilot", root, sealed=tmp_path / "sealed", pilot_report=tmp_path / "p.json")
    finally:
        sys.stdout = stdout
    output = stream.getvalue().replace(str(tmp_path), "<tmp>")  # its name says "diverged"
    lines = [line for line in output.splitlines() if "diverged" in line]
    assert len(lines) == 1 and lines[0].endswith(" pilot: 4 of 4 runs done, 1 diverged")
    assert not any(str(family) in stream.getvalue() for family in FAMILIES)
    record = read_record(tmp_path / "sealed" / "runs" / "ebt-seed900" / pilot.RUN_FILE, PilotRun)
    assert record.diverged and set(record.metrics.values()) == {None}
    assert record.trunk_curve == []
    runs = [read_record(path, PilotRun) for path in sorted(tmp_path.rglob(pilot.RUN_FILE))]
    assert [r.diverged for r in runs].count(True) == 1
    report = read_record(tmp_path / "p.json", PilotReport)
    assert report.metrics["validation_bpc"]["runs"] == 3
    for name in FAST_EVALUATION.pilot_metrics:
        defined = sum(r.metrics[name] is not None for r in runs)
        assert report.metrics[name]["runs"] == defined, name


# Code and data apart: the protocol data files and the values every record carries


def test_the_full_tier_values_are_data_read_from_the_protocol_files(tmp_path):
    """The full tier's values are the TOML files, read field for field; the code fingerprint
    hashes Python source only, so no value is in it. A missing or an unknown field is refused."""
    import tomllib

    from equipoise.experiments import evaluation_config, protocol_config
    from equipoise.experiments.protocol_files import PROTOCOL_DIRECTORY, as_data, read_config
    from equipoise.metrics.latency import repeats_for_percentile
    from equipoise.training.optimizer import BETAS

    for config, path, sha256 in (
        (FULL, protocol_config.PROTOCOL_FILE, protocol_config.FULL_SHA256),
        (FULL_EVALUATION, evaluation_config.EVALUATION_FILE,
         evaluation_config.FULL_EVALUATION_SHA256),
    ):  # fmt: skip
        assert path.parent == PROTOCOL_DIRECTORY == PACKAGE / "protocol"
        written = tomllib.loads(path.read_text())
        assert written == {name: as_data(getattr(config, name)) for name in written}
        assert set(written) == set(config.__dataclass_fields__)
        assert sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
        assert config.source_sha256() == sha256
    assert FAST.source_sha256() is None and FAST_EVALUATION.source_sha256() is None
    assert FULL.thinking == protocol_config.S2_THINKING and FULL.beta2 == BETAS[1]
    assert FULL_EVALUATION.c6_timed_calls == repeats_for_percentile(0.9, 0.005, 0.99)
    for module in ("text8_lm", "text8_eval", "text8_pilot"):
        assert all(path.suffix == ".py" for path in fingerprint_files(module))
    # A value filled in the file is read as that value.
    text = protocol_config.PROTOCOL_FILE.read_text()
    filled = tmp_path / "filled.toml"
    filled.write_text(text.replace("confirmatory_seeds = { open = 1 }", "confirmatory_seeds = 6"))
    config, _ = read_config(protocol_config.ProtocolConfig, filled, protocol_config.CONVERTERS)
    assert config == replace(FULL, confirmatory_seeds=6)
    for changed, message in (
        (
            text.replace("confirmatory_seeds = { open = 1 }\n", ""),
            r"missing \['confirmatory_seeds'\]",
        ),
        ("extra = 1\n" + text, r"unknown \['extra'\]"),
    ):
        filled.write_text(changed)
        with pytest.raises(ValueError, match=message):
            read_config(protocol_config.ProtocolConfig, filled, protocol_config.CONVERTERS)


LATER = (
    "confirmatory_seeds", "robustness_seeds", "c5_subsets", "c7_seeds", "c7_divergence_rule",
    "c7_mark", "c7_characters", "w5_components", "w5_runs", "w5_mark", "w5_characters",
)  # fmt: skip
"""The training values fixed after tuning (design.md section 4.9, D-order)."""


def test_filling_a_value_tuning_did_not_use_leaves_every_choice_current(tmp_path):
    """Tune with every later value open, then fill them: every TuningChoice stays current and
    final runs. Each record carries the values it depends on and the file's SHA-256 (none at the
    fast tier)."""
    from equipoise.experiments.protocol_files import Open

    unfilled = replace(FAST, **{name: Open(1) for name in LATER})
    root = tmp_path / "run"
    assert run("tune", root, protocol=unfilled)
    for family in FAMILIES:
        choice = read_record(root / "results" / "tune" / str(family) / "choice.json", TuningChoice)
        assert choice.protocol == FAST.values("tune") == unfilled.values("tune")
        assert not set(LATER) & set(choice.protocol)
        assert choice.protocol_sha256 == {"training": None}
        assert choice.warmup == dataclasses.asdict(text8_setup.warmup_decision(FAST))
        assert choice.warmup_marks == list(FAST.warmup_marks())
    assert run(
        "pilot", root, sealed=tmp_path / "sealed", pilot_report=root / "pilot" / "pilot.json"
    )
    assert run("final", root)
    for record in list_records(root / "results" / "final"):
        assert record.protocol == FAST.values("final")
        assert record.protocol_sha256 == {"training": None}
    log = RunLog(root / "checkpoints" / "final" / "ebt" / "seed0" / "log.jsonl").first()
    assert log.config["protocol"] == FAST.run_values()


def test_a_value_tuning_used_changed_after_tuning_is_refused_naming_the_field(tuned, tmp_path):
    root = copy_of(tuned, tmp_path)
    before = files(root)
    larger = replace(FAST, effective_batch=8)
    with pytest.raises(ValueError, match=r"effective_batch \(recorded 4, now 8\); run tune again"):
        run("final", root, protocol=larger)
    with pytest.raises(ValueError, match=r"effective_batch \(recorded 4, now 8\)"):
        run("pilot", root, protocol=larger, sealed=tmp_path / "sealed",
            pilot_report=tmp_path / "p.json")  # fmt: skip
    assert files(root) == before and not (tmp_path / "sealed").exists()
    # A choice whose W was decided over other marks is refused too.
    path = root / "results" / "tune" / "ebt" / "choice.json"
    write_record(path, replace(read_record(path, TuningChoice), warmup_marks=[1]))
    with pytest.raises(ValueError, match=r"warmup_marks .*the common W was decided otherwise"):
        run("final", root)


def test_a_training_code_change_still_makes_the_choices_stale(tuned, tmp_path, monkeypatch):
    root = copy_of(tuned, tmp_path)
    before = files(root)
    edited(monkeypatch, PACKAGE / "experiments" / "training_stages.py")
    with pytest.raises(StaleResultsError, match="tuning choices of other training code"):
        run("final", root)
    assert files(root) == before


def test_c5_and_the_evaluation_refuse_a_final_record_of_other_values(finals, tmp_path):
    """The same rule for the records of `final` that C5 and the evaluation stages read: the code
    fingerprint and the values `final` depended on."""
    root = finals_copy(finals, tmp_path)
    path = root / "results" / "final" / "ebt" / "seed0" / "mark-1.json"
    record = read_record(path, MarkResult)
    write_record(path, replace(record, protocol={**record.protocol, "validate_every": 3}))
    before = files(root)
    whole = replace(FAST, c5_subsets={len(DATA.train): FAST.c5_subsets[len(DATA.train)]})
    for stage, protocol in (("c5", whole), ("c4", FAST)):
        with pytest.raises(ValueError, match=r"validate_every \(recorded 3, now 2\); run final"):
            run(stage, root, protocol=protocol)
    # Nothing but C5's check of the parameters, which a training stage writes first, is written.
    after = files(root)
    assert {name for name in after if after[name] != before.get(name)} == {
        "results/c5/parameters.json"
    }


def test_a_rerun_with_other_values_of_the_stage_is_refused_unless_replacing(finals, tmp_path):
    """A stage's own records written with other values of the stage are listed with the fields
    that differ and replaced only with --replace-other-code; a value of another stage (W5's mark)
    is no value of them."""
    root = finals_copy(finals, tmp_path)
    assert run("c7", root)
    assert run("c7", root, protocol=replace(FAST, w5_mark=16 * FAST_STEP_FLOPS))
    changed = replace(FAST, c7_characters=30_000)
    before = files(root)
    with pytest.raises(StaleResultsError, match=r"(?s)other protocol values.*\(c7_characters\)"):
        run("c7", root, protocol=changed)
    assert files(root) == before
    # The runs themselves were trained on another data size: the engine refuses them, so they
    # are moved aside first.
    shutil.move(root / "checkpoints" / "c7", tmp_path / "c7-aside")
    assert run("c7", root, protocol=changed, replace_other_code=True)
    records = [r for r in list_records(root / "results" / "c7") if r.KIND == "c7"]
    assert {r.protocol["c7_characters"] for r in records} == {30_000}


# The warm-up after tuning (owner, 2026-11-28)


def test_the_smallest_mark_the_common_w_admits():
    from equipoise.training.warmup import smallest_admissible_mark

    within = decide_warmup(2000, 0.999, 200_000, 10)  # ceiling 4000: W within it
    assert smallest_admissible_mark(within) == 2000 * 5 * 10
    assert decide_warmup(2000, 0.999, 100_000, 10).ceiling == 2000
    floor = decide_warmup(2000, 0.999, 50_000, 10)  # the floor over the ceiling of 1000
    assert floor.floor_over_ceiling and smallest_admissible_mark(floor) == 50_000


@pytest.mark.parametrize(
    ("stage", "field", "value"),
    [
        ("c7", "c7_mark", 11 * FAST_STEP_FLOPS),
        ("w5", "w5_mark", 11 * FAST_STEP_FLOPS),
        ("c5", "c5_subsets", {20_000: (11 * FAST_STEP_FLOPS,)}),
    ],
)
def test_a_later_mark_below_the_admissible_one_is_refused_and_w_stays_valid_for_final(
    tuned, tmp_path, stage, field, value
):
    """At the fast tier W = 4 is the floor over the ceiling at the smallest mark of 12 C, so the
    smallest mark it admits is 12 C: a mark of 11 C fixed after W is refused before any work,
    and the same W, with that mark filled, stays valid for final."""
    root = copy_of(tuned, tmp_path)
    before = files(root)
    small = replace(FAST, **{field: value})
    message = (
        rf"the {stage} mark of {11 * FAST_STEP_FLOPS} FLOPs is too small for the common W of 4 "
        rf"steps: the smallest mark it admits is {12 * FAST_STEP_FLOPS} FLOPs"
    )
    with pytest.raises(ValueError, match=message):
        run(stage, root, protocol=small)
    assert files(root) == before
    assert run("final", root, protocol=small)


# Smaller items


def test_w5_checks_the_warmup_against_each_components_step_cost_before_any_run(
    finals, tmp_path, monkeypatch
):
    """A component with more thinking steps costs the EBT more per step: W = 4 steps of it no
    longer end before the first cool-down of W5's mark, and W5 stops before any run."""
    more = ablations.Component(ablations.EBT_ONLY, ablations.thinking(steps_min=16, steps_max=16))
    monkeypatch.setitem(ablations.COMPONENTS, "more_steps", more)
    components = {Family.AUTOREGRESSIVE: ("no_weight_decay",), Family.EBT: ("more_steps",)}
    protocol = replace(FAST, w5_components=components)
    cost = text8_setup.largest_step_flops(protocol, Family.EBT, more.adjust)
    assert 4 * cost > 0.75 * FAST.w5_mark >= 4 * FAST_STEP_FLOPS
    root = finals_copy(finals, tmp_path)
    before = files(root)
    with pytest.raises(ValueError, match="the warm-up of 4 steps may need"):
        run("w5", root, protocol=protocol)
    assert files(root) == before


def test_the_evaluation_and_the_pilot_refuse_configurations_of_two_tiers(finals, tmp_path):
    other = replace(FAST_EVALUATION, tier="full")
    message = "the training configuration is of the fast tier and the evaluation configuration"
    root = finals_copy(finals, tmp_path)
    with pytest.raises(ValueError, match=message):
        run("c4", root, evaluation=other)
    with pytest.raises(ValueError, match=message):
        run("pilot", root, evaluation=other, sealed=tmp_path / "s", pilot_report=tmp_path / "p")
    assert not (tmp_path / "s").exists() and not (root / "results" / "c4").exists()
    with pytest.raises(KeyError):
        FAST_EVALUATION.unset("final")  # no evaluation fields for a stage that reads none


def test_the_initial_logits_type_and_the_sample_metrics_are_defined_once():
    from equipoise.experiments import generation_v11, sample_quality

    sources = [path.read_text() for path in PACKAGE.rglob("*.py")]
    signature = r"^InitialFn = Callable\[\[int, int, torch\.Generator\], Tensor\]"
    assert sum(re.findall(signature, text, re.M) != [] for text in sources) == 1
    assert sum(re.findall(r"^SAMPLE_METRICS = ", text, re.M) != [] for text in sources) == 1
    assert pilot.SAMPLE_METRICS is generation_v11.SAMPLE_METRICS is sample_quality.SAMPLE_METRICS
    assert "def ngram_value" not in (PACKAGE / "experiments" / "pilot.py").read_text()


def test_the_pilot_refuses_a_sealed_run_of_other_values(piloted, tmp_path):
    """The runs of one pilot are all of one protocol: a sealed run recorded with another value
    of the pilot's is refused, naming it, and nothing is written."""
    copy = tmp_path / "copy"
    shutil.copytree(piloted[0], copy)
    before = files(copy)
    more = replace(FAST_EVALUATION, sample_count=5)
    with pytest.raises(ValueError, match=r"sample_count \(recorded 4, now 5\)"):
        run("pilot", copy, evaluation=more, sealed=copy / "sealed",
            pilot_report=copy / "r" / "pilot.json")  # fmt: skip
    assert files(copy) == before


def test_the_evaluation_values_of_a_record_leave_out_the_marks_it_selects(finals, tmp_path):
    """`evaluation_marks` only selects the checkpoints, each record of one: changing another
    stage's marks makes no record stale. C6 depends on C2's knob grid and its timed calls."""
    for stage in ("c2", "c3", "c4", "c6", "t25", "step-sweep", "pilot"):
        assert "evaluation_marks" not in FAST_EVALUATION.values(stage)
    assert {"c2_knobs", "c6_timed_calls"} <= set(FAST_EVALUATION.values("c6"))
    root = finals_copy(finals, tmp_path)
    assert run("c4", root)
    marks = {**FAST_EVALUATION.evaluation_marks, "c2": (0,)}
    assert run("c4", root, evaluation=replace(FAST_EVALUATION, evaluation_marks=marks))


def toml_value(value) -> str:
    """`value`, as `protocol_files.as_data` writes it, in TOML."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, dict):
        return (
            "{ " + ", ".join(f"{json.dumps(k)} = {toml_value(v)}" for k, v in value.items()) + " }"
        )
    if isinstance(value, list):
        return "[" + ", ".join(toml_value(item) for item in value) + "]"
    return json.dumps(value) if isinstance(value, str) else repr(value)


def test_every_field_of_both_configurations_reads_back_from_a_protocol_file(tmp_path):
    """Each converter: the fast tier's values, every field set, written as a protocol file and
    read back, are the fast tier's values."""
    from equipoise.experiments import evaluation_config, protocol_config
    from equipoise.experiments.protocol_files import as_data, read_config

    for config, module in ((FAST, protocol_config), (FAST_EVALUATION, evaluation_config)):
        path = tmp_path / f"{type(config).__name__}.toml"
        path.write_text("".join(
            f"{name} = {toml_value(as_data(getattr(config, name)))}\n"
            for name in config.__dataclass_fields__
        ))  # fmt: skip
        read, _ = read_config(type(config), path, module.CONVERTERS)
        assert read == config


@pytest.mark.parametrize(
    ("setting", "value", "difference"),
    [
        ("gradient_clip", 0.5, "gradient_clip: run 1.0, resume 0.5"),
        (
            "micro_batches",
            {Family.AUTOREGRESSIVE: 1, Family.EBT: 1},
            "micro_batches: run 2, resume 1",
        ),
    ],
)
def test_a_finished_final_run_of_other_run_settings_is_refused_naming_its_directory(
    finals, tmp_path, setting, value, difference
):
    """A finished `final` run reused with one run setting changed: the stage refuses, naming the
    run directory and the setting, even with --replace-other-code. The tuned choices are
    restamped with the changed value, as if tuning had used it, so that the run reaches the
    engine's check of the finished run (`engine.finished_outcome`)."""
    root = finals_copy(finals, tmp_path)
    changed = replace(FAST, **{setting: value})
    for family in FAMILIES:
        path = root / "results" / "tune" / str(family) / "choice.json"
        write_record(
            path, replace(read_record(path, TuningChoice), protocol=changed.values("tune"))
        )
    restamp_pilot(root, changed)  # and the pilot rerun with it
    before = files(root)
    with pytest.raises(ValueError, match="holds a finished run that differs") as error:
        run("final", root, protocol=changed, replace_other_code=True)
    message = str(error.value)
    assert difference in message and "move the directory aside" in message
    assert f"{root}/checkpoints/final/autoregressive/seed0 holds" in message
    after = files(root)
    assert {name for name in after if after[name] != before.get(name)} <= {
        "results/final/parameters.json"
    }


def test_c3_scores_every_prompt_from_one_generator_of_the_declared_seed(
    finals, tmp_path, monkeypatch
):
    """The EBT's own score draws noise (its initial logits): within a checkpoint every prompt's
    score draws from one generator created once from the run's validation seed, so the prompts'
    draws are independent of one another and the whole is deterministic."""
    root = finals_copy(finals, tmp_path)
    seen = []
    original = sampling.EBTSampler.own_score

    def own_score(self, prompt, generated, generator):
        seen.append((id(generator), generator.initial_seed(), generator.get_state().clone()))
        return original(self, prompt, generated, generator)

    monkeypatch.setattr(sampling.EBTSampler, "own_score", own_score)
    evaluation = replace(FAST_EVALUATION, c3_prompts=(" the", " of", " a"))
    assert run("c3", root, evaluation=evaluation, seeds=[0])
    prompts = len(evaluation.c3_prompts)
    first = seen[:prompts]
    assert len({identity for identity, _, _ in first}) == 1
    seed = first[0][1]
    assert torch.equal(first[0][2], make_generator(seed).get_state())
    states = [state for _, _, state in first]
    assert all(not torch.equal(a, b) for a, b in itertools.pairwise(states))


def test_c3_times_the_own_score_at_its_knob(finals, tmp_path):
    """C3's own-score timing is made at C3's knob, 2 here, as its record says, after the own
    score's own warm-up calls."""
    root = finals_copy(finals, tmp_path)
    evaluation = replace(FAST_EVALUATION, c3_knob=2, own_score_warmup_calls=1)
    assert run("c3", root, evaluation=evaluation)
    records = list_records(root / "results" / "c3")
    assert len(records) == 4
    for record in records:
        timing = record.own_score_seconds
        assert (timing["knob"], timing["warmup"]) == (2, 1)


# One reuse check for every stage (owner, 2026-12-03: no record is reused on any mismatch)


@pytest.fixture(scope="module")
def every_stage(finals, piloted, tmp_path_factory) -> Path:
    """Every training stage and C4 complete after `final`, and the pilot's sealed runs."""
    root = tmp_path_factory.mktemp("every-stage") / "run"
    shutil.copytree(finals, root)
    for stage in ("warmup-robustness", "c5", "c7", "w5", "c4"):
        assert run(stage, root)
    return root


CUDA_SETTINGS = {
    "type": "cuda", "index": 0, "settings": dict(device_module.CONFIGURED), "configured": True,
    "gpu_name": "NVIDIA GeForce RTX 4090", "gpu_uuid": "GPU-58c4", "sm_count": 128,
    "compute_capability": "8.9", "cuda": "13.2", "cudnn": 92600,
    "nvml": {"name": "NVIDIA GeForce RTX 4090", "uuid": "GPU-58c4", "driver": "580.95.05",
             "power_limit_watts": 450.0, "memory_total_bytes": 25_757_220_864, "unread": {},
             "reason": None},
}  # fmt: skip
"""A CUDA device's settings record (`runtime.device.device_settings`)."""
CUDA_IDENTITY = device_module.platform_identity(CUDA_SETTINGS, torch.__version__)
OTHER_HOST = {
    **CUDA_SETTINGS, "gpu_uuid": "GPU-77aa",
    "nvml": {**CUDA_SETTINGS["nvml"], "uuid": "GPU-77aa", "driver": "595.71.05"},
}  # fmt: skip
"""The same GPU model on another host: another UUID and driver, every compared field the same."""


def moved_to(root: Path, settings: dict = CUDA_SETTINGS, only: str | None = None) -> None:
    """Every record under `root` that carries a runtime (and the pilot's report) as if made on
    the device `settings` (by default the CUDA device of `CUDA_SETTINGS`), its `device_settings`,
    which the platform identity reads, replaced; with `only`, the records under that path
    alone."""
    for path in sorted(root.rglob("*.json")):
        if only is not None and not path.is_relative_to(root / only):
            continue
        payload = json.loads(path.read_text())
        runtime = payload.get("runtime") if isinstance(payload, dict) else None
        if isinstance(runtime, dict) and "device_settings" in runtime:
            payload["runtime"] = {**runtime, "device_settings": settings}
            write_json(path, payload)  # as `write_record` writes it


def on_cuda(monkeypatch) -> None:
    """The current run on the CUDA device of `CUDA_SETTINGS`: its identity
    (`StageContext.identity`) and the runtime its records carry (`text8_setup.runtime`) both
    read that device's settings, as on a GPU; the work itself stays on the CPU."""
    monkeypatch.setattr(text8_setup, "device_settings", lambda device: CUDA_SETTINGS)


def mismatched(payload: dict, mismatch: str) -> dict:
    """A record's payload with one thing changed: its candidate, the torch version, the device
    type (CUDA for a record of the CPU) or the GPU (another SM count than `CUDA_SETTINGS`', a
    field of its identity, `runtime.device.GPU_FIELDS`)."""
    runtime = dict(payload["runtime"])
    if mismatch == "candidate":
        return {**payload, "candidate": {**payload["candidate"], "learning_rate": 0.123}}
    if mismatch == "torch":
        runtime["torch"] = "2.14.1"
    elif mismatch == "device_type":
        runtime["device"], runtime["device_settings"] = "cuda", CUDA_SETTINGS
    else:
        runtime["device"], runtime["device_settings"] = "cuda", {**CUDA_SETTINGS, "sm_count": 114}
    return {**payload, "runtime": runtime}


REUSED = {
    "tune": "results/tune/ebt/trial-0.json",
    "final": "results/final/autoregressive/seed0/mark-0.json",
    "warmup-robustness": "results/warmup-robustness/warmup-{w}/ebt/seed0.json",
    "c5": "results/c5/size-20000/ebt/seed0/mark-0.json",
    "c5 full size": "results/final/ebt/seed1/mark-0.json",
    "c7": "results/c7/initial/ebt/seed0.json",
    "c7 learning rate": "results/c7/lr-x2/autoregressive/seed0.json",
    "w5": "results/w5/identity/ebt/seed0.json",
    "c4": "results/c4/ebt/seed0/mark-1.json",
}
"""For each stage, a record it would reuse; "c5 full size" is the `final` record C5 copies."""
STAGE_OF = {"c5 full size": "c5", "c7 learning rate": "c7"}


REUSE_CASES = [
    (where, mismatch)
    for where in sorted(REUSED)
    for mismatch in ("candidate", "torch", "device_type", "gpu")
]


@pytest.mark.parametrize("stage", ["final", "warmup-robustness", "c5", "c7", "w5", "c4"])
def test_every_stage_reuses_the_records_of_another_host_of_the_same_gpu(
    every_stage, tmp_path, monkeypatch, stage
):
    """Every record and the pilot's report made on an RTX 4090 of another host (`OTHER_HOST`:
    another UUID and driver), the stage run on `CUDA_SETTINGS`' host: each stage reuses its
    records and writes no result (owner, 2026-12-03: the identity is the GPU model, its SM count
    and architecture and the CUDA and cuDNN versions, NVIDIA cuBLAS 13.2.2 section 2.1.4; the
    UUID and the driver are recorded, never compared). Before, the UUID and the driver were in
    the identity and every record was refused."""
    root = finals_copy(every_stage, tmp_path)
    moved_to(root, OTHER_HOST)
    on_cuda(monkeypatch)
    before = files(root / "results")
    assert run(stage, root)
    after = files(root / "results")
    assert {n for n in after if after[n] != before.get(n)} <= {f"{stage}/parameters.json"}


@pytest.mark.parametrize(("where", "mismatch"), REUSE_CASES)
def test_no_stage_reuses_a_record_of_another_candidate_or_platform(
    every_stage, tmp_path, monkeypatch, where, mismatch
):
    """Each stage, its records left in place, refuses the specific record made with another
    candidate, on another torch version, device type or GPU, naming it and the field, and writes
    nothing. For "gpu" the current run is on CUDA (its identity, `StageContext.identity`), every
    other record and the pilot's report made on that GPU too (`moved_to`), and the record on a
    GPU with another SM count: the refusal is that record's, not whichever check comes
    first."""
    root = finals_copy(every_stage, tmp_path)
    robustness = root / "results" / "warmup-robustness"
    warmups = sorted(p.name.split("-")[1] for p in robustness.iterdir() if p.is_dir())
    path = root / REUSED[where].format(w=warmups[0])
    if mismatch == "gpu":
        moved_to(root)
        on_cuda(monkeypatch)
    path.write_text(json.dumps(mismatched(json.loads(path.read_text()), mismatch)))
    stage = STAGE_OF.get(where, where)
    before = files(root)
    with pytest.raises(
        ValueError,
        match=rf"{re.escape(str(path))} was made from other data, on another platform or with "
        rf"another candidate \(.*{mismatch}",
    ):
        run(stage, root, protocol=FAST)
    after = files(root)
    assert {n for n in after if after[n] != before.get(n)} <= {f"results/{stage}/parameters.json"}


@pytest.mark.parametrize("mismatch", ["candidate", "torch", "device_type"])
def test_the_pilot_never_reuses_a_run_of_another_candidate_or_platform(tuned, tmp_path, mismatch):
    root, sealed = copy_of(tuned, tmp_path), tmp_path / "sealed"
    assert run("pilot", root, sealed=sealed, pilot_report=tmp_path / "p.json")
    pilot.archive_path(sealed).unlink()  # as if the first pilot had not been packed yet
    path = sorted((sealed / "runs").rglob(pilot.RUN_FILE))[0]
    path.write_text(json.dumps(mismatched(json.loads(path.read_text()), mismatch)))
    before = files(sealed)
    with pytest.raises(
        ValueError, match=rf"another platform or with another candidate \(.*{mismatch}"
    ):
        run("pilot", root, sealed=sealed, pilot_report=tmp_path / "again.json")
    assert files(sealed) == before


@pytest.mark.parametrize("gate", ["choice", "data", "pilot", "final"])
@pytest.mark.parametrize("stage", ["pilot", "c4"])
def test_a_stage_on_another_platform_than_its_inputs_is_refused_at_each_gate(
    finals, tmp_path, monkeypatch, gate, stage
):
    """One platform and one data set across every stage (PyTorch 2.15 Reproducibility notes:
    "Completely reproducible results are not guaranteed across PyTorch releases, individual
    commits, or different platforms"). `tune` and `final` made on the CPU, the stage run on
    CUDA: the tuned choice is refused (`read_choices`, before, a choice carried no platform);
    the choice made from other data likewise; the choices on CUDA with the pilot's report of
    the CPU, the report is refused (`check_pilot_report`); the choices and the report on CUDA
    with `final`'s records of the CPU, the `final` record is refused (`final_checkpoints`).
    Each before anything is written."""
    if stage == "pilot" and gate in ("pilot", "final"):
        pytest.skip("the pilot reads neither a pilot report nor final")
    root = finals_copy(finals, tmp_path)
    choice = root / "results" / "tune" / "ebt" / "choice.json"
    if gate == "data":
        choice.write_text(json.dumps({**json.loads(choice.read_text()), "data_sha256": "0" * 64}))
        expected = rf"{re.escape(str(choice))} was made from other data.*data_sha256"
    else:
        on_cuda(monkeypatch)
        if gate == "choice":
            expected = (
                r"results/tune/\w+/choice\.json was made from other data, on another platform"
            )
        else:
            moved_to(root, only="results/tune")
            if gate == "final":
                moved_to(root, only="pilot")
                expected = (
                    r"results/final/\w+/seed\d+/mark-\d+\.json was made from other data, "
                    r"on another platform"
                )
            else:
                expected = "is the pilot of another platform"
    sealed = tmp_path / "sealed"
    before = files(root)
    options = {"sealed": sealed, "pilot_report": tmp_path / "again.json"} if stage == "pilot" \
        else {}  # fmt: skip
    with pytest.raises(ValueError, match=expected):
        run(stage, root, **options)
    assert files(root) == before
    assert not sealed.exists() or files(sealed) == {}


def test_an_evaluation_stage_refuses_a_final_record_of_another_candidate(finals, tmp_path):
    """A `final` record trained with another candidate than the family's tuned choice is refused
    by an evaluation stage before anything is written (`final_checkpoints`); before, its
    candidate was never compared."""
    root = finals_copy(finals, tmp_path)
    (mark,) = FAST_EVALUATION.evaluation_marks["c4"]
    path = root / "results" / "final" / "ebt" / "seed0" / f"mark-{mark}.json"
    payload = json.loads(path.read_text())
    path.write_text(json.dumps({**payload, "candidate": {**payload["candidate"],
                                                         "learning_rate": 0.123}}))  # fmt: skip
    before = files(root)
    with pytest.raises(ValueError, match=rf"{re.escape(str(path))} .*another candidate.*candidate"):
        run("c4", root)
    assert files(root) == before


def test_an_evaluation_record_of_another_checkpoint_training_is_not_reused(every_stage, tmp_path):
    root = finals_copy(every_stage, tmp_path)
    path = root / REUSED["c4"]
    path.write_text(json.dumps({**json.loads(path.read_text()), "training_fingerprint": "old"}))
    before = files(root)
    with pytest.raises(ValueError, match="evaluated a checkpoint of other training code"):
        run("c4", root)
    assert files(root) == before


@pytest.mark.parametrize("stage", ["c4", "t25"])
def test_an_evaluation_stage_checks_the_pilot_before_writing_an_excluded_checkpoint(
    diverged_finals, tmp_path, stage
):
    """The pilot gate comes before `final_checkpoints`, which writes the EvaluationExcluded
    records of a diverged `final` run (design.md section 4.9, item 28, the D-order): without the
    pilot's report nothing is written."""
    root = finals_copy(diverged_finals, tmp_path)
    assert (root / "results" / "final" / "ebt" / "seed1" / "diverged.json").exists()
    with pytest.raises(ValueError, match="the pilot's pooled report is missing"):
        run(stage, root, pilot_report=tmp_path / "absent.json")
    assert not (root / "results" / stage).exists()


def test_item_10s_sweep_counts_are_fixed_before_any_measurement():
    """The owner's decision of 2026-12-03 (design.md section 4.9, item 10): 1, 2, 3 and 4 within
    and around the trained k = 2 to 4, then 8 and 16 beyond it; declared in the protocol file,
    no longer open, so that the counts cannot follow the results."""
    assert FULL_EVALUATION.step_sweep_counts == (1, 2, 3, 4, 8, 16)
    assert not any(name.startswith("step_sweep_counts")
                   for name in FULL_EVALUATION.unset("step-sweep"))  # fmt: skip


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA backend not available")
def test_on_cuda_two_training_runs_in_one_process_each_log_their_own_peak(tmp_path):
    """An EBT run, then an autoregressive run, which needs less memory, in one process: the
    second's logged peak is its own, below the first's (`build_run` starts each run's peak,
    `runtime.memory.start_peak`); without the reset it would be at least the first's."""
    from equipoise.runtime.device import select_device

    device = select_device("cuda")
    candidate = {"learning_rate": 1e-2, "step_size": 0.5}
    peaks = []
    for family in (Family.EBT, Family.AUTOREGRESSIVE):
        spec = text8_setup.RunSpec(
            "final", family, candidate, 0, tmp_path / str(family), FAST.marks[:1], SPLITS.train,
            text8_setup.warmup_decision(FAST),
        )  # fmt: skip
        setup, _ = text8_setup.build_run(
            FAST, spec, SPLITS.vocabulary, SPLITS.validation, "d", "f", device, Clock(),
            lambda *values: None,
        )  # fmt: skip
        settings = replace(text8_setup.engine_settings(FAST, family, None), max_steps=3)
        engine.train_to_marks(setup, settings)
        peaks.append(max(r.peak_memory_bytes for r in setup.log.records() if r.kind == "step"))
    assert 0 < peaks[1] < peaks[0], peaks
