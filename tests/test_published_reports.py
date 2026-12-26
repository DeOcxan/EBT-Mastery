"""Every published report regenerates from the committed per-seed result files.

Each report is rebuilt with the report functions of tools/ and src/ as they are, written to
tmp_path and compared with the committed file: JSON number by number, tables character by
character. Only result files are read: no checkpoint, no data and no device. Figures (PNG) are
not compared and are not drawn.

The code fingerprint is a property of the run that wrote a result, not of the current code: the
tests take it from the committed per-seed result files, so that the published reports keep
regenerating after the code changes.
"""

import argparse
import hashlib
import json
import math
import shutil
from pathlib import Path

import pytest

import test_pilot_tool
from equipoise.experiments import inference_g3_g4 as core
from equipoise.experiments import inference_g5 as g5
from equipoise.experiments import runner
from equipoise.experiments.records_v11 import write_record
from equipoise.results import read_json, write_json
from tools import g5_report, mnist_report, regression_g2_report, text8_report, text_report
from tools import pilot as pilot_tool
from tools.v11_budget import common as v11_budget_common
from tools.v11_budget import flops as v11_flops
from tools.v11_budget import metric_choice as v11_metric_choice
from tools.v11_budget import project as v11_project
from tools.v11_budget import schema as v11_schema
from tools.v11_budget.__main__ import main as v11_main

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
TASKS = ("regression", "mnist", "text")
TIER = "full"
MANIFEST = Path(__file__).parent / "data" / "v1_0_inputs.sha256"
"""SHA-256 of every v1.0 input under results/: the per-seed result files, the search.json files,
the search entries under search/<model>/ and the measurement files."""


def assert_same(produced, committed, where: str = "") -> None:
    """Equal structure, types and values; floats equal to 12 significant digits. The types must
    be the same: an integer is not accepted for a float, nor a bool for an integer."""
    assert type(produced) is type(committed), (
        f"{where}: {type(produced).__name__} {produced!r} != "
        f"{type(committed).__name__} {committed!r}"
    )
    if isinstance(committed, dict):
        assert sorted(produced) == sorted(committed), f"{where}: keys differ"
        for key in committed:
            assert_same(produced[key], committed[key], f"{where}.{key}")
    elif isinstance(committed, list):
        assert len(produced) == len(committed), f"{where}: lengths differ"
        for i, (a, b) in enumerate(zip(produced, committed, strict=True)):
            assert_same(a, b, f"{where}[{i}]")
    elif isinstance(committed, float):
        assert math.isclose(produced, committed, rel_tol=1e-12, abs_tol=0.0), (
            f"{where}: {produced!r} != {committed!r}"
        )
    else:
        assert produced == committed, f"{where}: {produced!r} != {committed!r}"


def recorded_fingerprint(directory: Path) -> str:
    """The one code fingerprint recorded by the committed per-seed result files under
    `directory`; fails if they record more than one or none."""
    found = {read_json(path)["code_fingerprint"] for path in directory.rglob("*-seed*.json")}
    assert len(found) == 1, f"{directory}: per-seed fingerprints {sorted(found)}"
    return found.pop()


def written(path: Path, payload) -> object:
    """The payload as it is read back from a file written by write_json."""
    write_json(path, payload)
    return json.loads(path.read_text())


@pytest.mark.parametrize("name", TASKS)
def test_g3_g4_summary_and_table(name, tmp_path):
    task = core.load_task(name)
    output = RESULTS / name / "g3_g4" / TIER
    committed = read_json(output / "summary.json")
    summary = core.summarize(task, list(task.models), list(task.report_seeds), output)
    # The three fields execute() adds after summarize(); a full run reuses no stale file.
    summary["reused_stale_files"] = []
    summary["code_fingerprint"] = recorded_fingerprint(output)
    summary["fingerprint_module"] = task.module
    assert_same(written(tmp_path / "summary.json", summary), committed, f"{name} summary")
    (tmp_path / "table.md").write_text(core.table(task.name, summary))
    assert (tmp_path / "table.md").read_text() == (output / "table.md").read_text()


@pytest.mark.parametrize("name", TASKS)
def test_g5_report_and_table(name, tmp_path):
    directory = RESULTS / name / "g5" / TIER
    report = g5_report.task_report(RESULTS, name, TIER)
    assert_same(written(tmp_path / "g5.json", report), read_json(directory / "g5.json"), name)
    (tmp_path / "table.md").write_text(g5_report.table(report))
    assert (tmp_path / "table.md").read_text() == (directory / "table.md").read_text()


def search_of(directory: Path):
    path = directory / "search.json"
    return read_json(path) if path.exists() else None


@pytest.mark.parametrize(
    ("directory", "render"),
    [
        ("regression/g2", lambda d: regression_g2_report.table(regression_g2_report.load(d))),
        ("mnist/denoising", lambda d: mnist_report.table(mnist_report.load(d), search_of(d))),
        ("text/lm", lambda d: text_report.table(text_report.load(d), search_of(d))),
    ],
)
def test_training_table(directory, render, tmp_path):
    source = RESULTS / directory / TIER
    (tmp_path / "table.md").write_text(render(source))
    assert (tmp_path / "table.md").read_text() == (source / "table.md").read_text()


G5_DIRECTORIES = (
    ("regression", "regression/g5/full"),
    ("text", "text/g5/full"),
    *(("mnist", f"mnist/g5/full/noise-{level:g}") for level in sorted(g5.MNIST_LEVELS)),
)
"""Every directory of G5 results, with its task."""


@pytest.mark.parametrize(("name", "directory"), G5_DIRECTORIES)
def test_g5_summary(name, directory, tmp_path):
    """The summary of G5 results, as `inference_g5.execute` writes it, from the per-seed files;
    the settings and the fingerprint are those recorded by the runs."""
    source = RESULTS / directory
    task = g5.TASKS[name]
    summary = core.summarize(task, list(task.models), list(task.report_seeds), source)
    settings = {
        json.dumps(read_json(path)["settings"], sort_keys=True)
        for path in source.glob("*-seed*.json")
    }
    assert len(settings) == 1
    summary["settings"] = json.loads(settings.pop())
    summary["reused_stale_files"] = []
    summary["code_fingerprint"] = recorded_fingerprint(source)
    summary["fingerprint_module"] = g5.EXPERIMENT
    committed = read_json(source / "summary.json")
    assert_same(written(tmp_path / "summary.json", summary), committed, directory)


def test_text_samples(tmp_path):
    source = RESULTS / "text/lm" / TIER
    (tmp_path / "samples.md").write_text(text_report.samples(text_report.load(source)))
    assert (tmp_path / "samples.md").read_text() == (source / "samples.md").read_text()


@pytest.mark.parametrize("directory", ["regression/g2", "mnist/denoising", "text/lm"])
def test_search_choice(directory):
    """Each model's recorded choice in search.json is the choice of the selection rule over the
    configurations it lists."""
    search = read_json(RESULTS / directory / TIER / "search.json")
    for record in search["models"].values():
        chosen = runner.choose(record["tried"])["candidate"]
        assert runner.same_configuration(chosen, record["chosen"])


def entry_name(candidate: dict) -> str:
    """`runner.candidate_name` of a recorded configuration."""
    return "_".join(
        f"{key}={candidate[key]}" for key in sorted(candidate) if candidate[key] is not None
    )


@pytest.mark.parametrize("directory", ["regression/g2", "mnist/denoising", "text/lm"])
def test_every_search_entry_equals_its_file_under_search(directory):
    """Each `tried` entry of search.json that has a file under search/ equals it, and every file
    under search/ is such an entry."""
    source = RESULTS / directory / TIER
    compared = set()
    for model, record in read_json(source / "search.json")["models"].items():
        for entry in record["tried"]:
            path = source / "search" / model / f"{entry_name(entry['candidate'])}.json"
            if path.exists():
                assert_same(entry, read_json(path), path.relative_to(RESULTS).as_posix())
                compared.add(path)
    assert compared == set((source / "search").rglob("*.json"))


COVERED = {
    *(f"{name}/g3_g4/full/{file}" for name in TASKS for file in ("summary.json", "table.md")),
    *(f"{name}/g5/full/{file}" for name in TASKS for file in ("g5.json", "table.md")),
    *(f"{directory}/summary.json" for _, directory in G5_DIRECTORIES),
    *(f"{d}/full/{file}" for d in ("regression/g2", "mnist/denoising", "text/lm")
      for file in ("table.md", "search.json")),
    "text/lm/full/samples.md",
    # Checked by tests/test_recorded_measurements.py:
    "text/measurements-2026-11-21/budget/choice.json",
    "text/measurements-2026-11-21/budget/section-18.8.md",
    "text/measurements-2026-11-21/mps-gradients/mps-decision.txt",
}  # fmt: skip
"""Every file under results/ that is not an input: each is checked by a test of this module or
of test_recorded_measurements."""


def is_input(relative: str) -> bool:
    """An input of the checked files: a per-seed result file, a file of a search, a measurement
    record (*.jsonl), a memory record or a figure (*.png)."""
    path = Path(relative)
    return (
        ("-seed" in path.name and path.suffix == ".json")
        or "search" in path.parts[:-1]
        or path.suffix in (".jsonl", ".png")
        or path.name == "memory.json"
        or path.name.startswith("memory-")
    )  # fmt: skip


V11_STAGE1, V11_TEXT8 = "v1.1-stage1", "text8"
"""The v1.1 directories under results/: the Stage 1 measurements and the text8 stages."""
V11_REGENERATED = {
    "projection.md",
    "flops.md",
    "metric_choice.md",
    "pilot.md",
    "report.json",
    "report.md",
}
"""The v1.1 reports regenerated from their inputs and compared byte for byte (with the C2
figures, report/figures/*.png)."""


def v11_kind(relative: str) -> str | None:
    """How a v1.1 file under results/ is checked: "regenerated" (compared byte for byte with its
    regeneration), "recorded" (a recorded measurement, checked for its schema and stamp by
    `tools.v11_budget.schema`), "input" (a record of a stage or the pilot, an input of the
    reports, carrying its own stamp); None for a file of no v1.1 directory, or one that no check
    covers."""
    path = Path(relative)
    if path.parts[0] not in (V11_STAGE1, V11_TEXT8):
        return None
    if path.name in V11_REGENERATED or ("figures" in path.parts and path.suffix == ".png"):
        return "regenerated"
    if path.parts[0] == V11_STAGE1 and (
        path.name in v11_schema.LINES
        or path.name in v11_schema.DOCUMENTS
        or path.name in v11_schema.TEXTS
        or path.name in ("command.json", "projection.json", "pilot.json")
    ):
        return "recorded"
    if path.parts[0] == V11_TEXT8 and path.suffix in (".json", ".jsonl"):
        return "input"
    return None


def test_every_file_under_results_is_an_input_or_checked():
    """Every file under results/, less the inputs, is checked by a test; every file of a v1.1
    directory by the v1.1 checks below."""
    every = {path.relative_to(RESULTS).as_posix() for path in RESULTS.rglob("*")
             if path.is_file() and not path.match(v11_schema.LOCAL)}  # fmt: skip
    assert every  # the logs (`schema.LOCAL`) are local diagnostics, ignored by git, no record
    v11 = {name for name in every if Path(name).parts[0] in (V11_STAGE1, V11_TEXT8)}
    assert {name for name in v11 if v11_kind(name) is None} == set()
    assert {name for name in every - v11 if not is_input(name)} == COVERED


def stage1_directories(results: Path = RESULTS) -> list[Path]:
    """The Stage 1 measurement directories: results/v1.1-stage1/<date>/ and their <tier>/."""
    return sorted(
        path.parent for path in (results / V11_STAGE1).glob("*/**/command.json")
    ) + sorted(path.parent for path in (results / V11_STAGE1).glob("*/*/pilot.json"))


def stage1_problems(directory: Path, tmp: Path) -> list[str]:
    """The schema and stamp problems of a Stage 1 directory, and every regenerated report that
    differs from its regeneration (projection.md from the recorded arguments, flops.md from
    flops.jsonl, pilot.md from pilot.json), each regenerated into `tmp` once the records hold
    their schema."""
    found = v11_schema.problems(directory)
    if found:
        return found  # records that break their schema cannot be regenerated from
    copy = tmp / directory.name
    shutil.copytree(directory, copy)
    if (directory / "flops.md").exists():
        records = v11_budget_common.read_lines(directory / "flops.jsonl")
        if (directory / "flops.md").read_text() != v11_flops.markdown(records):
            found.append(f"{directory / 'flops.md'} differs from its regeneration")
    if (directory / "metric_choice.md").exists():
        record = read_json(directory / "metric_choice.json")
        if (directory / "metric_choice.md").read_text() != v11_metric_choice.markdown(record):
            found.append(f"{directory / 'metric_choice.md'} differs from its regeneration")
    if (directory / "projection.md").exists():
        recorded = read_json(directory / "projection.json")["arguments"]
        args = argparse.Namespace(**recorded, output=copy, max_hours=None, command="project")
        v11_project.run(args)
        for name in ("projection.md", "projection.json"):
            if (copy / name).read_bytes() != (directory / name).read_bytes():
                found.append(f"{directory / name} differs from its regeneration")
    if (directory / "pilot.md").exists():
        (copy / "pilot.md").unlink()
        if pilot_tool.format_pilot(copy).read_bytes() != (directory / "pilot.md").read_bytes():
            found.append(f"{directory / 'pilot.md'} differs from its regeneration")
    return found


@pytest.mark.parametrize("directory", stage1_directories(), ids=str)
def test_every_stage_1_directory_holds_its_schema_and_regenerates(directory, tmp_path):
    assert stage1_problems(directory, tmp_path) == []


def report_problems(report: Path, tmp: Path) -> list[str]:
    """Every file of a text8 report directory (results/text8/lm/<tier>/report/) that differs
    from its regeneration from the records and the recorded pilot.json."""
    recorded = read_json(report / "report.json")
    pilot = Path(recorded["pilot"]["path"])
    paths = text8_report.write(report.parent, pilot, recorded["tier"], tmp / "report")
    return [
        f"{report / p.relative_to(tmp / 'report')} differs from its regeneration"
        for p in paths
        if p.read_bytes() != (report / p.relative_to(tmp / "report")).read_bytes()
    ]


@pytest.mark.parametrize("report", sorted(RESULTS.glob("text8/lm/*/report")), ids=str)
def test_every_text8_report_regenerates_byte_for_byte(report, tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)  # the recorded pilot.json path is relative to the repository
    assert report_problems(report, tmp_path) == []


def test_the_v1_1_checks_find_a_changed_report_or_record(tmp_path):
    """On a Stage 1 directory made here by the tools (M5 on a tiny size, M1b, pilot.md): no
    problem; then a changed flops.md, projection.md, pilot.md and record are each found."""
    results = tmp_path / "results"
    directory = results / V11_STAGE1 / "2026-12-01"
    assert v11_main(["flops", str(directory), "--sizes", "8x1", "--head-width", "4",
                     "--context", "8", "--steps", "2"]) == 0  # fmt: skip
    assert v11_main(["project", str(directory), "--sizes", "8x1", "--context", "8"]) == 0
    tier = directory / "fast"
    tier.mkdir()
    write_record(tier / "pilot.json", test_pilot_tool.REPORT)
    pilot_tool.format_pilot(tier)
    assert stage1_directories(results) == [directory, tier]
    assert [stage1_problems(d, tmp_path / f"a{i}") for i, d in enumerate([directory, tier])] == [
        [], []]  # fmt: skip
    every = {p.relative_to(results).as_posix() for p in results.rglob("*") if p.is_file()}
    assert {v11_kind(name) for name in every} == {"regenerated", "recorded"}
    for name in ("flops.md", "projection.md"):
        original = (directory / name).read_bytes()
        (directory / name).write_bytes(original + b"x")
        assert any(name in p for p in stage1_problems(directory, tmp_path / f"b-{name}"))
        (directory / name).write_bytes(original)
    (tier / "pilot.md").write_text("changed")
    assert any("pilot.md" in p for p in stage1_problems(tier, tmp_path / "c"))
    lines = (directory / "flops.jsonl").read_text().splitlines()
    (directory / "flops.jsonl").write_text(lines[0].replace('"rows"', '"rows2"') + "\n")
    assert any("flops.jsonl:1" in p for p in stage1_problems(directory, tmp_path / "d"))


def manifest_entries(manifest: Path = MANIFEST) -> dict[str, str]:
    """The SHA-256 of each file of the manifest, by its path relative to results/."""
    entries = {}
    for line in manifest.read_text().splitlines():
        digest, name = line.split("  ", 1)
        entries[name] = digest
    return entries


def v1_0_directories() -> set[str]:
    """The v1.0 directories, relative to results/: <task>/<experiment>/<tier> of each result
    file of the manifest, and <task>/<measurements directory> of each measurement record."""
    directories = set()
    for name in manifest_entries():
        parts = Path(name).parts
        tiered = len(parts) > 3 and parts[2] == TIER
        directories.add("/".join(parts[:3] if tiered else parts[:2]))
    return directories


REGENERATED = {
    name
    for name in COVERED
    if Path(name).name in ("table.md", "summary.json", "g5.json", "samples.md")
}
"""The reports that the tests above regenerate from the inputs and compare."""

FIGURES = {
    "mnist/denoising/full/examples.png", "mnist/denoising/full/validation.png",
    "regression/g2/full/density_mdn.png", "regression/g2/full/predictions.png",
    *(f"regression/g2/full/energy_{model}.png" for model in (
        "ebt_combined", "ebt_contrastive", "ebt_mse", "ebt_regularized", "ibc", "ired",
        "ired_k9",
    )),
    "text/lm/full/validation.png",
}  # fmt: skip
"""The v1.0 figures under the v1.0 directories (not compared, not inputs)."""


def is_v1_0_input(relative: Path) -> bool:
    """A file anywhere under a v1.0 directory (`v1_0_directories`, any depth), other than the
    reports regenerated from the inputs (REGENERATED) and the v1.0 figures (FIGURES): such a
    file must be an entry of the manifest. Files outside these directories, such as those of
    v1.1 runs, are not v1.0 inputs whatever their names."""
    name = relative.as_posix()
    return (
        any(name.startswith(f"{directory}/") for directory in v1_0_directories())
        and name not in REGENERATED
        and name not in FIGURES
    )


def manifest_differences(results: Path) -> list[str]:
    """Every difference between the v1.0 inputs under `results` and the manifest: a file
    added, removed or changed."""
    recorded = manifest_entries()
    found = {
        path.relative_to(results).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(results.rglob("*"))
        if path.is_file() and is_v1_0_input(path.relative_to(results))
    }
    return [
        *(f"added {name}" for name in sorted(set(found) - set(recorded))),
        *(f"removed {name}" for name in sorted(set(recorded) - set(found))),
        *(f"changed {name}" for name in sorted(found) if name in recorded
          and found[name] != recorded[name]),
    ]  # fmt: skip


def test_a_v1_1_file_is_not_taken_for_a_v1_0_input():
    """Only the v1.0 directories count, not the file names."""
    assert not is_v1_0_input(Path("text8/lm/full/transformer-seed0.json"))
    assert not is_v1_0_input(Path("text8/lm/full/search.json"))
    assert not is_v1_0_input(Path("v1.1-stage1/text/lm/full/transformer-seed0.json"))
    assert not is_v1_0_input(Path("v1.1-stage1/mnist/g5/full/ebt-seed0.json"))
    assert is_v1_0_input(Path("text/lm/full/transformer-seed0.json"))
    assert is_v1_0_input(Path("text/lm/full/search/transformer/new.json"))
    assert not is_v1_0_input(Path("text/lm/full/table.md"))


@pytest.mark.parametrize(
    "added",
    ["mnist/g5/full/ebt-seed0.json", "text/lm/full/extra/x-seed0.json", "text/lm/full/new.png"],
)
def test_a_file_added_anywhere_under_a_v1_0_directory_is_found(tmp_path, added):
    """On a copy of results/: a new file beside the v1.0 noise levels, and one in a new
    subdirectory and a new figure are reported; files of v1.1 directories beside them are not."""
    results = tmp_path / "results"
    shutil.copytree(RESULTS, results)
    assert manifest_differences(results) == []
    for name in ("text8/lm/full/transformer-seed0.json", "v1.1-stage1/text/lm/full/x-seed0.json"):
        (results / name).parent.mkdir(parents=True, exist_ok=True)
        (results / name).write_text("{}")
    assert manifest_differences(results) == []
    (results / added).parent.mkdir(parents=True, exist_ok=True)
    (results / added).write_text("{}")
    assert manifest_differences(results) == [f"added {added}"]


def test_the_v1_0_inputs_are_those_of_the_committed_manifest():
    """No v1.0 input under results/ is changed, added or removed: the reports above regenerate
    from these files, so a changed input could pass unnoticed with a changed report."""
    assert manifest_differences(RESULTS) == []


def test_a_log_is_a_local_diagnostic_and_no_record():
    """The logs of the measurements are gitignored local diagnostics, which can hold machine
    paths: no check counts them as published records (owner, 2026-12-03)."""
    for name in ("timing.log", "measure-stderr.log"):
        path = Path(V11_STAGE1) / "2026-11-29" / name
        assert path.match(v11_schema.LOCAL) and v11_kind(path.as_posix()) is None
    assert "*.log" in (Path(__file__).resolve().parents[1] / ".gitignore").read_text().split()
