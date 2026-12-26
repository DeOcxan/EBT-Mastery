"""The shared command line: the path rule, the repository-root check and where files go."""

import argparse
import os
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

import pytest

from equipoise.experiments import cli
from equipoise.experiments.cli import (
    PROJECT,
    RunPaths,
    experiment_parser,
    require_repository_root,
    run_paths,
)

ROOT = Path(__file__).resolve().parents[1]
ENV = {
    **os.environ,
    "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(ROOT)]),
    "PYTHONDONTWRITEBYTECODE": "1",
}


def tree(directory: Path, excluded: tuple[Path, ...] = ()) -> dict[str, tuple]:
    """Every file and directory under `directory`, except those under `excluded`: files with
    their size and modification time, directories with their modification time (which changes
    when an entry is created or removed in them)."""
    if not directory.exists():
        return {}
    entries = {}
    for path in sorted(directory.rglob("*")):
        if any(path == e or path.is_relative_to(e) for e in excluded):
            continue
        status = path.stat()
        kind = "file" if path.is_file() else "directory"
        size = status.st_size if path.is_file() else None
        entries[path.relative_to(directory).as_posix()] = (kind, size, status.st_mtime_ns)
    return entries


def snapshot(tmp_path: Path, *excluded: Path) -> dict[str, dict]:
    """The trees of `tmp_path` (without `excluded`) and of results/ and checkpoints/ of the
    repository."""
    return {
        "tmp": tree(tmp_path, excluded),
        "results": tree(ROOT / "results"),
        "checkpoints": tree(ROOT / "checkpoints"),
    }


def fake_root(directory: Path) -> Path:
    """A directory that passes the root check: it holds a copy of the repository's
    pyproject.toml and nothing else."""
    directory.mkdir(parents=True)
    shutil.copy(ROOT / "pyproject.toml", directory / "pyproject.toml")
    return directory


@pytest.mark.parametrize(
    ("output", "checkpoints", "expected"),
    [
        (None, None, RunPaths(Path("results/text/lm/fast"), Path("checkpoints/text_lm/fast"))),
        (None, "ck", RunPaths(Path("results/text/lm/fast"), Path("ck"))),
        ("out", None, RunPaths(Path("out"), Path("out/checkpoints"))),
        ("out", "ck", RunPaths(Path("out"), Path("ck"))),
    ],
)
def test_run_paths_for_every_combination_of_output_and_checkpoints(output, checkpoints, expected):
    arguments = ["--tier", "fast", "--device", "cpu"]
    arguments += ["--output", output] if output else []
    arguments += ["--checkpoints", checkpoints] if checkpoints else []
    args = experiment_parser("text_lm", "test").parse_args(arguments)
    assert run_paths(args, "text_lm", Path("results/text/lm")) == expected


def test_the_parser_has_the_shared_options_and_leaves_defaults_to_the_experiment():
    args = experiment_parser("text_lm", "test", ("ebt", "transformer")).parse_args(
        ["--tier", "full", "--device", "mps", "--seeds", "0", "3", "--models", "ebt"]
    )
    assert vars(args) == {
        "tier": "full",
        "device": "mps",
        "output": None,
        "checkpoints": None,
        "data": None,
        "reuse_stale": False,
        "replace_other_code": False,
        "seeds": [0, 3],
        "models": ["ebt"],
    }
    with pytest.raises(SystemExit):
        experiment_parser("text_lm", "test", ("ebt",)).parse_args(
            ["--tier", "full", "--device", "cpu", "--models", "transformer"]
        )


def test_the_root_check_accepts_only_a_directory_whose_pyproject_names_the_project(tmp_path):
    assert require_repository_root(ROOT) == ROOT
    root = fake_root(tmp_path / "root")
    assert require_repository_root(root) == root.resolve()
    for name, content in [("empty", None), ("other", '[project]\nname = "other"\n')]:
        directory = tmp_path / name
        directory.mkdir()
        if content is not None:
            (directory / "pyproject.toml").write_text(content)
        with pytest.raises(SystemExit) as error:
            require_repository_root(directory)
        message = str(error.value)
        assert str(directory.resolve()) in message and PROJECT in message
        assert "not the repository root" in message
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "pyproject.toml").write_text("[project\n")
    with pytest.raises(SystemExit) as error:
        require_repository_root(broken)
    message = str(error.value)
    assert message.startswith(f"{broken.resolve() / 'pyproject.toml'} is not valid TOML: ")
    assert "not the repository root" not in message


@pytest.mark.parametrize(
    "command",
    [
        ["-m", "equipoise.experiments.regression_g2", "--tier", "fast", "--device", "cpu"],
        ["-m", "equipoise.experiments.inference_g5", "--task", "regression", "--tier", "fast",
         "--device", "cpu"],
        ["-m", "tools.g5_report"],
        ["-m", "tools.regression_g2_report", "results/regression/g2/fast"],
    ],
    ids=["experiment", "inference", "tool-default-input", "tool-relative-input"],
)  # fmt: skip
def test_started_outside_the_root_an_experiment_or_tool_stops_and_writes_nothing(tmp_path, command):
    working = tmp_path / "elsewhere"
    working.mkdir()
    (working / "results/regression/g2/fast").mkdir(parents=True)
    before = snapshot(tmp_path)
    done = subprocess.run(
        [sys.executable, *command], cwd=working, env=ENV, capture_output=True, text=True
    )
    assert done.returncode != 0
    assert "not the repository root" in done.stderr and str(working.resolve()) in done.stderr
    assert snapshot(tmp_path) == before


def test_a_fast_training_run_with_output_writes_nothing_outside_it(tmp_path):
    """The checkpoints follow --output: nothing goes to checkpoints/ of the working directory
    or of the repository."""
    root, output = fake_root(tmp_path / "root"), tmp_path / "out"
    before = snapshot(tmp_path, output)
    command = [sys.executable, "-m", "equipoise.experiments.regression_g2", "--tier", "fast",
               "--device", "cpu", "--models", "regressor", "--output", str(output)]  # fmt: skip
    done = subprocess.run(command, cwd=root, env=ENV, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert snapshot(tmp_path, output) == before
    written = tree(output)
    assert "search.json" in written and "regressor-seed0.json" in written
    assert {f"checkpoints/regressor-seed{seed}.pt" for seed in range(5)} <= set(written)


def test_a_non_editable_install_writes_checkpoints_under_the_working_directory(tmp_path):
    """Built as a wheel offline and installed into a new environment, the package writes its
    checkpoints to checkpoints/ of the working directory, not next to its installed files."""
    source = tmp_path / "source"
    source.mkdir()
    shutil.copytree(ROOT / "src", source / "src",
                    ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))  # fmt: skip
    for name in ("pyproject.toml", "README.md", "LICENSE"):
        shutil.copy(ROOT / name, source / name)
    pip = [sys.executable, "-m", "pip", "--disable-pip-version-check", "--no-input"]
    build = [*pip, "wheel", "--no-deps", "--no-build-isolation", "--no-index",
             "-w", str(tmp_path / "wheel"), str(source)]  # fmt: skip
    subprocess.run(build, check=True, capture_output=True)
    (wheel,) = (tmp_path / "wheel").glob("equipoise_lm-*.whl")
    environment = tmp_path / "venv"
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(environment)], check=True)
    python = environment / "bin" / "python"
    install = [*pip, "--python", str(python), "install", "--no-deps", "--no-index", str(wheel)]
    subprocess.run(install, check=True, capture_output=True)
    # The dependencies (torch, numpy) from the current environment, as a path only: its .pth
    # files, among them an editable install of this repository, are not processed.
    purelib = "import sysconfig; print(sysconfig.get_paths()['purelib'])"
    found = subprocess.run([str(python), "-c", purelib], check=True, capture_output=True, text=True)
    site = Path(found.stdout.strip())
    (site / "dependencies.pth").write_text(sysconfig.get_paths()["purelib"] + "\n")
    clean = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    clean["PYTHONDONTWRITEBYTECODE"] = "1"
    root = fake_root(tmp_path / "root")
    located = [str(python), "-c", "import equipoise; print(equipoise.__file__)"]
    where = subprocess.run(located, cwd=root, env=clean, check=True, capture_output=True, text=True)
    assert Path(where.stdout.strip()).is_relative_to(environment)
    command = [str(python), "-m", "equipoise.experiments.regression_g2", "--tier", "fast",
               "--device", "cpu", "--models", "regressor"]  # fmt: skip
    done = subprocess.run(command, cwd=root, env=clean, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    checkpoints = sorted((root / "checkpoints/regression_g2/fast").glob("*.pt"))
    assert [path.name for path in checkpoints] == [f"regressor-seed{s}.pt" for s in range(5)]
    assert (root / "results/regression/g2/fast/regressor-seed0.json").exists()
    assert not list(environment.rglob("*.pt"))


def test_regression_refuses_a_data_directory(tmp_path):
    """The regression task generates its data; --data is a usage error, not ignored."""
    root = fake_root(tmp_path / "root")
    done = subprocess.run(
        [sys.executable, "-m", "equipoise.experiments.regression_g2", "--tier", "fast",
         "--device", "cpu", "--data", "data"],
        cwd=root, env=ENV, capture_output=True, text=True,
    )  # fmt: skip
    assert done.returncode == 2
    assert done.stderr.splitlines()[-1] == (
        "python -m equipoise.experiments.regression_g2: error: "
        "--data: the regression task generates its data and reads no files"
    )
    assert sorted(path.name for path in root.iterdir()) == ["pyproject.toml"]


def test_add_stage_parses_the_stages_and_refuses_another():
    parser = argparse.ArgumentParser()
    cli.add_stage(parser, cli.RUNNER_STAGES, default="all")
    assert parser.parse_args([]).stage == "all"
    for stage in ("search", "final", "all"):
        assert parser.parse_args(["--stage", stage]).stage == stage
    with pytest.raises(SystemExit):
        parser.parse_args(["--stage", "tune"])
    required = argparse.ArgumentParser()
    cli.add_stage(required, ("tune", "pilot"), default=None)
    assert required.parse_args(["--stage", "pilot"]).stage == "pilot"
    with pytest.raises(SystemExit):
        required.parse_args([])
