"""The code fingerprint covers the experiment's module and the equipoise modules it imports."""

import ast
from pathlib import Path

import pytest

from equipoise.fingerprint import PACKAGE, code_fingerprint, fingerprint_files

EXPERIMENTS = (
    "text_lm",
    "regression_g2",
    "mnist_denoising",
    "inference_regression",
    "inference_mnist",
    "inference_text",
    "inference_g5",
)


def names(experiment):
    return {path.relative_to(PACKAGE).as_posix() for path in fingerprint_files(experiment)}


def test_fingerprint_files_are_the_experiment_and_its_imports():
    files = names("regression_g2")
    assert {"experiments/runner.py", "experiments/regression_g2.py", "results.py"} <= files
    assert {"energy/thinking.py", "energy/__init__.py", "__init__.py"} <= files
    assert "tasks/regression.py" in files


def test_modules_the_experiment_does_not_import_are_left_out():
    assert "experiments/mnist_denoising.py" not in names("regression_g2")
    assert "tasks/mnist.py" not in names("regression_g2")
    assert "tasks/regression.py" not in names("mnist_denoising")


def test_fingerprint_is_stable_and_differs_between_experiments():
    assert code_fingerprint("regression_g2") == code_fingerprint("regression_g2")
    assert code_fingerprint("regression_g2") != code_fingerprint("mnist_denoising")


def import_closure(experiment: str) -> set[str]:
    """The files (relative to the package) of the experiment's module, of every equipoise module
    it imports directly or indirectly (absolute imports, read with ast), and of the __init__.py of
    every package on the way; built here independently of fingerprint.py."""

    def source(module: str) -> Path | None:
        path = PACKAGE.parent.joinpath(*module.split("."))
        if path.is_dir():
            return path / "__init__.py"
        return path.with_suffix(".py") if path.with_suffix(".py").exists() else None

    pending, files = [f"equipoise.experiments.{experiment}"], set()
    while pending:
        module = pending.pop()
        parts = module.split(".")
        for depth in range(1, len(parts) + 1):
            path = source(".".join(parts[:depth]))
            if path is None or path in files:
                continue
            files.add(path)
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.Import):
                    pending += [a.name for a in node.names if a.name.startswith("equipoise")]
                elif (
                    isinstance(node, ast.ImportFrom)
                    and node.level == 0
                    and (node.module or "").split(".")[0] == "equipoise"
                ):
                    pending.append(node.module)
                    pending += [f"{node.module}.{a.name}" for a in node.names]
    return {path.relative_to(PACKAGE).as_posix() for path in files}


@pytest.mark.parametrize("experiment", EXPERIMENTS)
def test_the_files_are_the_import_closure_without_the_version_file(experiment):
    """__init__.py imports equipoise.version, so the closure reaches it; it is the one file
    left out, and every other file of the closure is hashed."""
    closure = import_closure(experiment)
    assert "version.py" in closure and "__init__.py" in closure
    assert names(experiment) == closure - {"version.py"}


def test_a_relative_import_is_refused(tmp_path):
    """The fingerprint follows absolute imports only, so a relative one is an error."""
    from equipoise.fingerprint import _imported

    path = tmp_path / "module.py"
    path.write_text("from . import sibling\n")
    with pytest.raises(ValueError, match=r"module.py:1: relative import"):
        _imported(path)
