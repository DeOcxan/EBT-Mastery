"""Shared fixtures: each fast-tier checkpoint that several tests evaluate is trained once per test
run, in a temporary directory, and shared. Nothing is written into the repository."""

import copy
import shutil
from pathlib import Path

import pytest

from equipoise.checkpoints import checkpoint_path, save_checkpoint
from equipoise.config import Tier
from equipoise.experiments import mnist_denoising, regression_g2
from equipoise.fingerprint import code_fingerprint
from equipoise.results import RunResult
from support import CPU, synthetic_images


class RegressionCheckpoints:
    """Fast-tier regression checkpoints of the current code, trained with test data on first use
    and kept for the rest of the run."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.trained: dict[tuple[str, int], RunResult] = {}

    def copy(self, directory: Path, model: str, seed: int = 0) -> tuple[Path, RunResult]:
        """The checkpoint of `model` and `seed` copied to its path in `directory`, so that a test
        may change or replace it, and the result of its run."""
        source = checkpoint_path(self.directory, model, seed)
        if (model, seed) not in self.trained:
            candidate = regression_g2.search_space(model, Tier.FAST)[0]
            result, _, trained = regression_g2.run(candidate, Tier.FAST, seed, CPU, with_test=True)
            save_checkpoint(source, trained, code_fingerprint("regression_g2"), result)
            self.trained[(model, seed)] = result
        path = checkpoint_path(directory, model, seed)
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, path)
        return path, self.trained[(model, seed)]


@pytest.fixture(scope="session")
def regression_checkpoints(tmp_path_factory) -> RegressionCheckpoints:
    return RegressionCheckpoints(tmp_path_factory.mktemp("regression_checkpoints"))


@pytest.fixture(scope="session")
def trained_mnist_checkpoint(tmp_path_factory) -> tuple[Path, RunResult]:
    """The fast-tier MNIST EBT of seed 0 on the synthetic images, trained once per test run:
    its checkpoint path and the result of its run. Tests use `mnist_checkpoint`, which hands
    out copies."""
    directory = tmp_path_factory.mktemp("mnist")
    candidate = mnist_denoising.search_space("ebt", Tier.FAST)[0]
    result, _, trained = mnist_denoising.run(candidate, Tier.FAST, 0, CPU, True, synthetic_images())
    path = checkpoint_path(directory, "ebt", 0)
    save_checkpoint(path, trained, code_fingerprint("mnist_denoising"), result)
    return path, result


@pytest.fixture
def mnist_checkpoint(trained_mnist_checkpoint, tmp_path):
    """A copy for one test of the shared MNIST checkpoint, in its path under `tmp_path`, with
    the synthetic images freshly built and a copy of the result of its run, so that a test may
    change any of them."""
    source, result = trained_mnist_checkpoint
    path = checkpoint_path(tmp_path / "mnist", "ebt", 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, path)
    return path, synthetic_images(), copy.deepcopy(result)


@pytest.fixture(autouse=True)
def configured_cuda(request):
    """A test marked `cuda` runs on the device as every v1.1 run on CUDA does: configured by
    `select_device` (deterministic algorithms, strict float32, CUBLAS_WORKSPACE_CONFIG; method.md
    section 26.12) before any work on it. Skipped tests never reach this fixture."""
    if request.node.get_closest_marker("cuda") is not None:
        from equipoise.runtime.device import select_device

        select_device("cuda")
    yield
