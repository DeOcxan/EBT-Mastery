"""A saved and reloaded final-run model gives identical predictions on the CPU, and a checkpoint
has the bytes v1.0 wrote."""

import json
import math

import pytest
import torch
from torch import nn

from equipoise.checkpoints import load_checkpoint, save_checkpoint
from equipoise.config import Tier
from equipoise.data.batch import Batch
from equipoise.experiments import mnist_denoising, regression_g2
from equipoise.inference.evaluation import predict_ebt, predict_feedforward
from equipoise.results import RunResult
from equipoise.runtime import make_generator
from equipoise.runtime.seeding import run_seeds
from equipoise.tasks.mnist import denoising_metrics
from equipoise.tasks.regression import make_data, regression_metrics
from support import CPU, synthetic_images

SEED = 2
DATA = synthetic_images()


@pytest.mark.parametrize("model", regression_g2.MODELS)
def test_regression_model_reloads_with_identical_predictions(tmp_path, model):
    candidate = regression_g2.search_space(model, Tier.FAST)[0]
    result, _, trained = regression_g2.run(candidate, Tier.FAST, SEED, CPU, with_test=False)
    path = tmp_path / f"{model}-seed{SEED}.pt"
    save_checkpoint(path, trained, "current code", result)

    restored, _ = regression_g2.restore(path, CPU)
    data = make_data(regression_g2.TIERS[Tier.FAST].data, regression_g2.DATA_SEED)
    evaluation = make_generator(run_seeds(regression_g2.RUN_SOURCES, SEED)["evaluation"], CPU)
    predictions = restored.predict(data.validation, evaluation)
    metrics = regression_metrics(data.validation, predictions.final, predictions.initial)

    saved = load_checkpoint(path)
    assert saved["code_fingerprint"] == "current code"
    assert saved["run"]["seed"] == SEED
    for key, value in metrics.items():
        stored = result.metrics["validation"][key]
        assert value == stored or (math.isnan(value) and math.isnan(stored)), key


@pytest.mark.parametrize("model", mnist_denoising.MODELS)
def test_denoising_model_reloads_with_identical_predictions(tmp_path, model):
    candidate = mnist_denoising.search_space(model, Tier.FAST)[0]
    result, _, trained = mnist_denoising.run(candidate, Tier.FAST, SEED, CPU, False, DATA)
    path = tmp_path / f"{model}-seed{SEED}.pt"
    save_checkpoint(path, trained, "current code", result)

    network, loop, _ = mnist_denoising.restore(path, CPU)
    clean = DATA.validation.target
    noisy = mnist_denoising.fixed_noise(clean, mnist_denoising.VALIDATION_NOISE_SEED)
    rows = mnist_denoising.TIERS[Tier.FAST].eval_batch
    if loop is None:
        final = predict_feedforward(network, noisy, rows).final
    else:
        batch = Batch(None, noisy)
        inference = mnist_denoising.INFERENCE
        final = predict_ebt(network, loop, batch, noisy, inference, None, rows, False).final
    metrics = denoising_metrics(final, clean)

    assert metrics["smooth_l1"] == result.metrics["validation"]["smooth_l1"]
    assert metrics["psnr"] == result.metrics["validation"]["psnr"]


def v1_0_save_checkpoint(path, module, fingerprint, result) -> None:
    """`save_checkpoint` as v1.0 wrote it: `torch.save` to the path itself."""
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {name: value.detach().cpu() for name, value in module.state_dict().items()}
    run = {key: getattr(result, key) for key in ("experiment", "model", "tier", "seed", "config")}
    run = json.loads(json.dumps(run))
    torch.save({"state_dict": state, "code_fingerprint": fingerprint, "run": run}, path)


def test_a_checkpoint_has_the_bytes_of_v1_0(tmp_path):
    """The atomic write keeps the file's name inside the archive, so the bytes are those that
    v1.0's `torch.save` to the final path writes on the same machine; the payload has exactly
    v1.0's keys."""
    module = nn.Linear(3, 2)
    with torch.no_grad():
        module.weight.copy_(torch.arange(6, dtype=torch.float32).reshape(2, 3) / 7)
        module.bias.copy_(torch.tensor([0.5, -1.25]))
    result = RunResult(
        "regression_g2", "task", "mlp", "fast", 3, "cpu", "float32", {},
        {"width": 3, "mode": "s2"}, {}, {}, {}, {},
    )  # fmt: skip
    current, v1_0 = tmp_path / "current", tmp_path / "v1.0"
    save_checkpoint(current / "mlp-seed3.pt", module, "f" * 64, result)
    v1_0_save_checkpoint(v1_0 / "mlp-seed3.pt", module, "f" * 64, result)
    assert (current / "mlp-seed3.pt").read_bytes() == (v1_0 / "mlp-seed3.pt").read_bytes()
    saved = load_checkpoint(current / "mlp-seed3.pt")
    assert list(saved) == ["state_dict", "code_fingerprint", "run"]
    assert list(saved["state_dict"]) == ["weight", "bias"]
    assert saved["run"] == {
        "experiment": "regression_g2", "model": "mlp", "tier": "fast", "seed": 3,
        "config": {"width": 3, "mode": "s2"},
    }  # fmt: skip
    assert sorted(p.name for p in current.iterdir()) == ["mlp-seed3.pt"]
