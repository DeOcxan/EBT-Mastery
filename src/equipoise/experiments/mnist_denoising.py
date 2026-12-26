"""MNIST denoising: an S1 EBT against a feed-forward denoiser of the same size (method.md 17).

    python -u -m equipoise.experiments.mnist_denoising --tier full --device mps --stage all

Hyperparameters are chosen on validation data by each model's own objective (method.md
section 17.5); the test split is used only by the final runs. Every search configuration and
every final run is written to disk as soon as it finishes, and a rerun skips the work already
on disk.
"""

import dataclasses
import itertools
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from equipoise.checkpoints import load_checkpoint, restore_modules
from equipoise.compute.cost import cost_record, parameter_count
from equipoise.config import (
    InferenceConfig,
    ObjectiveConfig,
    PatchTransformerConfig,
    ThinkingConfig,
    Tier,
    TrainingConfig,
    TrainingMode,
)
from equipoise.data.batch import Batch
from equipoise.energy.thinking import ThinkingLoop
from equipoise.experiments import cli, runner
from equipoise.fingerprint import code_fingerprint
from equipoise.inference.evaluation import Predictions, predict_ebt, predict_feedforward
from equipoise.models.patch_transformer import PatchDenoiser, PatchEnergy
from equipoise.results import RunResult, environment
from equipoise.runtime import make_generator, run_seeds, seed_everything, select_device
from equipoise.tasks.mnist import (
    ImageData,
    add_noise,
    alpha_bar,
    denoising_metrics,
    load_images,
    make_data,
    psnr,
)
from equipoise.training.objectives import EBTObjective, FeedForwardObjective
from equipoise.training.trainer import TrainingHistory, train

EXPERIMENT = "mnist_denoising"
RESULTS = Path("results/mnist/denoising")
"""Default results directory (one subdirectory per tier)."""
DATA = Path("data/mnist/raw")
MODELS = ("ebt", "denoiser")
DATA_SEED = 0
SEARCH_SEED = 100
REPORT_SEEDS = (0, 1, 2, 3, 4)
VALIDATION_SIZE = 5_000
NOISE_LEVEL = 0.1
VALIDATION_NOISE_SEED, TEST_NOISE_SEED = 40_000, 40_001
"""Seeds of the fixed noise of the validation and test images, the same for every run."""
FIXED_SEEDS = {
    "data_split": DATA_SEED,
    "validation_noise": VALIDATION_NOISE_SEED,
    "test_noise": TEST_NOISE_SEED,
}
"""Seeds shared by every run on purpose: the same split and the same noisy evaluation images."""
RUN_SOURCES = ("initialization", "batch", "noise")
"""The random sources of one run, each with its own seed (`run_seeds`)."""


EXAMPLES = 8
"""Test images whose denoising is saved for the plots."""
INFERENCE = InferenceConfig(steps=2)
"""Two inference steps, as in the authors' denoising inference script (method.md 17.5)."""
STEP_SIZE_LR_FACTOR = 3.0
"""The learning-rate multiplier of α is 3 x its initial value (§I.2; upstream 3000 and 9000)."""


def smooth_l1(prediction: Tensor, target: Tensor) -> Tensor:
    """Smooth L1 with β = 1, the authors' image loss (method.md section 6.1)."""
    return F.smooth_l1_loss(prediction, target, beta=1.0)


@dataclass(frozen=True)
class TierSettings:
    model: PatchTransformerConfig
    train_steps: int
    batch_size: int
    warmup_steps: int
    validate_every: int
    eval_batch: int
    denoiser_learning_rates: tuple[float, ...]
    ebt_grid: tuple[tuple[float, float], ...]
    """(learning rate, α) of the EBT's search, in grid order (method.md section 17.5)."""


TIERS = {
    Tier.FAST: TierSettings(
        PatchTransformerConfig(dim=32, depth=1, heads=2),
        train_steps=40,
        batch_size=16,
        warmup_steps=4,
        validate_every=20,
        eval_batch=64,
        denoiser_learning_rates=(1e-3,),
        ebt_grid=((1e-3, 3000.0),),
    ),
    Tier.FULL: TierSettings(
        PatchTransformerConfig(patch=4, dim=128, depth=4, heads=4),
        train_steps=10_000,
        batch_size=128,
        warmup_steps=1_000,
        validate_every=500,
        eval_batch=1_000,
        denoiser_learning_rates=(1e-4, 3e-4, 1e-3, 3e-3),
        # The first grid, then its extension at the edge where both first selections lay:
        # learning rate 3e-3 for both models and, for the EBT, α = 100 000.
        ebt_grid=(
            *itertools.product((1e-4, 3e-4, 1e-3), (300.0, 3000.0, 30000.0)),
            (3e-3, 30000.0),
            (3e-3, 100000.0),
            (1e-3, 100000.0),
        ),
    ),
}


@dataclass(frozen=True)
class Candidate:
    """One hyperparameter configuration; `step_size` is the initial α of the EBT."""

    model: str
    learning_rate: float
    step_size: float | None = None


def search_space(model: str, tier: Tier) -> list[Candidate]:
    """The configurations tried on validation data, in grid order (method.md section 17.5)."""
    settings = TIERS[tier]
    spaces = {
        "denoiser": [Candidate(model, lr) for lr in settings.denoiser_learning_rates],
        "ebt": [Candidate(model, lr, alpha) for lr, alpha in settings.ebt_grid],
    }
    return spaces[model]


def thinking_config(candidate: Candidate) -> ThinkingConfig:
    return ThinkingConfig(
        mode=TrainingMode.S1, step_size=candidate.step_size, step_size_learnable=True
    )


def training_config(candidate: Candidate, settings: TierSettings) -> TrainingConfig:
    multiplier = 1.0 if candidate.step_size is None else STEP_SIZE_LR_FACTOR * candidate.step_size
    return TrainingConfig(
        learning_rate=candidate.learning_rate,
        train_steps=settings.train_steps,
        batch_size=settings.batch_size,
        warmup_steps=settings.warmup_steps,
        step_size_lr_multiplier=multiplier,
    )


def fixed_noise(images: Tensor, seed: int, level: float = NOISE_LEVEL) -> Tensor:
    """Noisy copies of `images` at noise `level` (method.md 17.2), √ᾱ x + √(1 - ᾱ) ε with
    ᾱ = alpha_bar(level), from a CPU generator with `seed`: identical in every run."""
    return add_noise(images, alpha_bar(level), make_generator(seed))


@dataclass
class Trained:
    """A trained model of one run, with what its evaluation and its result file need."""

    model: nn.Module
    loop: ThinkingLoop | None
    """The thinking loop of the EBT; None for the denoiser."""
    objective: EBTObjective | FeedForwardObjective
    training: TrainingConfig
    history: TrainingHistory
    denoise: Callable[[Tensor], Predictions]


def train_model(
    candidate: Candidate,
    settings: TierSettings,
    seeds: dict[str, int],
    device: torch.device,
    data: ImageData,
    noisy_validation: Tensor,
) -> Trained:
    """Train one model from the seeds of its run, validating on `noisy_validation`, the fixed
    noisy validation images (`evaluation_images`), every `validate_every` steps."""
    seed_everything(seeds["initialization"])
    alpha = alpha_bar(NOISE_LEVEL)
    batch_generator = make_generator(seeds["batch"])
    noise_generator = make_generator(seeds["noise"], device)
    training = training_config(candidate, settings)

    def noised(batch: Batch, generator: torch.Generator) -> Tensor:
        return add_noise(batch.target, alpha, generator)

    loop = None
    if candidate.model == "ebt":
        model = PatchEnergy(settings.model).to(device)
        loop = ThinkingLoop(thinking_config(candidate)).to(device)
        objective = EBTObjective(model, loop, smooth_l1, ObjectiveConfig(), initial=noised)
    else:
        model = PatchDenoiser(settings.model).to(device)
        objective = FeedForwardObjective(model, smooth_l1, inputs=noised)

    def denoise(noisy: Tensor) -> Predictions:
        if loop is None:
            return predict_feedforward(model, noisy.to(device), settings.eval_batch)
        batch = Batch(None, noisy.to(device))
        return predict_ebt(
            model, loop, batch, batch.target, INFERENCE, None, settings.eval_batch, False
        )

    clean = data.validation.target

    def validate() -> dict[str, float]:
        metrics = denoising_metrics(denoise(noisy_validation).final, clean)
        return {"smooth_l1": metrics["smooth_l1"], "psnr": metrics["psnr"]}

    history = train(
        objective,
        data.train.to(device),
        training,
        batch_generator,
        noise_generator,
        validate=validate,
        validate_every=settings.validate_every,
    )
    return Trained(model, loop, objective, training, history, denoise)


def evaluation_images(data: ImageData, with_test: bool) -> tuple[dict, dict]:
    """The clean and the fixed noisy images of each evaluation split, by split name."""
    clean = {"validation": data.validation.target}
    noisy = {"validation": fixed_noise(clean["validation"], VALIDATION_NOISE_SEED)}
    if with_test:
        clean["test"] = data.test.target
        noisy["test"] = fixed_noise(clean["test"], TEST_NOISE_SEED)
    return clean, noisy


def evaluate_model(trained: Trained, clean: dict, noisy: dict) -> tuple[dict, dict]:
    """The predictions and the metrics of every evaluation split (method.md 17.6)."""
    predictions = {name: trained.denoise(images) for name, images in noisy.items()}
    metrics = {
        name: {
            **denoising_metrics(predictions[name].final, clean[name]),
            "noisy_input_psnr": psnr(noisy[name], clean[name]),
        }
        for name in noisy
    }
    return predictions, metrics


def record(
    candidate: Candidate,
    tier: Tier,
    seed: int,
    device: torch.device,
    seeds: dict[str, int],
    trained: Trained,
    metrics: dict,
    reported: Predictions,
) -> RunResult:
    """The result file of one run."""
    settings = TIERS[tier]
    loop, history = trained.loop, trained.history
    thinks = loop is not None
    return RunResult(
        experiment=EXPERIMENT,
        task="mnist_denoising",
        model=candidate.model,
        tier=tier.value,
        seed=seed,
        device=device.type,
        dtype="float32",
        environment=environment(),
        config={
            "candidate": dataclasses.asdict(candidate),
            "model": dataclasses.asdict(settings.model),
            "training": dataclasses.asdict(trained.training),
            "thinking": dataclasses.asdict(thinking_config(candidate)) if thinks else None,
            "inference": dataclasses.asdict(INFERENCE) if thinks else None,
            "noise_level": NOISE_LEVEL,
            "alpha_bar": alpha_bar(NOISE_LEVEL),
            "data_seed": DATA_SEED,
            "run_seeds": seeds,
            "validation_size": VALIDATION_SIZE,
        },
        parameters={"trainable": parameter_count(trained.objective.module)},
        metrics=metrics,
        cost=cost_record(history.cost, history.examples, reported.cost, len(reported.final)),
        history={
            "steps": history.steps,
            "train_loss": history.train_loss,
            "validation_steps": history.validation_steps,
            **{f"validation_{name}": values for name, values in history.validation.items()},
            "final_step_size": loop.step_size.value() if thinks else None,
        },
    )


def run(
    candidate: Candidate,
    tier: Tier,
    seed: int,
    device: torch.device,
    with_test: bool,
    data: ImageData,
) -> tuple[RunResult, tuple[str, float], nn.Module]:
    """Train one model with one seed; evaluate on validation and, if requested, test data."""
    seeds = run_seeds(RUN_SOURCES, seed)
    clean, noisy = evaluation_images(data, with_test)
    trained = train_model(candidate, TIERS[tier], seeds, device, data, noisy["validation"])
    predictions, metrics = evaluate_model(trained, clean, noisy)
    selection = ("validation_smooth_l1", metrics["validation"]["smooth_l1"])
    reported = predictions["test" if with_test else "validation"]
    result = record(candidate, tier, seed, device, seeds, trained, metrics, reported)
    if with_test and seed == REPORT_SEEDS[0]:
        result.artifacts = examples(
            trained.model, trained.loop, noisy["test"], clean["test"], device
        )
    return result, selection, trained.objective.module


def restore(path: Path, device: torch.device) -> tuple[nn.Module, ThinkingLoop | None, dict]:
    """The trained model of a final run, for the EBT its thinking loop (with α; None for the
    denoiser), loaded from the run's checkpoint, and the loaded checkpoint (`load_checkpoint`)."""
    saved = load_checkpoint(path)
    candidate = Candidate(**saved["run"]["config"]["candidate"])
    settings = TIERS[Tier(saved["run"]["tier"])]
    loop = None
    if candidate.model == "denoiser":
        model = PatchDenoiser(settings.model).to(device)
    else:
        model = PatchEnergy(settings.model).to(device)
        loop = ThinkingLoop(thinking_config(candidate)).to(device)
    restore_modules(saved, model, loop)
    return model, loop, saved


def examples(model, loop, noisy: Tensor, clean: Tensor, device: torch.device) -> dict:
    """The first EXAMPLES test images: clean, noisy and the output after every step."""
    rows = slice(0, EXAMPLES)
    if loop is None:
        with torch.no_grad():
            steps = [model(noisy[rows].to(device)).cpu()]
    else:
        trajectory = loop.infer(model, None, noisy[rows].to(device), INFERENCE)
        steps = [candidate.cpu() for candidate in trajectory.candidates[1:]]
    return {
        "examples": {
            "clean": clean[rows].squeeze(1).tolist(),
            "noisy": noisy[rows].squeeze(1).tolist(),
            "outputs": [output.squeeze(1).tolist() for output in steps],
        }
    }


def main() -> None:
    parser = cli.experiment_parser(EXPERIMENT, __doc__.splitlines()[0], MODELS)
    cli.add_stage(parser, cli.RUNNER_STAGES, default="all")
    args = parser.parse_args()
    cli.require_repository_root()
    tier, device = Tier(args.tier), select_device(args.device)
    paths = cli.run_paths(args, EXPERIMENT, RESULTS)
    data = make_data(*load_images(args.data or DATA), VALIDATION_SIZE, DATA_SEED)
    runner.execute(
        paths.results,
        args.stage,
        tuple(args.models or MODELS),
        lambda model: search_space(model, tier),
        Candidate,
        partial(_train_one, tier=tier, device=device, data=data),
        SEARCH_SEED,
        tuple(args.seeds or REPORT_SEEDS),
        runner.Provenance(code_fingerprint(EXPERIMENT), args.reuse_stale, args.replace_other_code),
        paths.checkpoints,
    )


def _train_one(candidate, seed, with_test, *, tier, device, data):
    return run(candidate, tier, seed, device, with_test, data)


if __name__ == "__main__":
    main()
