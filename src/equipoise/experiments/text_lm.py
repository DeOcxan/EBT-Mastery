"""Character-level language model: a causal S2 EBT against a causal transformer (method.md 18).

    python -u -m equipoise.experiments.text_lm --tier full --device mps --stage search

Hyperparameters are chosen on validation data by each model's own objective, the validation
bits per character at its best checkpoint (method.md section 18.5); the test split and the
out-of-distribution text are used only by the final runs. Every search configuration and
every final run is written to disk as soon as it finishes, and a rerun skips the work already
on disk. Final runs save their best checkpoint.
"""

import copy
import dataclasses
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import torch
from torch import Tensor, nn

from equipoise.checkpoints import load_checkpoint, restore_modules
from equipoise.compute.cost import cost_record, parameter_count
from equipoise.config import (
    TEXT_LANGEVIN_STD,
    TEXT_STEP_SIZE_JITTER,
    TEXT_STEPS_MAX,
    TEXT_STEPS_MIN,
    Family,
    InferenceConfig,
    ReplayConfig,
    TextTransformerConfig,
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
from equipoise.inference.sampling import categorical_draw
from equipoise.metrics.likelihood import bits_per_character
from equipoise.models.text_transformer import CausalTransformer, TextEnergy
from equipoise.results import RunResult, environment, read_json
from equipoise.runtime import make_generator, run_seeds, seed_everything, select_device
from equipoise.tasks.characters import OOD_SHA256
from equipoise.tasks.families import ADAPTERS, FamilyConfig, initial_logits
from equipoise.tasks.text import CORPUS_SHA256, TextData, load_data
from equipoise.training.objectives import EBTObjective, FeedForwardObjective
from equipoise.training.trainer import TrainingHistory, train

EXPERIMENT = "text_lm"
RESULTS = Path("results/text/lm")
"""Default results directory (one subdirectory per tier)."""
DATA = Path("data/text/raw")
MODELS = ("ebt", "transformer")
SEARCH_SEED = 100
REPORT_SEEDS = (0, 1, 2, 3, 4)
FIXED_SEEDS = {"validation_initial": 50_000, "test_initial": 50_001, "ood_initial": 50_002}
"""Seeds of the initial logits of the EBT on each evaluation split, the same for every run, so
that every configuration and checkpoint is evaluated from the same starting point."""
RUN_SOURCES = ("initialization", "batch", "noise", "replay", "generation")
"""The random sources of one run, each with its own seed (`run_seeds`)."""
SEARCH_STAGES = 2
"""Calls of the search: the second adds the second EBT stage once the first is on disk
(`search_space`)."""


INFERENCE = InferenceConfig(steps=4)
"""Four steps, the maximum of the training range {2, 3, 4}, without noise (method.md 18.4)."""
STEP_SIZE_JITTER = TEXT_STEP_SIZE_JITTER
STEPS_MIN, STEPS_MAX = TEXT_STEPS_MIN, TEXT_STEPS_MAX
LANGEVIN_STD = TEXT_LANGEVIN_STD
REPLAY = ReplayConfig()
WARMUP_FRACTION = 0.1
PROMPT_LENGTH = 32
"""Generation prompt: the first characters of the validation split."""
SAMPLES, SAMPLE_LENGTH = 2, 500


@dataclass(frozen=True)
class TierSettings:
    dim: int
    depth: int
    layout: str
    sequence_length: int
    batch_size: int
    train_steps: int
    validate_every: int
    eval_batch: int
    transformer_learning_rates: tuple[float, ...]
    step_sizes: tuple[float, ...]
    """α grid of the first EBT search stage, at `ebt_learning_rate`."""
    ebt_learning_rate: float
    second_stage_learning_rate: float
    """Learning rate of the second EBT stage, at the best α of the first (method.md 18.5)."""
    sample_length: int


TIERS = {
    Tier.FAST: TierSettings(
        dim=64,
        depth=1,
        layout="split",
        sequence_length=32,
        batch_size=8,
        train_steps=20,
        validate_every=10,
        eval_batch=64,
        transformer_learning_rates=(1e-3,),
        step_sizes=(0.5, 5.0),
        ebt_learning_rate=1.2e-3,
        second_stage_learning_rate=3e-3,
        sample_length=16,
    ),
    Tier.FULL: TierSettings(
        dim=256,
        depth=6,
        layout="split",
        sequence_length=128,
        batch_size=32,
        train_steps=2_000,
        validate_every=200,
        eval_batch=32,
        transformer_learning_rates=(3e-4, 1e-3, 3e-3, 1e-2),
        step_sizes=(0.5, 5.0, 50.0),
        ebt_learning_rate=1.2e-3,
        second_stage_learning_rate=3e-3,
        sample_length=SAMPLE_LENGTH,
    ),
}


@dataclass(frozen=True)
class Candidate:
    """One hyperparameter configuration; `step_size` is the EBT's fixed α."""

    model: str
    learning_rate: float
    step_size: float | None = None


def search_space(model: str, tier: Tier, output: Path) -> list[Candidate]:
    """The configurations tried on validation data, in grid order (method.md section 18.5).

    The EBT search has two stages. The first tries every α of the grid at the authors'
    learning rate. Once all of them are on disk in `output`, the second stage adds one
    configuration: the second-stage learning rate at the α chosen among the first stage by
    `runner.choose`. The selection is then made over all EBT configurations.
    """
    settings = TIERS[tier]
    if model == "transformer":
        return [Candidate(model, lr) for lr in settings.transformer_learning_rates]
    first = [Candidate(model, settings.ebt_learning_rate, alpha) for alpha in settings.step_sizes]
    paths = [runner.search_path(output, model, candidate) for candidate in first]
    if not all(path.exists() for path in paths):
        return first
    alpha = runner.choose([read_json(path) for path in paths])["candidate"]["step_size"]
    return [*first, Candidate(model, settings.second_stage_learning_rate, alpha)]


def model_config(settings: TierSettings, vocabulary: int) -> TextTransformerConfig:
    return TextTransformerConfig(vocabulary, settings.dim, settings.depth, settings.layout)


def thinking_config(candidate: Candidate) -> ThinkingConfig:
    """S2 with fixed α, energy-scaled step, jitter 2, k ∈ {2, 3, 4} and Langevin σ = 3."""
    return ThinkingConfig(
        mode=TrainingMode.S2,
        step_size=candidate.step_size,
        step_size_jitter=STEP_SIZE_JITTER,
        energy_scaled_step=True,
        steps_min=STEPS_MIN,
        steps_max=STEPS_MAX,
        langevin_std=LANGEVIN_STD,
    )


def training_config(candidate: Candidate, settings: TierSettings) -> TrainingConfig:
    return TrainingConfig(
        learning_rate=candidate.learning_rate,
        train_steps=settings.train_steps,
        batch_size=settings.batch_size,
        warmup_steps=int(WARMUP_FRACTION * settings.train_steps),
    )


def predict(
    model: nn.Module, loop: ThinkingLoop | None, split: Batch, seed: int, settings, device
) -> Predictions:
    """Next-character logits for every window of `split`; for the EBT after the inference
    steps from the initial logits of a CPU generator seeded with `seed`."""
    split = split.to(device)
    if loop is None:
        return predict_feedforward(model, split.context, settings.eval_batch)
    rows, length = split.context.shape
    vocabulary = model.config.vocabulary
    initial = initial_logits(rows, length, vocabulary, make_generator(seed))
    return predict_ebt(
        model, loop, split, initial.to(device), INFERENCE, None, settings.eval_batch, False
    )


@dataclass
class Trained:
    """The best checkpoint of one run by validation BPC, with what its evaluation and its result
    file need."""

    model: nn.Module
    loop: ThinkingLoop | None
    """The thinking loop of the EBT; None for the transformer."""
    objective: EBTObjective | FeedForwardObjective
    config: TextTransformerConfig
    training: TrainingConfig
    history: TrainingHistory
    best_step: int


class BestCheckpoint:
    """The parameters of a module at its lowest finite validation BPC so far, kept in memory."""

    def __init__(self, module: nn.Module, validate_every: int) -> None:
        self.module, self.validate_every = module, validate_every
        self.bpc = float("inf")
        self.step: int | None = None
        self.state: dict | None = None
        self.evaluations = 0
        self.last: float | None = None

    def update(self, value: float) -> None:
        self.evaluations += 1
        self.last = value
        if value < self.bpc:
            self.bpc, self.step = value, self.evaluations * self.validate_every
            self.state = copy.deepcopy(self.module.state_dict())

    def load(self) -> int:
        """Load the best parameters into the module and return their step. ValueError if no
        validation ran; FloatingPointError if every validation BPC was non-finite (the runner
        records the run as undefined)."""
        if self.evaluations == 0:
            raise ValueError("no validation ran: train_steps is below validate_every")
        if self.state is None:
            raise FloatingPointError(
                f"no finite validation BPC in {self.evaluations} validations "
                f"(last value {self.last})"
            )
        self.module.load_state_dict(self.state)
        return self.step


MODEL_FAMILIES = {"ebt": Family.EBT, "transformer": Family.AUTOREGRESSIVE}
"""The family of each v1.0 model name."""


def model_family(model: str) -> Family:
    """The family of a v1.0 model name; ValueError for another name."""
    if model not in MODEL_FAMILIES:
        raise ValueError(
            f"no family for the model {model!r}; expected one of {list(MODEL_FAMILIES)}"
        )
    return MODEL_FAMILIES[model]


def build_objective(
    candidate: Candidate, config: TextTransformerConfig, seeds: dict[str, int], device
) -> tuple[nn.Module, ThinkingLoop | None, EBTObjective | FeedForwardObjective]:
    """The model, the EBT's thinking loop (None for the transformer) and the objective, built by
    the family's adapter (`tasks/families.py`)."""
    family = model_family(candidate.model)
    if family is Family.AUTOREGRESSIVE:
        settings = FamilyConfig(config)
        built = ADAPTERS[family].build(settings, seeds["replay"], device)
    else:
        thinking = thinking_config(candidate)
        settings = FamilyConfig(config, thinking, replay=REPLAY, inference=INFERENCE)
        built = ADAPTERS[family].build(settings, seeds["replay"], device)
    return built.model, built.loop, built.objective


def train_model(
    candidate: Candidate,
    settings: TierSettings,
    seeds: dict[str, int],
    device: torch.device,
    data: TextData,
) -> Trained:
    """Train one model from the seeds of its run and load its parameters at the lowest finite
    validation BPC. Raises FloatingPointError if every validation BPC is non-finite (the runner
    records the run as undefined) and ValueError if no validation ran."""
    seed_everything(seeds["initialization"])
    batch_generator = make_generator(seeds["batch"])
    noise_generator = make_generator(seeds["noise"], device)
    training = training_config(candidate, settings)
    config = model_config(settings, len(data.vocabulary))
    model, loop, objective = build_objective(candidate, config, seeds, device)
    best = BestCheckpoint(objective.module, settings.validate_every)

    def validate() -> dict[str, float]:
        """Validation BPC; the parameters with the lowest finite value so far are kept."""
        predictions = predict(
            model, loop, data.validation, FIXED_SEEDS["validation_initial"], settings, device
        )
        value = bits_per_character(predictions.final, data.validation.target)
        best.update(value)
        return {"bpc": value}

    history = train(
        objective,
        data.train.to(device),
        training,
        batch_generator,
        noise_generator,
        validate=validate,
        validate_every=settings.validate_every,
    )
    best_step = best.load()
    return Trained(model, loop, objective, config, training, history, best_step)


def evaluate_model(
    trained: Trained, data: TextData, with_test: bool, settings: TierSettings, device
) -> tuple[dict, dict]:
    """The predictions and the BPC of every evaluation split, each from the fixed initial logits
    of its split."""
    splits = {"validation": (data.validation, FIXED_SEEDS["validation_initial"])}
    if with_test:
        splits["test"] = (data.test, FIXED_SEEDS["test_initial"])
        splits["ood"] = (data.ood, FIXED_SEEDS["ood_initial"])
    predictions = {
        name: predict(trained.model, trained.loop, split, initial_seed, settings, device)
        for name, (split, initial_seed) in splits.items()
    }
    metrics = {
        name: {"bpc": bits_per_character(predictions[name].final, split.target)}
        for name, (split, _) in splits.items()
    }
    return predictions, metrics


def record(
    candidate: Candidate,
    tier: Tier,
    seed: int,
    device: torch.device,
    seeds: dict[str, int],
    trained: Trained,
    data: TextData,
    metrics: dict,
    reported: Predictions,
) -> RunResult:
    """The result file of one run."""
    settings = TIERS[tier]
    history, ood = trained.history, data.ood_text
    thinks = trained.loop is not None
    return RunResult(
        experiment=EXPERIMENT,
        task="text",
        model=candidate.model,
        tier=tier.value,
        seed=seed,
        device=device.type,
        dtype="float32",
        environment=environment(),
        config={
            "candidate": dataclasses.asdict(candidate),
            "model": dataclasses.asdict(trained.config),
            "sequence_length": settings.sequence_length,
            "training": dataclasses.asdict(trained.training),
            "thinking": dataclasses.asdict(thinking_config(candidate)) if thinks else None,
            "inference": dataclasses.asdict(INFERENCE) if thinks else None,
            "replay": dataclasses.asdict(REPLAY) if thinks else None,
            "run_seeds": seeds,
            "fixed_seeds": FIXED_SEEDS,
            "corpus_sha256": CORPUS_SHA256,
            "ood_sha256": OOD_SHA256,
            "ood_text": {
                "body_characters": ood.body_characters,
                "novel_characters": ood.novel_characters,
                "dropped": ood.dropped,
                "dropped_fraction": ood.dropped_fraction,
                "block_characters": len(ood.block),
            },
        },
        parameters={"trainable": parameter_count(trained.objective.module)},
        metrics=metrics,
        cost=cost_record(history.cost, history.examples, reported.cost, len(reported.final)),
        history={
            "steps": history.steps,
            "train_loss": history.train_loss,
            "validation_steps": history.validation_steps,
            "validation_bpc": history.validation["bpc"],
            "best_step": trained.best_step,
        },
    )


def run(
    candidate: Candidate,
    tier: Tier,
    seed: int,
    device: torch.device,
    with_test: bool,
    data: TextData,
) -> tuple[RunResult, tuple[str, float], nn.Module]:
    """Train one model with one seed; evaluate its best checkpoint on validation data and, if
    requested, on test and out-of-distribution data."""
    settings = TIERS[tier]
    seeds = run_seeds(RUN_SOURCES, seed)
    trained = train_model(candidate, settings, seeds, device, data)
    predictions, metrics = evaluate_model(trained, data, with_test, settings, device)
    selection = ("validation_bpc_best_checkpoint", metrics["validation"]["bpc"])
    reported = predictions["test" if with_test else "validation"]
    result = record(candidate, tier, seed, device, seeds, trained, data, metrics, reported)
    if with_test and seed == REPORT_SEEDS[0]:
        prompt = data.validation.context[0, :PROMPT_LENGTH]
        generator = make_generator(seeds["generation"])
        samples = generate(trained.model, trained.loop, prompt, settings, generator, device)
        result.artifacts = {
            "samples": {
                "prompt": data.vocabulary.decode(prompt),
                "texts": [data.vocabulary.decode(sample) for sample in samples],
            }
        }
    return result, selection, trained.objective.module


def generate(
    model: nn.Module,
    loop: ThinkingLoop | None,
    prompt: Tensor,
    settings: TierSettings,
    generator: torch.Generator,
    device: torch.device,
) -> Tensor:
    """SAMPLES continuations of `prompt`, sampled one character at a time at temperature 1.

    The window is the last `sequence_length` characters. The EBT thinks INFERENCE.steps steps
    from N(0, 1) logits for the whole window and samples from its final logits at the last
    position. Illustration only, not a metric. Returns the generated indices (SAMPLES, n).
    """
    tokens = prompt.to(device).repeat(SAMPLES, 1)
    vocabulary = model.config.vocabulary
    for _ in range(settings.sample_length):
        window = tokens[:, -settings.sequence_length :]
        if loop is None:
            with torch.no_grad():
                logits = model(window)[:, -1]
        else:
            initial = initial_logits(SAMPLES, window.shape[1], vocabulary, generator)
            trajectory = loop.infer(model, window, initial.to(device), INFERENCE)
            logits = trajectory.candidates[-1][:, -1]
        chosen = categorical_draw(logits, 1.0, generator)
        tokens = torch.cat((tokens, chosen.to(device=device, dtype=tokens.dtype)), dim=1)
    return tokens[:, len(prompt) :].cpu()


def restore(path: Path, device: torch.device) -> tuple[nn.Module, ThinkingLoop | None, dict]:
    """The best checkpoint of a final run: the model, for the EBT its thinking loop (None for
    the transformer), and the loaded checkpoint (`load_checkpoint`)."""
    saved = load_checkpoint(path)
    config = saved["run"]["config"]
    model_settings = TextTransformerConfig(**config["model"])
    candidate = Candidate(**config["candidate"])
    loop = None
    if candidate.model == "transformer":
        model = CausalTransformer(model_settings).to(device)
    else:
        model = TextEnergy(model_settings).to(device)
        loop = ThinkingLoop(thinking_config(candidate)).to(device)
    restore_modules(saved, model, loop)
    return model, loop, saved


def execute(
    output: Path,
    checkpoints: Path,
    stage: str,
    models,
    tier: Tier,
    device,
    data,
    reuse_stale: bool,
    seeds=None,
    replace_other_code: bool = False,
):
    """The search in two calls of `runner.execute` (the second adds the second EBT stage once
    the first stage is on disk), then the final runs with `seeds` (default REPORT_SEEDS), with
    checkpoints in `checkpoints`. The checks of the whole stage (`runner.check_stage`) run
    before any of these calls."""
    models, seeds = tuple(models), tuple(seeds or REPORT_SEEDS)
    space = partial(search_space, tier=tier, output=output)
    provenance = runner.Provenance(code_fingerprint(EXPERIMENT), reuse_stale, replace_other_code)
    runner.check_stage(output, stage, models, space, seeds, provenance)
    common = (
        models,
        space,
        Candidate,
        partial(_train_one, tier=tier, device=device, data=data),
        SEARCH_SEED,
        seeds,
        provenance,
        checkpoints,
    )
    if stage in ("search", "all"):
        for _ in range(SEARCH_STAGES):
            runner.execute(output, "search", *common)
    if stage in ("final", "all"):
        runner.execute(output, "final", *common)


def main() -> None:
    parser = cli.experiment_parser(EXPERIMENT, __doc__.splitlines()[0], MODELS)
    cli.add_stage(parser, cli.RUNNER_STAGES, default="all")
    args = parser.parse_args()
    cli.require_repository_root()
    tier, device = Tier(args.tier), select_device(args.device)
    paths = cli.run_paths(args, EXPERIMENT, RESULTS)
    data = load_data(args.data or DATA, TIERS[tier].sequence_length)
    models = args.models or list(MODELS)
    execute(paths.results, paths.checkpoints, args.stage, models, tier, device, data,
            args.reuse_stale, args.seeds, args.replace_other_code)  # fmt: skip


def _train_one(candidate, seed, with_test, *, tier, device, data):
    return run(candidate, tier, seed, device, with_test, data)


if __name__ == "__main__":
    main()
