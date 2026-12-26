"""The engine runs of the v1.1 text8 stages, built from the protocol configuration through the
family adapters (method.md sections 23 and 25.1).

Every run of every training stage is built here: the model and objective by
`ADAPTERS[family].build`, the FLOPs of each optimizer step by its `step_counter`, AdamW with the
protocol's β2, the batch sampler over the training text, the validation during training, the
warm-up decision of `training/warmup.py`, and the run record. A cooled-down checkpoint is
loaded here for evaluation (`load_mark`).
"""

import dataclasses
import json
import platform
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import torch

from equipoise.compute.cost import non_embedding_parameter_count, parameter_count
from equipoise.config import Family
from equipoise.data.batch import Batch, BatchSampler
from equipoise.experiments.protocol_config import ProtocolConfig
from equipoise.experiments.records_v11 import ParameterCheck, Stamp
from equipoise.experiments.runner import status
from equipoise.experiments.units import Deadline, progress_line
from equipoise.metrics.likelihood import block_bits
from equipoise.results import environment
from equipoise.runtime.device import device_settings, platform_identity, require_configured
from equipoise.runtime.memory import memory_size, memory_snapshot, start_peak
from equipoise.runtime.seeding import make_generator, run_seeds, seed_everything
from equipoise.tasks.characters import Vocabulary, evaluation_windows
from equipoise.tasks.families import ADAPTERS, Built, FamilyAdapter, FamilyConfig
from equipoise.tasks.text8 import training_tokens
from equipoise.training import engine
from equipoise.training.engine import (
    EngineSettings,
    EngineState,
    Outcome,
    RunProvenance,
    RunSetup,
    Validation,
    check_warmup_fits,
    read_state,
    step_cost_bound,
)
from equipoise.training.log import RunLog, RunRecord
from equipoise.training.optimizer import BETAS, adamw
from equipoise.training.schedule import ScheduleConfig
from equipoise.training.warmup import WarmupDecision, decide_warmup

SOURCES = ("model", "batches", "noise", "replay", "validation", "samples")
"""The random sources of a run, seeded by `run_seeds`."""
CPU = torch.device("cpu")


def family_config(
    protocol: ProtocolConfig, family: Family, candidate: dict | None = None
) -> FamilyConfig:
    """The configuration of `family` with a tuned or trial `candidate`, as its adapter makes it
    (`FamilyAdapter.family_config`); without a candidate, the configuration whose parameters and
    step costs every candidate shares."""
    return ADAPTERS[family].family_config(
        protocol.model, protocol.thinking, protocol.effective_batch, candidate
    )


def largest_step_flops(
    protocol: ProtocolConfig,
    family: Family,
    adjust: Callable[[FamilyConfig], FamilyConfig] = lambda config: config,
) -> int:
    """The family's largest optimizer-step cost at the protocol (`engine.step_cost_bound`), with
    its configuration changed by `adjust` (a W5 ablation); no candidate changes a product, so
    the configuration without one gives it for every candidate."""
    adapter = ADAPTERS[family]
    config = adjust(family_config(protocol, family))
    built = adapter.build(config, 0, CPU)
    counter = adapter.step_counter(config, protocol.context_length)
    return step_cost_bound(built.objective, protocol.effective_batch, counter)


def ebt_largest_step_flops(protocol: ProtocolConfig) -> int:
    """The EBT's largest optimizer-step cost, the cost the warm-up ceiling counts with."""
    return largest_step_flops(protocol, Family.EBT)


PARAMETER_TOLERANCE = 0.05
"""The primary condition of design.md section 4.1: equal parameters within ±5%."""


def check_parameters(protocol: ProtocolConfig, stamp: Stamp) -> ParameterCheck:
    """The total and non-embedding parameters of both families at the protocol's size, and
    their ratio (EBT over autoregressive); ValueError, naming both counts and the ratio, when the
    totals differ by more than 5% (design.md section 4.1). Checked once per protocol before any
    training stage."""
    counts = {}
    for family in Family:
        adapter = ADAPTERS[family]
        built = adapter.build(family_config(protocol, family), 0, CPU)
        module = built.objective.module
        counts[family] = (
            parameter_count(module),
            non_embedding_parameter_count(module, adapter.embedding_parameters(built)),
        )
    (ar, ar_n), (ebt, ebt_n) = counts[Family.AUTOREGRESSIVE], counts[Family.EBT]
    ratio = ebt / ar
    if abs(ratio - 1) > PARAMETER_TOLERANCE:
        raise ValueError(
            f"the families' parameters differ by more than 5% (design.md section 4.1): "
            f"autoregressive {ar} ({ar_n} non-embedding), EBT {ebt} ({ebt_n} non-embedding), "
            f"ratio {ratio:.4f}"
        )
    return ParameterCheck(ar, ar_n, ebt, ebt_n, ratio, *stamp.fields())


def warmup_decision(
    protocol: ProtocolConfig, warmup_steps: int | None = None, exempt: bool = False
) -> WarmupDecision:
    """The warm-up of a run, checked by the rule of `training/warmup.py` against the smallest
    of the marks W is decided over (`ProtocolConfig.warmup_marks`: the marks and the scoring
    mark, never a mark fixed later) and the EBT's largest step cost, the same for both families
    (the common W unless a robustness run gives its own, `exempt`). Every training stage of both
    families trains with the common W, the W5 ablations included: one setting is changed at a
    time. Every stage decides it over the same marks, those `tune` records in its choices."""
    return decide_warmup(
        protocol.warmup_steps if warmup_steps is None else warmup_steps,
        protocol.beta2,
        min(protocol.warmup_marks()),
        ebt_largest_step_flops(protocol),
        exempt,
    )


def check_robustness_warmups(protocol: ProtocolConfig, steps: Sequence[int]) -> None:
    """Before any run of `warmup-robustness`: each warm-up of `steps` ends before the first
    cool-down of the smallest mark for both families, by the arithmetic of
    `engine.check_warmup_fits` with each family's largest step cost."""
    for family in Family:
        cost = largest_step_flops(protocol, family)
        for warmup_steps in steps:
            check_warmup_fits(warmup_steps, cost, protocol.marks[0], protocol.cooldown_fraction)


@dataclass(frozen=True)
class RunSpec:
    """One engine run of a stage."""

    stage: str
    family: Family
    candidate: dict
    seed: int
    directory: Path
    marks: tuple
    train: str
    """The training text: the training split or a prefix of it."""
    warmup: WarmupDecision
    adjust: Callable[[FamilyConfig], FamilyConfig] = lambda config: config
    """A change of the family's configuration (a W5 ablation)."""
    overrides: dict = field(default_factory=dict)
    """Protocol fields replaced for this run (a W5 ablation), written into the run record's
    configuration."""
    experiment: str = "text8_lm"
    """The entry module that runs the stage, named in the run record."""
    label: str | None = None
    """The run's name in status lines; None: the stage, family and seed. The pilot labels its
    runs by an index and prints no line about a run that diverged (`execute_run`)."""

    def protocol_of(self, protocol: ProtocolConfig) -> ProtocolConfig:
        return replace(protocol, **self.overrides)


def build_run(
    protocol: ProtocolConfig,
    spec: RunSpec,
    vocabulary: Vocabulary,
    validation: str,
    data_sha256: str,
    fingerprint: str,
    device: torch.device,
    clock: Callable[[], float],
    progress: Callable[[int, int, float], None],
) -> tuple[RunSetup, Built]:
    """The engine's `RunSetup` of `spec` and the built family it trains. The run's memory is its
    own: on CUDA its peaks are counted from here (`runtime.memory.start_peak`), so that a run
    after another in the same process logs its own peak."""
    start_peak(device)
    protocol = spec.protocol_of(protocol)
    adapter = ADAPTERS[spec.family]
    config = spec.adjust(family_config(protocol, spec.family, spec.candidate))
    length = protocol.context_length
    seeds = run_seeds(SOURCES, spec.seed)
    seed_everything(seeds["model"])
    built = adapter.build(config, seeds["replay"], device)
    optimizer = adamw(
        built.objective.module, built.loop, spec.candidate["learning_rate"],
        protocol.weight_decay, betas=(BETAS[0], protocol.beta2),
    )  # fmt: skip
    sampler = BatchSampler(
        training_tokens(spec.train, vocabulary, length, device),
        protocol.effective_batch,
        make_generator(seeds["batches"]),
    )
    windows = training_validation_windows(protocol, vocabulary, validation).to(device)

    def validate() -> Validation:
        return chunk_validation(protocol, adapter, built, windows, seeds["validation"])

    schedule = ScheduleConfig(
        spec.warmup.warmup_steps, tuple(spec.marks), protocol.cooldown_fraction
    )
    require_configured(device)
    identity = platform_identity(device_settings(device), torch.__version__)
    provenance = RunProvenance(
        fingerprint, torch.__version__, data_sha256, identity["device_type"],
        json.dumps(identity["gpu"], sort_keys=True),
        json.dumps(identity["settings"], sort_keys=True),
    )  # fmt: skip
    snapshot = memory_snapshot(device)
    record = RunRecord(
        experiment=f"{spec.experiment} {spec.stage}", family=str(spec.family),
        config={"candidate": spec.candidate, "model": dataclasses.asdict(protocol.model),
                "family": dataclasses.asdict(config), "warmup": dataclasses.asdict(spec.warmup),
                "overrides": dict(spec.overrides), "protocol": protocol.run_values()},
        code_fingerprint=fingerprint, torch_version=torch.__version__, data_sha256=data_sha256,
        seeds=seeds, subset_size=len(spec.train), batch_size=protocol.effective_batch,
        device=str(device), dtype=str(torch.get_default_dtype()),
        gradient_clip=protocol.gradient_clip, parameters=parameter_count(built.objective.module),
        non_embedding_parameters=non_embedding_parameter_count(
            built.objective.module, adapter.embedding_parameters(built)
        ),
        marks=list(spec.marks), cooldown_fraction=protocol.cooldown_fraction,
        warmup_steps=spec.warmup.warmup_steps,
        warmup_floor_over_ceiling=spec.warmup.floor_over_ceiling,
        warmup_exempt=spec.warmup.exempt,
        micro_batches=protocol.micro_batches[spec.family], memory_source=snapshot.source,
    )  # fmt: skip
    setup = RunSetup(
        objective=built.objective, optimizer=optimizer, sampler=sampler,
        noise_generator=make_generator(seeds["noise"], device),
        step_flops=adapter.step_counter(config, length), schedule=schedule,
        directory=spec.directory, log=RunLog(spec.directory / "log.jsonl"), run_record=record,
        provenance=provenance, characters_per_row=length, validate=validate,
        memory=lambda: memory_size(memory_snapshot(device)), clock=clock, progress=progress,
    )  # fmt: skip
    return setup, built


def training_validation_windows(
    protocol: ProtocolConfig, vocabulary: Vocabulary, validation: str
) -> Batch:
    """The windows of every validation during training: the first `validation_characters`
    characters of the validation split."""
    text = validation[: protocol.validation_characters]
    return evaluation_windows(vocabulary.encode(text), protocol.context_length)


def chunk_validation(
    protocol: ProtocolConfig,
    adapter: FamilyAdapter,
    built: Built,
    windows: Batch,
    initial_seed: int,
) -> Validation:
    """The BPC of each chunk of `evaluation_batch` validation windows at the evaluated inference,
    and the FLOPs of the whole validation."""
    initial = adapter.initial(built, windows, initial_seed)
    losses = []
    for rows, values in adapter.chunk_log_probabilities(
        built, windows, initial, protocol.evaluation_batch, adapter.evaluated(built.config)
    ):
        target = windows.target[rows].cpu()
        losses.append(block_bits(values, target).sum().item() / target.numel())
    flops = adapter.evaluation_flops(built.config, len(windows), protocol.context_length)
    return Validation(losses, flops)


def engine_settings(
    protocol: ProtocolConfig, family: Family, remaining: float | None
) -> EngineSettings:
    """The settings of a run: the protocol's micro-batches, clip, validation cadence and
    checkpoint interval, and the time left of the invocation (`--max-hours`) as
    `max_seconds`."""
    return EngineSettings(
        micro_batches=protocol.micro_batches[family],
        gradient_clip=protocol.gradient_clip,
        validate_every=protocol.validate_every,
        checkpoint_seconds=protocol.checkpoint_seconds,
        max_seconds=remaining,
    )


def train(setup: RunSetup, settings: EngineSettings) -> Outcome:
    """Start, continue or read the finished run of `setup` (`engine.train_or_continue`): a
    finished run is not trained again, and is refused, with its directory named, if it was
    written by other code or settings (`engine.finished_outcome`)."""
    return engine.train_or_continue(setup, settings)


def load_mark(built: Built, mark: Path) -> EngineState:
    """Load the cooled-down checkpoint `mark` into `built`, in evaluation mode; its engine
    state (the position reached)."""
    saved = read_state(mark)
    built.objective.module.load_state_dict(saved["module"])
    built.objective.module.eval()
    return engine.engine_state_from(saved["engine"])


@dataclass(frozen=True)
class StageContext:
    """What every run of a stage shares."""

    protocol: ProtocolConfig
    vocabulary: Vocabulary
    validation: str
    data_sha256: str
    fingerprint: str
    device: torch.device
    deadline: Deadline
    clock: Callable[[], float]
    warmup: WarmupDecision | None
    """The common W of both families, checked by the rule of `training/warmup.py`; None for an
    evaluation stage, which trains nothing."""
    values: dict = field(default_factory=dict)
    """The protocol values the stage's records depend on (`ProtocolConfig.values`, with
    `EvaluationConfig.values` for the pilot and the evaluation stages)."""
    protocol_sha256: dict = field(default_factory=dict)
    """The SHA-256 of each protocol data file the values come from (null at the fast tier)."""

    @property
    def stamp(self) -> Stamp:
        """What every record of the stage carries after its result."""
        return Stamp(self.fingerprint, self.data_sha256, self.values, self.protocol_sha256)

    @property
    def identity(self) -> dict:
        """The platform of this run (`runtime.device.platform_identity`), which a record must
        share to be reused (`records_v11.reusable`)."""
        return platform_identity(device_settings(self.device), torch.__version__)

    def windows(self, text: str) -> Batch:
        """The non-overlapping evaluation windows of `text` at the protocol's context, on the
        device."""
        return evaluation_windows(self.vocabulary.encode(text), self.protocol.context_length).to(
            self.device
        )


def machine_name() -> str:
    """The processor's name (on macOS its brand, such as "Apple M5"), else its architecture."""
    if sys.platform == "darwin":
        found = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
        ).stdout.strip()
        if found:
            return found
    return platform.processor() or platform.machine()


def run_wall_seconds(directory: Path) -> float | None:
    """The wall-clock seconds of the run in `directory`: the last wall time its log records,
    cumulative across resumptions (`training/log.py`); None for a run without a timed record."""
    times = [
        record.wall_seconds
        for record in RunLog(directory / "log.jsonl").records()
        if hasattr(record, "wall_seconds")
    ]
    return max(times) if times else None


def runtime(device: torch.device, wall_seconds) -> dict:
    """The runtime field of a run's record: the environment (`results.environment`: Python,
    torch, NumPy and the OS), the machine, the device and its configuration
    (`device.device_settings`: on CUDA the deterministic and strict-float32 settings, the GPU,
    the driver, CUDA and cuDNN versions and the power limit), and the wall-clock seconds (ML
    Reproducibility Checklist, Pineau et al. 2021: the computing infrastructure and the average
    runtime of each result)."""
    return {**environment(), "machine": machine_name(), "device": str(device),
            "device_settings": device_settings(device),
            "wall_seconds": wall_seconds}  # fmt: skip


def execute_run(context: StageContext, spec: RunSpec) -> tuple[Outcome | None, Built, dict]:
    """Train or continue the run of `spec` within the time left; the outcome (None if the run
    diverged, `RunDivergedError`, now or before), the built family and the seeds of the run's
    random sources."""
    label = f"{spec.stage} " + (spec.label or f"{spec.family} seed {spec.seed}")
    setup, built = build_run(
        context.protocol, spec, context.vocabulary, context.validation, context.data_sha256,
        context.fingerprint, context.device, context.clock,
        progress_line(label, clock=context.clock),
    )  # fmt: skip
    protocol = spec.protocol_of(context.protocol)
    settings = engine_settings(protocol, spec.family, context.deadline.remaining())
    seeds = setup.run_record.seeds
    try:
        return train(setup, settings), built, seeds
    except engine.RunDivergedError:
        # No reason and no metric: a divergence is a result of the run, which status lines do
        # not carry (design.md section 4.9, item 28); the reason is in the run's directory. A
        # run with a label is the pilot's: no line names it, since the run order and the FLOPs
        # per step identify its family, and the pilot reports only how many of its runs
        # diverged, at the end of each invocation. Any other run is named by its seed and its
        # directory.
        if spec.label is None:
            status(f"{spec.stage}: a run of seed {spec.seed} diverged; see {spec.directory}")
        return None, built, seeds
