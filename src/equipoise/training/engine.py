"""The training engine of v1.1 (method.md section 23): the trunk, a cool-down branch at each
compute mark, the budget boundaries, the resumable state and the log."""

import contextlib
import dataclasses
import json
import logging
import math
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import torch

from equipoise.data.batch import BatchSampler
from equipoise.runtime.device import same_gpu_texts
from equipoise.runtime.files import write_atomically
from equipoise.training.accumulate import StepResult, accumulated_step
from equipoise.training.log import (
    CheckpointReason,
    CheckpointRecord,
    DivergenceRecord,
    Phase,
    RunLog,
    RunRecord,
    StepRecord,
    ValidationRecord,
    from_line,
    to_line,
)
from equipoise.training.objectives import PreparedObjective
from equipoise.training.schedule import FlopSchedule, Position, ScheduleConfig

LOGGER = logging.getLogger(__name__)
RESUME_FILE = "resume.pt"
MARKS_DIRECTORY = "marks"


COOLED, TRUNK = "mark", "trunk"
"""The kinds of a mark's checkpoint: the cooled-down endpoint and the trunk point its cool-down
branch starts from."""


def mark_path(directory: Path, mark_index: int, kind: str = COOLED) -> Path:
    """The checkpoint of mark `mark_index` of kind `kind` in the run directory `directory`: the
    one definition of the file name."""
    return directory / MARKS_DIRECTORY / f"{kind}-{mark_index}.pt"


def reached_marks(directory: Path) -> list[Path]:
    """The cooled-down checkpoints (`mark_path`) in the run directory `directory`, by mark."""
    paths = (directory / MARKS_DIRECTORY).glob(f"{COOLED}-*.pt")
    return sorted(paths, key=lambda path: int(path.stem.split("-")[1]))


@dataclass(frozen=True)
class RunProvenance:
    """What a resumed run must share with the run that wrote its checkpoint: the code, the torch
    version, the data, the device type, the GPU's identity (`runtime.device.gpu_identity`) and
    the device's settings (owner, 2026-12-03: no run is resumed on any mismatch, a run started
    on one device type never on another; `runtime.device.platform_identity`). The last two are
    JSON texts, null on the CPU. v1.1 runs on CUDA only (owner, 2026-12-31)."""

    code_fingerprint: str
    torch_version: str
    data_sha256: str
    device_type: str
    gpu: str
    device_settings: str


@dataclass
class Validation:
    """The result of one validation: the loss of each chunk and its FLOPs, which are not
    training FLOPs."""

    chunk_losses: list[float]
    flops: int


@dataclass
class RunSetup:
    """Everything a run trains with. The optimizer's learning rates at construction are the
    base rates of the schedule."""

    objective: PreparedObjective
    optimizer: torch.optim.Optimizer
    sampler: BatchSampler
    noise_generator: torch.Generator
    step_flops: Callable[[int, int | None], int]
    """The training FLOPs of one optimizer step from its rows and its thinking steps
    (`FamilyAdapter.step_counter`, `tasks/families.py`)."""
    schedule: ScheduleConfig
    directory: Path
    log: RunLog
    run_record: RunRecord
    provenance: RunProvenance
    characters_per_row: int
    """Characters of one fresh row, for the count of fresh characters."""
    validate: Callable[[], Validation] | None = None
    memory: Callable[[], int | None] = lambda: None
    """The peak memory in bytes so far (`RunRecord.memory_source` says what it measures)."""
    clock: Callable[[], float] = time.monotonic
    """Seconds of a monotonic clock, for the wall-clock time and the time limits."""
    progress: Callable[[int, int, float], None] = lambda step, flops, wall: None
    """Called after every optimizer step with the step, the cumulative training FLOPs and the
    run's wall-clock seconds, and nothing else, so that no loss or metric reaches a status line
    through it (`experiments/units.py: progress_line`)."""


@dataclass(frozen=True)
class EngineSettings:
    micro_batches: int = 1
    gradient_clip: float = 1.0
    validate_every: int = 0
    """Trunk steps between validations; 0 validates only after each cool-down."""
    checkpoint_seconds: float = 600.0
    """Wall-clock interval of the resumable checkpoint."""
    max_seconds: float | None = None
    """Stop at a resumable checkpoint once this call has run this long (`--max-hours`)."""
    max_steps: int | None = None
    """Stop at a resumable checkpoint after this many optimizer steps of this call."""


@dataclass
class EngineState:
    """The position of a run in its schedule."""

    phase: Phase = Phase.TRUNK
    mark_index: int = 0
    """The index of the next mark (in a branch, the mark of the branch)."""
    position: Position = field(default_factory=Position)
    fresh_characters: int = 0
    fresh_flops: int = 0
    """The training FLOPs of the fresh rows alone, every step counted without its replayed rows
    (the "replayed rows not counted" sensitivity of method.md section 22.5)."""
    replayed_characters: int = 0
    """Cumulative characters of the replayed rows (with `fresh_characters`, the tokens of the
    D.5 convention, method.md section 22.5)."""
    wall_seconds: float = 0.0
    cooldown: tuple[int, int] | None = None
    """(start, end) FLOPs of the current branch; None in the trunk."""
    base_rates: list[float] = field(default_factory=list)
    branch_steps: int = 0
    """Optimizer steps taken in the current branch."""
    branch_complete: bool = False
    """The current branch has its validation and its cooled-down checkpoint."""
    finished: bool = False
    """Every mark has its cooled-down checkpoint."""


@dataclass
class Outcome:
    """How a call of the engine ended."""

    finished: bool
    """True once every mark has its cooled-down checkpoint; False after a resumable stop."""
    position: Position
    marks: list[Path]
    """The cooled-down checkpoint of each mark reached so far."""


def fresh_share(cost: int, fresh: int, rows: int) -> int:
    """The FLOPs of a step's fresh rows: every count is per row, a step of B rows costing B
    times one row (method.md section 22.3), so its cost times fresh / rows, exactly.
    ValueError if that is not a whole number of FLOPs."""
    share, remainder = divmod(cost * fresh, rows)
    if remainder:
        raise ValueError(f"a step of {rows} rows costs {cost} FLOPs, not a multiple of a row's")
    return share


def draw_state(setup: RunSetup, rows: bool = True) -> dict:
    """The state of every source of random draws: the batch sampler, the noise generator, the
    global CPU generator and the objective's own state (the replay buffer's generator and,
    with `rows`, its rows)."""
    return {
        "sampler": setup.sampler.state(),
        "noise": setup.noise_generator.get_state(),
        "objective": setup.objective.state(rows),
        "torch": torch.get_rng_state(),
    }


def load_draw_state(setup: RunSetup, state: dict) -> None:
    setup.sampler.load_state(state["sampler"])
    setup.noise_generator.set_state(state["noise"])
    device = next(setup.objective.module.parameters()).device
    setup.objective.load_state(state["objective"], device)
    torch.set_rng_state(state["torch"])


ENGINE_FIELDS = (
    "mark_index", "fresh_characters", "fresh_flops", "replayed_characters", "wall_seconds",
    "branch_steps", "branch_complete", "finished",
)  # fmt: skip
"""The plain fields of `EngineState`, saved as they are; the others are converted."""


def engine_state_dict(state: EngineState) -> dict:
    saved = {name: getattr(state, name) for name in ENGINE_FIELDS}
    saved["phase"] = str(state.phase)
    saved["base_rates"] = list(state.base_rates)
    saved["steps"], saved["flops"] = state.position.steps, state.position.flops
    saved["cooldown"] = None if state.cooldown is None else list(state.cooldown)
    return saved


def engine_state_from(saved: dict) -> EngineState:
    cooldown = saved["cooldown"]
    return EngineState(
        **{name: saved[name] for name in ENGINE_FIELDS},
        phase=Phase(saved["phase"]),
        base_rates=list(saved["base_rates"]),
        position=Position(saved["steps"], saved["flops"]),
        cooldown=None if cooldown is None else (cooldown[0], cooldown[1]),
    )


def save_state(path: Path, setup: RunSetup, state: EngineState) -> None:
    """Write the full training state atomically (write, flush, sync, then rename)."""
    payload = {
        "provenance": {
            key: str(value) for key, value in dataclasses.asdict(setup.provenance).items()
        },
        "module": setup.objective.module.state_dict(),
        "optimizer": setup.optimizer.state_dict(),
        "engine": engine_state_dict(state),
        "draws": draw_state(setup),
        "log_lines": setup.log.lines(),
    }
    setup.log.sync()
    path.parent.mkdir(parents=True, exist_ok=True)
    write_atomically(path, lambda file: torch.save(payload, file))


def read_state(path: Path) -> dict:
    """A saved training state (`save_state`); loading runs no stored code."""
    return torch.load(path, map_location="cpu", weights_only=True)


def check_provenance(saved: dict, provenance: RunProvenance) -> None:
    """ValueError naming every field of the provenance (`RunProvenance`) that differs between a
    checkpoint and the current run; a field the checkpoint does not record (one written before
    it existed) differs, and so does a GPU identity with a null field
    (`runtime.device.same_gpu_texts`)."""
    current = {key: str(value) for key, value in dataclasses.asdict(provenance).items()}
    recorded = saved["provenance"]
    differing = [
        f"{name}: checkpoint {recorded.get(name, 'not recorded')}, current {current[name]}"
        for name in current
        if not (same_gpu_texts(recorded.get(name), current[name]) if name == "gpu"
                else recorded.get(name) == current[name])
    ]  # fmt: skip
    if differing:
        raise ValueError("cannot resume: " + "; ".join(differing))


def check_run_record(setup: RunSetup, settings: EngineSettings) -> None:
    """ValueError naming every field of the run record that does not match the run it describes:
    the marks, the cool-down fraction and the warm-up of the schedule, the micro-batches and the
    gradient clip of the settings, and the batch size of the sampler."""
    record, schedule = setup.run_record, setup.schedule
    pairs = {
        "marks": (list(record.marks), list(schedule.marks)),
        "cooldown_fraction": (record.cooldown_fraction, schedule.cooldown_fraction),
        "warmup_steps": (record.warmup_steps, schedule.warmup_steps),
        "micro_batches": (record.micro_batches, settings.micro_batches),
        "gradient_clip": (record.gradient_clip, settings.gradient_clip),
        "batch_size": (record.batch_size, setup.sampler.batch_size),
    }
    differing = [f"{name}: record {a}, run {b}" for name, (a, b) in pairs.items() if a != b]
    if differing:
        raise ValueError("the run record does not match the run: " + "; ".join(differing))


def check_resumed_record(recorded: RunRecord, setup: RunSetup) -> None:
    """ValueError naming every field in which the resumed run's record differs from the run
    record of the log: the experiment, the family, the configuration, the seeds, the data
    checksum and subset size, the batch size, the device and dtype, the gradient clip, the
    marks, the cool-down, the warm-up, the micro-batches and every other field. These are run
    settings, not code, so the code fingerprint does not cover them; both are compared as the log
    writes them."""
    current = from_line(to_line(setup.run_record))
    differing = [
        f"{field.name}: run {getattr(recorded, field.name)!r}, "
        f"resume {getattr(current, field.name)!r}"
        for field in dataclasses.fields(RunRecord)
        if getattr(recorded, field.name) != getattr(current, field.name)
    ]
    if differing:
        raise ValueError("cannot resume: " + "; ".join(differing))


def step_cost_bound(
    objective: PreparedObjective,
    batch_size: int,
    step_flops: Callable[[int, int | None], int],
) -> int:
    """The most training FLOPs one optimizer step of `objective` can cost: every fresh row of
    the batch, the most replayed rows the objective can add, and the largest thinking step
    count."""
    rows = batch_size + objective.largest_replayed_rows(batch_size)
    loop = objective.loop
    return step_flops(rows, None if loop is None else loop.config.steps_max)


def largest_step_flops(setup: RunSetup) -> int:
    """`step_cost_bound` of the run's objective, batch size and step counter."""
    return step_cost_bound(setup.objective, setup.sampler.batch_size, setup.step_flops)


def check_warmup_fits(
    warmup_steps: int, step_cost: int, first_mark: int, cooldown_fraction: float
) -> None:
    """ValueError if `warmup_steps` steps of `step_cost` FLOPs each might not end before the
    first cool-down branch, at (1 - cool-down fraction) of the first mark (design.md section
    4.9, item 7)."""
    needed = warmup_steps * step_cost
    trunk_point = (1 - cooldown_fraction) * first_mark
    if needed > trunk_point:
        raise ValueError(
            f"the warm-up of {warmup_steps} steps may need {needed} FLOPs at the largest "
            f"step cost, more than the {trunk_point:.0f} FLOPs before the first cool-down branch"
        )


def check_warmup(setup: RunSetup) -> None:
    """ValueError before any training if the warm-up might not end before the first cool-down
    branch: its steps at the largest step cost must fit below the trunk point of the first mark
    (`check_warmup_fits`)."""
    schedule = setup.schedule
    if not schedule.marks or schedule.warmup_steps == 0:
        return
    check_warmup_fits(
        schedule.warmup_steps, largest_step_flops(setup), schedule.marks[0],
        schedule.cooldown_fraction,
    )  # fmt: skip


LOCK_FILE = "run.lock"
"""Created exclusively for the whole call of `train_to_marks` or `resume`."""
DIVERGED_FILE = "diverged.json"
"""Written when a run meets a non-finite loss, energy, gradient norm or validation loss; such a
run is not resumed."""


class RunLockedError(RuntimeError):
    """Another process holds the run directory."""


class RunDivergedError(FloatingPointError):
    """The run met a non-finite loss, energy, gradient norm or validation loss; it is recorded as
    undefined and not resumed."""


@contextlib.contextmanager
def run_lock(directory: Path):
    """Hold `directory/run.lock`, created exclusively (O_CREAT | O_EXCL), for the whole call;
    RunLockedError if it exists."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / LOCK_FILE
    try:
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise RunLockedError(
            f"{path} exists: another process is training this run, or a process that held it "
            "ended without removing it; delete the file once no process trains the run"
        ) from None
    try:
        os.write(descriptor, f"{os.getpid()}\n".encode())
        os.close(descriptor)
        yield
    finally:
        path.unlink(missing_ok=True)


def check_same_run(setup: RunSetup, state: str, saved: dict | None = None) -> None:
    """ValueError unless the run in `setup.directory` is this run: its log's first record, the
    run record, matches the current one in every field, the code fingerprint, the torch version
    and the data checksum included (`check_resumed_record`), and so does the provenance of its
    saved state `saved` when there is one (`check_provenance`). A result of a run is replaced
    only by training again, so the message says to move the directory aside; `state` names what
    the directory holds ("a finished run", "a diverged run")."""
    try:
        if saved is not None:
            check_provenance(saved, setup.provenance)
        check_resumed_record(setup.log.first(), setup)
    except ValueError as error:
        raise ValueError(
            f"{setup.directory} holds {state} that differs from this run ({error}); it is not "
            "reused: move the directory aside, then run the same command to train it again"
        ) from None


def check_not_diverged(setup: RunSetup) -> None:
    """RunDivergedError if the run in `setup.directory` diverged and is this run; ValueError, by
    `check_same_run`, if it diverged as a run of other code, torch version, data or run record,
    which is never recorded as a divergence of this run."""
    path = setup.directory / DIVERGED_FILE
    if path.exists():
        resume_path = setup.directory / RESUME_FILE
        saved = read_state(resume_path) if resume_path.exists() else None
        check_same_run(setup, "a diverged run", saved)
        raise RunDivergedError(
            f"{setup.directory} diverged ({path.read_text().strip()}); not resumed"
        )


def restore(setup: RunSetup, saved: dict) -> EngineState:
    """Load the module, the optimizer, the draw sources and the position of a saved state."""
    setup.objective.module.load_state_dict(saved["module"])
    setup.optimizer.load_state_dict(saved["optimizer"])
    load_draw_state(setup, saved["draws"])
    return engine_state_from(saved["engine"])


class Engine:
    """One call of `train_to_marks` or `resume` (method.md section 23)."""

    def __init__(self, setup: RunSetup, settings: EngineSettings, state: EngineState) -> None:
        self.setup, self.settings, self.state = setup, settings, state
        self.call_started = setup.clock()
        """When this call started; the time limit counts from here, whatever restores the
        trunk."""
        self.wall_before = state.wall_seconds
        """The run's wall-clock time before this call."""
        self.last_checkpoint = self.call_started
        self.steps_this_call = 0
        self.schedule = self.make_schedule()

    def make_schedule(self) -> FlopSchedule:
        return FlopSchedule(
            self.setup.optimizer,
            self.state.base_rates,
            self.setup.schedule.warmup_steps,
            self.state.position,
            self.state.cooldown,
        )

    def elapsed(self) -> float:
        """Seconds since this call started."""
        return self.setup.clock() - self.call_started

    def wall(self) -> float:
        """The run's wall-clock time: before this call, plus this call."""
        return self.wall_before + self.elapsed()

    def mark_path(self, kind: str, mark_index: int) -> Path:
        return mark_path(self.setup.directory, mark_index, kind)

    def record_mark(self) -> int | None:
        """The mark of a record: the branch's mark; None in the trunk."""
        return None if self.state.phase is Phase.TRUNK else self.state.mark_index

    def target(self) -> float:
        """The FLOPs the current phase may not exceed."""
        schedule = self.setup.schedule
        if self.state.phase is Phase.TRUNK:
            return schedule.branch_start(self.state.mark_index)
        return schedule.marks[self.state.mark_index]

    def checkpoint(self, reason: CheckpointReason, path: Path, mark_index: int | None) -> None:
        """Log a checkpoint record and write the resumable state, the record included. `path`,
        if not the resumable state itself, is written first."""
        self.state.wall_seconds = self.wall()
        resume_path = self.setup.directory / RESUME_FILE
        if path != resume_path:
            save_state(path, self.setup, self.state)
        self.log_checkpoint(reason, path, mark_index, self.state.phase)
        save_state(resume_path, self.setup, self.state)

    def log_checkpoint(
        self, reason: CheckpointReason, path: Path, mark_index: int | None, phase: Phase
    ) -> None:
        self.setup.log.write(
            CheckpointRecord(
                reason=reason,
                path=path.relative_to(self.setup.directory).as_posix(),
                phase=phase,
                mark=mark_index,
                step=self.state.position.steps,
                flops=self.state.position.flops,
                wall_seconds=self.state.wall_seconds,
            )
        )
        self.last_checkpoint = self.setup.clock()

    def validate(self) -> None:
        if self.setup.validate is None:
            return
        module = self.setup.objective.module
        module.eval()
        result = self.setup.validate()
        module.train()
        for index, loss in enumerate(result.chunk_losses):
            if not math.isfinite(loss):
                # Never written as a validation record: the log refuses non-finite numbers.
                self.diverge(
                    f"non-finite validation loss {loss} in chunk {index}",
                    self.state.position.flops,
                )
        self.setup.log.write(
            ValidationRecord(
                phase=self.state.phase,
                mark=self.record_mark(),
                step=self.state.position.steps,
                flops=self.state.position.flops,
                validation_flops=result.flops,
                chunk_losses=list(result.chunk_losses),
                wall_seconds=self.wall(),
            )
        )

    def try_step(self) -> bool:
        """Take one optimizer step if it fits the target of the phase; otherwise undo its
        draws (the generators: preparing a batch reads the replay rows without changing them)
        and return False."""
        setup, state = self.setup, self.state
        before = draw_state(setup, rows=False)
        prepared = setup.objective.prepare(setup.sampler.next(), setup.noise_generator)
        cost = setup.step_flops(prepared.rows, prepared.steps)
        if state.position.flops + cost > self.target():
            load_draw_state(setup, before)
            return False
        learning_rate = setup.optimizer.param_groups[0]["lr"]
        flops_before = state.position.flops
        state.position.steps += 1
        state.position.flops += cost
        try:
            result = accumulated_step(
                setup.objective,
                prepared,
                self.settings.micro_batches,
                setup.optimizer,
                self.settings.gradient_clip,
                self.schedule,
                check_finite=True,
            )
        except FloatingPointError as error:
            # NonFiniteStep from the check before the optimizer step, or a plain
            # FloatingPointError raised inside the loss (the thinking loop's check of the
            # candidate gradient): both are a divergence.
            self.diverge(str(error), flops_before)
        state.fresh_characters += prepared.fresh * setup.characters_per_row
        state.fresh_flops += fresh_share(cost, prepared.fresh, prepared.rows)
        state.replayed_characters += (prepared.rows - prepared.fresh) * setup.characters_per_row
        if state.phase is Phase.BRANCH:
            state.branch_steps += 1
        self.steps_this_call += 1
        wall = self.wall()
        setup.log.write(
            StepRecord(
                phase=state.phase,
                mark=self.record_mark(),
                step=state.position.steps,
                flops=state.position.flops,
                fresh_characters=state.fresh_characters,
                rows=prepared.rows,
                learning_rate=learning_rate,
                loss=result.loss,
                thinking_steps=prepared.steps,
                energies=step_energies(result),
                wall_seconds=wall,
                peak_memory_bytes=setup.memory(),
            )
        )
        setup.progress(state.position.steps, state.position.flops, wall)
        return True

    def diverge(self, reason: str, flops_before: int) -> None:
        """Record a non-finite loss, energy or gradient norm met in the step numbered
        `state.position.steps`, with the FLOPs before that step (`flops_before`), or a
        non-finite validation loss after that step, with the FLOPs after it; mark the run as
        diverged so that it is not resumed, and raise RunDivergedError. The run is recorded as
        undefined."""
        state = self.state
        self.setup.log.write(
            DivergenceRecord(
                phase=state.phase,
                mark=self.record_mark(),
                step=state.position.steps,
                flops=flops_before,
                reason=reason,
            )
        )
        self.setup.log.sync()
        marker = json.dumps({"step": state.position.steps, "reason": reason}).encode()
        write_atomically(self.setup.directory / DIVERGED_FILE, lambda file: file.write(marker))
        raise RunDivergedError(f"{self.setup.directory}: step {state.position.steps}: {reason}")

    def should_stop(self) -> bool:
        settings = self.settings
        if settings.max_steps is not None and self.steps_this_call >= settings.max_steps:
            return True
        return settings.max_seconds is not None and self.elapsed() >= settings.max_seconds

    def start_branch(self) -> None:
        """Save the trunk at the trunk point of the next mark, then continue as its branch. The
        resumable state is written after the switch, so a run stopped in the branch resumes in
        the branch."""
        state, schedule = self.state, self.setup.schedule
        trunk_path = self.mark_path(TRUNK, state.mark_index)
        state.wall_seconds = self.wall()
        save_state(trunk_path, self.setup, state)
        state.phase = Phase.BRANCH
        state.cooldown = (state.position.flops, schedule.marks[state.mark_index])
        state.branch_steps, state.branch_complete = 0, False
        self.schedule = self.make_schedule()
        self.log_checkpoint(
            CheckpointReason.TRUNK_AT_MARK, trunk_path, state.mark_index, Phase.TRUNK
        )
        save_state(self.setup.directory / RESUME_FILE, self.setup, state)

    def complete_branch(self) -> None:
        """Validate the branch and save its cooled-down checkpoint, once."""
        state = self.state
        if state.branch_steps == 0:
            LOGGER.critical(
                "the cool-down branch of mark %d took no step: no step fits between the trunk "
                "point (%d FLOPs) and the mark (%d FLOPs)",
                state.mark_index, state.position.flops, self.setup.schedule.marks[state.mark_index],
            )  # fmt: skip
        self.validate()
        state.branch_complete = True
        state.finished = state.mark_index == len(self.setup.schedule.marks) - 1
        self.checkpoint(
            CheckpointReason.COOLED_AT_MARK,
            self.mark_path(COOLED, state.mark_index),
            state.mark_index,
        )

    def restore_trunk(self) -> None:
        """Continue the trunk from its state at the trunk point of the branch just ended."""
        mark = self.state.mark_index
        self.state = restore(self.setup, read_state(self.mark_path(TRUNK, mark)))
        self.state.mark_index, self.state.wall_seconds = mark + 1, self.wall()
        self.schedule = self.make_schedule()
        save_state(self.setup.directory / RESUME_FILE, self.setup, self.state)

    def run(self) -> Outcome:
        while True:
            if self.state.phase is Phase.BRANCH and self.state.branch_complete:
                if self.state.finished:
                    return self.outcome(True)
                self.restore_trunk()
            if self.should_stop():
                self.checkpoint(
                    CheckpointReason.STOP, self.setup.directory / RESUME_FILE, self.record_mark()
                )
                return self.outcome(False)
            if self.setup.clock() - self.last_checkpoint >= self.settings.checkpoint_seconds:
                self.checkpoint(
                    CheckpointReason.INTERVAL,
                    self.setup.directory / RESUME_FILE,
                    self.record_mark(),
                )
            if self.try_step():
                every = self.settings.validate_every
                if (
                    self.state.phase is Phase.TRUNK
                    and every
                    and self.state.position.steps % every == 0
                ):
                    self.validate()
                continue
            if self.state.phase is Phase.TRUNK:
                self.start_branch()
            else:
                self.complete_branch()

    def outcome(self, finished: bool) -> Outcome:
        reached = self.state.mark_index + (1 if finished else 0)
        marks = []
        for m in range(reached):
            path = self.mark_path(COOLED, m)
            if path.exists():
                marks.append(path)
            else:
                LOGGER.critical(
                    "the cooled-down checkpoint %s of mark %d is missing, while the resumable "
                    "state %s is kept",
                    path, m, self.setup.directory / RESUME_FILE,
                )  # fmt: skip
        return Outcome(
            finished, Position(self.state.position.steps, self.state.position.flops), marks
        )


def step_energies(result: StepResult) -> list[float] | None:
    """The mean energy of each thinking step over every row of an optimizer step; None
    without thinking."""
    trajectories = [part.trajectory for part in result.parts]
    if any(trajectory is None for trajectory in trajectories):
        return None
    steps = len(trajectories[0].energies)
    return [
        (
            sum(t.energies[i].detach().cpu().double().sum().item() for t in trajectories)
            / sum(t.energies[i].numel() for t in trajectories)
        )
        for i in range(steps)
    ]


def train_to_marks(setup: RunSetup, settings: EngineSettings) -> Outcome:
    """Train a new run: the trunk, and at each mark a cool-down branch from the trunk point of
    that mark, its validation and its cooled-down checkpoint, then the trunk again (method.md
    section 23). Under the run's lock: RunDivergedError if the run directory holds this run,
    diverged, ValueError if it holds a run that diverged as a run of other code, torch version,
    data or run record (`check_not_diverged`), or a resumable state, or a log without a
    resumable state (a run stopped before its first resumable checkpoint)."""
    check_run_record(setup, settings)
    check_warmup(setup)
    with run_lock(setup.directory):
        check_not_diverged(setup)
        if (setup.directory / RESUME_FILE).exists():
            raise ValueError(f"{setup.directory} holds a run; resume it instead")
        if setup.log.path.exists():
            raise ValueError(
                f"{setup.log.path} exists without {RESUME_FILE}: a run was started in "
                f"{setup.directory} and stopped before its first resumable checkpoint, so it "
                "cannot be resumed; to train it from the start, move the directory aside or "
                "delete it, then start again"
            )
        setup.objective.module.train()
        setup.log.write(setup.run_record)
        state = EngineState(base_rates=[group["lr"] for group in setup.optimizer.param_groups])
        return Engine(setup, settings, state).run()


def resume(setup: RunSetup, settings: EngineSettings) -> Outcome:
    """Continue a run from its resumable state: the module, the optimizer, the schedule
    position in FLOPs and steps, every draw source (the batch sampler, the noise generator, the
    replay buffer and its generator, the global CPU generator), the cumulative FLOPs and fresh
    characters, and the log, truncated to the checkpoint's last line. A run stopped after a
    cooled-down checkpoint continues without repeating it.

    ValueError for a run that is complete, for another code fingerprint, torch version or data
    checksum, for a directory without a resumable state, and for a run record that differs from
    the log's first record in any field (`check_resumed_record`); RunDivergedError for a run
    that diverged, and ValueError for one that diverged as a run of other code, torch version,
    data or run record (`check_not_diverged`); RunLockedError while another process holds the
    run. The checks of the
    directory's files run under the run's lock."""
    check_run_record(setup, settings)
    check_warmup(setup)
    with run_lock(setup.directory):
        check_not_diverged(setup)
        path = setup.directory / RESUME_FILE
        if not path.exists():
            raise ValueError(
                f"{setup.directory} has no {RESUME_FILE}: no run was started there, or the run "
                "stopped before its first resumable checkpoint was written, so it cannot be "
                "resumed; to train it from the start, move the directory aside or delete it, "
                "then start again"
            )
        saved = read_state(path)
        if saved["engine"]["finished"]:
            raise ValueError(f"{setup.directory}: the run is complete; there is nothing to resume")
        check_provenance(saved, setup.provenance)
        check_resumed_record(setup.log.first(), setup)
        state = restore(setup, saved)
        setup.log.truncate(saved["log_lines"])
        setup.objective.module.train()
        return Engine(setup, settings, state).run()


def finished_outcome(setup: RunSetup, settings: EngineSettings) -> Outcome:
    """The outcome of a finished run, which is not trained again, after the checks a resume
    makes (`check_provenance`, `check_resumed_record`), under the run's lock. ValueError naming
    the run directory for a run of other code, torch version, data or run settings: a training
    result is replaced only by training again, so the message says to move the directory
    aside; a cooled-down checkpoint missing beside the finished state is refused too."""
    check_run_record(setup, settings)
    with run_lock(setup.directory):
        saved = read_state(setup.directory / RESUME_FILE)
        if not saved["engine"]["finished"]:
            raise ValueError(f"{setup.directory}: the run is not finished")
        check_same_run(setup, "a finished run", saved)
        marks = [mark_path(setup.directory, m) for m in range(len(setup.schedule.marks))]
        missing = [str(path) for path in marks if not path.exists()]
        if missing:
            raise ValueError(f"{setup.directory}: the finished run lacks {missing}")
        return Outcome(True, engine_state_from(saved["engine"]).position, marks)


def train_or_continue(setup: RunSetup, settings: EngineSettings) -> Outcome:
    """The run of `setup` in whatever state its directory holds: started (`train_to_marks`)
    without a resumable state, continued (`resume`) from an unfinished one, and for a finished
    one its outcome after the checks of a resume (`finished_outcome`), so that a finished run is
    never reused unchecked."""
    path = setup.directory / RESUME_FILE
    if not path.exists():
        return train_to_marks(setup, settings)
    if read_state(path)["engine"]["finished"]:
        return finished_outcome(setup, settings)
    return resume(setup, settings)
