"""The v1.1 training engine: accumulation, schedule, budget boundaries, resumption and the log
(method.md section 23)."""

import dataclasses
import json
import logging
import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from equipoise.compute import flops
from equipoise.config import (
    ObjectiveConfig,
    ReplayConfig,
    TextTransformerConfig,
    ThinkingConfig,
    TrainingConfig,
    TrainingMode,
)
from equipoise.data.batch import Batch, BatchSampler, shuffled_batches
from equipoise.energy.replay import ReplayBuffer
from equipoise.energy.thinking import ThinkingLoop
from equipoise.models.text_transformer import CausalTransformer, TextEnergy
from equipoise.runtime.device import gpu_identity
from equipoise.training import engine
from equipoise.training import log as run_log
from equipoise.training.accumulate import accumulated_gradient, parts
from equipoise.training.convergence import not_converged
from equipoise.training.engine import (
    RESUME_FILE,
    Engine,
    EngineSettings,
    EngineState,
    RunProvenance,
    RunSetup,
    Validation,
    draw_state,
    read_state,
    resume,
    train_to_marks,
)
from equipoise.training.objectives import EBTObjective, FeedForwardObjective
from equipoise.training.optimizer import build_optimizer
from equipoise.training.schedule import (
    FlopSchedule,
    Position,
    ScheduleConfig,
    cooldown_factor,
    warmup_factor,
)

VOCABULARY, LENGTH = 5, 6
CONFIG = TextTransformerConfig(VOCABULARY, 8, 1, head_width=4)
THINKING = ThinkingConfig(
    mode=TrainingMode.S2,
    step_size=0.5,
    step_size_jitter=2.0,
    energy_scaled_step=True,
    steps_min=2,
    steps_max=4,
    langevin_std=3.0,
)
PROVENANCE = RunProvenance("fingerprint", torch.__version__, "data", "cpu", "null", "null")
CPU = torch.device("cpu")


def cross_entropy(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1).long())


def windows(rows: int, seed: int) -> Batch:
    tokens = torch.randint(
        0, VOCABULARY, (rows, LENGTH + 1), generator=torch.Generator().manual_seed(seed)
    )
    return Batch(tokens[:, :-1], tokens[:, 1:])


def initial_logits(batch: Batch, generator: torch.Generator, dtype=torch.float64) -> torch.Tensor:
    shape = (len(batch), LENGTH, VOCABULARY)
    return torch.randn(shape, generator=generator, dtype=dtype, device=generator.device)


def ebt_objective(thinking=THINKING, seed=0, replay=True, device=CPU, dtype=torch.float64):
    torch.manual_seed(seed)
    model = TextEnergy(CONFIG).to(device, dtype)
    loop = ThinkingLoop(thinking).to(device, dtype)
    buffer = ReplayBuffer(ReplayConfig(capacity=16, fraction=0.5), torch.Generator().manual_seed(7))

    def initial(batch, generator):
        return initial_logits(batch, generator, dtype)

    return EBTObjective(
        model, loop, cross_entropy, ObjectiveConfig(), initial, buffer if replay else None
    )


def autoregressive_objective(seed=0, device=CPU, dtype=torch.float64):
    torch.manual_seed(seed)
    return FeedForwardObjective(CausalTransformer(CONFIG).to(device, dtype), cross_entropy)


def gradients(objective) -> list[torch.Tensor]:
    return [p.grad.clone() for p in objective.module.parameters() if p.grad is not None]


# Accumulation


def test_parts_cover_the_rows_as_equally_as_possible():
    assert parts(6, 3) == [slice(0, 2), slice(2, 4), slice(4, 6)]
    assert parts(7, 3) == [slice(0, 3), slice(3, 5), slice(5, 7)]
    with pytest.raises(ValueError):
        parts(2, 3)


def prepared_pair(build, batch, fill):
    """Two objectives built alike and the same prepared batch for each (the replay buffer
    filled by `fill` batches first)."""
    prepared = []
    for _ in range(2):
        objective = build()
        generator = torch.Generator().manual_seed(11)
        for index in range(fill):
            objective.batch_loss(windows(4, 100 + index), generator)
            objective.module.zero_grad(set_to_none=True)
        prepared.append((objective, objective.prepare(batch, generator)))
    return prepared


@pytest.mark.parametrize("micro_batches", [2, 3])
@pytest.mark.parametrize("mode", [TrainingMode.S2, TrainingMode.S1, TrainingMode.FULL])
def test_micro_batches_give_the_gradient_of_one_ebt_batch(mode, micro_batches):
    """With replay rows and a random step count drawn once for the whole batch."""
    thinking = replace(THINKING, mode=mode)
    (whole, first), (split, second) = prepared_pair(
        lambda: ebt_objective(thinking), windows(4, 1), 2
    )
    assert first.rows == 6 and first.fresh == 4 and first.steps == second.steps
    assert torch.equal(first.batch.context, second.batch.context)
    accumulated_gradient(whole, first, 1)
    accumulated_gradient(split, second, micro_batches)
    assert_same_gradients(whole, split)


def assert_same_gradients(whole, split) -> None:
    """Equal to 1e-12, and not so small that the comparison would be empty."""
    first, second = gradients(whole), gradients(split)
    assert max(g.abs().max().item() for g in first) > 1e-8
    for a, b in zip(first, second, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-12)


@pytest.mark.parametrize("micro_batches", [2, 4])
def test_micro_batches_give_the_gradient_of_one_autoregressive_batch(micro_batches):
    (whole, first), (split, second) = prepared_pair(autoregressive_objective, windows(8, 2), 0)
    accumulated_gradient(whole, first, 1)
    accumulated_gradient(split, second, micro_batches)
    assert_same_gradients(whole, split)


def test_the_replay_buffer_is_updated_once_with_every_final_candidate():
    (whole, first), (split, second) = prepared_pair(ebt_objective, windows(4, 1), 2)
    whole.complete(first, accumulated_gradient(whole, first, 1))
    split.complete(second, accumulated_gradient(split, second, 3))
    a, b = whole.replay.state(), split.replay.state()
    assert len(a["rows"]) == len(b["rows"]) == 12
    for row_a, row_b in zip(a["rows"], b["rows"], strict=True):
        for x, y in zip(row_a, row_b, strict=True):
            torch.testing.assert_close(x, y, rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    "build",
    [autoregressive_objective, lambda: ebt_objective(replace(THINKING, mode=TrainingMode.FULL))],
    ids=["autoregressive", "ebt-full-unroll"],
)
def test_the_accumulated_gradient_matches_finite_differences(build):
    """Central differences of the whole batch's loss, with the draws fixed, against the
    gradient accumulated over two micro-batches (float64, h = 1e-6). The EBT in the full
    unroll: S1 and S2 truncate the gradient by design (method.md section 6.2), so their training
    gradient is not the derivative of their loss."""
    objective = build()
    generator = torch.Generator().manual_seed(3)
    prepared = objective.prepare(windows(4, 5), generator)
    accumulated_gradient(objective, prepared, 2)
    parameter = next(p for p in objective.module.parameters() if p.requires_grad and p.dim() == 2)
    analytic = parameter.grad.clone()

    def loss() -> float:
        return objective.part_loss(prepared, slice(0, prepared.rows)).loss.item()

    h = 1e-6
    for index in [(0, 0), (1, 2), (3, 1)]:
        original = parameter.data[index].item()
        parameter.data[index] = original + h
        up = loss()
        parameter.data[index] = original - h
        down = loss()
        parameter.data[index] = original
        numeric = (up - down) / (2 * h)
        assert abs(analytic[index].item()) > 1e-6
        assert math.isclose(numeric, analytic[index].item(), rel_tol=1e-6, abs_tol=1e-9)


def v1_0_batches(data: Batch, batch_size: int, generator: torch.Generator):
    """The sampling of v1.0, written out: a new permutation per pass over the data, the rows
    that do not fill a whole batch at the end of a pass dropped."""
    while True:
        order = torch.randperm(len(data), generator=generator)
        for start in range(0, len(data) - batch_size + 1, batch_size):
            yield data.rows(order[start : start + batch_size])


def test_the_batch_sampler_reads_the_batches_of_v1_0_and_resumes():
    data = windows(10, 9)
    expected = v1_0_batches(data, 4, torch.Generator().manual_seed(1))
    sampler = BatchSampler(data, 4, torch.Generator().manual_seed(1))
    stream = shuffled_batches(data, 4, torch.Generator().manual_seed(1))
    for _ in range(7):  # three and a half passes of two batches each
        batch = next(expected)
        assert torch.equal(batch.context, sampler.next().context)
        assert torch.equal(batch.context, next(stream).context)
    saved = sampler.state()
    following = [sampler.next().context for _ in range(4)]
    other = BatchSampler(data, 4, torch.Generator().manual_seed(99))
    other.load_state(saved)
    assert all(torch.equal(a, other.next().context) for a in following)


# Schedule


def test_the_1_sqrt_cool_down_at_hand_points_in_flops():
    assert cooldown_factor(800, 800, 1000) == 1.0
    assert cooldown_factor(850, 800, 1000) == pytest.approx(0.5)  # 1 - sqrt(50 / 200)
    assert cooldown_factor(872, 800, 1000) == pytest.approx(1 - math.sqrt(0.36))
    assert cooldown_factor(1000, 800, 1000) == 0.0
    with pytest.raises(ValueError):
        cooldown_factor(1001, 800, 1000)


def test_warm_up_in_steps_then_constant_and_the_rates_follow_the_position():
    assert [warmup_factor(step, 4) for step in range(6)] == [0.25, 0.5, 0.75, 1.0, 1.0, 1.0]
    parameter = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.SGD([parameter], lr=0.2)
    position = Position(steps=1, flops=0)
    schedule = FlopSchedule(optimizer, [0.2], 4, position)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.1)
    position.steps, position.flops = 9, 850
    branch = FlopSchedule(optimizer, [0.2], 4, position, cooldown=(800, 1000))
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.1)
    position.flops = 1000
    branch.step()
    assert optimizer.param_groups[0]["lr"] == 0.0
    schedule.step()
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.2)


def test_the_schedule_config_is_checked():
    assert ScheduleConfig(2, (100, 300), 0.2).branch_start(1) == pytest.approx(240)
    for marks in ((), (300, 100)):
        with pytest.raises(ValueError):
            ScheduleConfig(2, marks, 0.2)
    with pytest.raises(ValueError):
        ScheduleConfig(2, (100,), 1.0)


# The engine


def build_setup(
    directory: Path,
    family: str,
    schedule: ScheduleConfig,
    seed=0,
    device=CPU,
    dtype=torch.float64,
    recorded_seed: int | None = None,
) -> RunSetup:
    """A run of `family`; `recorded_seed` (default `seed`) is the seed its run record names, so
    that a resumed run built from another seed still matches the record and must restore its
    state from the checkpoint."""
    if family == "ebt":
        objective = ebt_objective(seed=seed, device=device, dtype=dtype)
    else:
        objective = autoregressive_objective(seed, device, dtype)
    loop = objective.loop
    training = TrainingConfig(learning_rate=1e-2, train_steps=1, batch_size=4, warmup_steps=0)
    optimizer = build_optimizer(objective.module, loop, training)
    sampler = BatchSampler(windows(40, 21).to(device), 4, torch.Generator().manual_seed(5))
    noise = torch.Generator(device=device).manual_seed(6)
    validation = windows(3, 31).to(device)
    if family == "ebt":
        step_flops = flops.ebt_step_counter(CONFIG, LENGTH, THINKING, ObjectiveConfig())
    else:
        step_flops = flops.autoregressive_step_counter(CONFIG, LENGTH)

    def validate() -> Validation:
        with torch.no_grad():
            if family == "ebt":
                initial = torch.zeros(3, LENGTH, VOCABULARY, dtype=dtype, device=device)
                energy = objective.model.energy(
                    validation.context, objective.model.encode_candidate(initial.softmax(-1))
                )
                losses = energy.mean(dim=1).tolist()
            else:
                logits = objective.model(validation.context)
                losses = [cross_entropy(logits[i], validation.target[i]).item() for i in range(3)]
        return Validation(losses, 0)

    record = run_log.RunRecord(
        experiment="test", family=family, config={}, code_fingerprint="fingerprint",
        torch_version=torch.__version__, data_sha256="data",
        seeds={"model": seed if recorded_seed is None else recorded_seed},
        subset_size=None, batch_size=4, device=str(device), dtype=str(dtype), gradient_clip=1.0,
        parameters=1, non_embedding_parameters=1, marks=list(schedule.marks),
        cooldown_fraction=schedule.cooldown_fraction, warmup_steps=schedule.warmup_steps,
        warmup_floor_over_ceiling=False, warmup_exempt=False,
        micro_batches=2, memory_source="none",
    )  # fmt: skip
    return RunSetup(
        objective=objective, optimizer=optimizer, sampler=sampler, noise_generator=noise,
        step_flops=step_flops, schedule=schedule, directory=directory,
        log=run_log.RunLog(directory / "log.jsonl"), run_record=record, provenance=PROVENANCE,
        characters_per_row=LENGTH, validate=validate,
    )  # fmt: skip


def ebt_schedule() -> ScheduleConfig:
    """Marks of about 8 and 14 steps of the small EBT, a quarter of each in its cool-down."""
    step = flops.training_call_flops(CONFIG, THINKING, 6, LENGTH, 3)
    return ScheduleConfig(warmup_steps=2, marks=(8 * step, 14 * step), cooldown_fraction=0.25)


SETTINGS = EngineSettings(micro_batches=2, validate_every=3, checkpoint_seconds=1e9)
LARGEST_STEP = flops.training_call_flops(CONFIG, THINKING, 6, LENGTH, 4)
"""The most FLOPs one optimizer step of the small EBT can cost: k = 4 on 4 fresh and 2
replayed rows."""


def comparable(records) -> list[dict]:
    """The log records without wall-clock time and memory, and without the checkpoints that
    only a stopped run writes."""
    kept = []
    for record in records:
        payload = {"kind": record.kind, **dataclasses.asdict(record)}
        if payload["kind"] == "checkpoint" and payload["reason"] in ("interval", "stop"):
            continue
        payload.pop("wall_seconds", None)
        payload.pop("peak_memory_bytes", None)
        kept.append(payload)
    return kept


def final_state(setup: RunSetup) -> dict:
    """The state of a run, taken right after it ends: the global CPU generator is read now, so a
    resume that did not restore it gives another state."""
    return {
        "module": setup.objective.module.state_dict(),
        "optimizer": setup.optimizer.state_dict(),
        "replay": None if setup.objective.loop is None else setup.objective.replay.state(),
        "sampler": setup.sampler.state(),
        "noise": setup.noise_generator.get_state(),
        "torch": torch.get_rng_state(),
    }


def assert_equal_states(a, b) -> None:
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            assert_equal_states(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            assert_equal_states(x, y)
    else:
        assert a == b


@pytest.fixture(scope="module")
def uninterrupted(tmp_path_factory):
    directory = tmp_path_factory.mktemp("uninterrupted")
    setup = build_setup(directory, "ebt", ebt_schedule())
    outcome = train_to_marks(setup, SETTINGS)
    setup.after_run = final_state(setup)  # the global CPU generator now, not at assertion time
    return setup, outcome


def test_every_branch_stops_within_its_mark_and_starts_at_the_trunk_point(uninterrupted):
    setup, outcome = uninterrupted
    assert outcome.finished and len(outcome.marks) == 2
    schedule = setup.schedule
    records = setup.log.records()
    steps = [r for r in records if r.kind == "step"]
    for mark, value in enumerate(schedule.marks):
        branch = [r for r in steps if r.phase == "branch" and r.mark == mark]
        assert branch and branch[-1].flops <= value
        trunk_point = next(
            r for r in records if r.kind == "checkpoint" and r.reason == "trunk_at_mark" and
            r.path.endswith(f"trunk-{mark}.pt")
        )  # fmt: skip
        assert trunk_point.flops <= schedule.branch_start(mark)
        # The first branch step starts where the trunk stopped, and the step that would cross
        # the branch's start was not taken in the trunk.
        trunk_steps = [r for r in steps if r.phase == "trunk" and r.flops <= trunk_point.flops]
        assert trunk_steps[-1].flops == trunk_point.flops
        assert branch[0].learning_rate == pytest.approx(1e-2)
        assert branch[-1].learning_rate < branch[0].learning_rate
        # Neither stopped too early: what is left of each budget is less than the largest
        # possible step (k = 4 on 6 rows).
        assert schedule.branch_start(mark) - trunk_point.flops < LARGEST_STEP
        assert value - branch[-1].flops < LARGEST_STEP
    # The trunk continues after the first branch from its own state.
    trunk = [r.flops for r in steps if r.phase == "trunk"]
    assert trunk == sorted(trunk)


def test_a_step_that_would_exceed_a_mark_is_not_taken(tmp_path):
    """The autoregressive step costs the same every step, so the boundaries are multiples."""
    step = flops.autoregressive_step_flops("training", CONFIG, 4, LENGTH)
    schedule = ScheduleConfig(warmup_steps=1, marks=(int(5.5 * step),), cooldown_fraction=0.4)
    setup = build_setup(tmp_path, "autoregressive", schedule)
    outcome = train_to_marks(setup, SETTINGS)
    assert outcome.finished
    steps = [r for r in setup.log.records() if r.kind == "step"]
    trunk = [r for r in steps if r.phase == "trunk"]
    branch = [r for r in steps if r.phase == "branch"]
    # Branch start: the last step not exceeding 0.6 · 5.5 = 3.3 steps; the mark: 5.5 steps.
    assert trunk[-1].flops == 3 * step and len(trunk) == 3
    assert branch[-1].flops == 5 * step and len(branch) == 2
    assert outcome.position.flops == 5 * step


def test_a_step_that_lands_exactly_on_a_mark_is_taken(tmp_path):
    """Mark = 5 steps exactly, cool-down 0.4: the trunk ends at 3 steps (equal to the trunk point)
    and the branch at 5 steps (equal to the mark), both taken."""
    step = flops.autoregressive_step_flops("training", CONFIG, 4, LENGTH)
    schedule = ScheduleConfig(warmup_steps=1, marks=(5 * step,), cooldown_fraction=0.4)
    setup = build_setup(tmp_path, "autoregressive", schedule)
    outcome = train_to_marks(setup, SETTINGS)
    steps = [r for r in setup.log.records() if r.kind == "step"]
    assert [r.flops for r in steps if r.phase == "trunk"][-1] == 3 * step
    assert [r.flops for r in steps if r.phase == "branch"][-1] == 5 * step
    assert outcome.finished and outcome.position.flops == 5 * step


def test_a_second_process_on_the_same_run_is_refused(tmp_path):
    (tmp_path / engine.LOCK_FILE).write_text("4242\n")
    with pytest.raises(engine.RunLockedError, match=r"run\.lock exists"):
        train_to_marks(build_setup(tmp_path, "ebt", ebt_schedule()), SETTINGS)
    (tmp_path / engine.LOCK_FILE).unlink()
    train_to_marks(build_setup(tmp_path, "ebt", ebt_schedule()), replace(SETTINGS, max_steps=1))
    assert not (tmp_path / engine.LOCK_FILE).exists()  # released at the end of the call


def test_a_non_finite_loss_stops_the_run_before_the_step_and_is_not_resumed(tmp_path):
    setup = build_setup(tmp_path, "ebt", ebt_schedule())
    original = setup.objective.part_loss
    calls = [0]

    def part_loss(prepared, index):
        calls[0] += 1
        part = original(prepared, index)
        if calls[0] == 5:
            part = dataclasses.replace(part, loss=part.loss * float("nan"))
        return part

    setup.objective.part_loss = part_loss
    with pytest.raises(engine.RunDivergedError, match="non-finite loss"):
        train_to_marks(setup, replace(SETTINGS, checkpoint_seconds=0.0))
    records = setup.log.records()
    divergence = [r for r in records if r.kind == "divergence"]
    assert len(divergence) == 1 and divergence[0].reason.startswith("non-finite loss")
    steps = [r for r in records if r.kind == "step"]
    assert divergence[0].step == len(steps) + 1  # the step that was not taken
    assert divergence[0].flops == steps[-1].flops  # the FLOPs before it
    assert (tmp_path / engine.DIVERGED_FILE).exists()
    with pytest.raises(engine.RunDivergedError, match="not resumed"):
        resume(build_setup(tmp_path, "ebt", ebt_schedule()), SETTINGS)


def poison(module: torch.nn.Module) -> None:
    """Put NaN into the first parameter of the energy model."""
    with torch.no_grad():
        next(module.parameters()).view(-1)[0] = float("nan")


def assert_diverged_at(directory: Path, setup: RunSetup, step: int, flops_before: int) -> None:
    """One divergence record, for `step` with the FLOPs before it, and diverged.json naming the
    step; a resume of the run is refused."""
    (record,) = [r for r in setup.log.records() if r.kind == "divergence"]
    assert (record.step, record.flops) == (step, flops_before)
    assert "non-finite candidate gradient" in record.reason
    marker = json.loads((directory / engine.DIVERGED_FILE).read_text())
    assert marker["step"] == step and "non-finite candidate gradient" in marker["reason"]
    with pytest.raises(engine.RunDivergedError, match="not resumed"):
        resume(build_setup(directory, "ebt", ebt_schedule()), SETTINGS)


def test_a_nan_parameter_of_the_ebt_diverges_in_the_thinking_loop(tmp_path):
    """The thinking loop raises a plain FloatingPointError for a non-finite candidate gradient,
    inside the loss and before the check of the step: it is a divergence like any other."""
    setup = build_setup(tmp_path, "ebt", ebt_schedule())
    poison(setup.objective.model)
    with pytest.raises(engine.RunDivergedError, match="non-finite candidate gradient"):
        train_to_marks(setup, SETTINGS)
    assert_diverged_at(tmp_path, setup, 1, 0)


def test_a_resume_from_a_state_with_nan_parameters_diverges(tmp_path):
    first = build_setup(tmp_path, "ebt", ebt_schedule())
    train_to_marks(first, replace(SETTINGS, max_steps=3))
    path = tmp_path / RESUME_FILE
    saved = engine.read_state(path)
    name = next(iter(saved["module"]))
    saved["module"][name].view(-1)[0] = float("nan")
    torch.save(saved, path)
    second = build_setup(tmp_path, "ebt", ebt_schedule())
    with pytest.raises(engine.RunDivergedError, match="non-finite candidate gradient"):
        resume(second, SETTINGS)
    steps = [r for r in second.log.records() if r.kind == "step"]
    assert len(steps) == 3
    assert_diverged_at(tmp_path, second, 4, steps[-1].flops)


def saved_tensors(directory: Path):
    """Every module and optimizer tensor of every state saved under `directory`."""
    for path in sorted(directory.rglob("*.pt")):
        saved = engine.read_state(path)
        yield from ((path, t) for t in saved["module"].values())
        for state in saved["optimizer"]["state"].values():
            yield from ((path, t) for t in state.values() if torch.is_tensor(t))


def test_a_nan_gradient_with_a_finite_loss_diverges_before_the_step(tmp_path):
    """A NaN in one parameter's gradient, with a finite loss and finite energies: the step is
    not taken, the divergence names it with the FLOPs before it, and no saved state holds a NaN
    weight."""
    setup = build_setup(tmp_path, "ebt", ebt_schedule())
    parameter = next(setup.objective.model.parameters())
    calls = [0]

    def hook(gradient):
        calls[0] += 1
        if calls[0] == 5:  # the first micro-batch of step 3
            gradient = gradient.clone()
            gradient.view(-1)[0] = float("nan")
        return gradient

    parameter.register_hook(hook)
    with pytest.raises(engine.RunDivergedError, match="non-finite gradient norm"):
        train_to_marks(setup, replace(SETTINGS, checkpoint_seconds=0.0))
    steps = [r for r in setup.log.records() if r.kind == "step"]
    assert len(steps) == 2 and all(math.isfinite(r.loss) for r in steps)
    (record,) = [r for r in setup.log.records() if r.kind == "divergence"]
    assert (record.step, record.flops) == (3, steps[-1].flops)
    assert json.loads((tmp_path / engine.DIVERGED_FILE).read_text())["step"] == 3
    assert all(torch.isfinite(p).all() for p in setup.objective.module.parameters())
    tensors = list(saved_tensors(tmp_path))
    assert tensors and all(torch.isfinite(t).all() for _, t in tensors)
    with pytest.raises(engine.RunDivergedError, match="not resumed"):
        resume(build_setup(tmp_path, "ebt", ebt_schedule()), SETTINGS)


def test_a_nan_validation_loss_diverges_and_never_reaches_the_log(tmp_path):
    setup = build_setup(tmp_path, "ebt", ebt_schedule())
    original, calls = setup.validate, [0]

    def validate():
        calls[0] += 1
        result = original()
        if calls[0] == 2:
            result.chunk_losses[1] = float("nan")
        return result

    setup.validate = validate
    with pytest.raises(engine.RunDivergedError, match="non-finite validation loss nan in chunk 1"):
        train_to_marks(setup, SETTINGS)
    records = setup.log.records()  # every line parses
    validations = [r for r in records if r.kind == "validation"]
    (record,) = [r for r in records if r.kind == "divergence"]
    last = [r for r in records if r.kind == "step"][-1]
    assert len(validations) == 1  # the trunk's; the branch's is the divergence
    assert (record.phase, record.mark, record.step, record.flops) == (
        "branch", 0, last.step, last.flops,
    )  # fmt: skip
    assert not (tmp_path / engine.MARKS_DIRECTORY / "mark-0.pt").exists()
    with pytest.raises(engine.RunDivergedError, match="not resumed"):
        resume(build_setup(tmp_path, "ebt", ebt_schedule()), SETTINGS)


def test_a_resume_reads_the_run_directory_only_under_its_lock(tmp_path, monkeypatch):
    """While another process holds the run, a resume is refused before it reads diverged.json
    or resume.pt."""
    train_to_marks(build_setup(tmp_path, "ebt", ebt_schedule()), replace(SETTINGS, max_steps=2))
    (tmp_path / engine.DIVERGED_FILE).write_text('{"step": 3, "reason": "elsewhere"}')
    (tmp_path / engine.LOCK_FILE).write_text("4242\n")

    def read_state(path):
        raise AssertionError(f"{path} read without the lock")

    monkeypatch.setattr(engine, "read_state", read_state)
    with pytest.raises(engine.RunLockedError, match=r"run\.lock exists"):
        resume(build_setup(tmp_path, "ebt", ebt_schedule()), SETTINGS)


class Killed(BaseException):
    """The process ending at a given point (not an Exception, so nothing catches it)."""


def test_a_run_killed_before_its_first_checkpoint_is_not_started_again(tmp_path):
    """A log without resume.pt: the run cannot be resumed, and a fresh start in its directory is
    refused under the lock without touching the log."""
    setup = build_setup(tmp_path, "ebt", ebt_schedule())
    original, calls = setup.objective.part_loss, [0]

    def part_loss(prepared, index):
        calls[0] += 1
        if calls[0] == 5:
            raise Killed
        return original(prepared, index)

    setup.objective.part_loss = part_loss
    with pytest.raises(Killed):
        train_to_marks(setup, SETTINGS)
    assert not (tmp_path / RESUME_FILE).exists() and not (tmp_path / engine.LOCK_FILE).exists()
    before = (tmp_path / "log.jsonl").read_bytes()
    assert [r.kind for r in setup.log.records()] == ["run", "step", "step"]
    with pytest.raises(ValueError, match=r"log\.jsonl exists without resume\.pt: .* move the"):
        train_to_marks(build_setup(tmp_path, "ebt", ebt_schedule()), SETTINGS)
    assert (tmp_path / "log.jsonl").read_bytes() == before
    assert not (tmp_path / engine.LOCK_FILE).exists()


def test_a_run_killed_in_its_first_resumable_save_is_refused_with_what_to_do(tmp_path, monkeypatch):
    setup = build_setup(tmp_path, "ebt", ebt_schedule())
    original = engine.write_atomically

    def write_atomically(path, write):
        if path.name == RESUME_FILE:
            raise Killed
        original(path, write)

    monkeypatch.setattr(engine, "write_atomically", write_atomically)
    with pytest.raises(Killed):
        train_to_marks(setup, replace(SETTINGS, checkpoint_seconds=0.0))
    monkeypatch.setattr(engine, "write_atomically", original)
    assert not (tmp_path / RESUME_FILE).exists() and (tmp_path / "log.jsonl").exists()
    with pytest.raises(ValueError) as refused:
        resume(build_setup(tmp_path, "ebt", ebt_schedule()), SETTINGS)
    message = str(refused.value)
    assert f"{tmp_path} has no resume.pt" in message
    assert "move the directory aside or delete it, then start again" in message
    assert not (tmp_path / engine.LOCK_FILE).exists()


def test_a_missing_mark_checkpoint_beside_the_resumable_state_is_logged(
    uninterrupted, tmp_path, caplog
):
    full, _ = uninterrupted
    steps = [r for r in full.log.records() if r.kind == "step"]
    after_mark = max(i for i, r in enumerate(steps) if r.phase == "branch" and r.mark == 0) + 2
    train_to_marks(
        build_setup(tmp_path, "ebt", ebt_schedule()), replace(SETTINGS, max_steps=after_mark)
    )
    (tmp_path / engine.MARKS_DIRECTORY / "mark-0.pt").unlink()
    with caplog.at_level(logging.CRITICAL, logger=engine.__name__):
        outcome = resume(
            build_setup(tmp_path, "ebt", ebt_schedule()), replace(SETTINGS, max_steps=1)
        )
    assert outcome.marks == []
    (message,) = [r.getMessage() for r in caplog.records if r.levelno == logging.CRITICAL]
    assert "mark-0.pt of mark 0 is missing" in message and "resume.pt is kept" in message


def test_a_torn_last_log_line_is_dropped_by_the_resume(uninterrupted, tmp_path):
    """A process killed while appending a line leaves part of it: the resume truncates the log
    to the checkpoint's lines and ends equal to the uninterrupted run."""
    full, _ = uninterrupted
    train_to_marks(build_setup(tmp_path, "ebt", ebt_schedule()), replace(SETTINGS, max_steps=6))
    with (tmp_path / "log.jsonl").open("a") as file:
        file.write('{"kind": "step", "phase": "tru')
    second = build_setup(tmp_path, "ebt", ebt_schedule())
    assert resume(second, SETTINGS).finished
    assert_equal_states(full.after_run, final_state(second))
    assert comparable(full.log.records()) == comparable(second.log.records())


def test_a_resume_with_another_gradient_clip_is_refused(tmp_path):
    train_to_marks(build_setup(tmp_path, "ebt", ebt_schedule()), replace(SETTINGS, max_steps=2))
    with pytest.raises(
        ValueError, match=r"does not match the run: gradient_clip: record 1\.0, run 0\.5"
    ):
        resume(build_setup(tmp_path, "ebt", ebt_schedule()), replace(SETTINGS, gradient_clip=0.5))


def test_a_resume_restores_the_global_generator_before_its_first_step(tmp_path, monkeypatch):
    """Read right after `restore`, before any step draws from it: the global CPU generator is the
    saved one, and differs from what building the resumed run left."""
    train_to_marks(build_setup(tmp_path, "ebt", ebt_schedule()), replace(SETTINGS, max_steps=3))
    saved = engine.read_state(tmp_path / RESUME_FILE)["draws"]["torch"]
    second = build_setup(tmp_path, "ebt", ebt_schedule(), seed=123, recorded_seed=0)
    assert not torch.equal(torch.get_rng_state(), saved)
    original, seen = engine.restore, []

    def restore(setup, state):
        restored = original(setup, state)
        seen.append(torch.get_rng_state())
        return restored

    monkeypatch.setattr(engine, "restore", restore)
    resume(second, replace(SETTINGS, max_steps=1))
    assert torch.equal(seen[0], saved)


@pytest.mark.parametrize("where", ["trunk", "branch", "mark", "after_mark"])
def test_a_resumed_run_equals_the_uninterrupted_run_bit_for_bit(uninterrupted, tmp_path, where):
    full, _ = uninterrupted
    steps = [r for r in full.log.records() if r.kind == "step"]
    stop = {
        "trunk": 5,
        "branch": next(i for i, r in enumerate(steps) if r.phase == "branch") + 2,
        "mark": max(i for i, r in enumerate(steps) if r.phase == "branch" and r.mark == 0) + 1,
        "after_mark": max(i for i, r in enumerate(steps) if r.phase == "branch" and r.mark == 0)
        + 2,
    }[where]
    first = build_setup(tmp_path, "ebt", ebt_schedule())
    outcome = train_to_marks(first, replace(SETTINGS, max_steps=stop))
    assert not outcome.finished and (tmp_path / RESUME_FILE).exists()
    second = build_setup(tmp_path, "ebt", ebt_schedule(), seed=123, recorded_seed=0)
    outcome = resume(second, SETTINGS)
    assert outcome.finished
    assert_equal_states(full.after_run, final_state(second))
    assert comparable(full.log.records()) == comparable(second.log.records())


@pytest.mark.parametrize("field", ["code_fingerprint", "torch_version", "data_sha256"])
def test_a_resume_with_another_fingerprint_torch_version_or_data_is_refused(tmp_path, field):
    first = build_setup(tmp_path, "ebt", ebt_schedule())
    train_to_marks(first, replace(SETTINGS, max_steps=2))
    second = build_setup(tmp_path, "ebt", ebt_schedule())
    second.provenance = replace(PROVENANCE, **{field: "other"})
    with pytest.raises(ValueError, match=rf"cannot resume: {field}: checkpoint .*, current other$"):
        resume(second, SETTINGS)
    with pytest.raises(ValueError, match="holds a run"):
        train_to_marks(build_setup(tmp_path, "ebt", ebt_schedule()), SETTINGS)


HOST_SETTINGS = {"type": "cuda", "gpu_name": "NVIDIA GeForce RTX 4090", "gpu_uuid": "GPU-58c4",
                 "sm_count": 128, "compute_capability": "8.9", "cuda": "13.2", "cudnn": 92600,
                 "nvml": {"uuid": "GPU-58c4", "driver": "580.95.05"}}  # fmt: skip
"""An RTX 4090's settings record (`runtime.device.device_settings`), the fields its identity
reads and the UUID and driver it records."""
GPU_FIELDS = gpu_identity(HOST_SETTINGS)
GPU = json.dumps(GPU_FIELDS, sort_keys=True)
UNREAD_SM_COUNT = json.dumps({**GPU_FIELDS, "sm_count": None}, sort_keys=True)


def gpu_with(**changes) -> str:
    return json.dumps({**GPU_FIELDS, **changes}, sort_keys=True)


@pytest.mark.parametrize(
    ("started", "resumed", "field"),
    [
        ({"device_type": "mps"}, {"device_type": "cuda", "gpu": GPU}, "device_type"),
        *(({"device_type": "cuda", "gpu": GPU}, {"device_type": "cuda", "gpu": gpu_with(**c)},
           "gpu")
          for c in ({"sm_count": 114}, {"compute_capability": "9.0"},
                    {"name": "NVIDIA GeForce RTX 5090"}, {"cuda": "13.0"}, {"cudnn": 91000})),
        ({"device_type": "cuda", "gpu": UNREAD_SM_COUNT},
         {"device_type": "cuda", "gpu": UNREAD_SM_COUNT}, "gpu"),
        ({"device_type": "cuda", "gpu": GPU,
          "device_settings": '{"cudnn_conv_fp32_precision": "ieee"}'},
         {"device_type": "cuda", "gpu": GPU,
          "device_settings": '{"cudnn_conv_fp32_precision": "tf32"}'},
         "device_settings"),
    ],
)  # fmt: skip
def test_a_resume_on_another_device_gpu_or_settings_is_refused(tmp_path, started, resumed, field):
    """A run started on MPS never resumes on CUDA, nor one started on one GPU on another (another
    SM count, architecture, model, CUDA or cuDNN version, `runtime.device.GPU_FIELDS`) or with
    one set of settings on another (owner, 2026-12-03); a GPU whose SM count was not read is
    never the same, null == null being a mismatch (`runtime.device.same_gpu`). The run directory
    stays as it was."""
    first = build_setup(tmp_path, "ebt", ebt_schedule())
    first.provenance = replace(PROVENANCE, **started)
    train_to_marks(first, replace(SETTINGS, max_steps=2))
    before = sorted(p.name for p in tmp_path.iterdir())
    second = build_setup(tmp_path, "ebt", ebt_schedule())
    second.provenance = replace(PROVENANCE, **resumed)
    with pytest.raises(ValueError, match=rf"cannot resume: .*{field}: checkpoint "):
        resume(second, SETTINGS)
    assert sorted(p.name for p in tmp_path.iterdir()) == before


def test_a_run_resumes_on_another_host_of_the_same_gpu(tmp_path):
    """A run started on one RTX 4090 resumes on another host's (another UUID and driver in its
    settings record): the identity is the GPU model, SM count, architecture and the CUDA and
    cuDNN versions (owner, 2026-12-03; NVIDIA cuBLAS 13.2.2 section 2.1.4). Before, the UUID and
    the driver were in the identity and the resume was refused."""
    other = {**HOST_SETTINGS, "gpu_uuid": "GPU-77aa",
             "nvml": {"uuid": "GPU-77aa", "driver": "595.71.05"}}  # fmt: skip
    first = build_setup(tmp_path, "ebt", ebt_schedule())
    first.provenance = replace(PROVENANCE, device_type="cuda", gpu=GPU)
    train_to_marks(first, replace(SETTINGS, max_steps=2))
    second = build_setup(tmp_path, "ebt", ebt_schedule())
    moved = json.dumps(gpu_identity(other), sort_keys=True)
    second.provenance = replace(PROVENANCE, device_type="cuda", gpu=moved)
    resume(second, SETTINGS)


def test_a_checkpoint_without_the_platform_fields_is_refused(tmp_path):
    first = build_setup(tmp_path, "ebt", ebt_schedule())
    train_to_marks(first, replace(SETTINGS, max_steps=2))
    saved = read_state(tmp_path / RESUME_FILE)
    for name in ("device_type", "gpu", "device_settings"):
        del saved["provenance"][name]
    torch.save(saved, tmp_path / RESUME_FILE)
    second = build_setup(tmp_path, "ebt", ebt_schedule())
    with pytest.raises(ValueError, match="device_type: checkpoint not recorded, current cpu"):
        resume(second, SETTINGS)


def test_a_finished_run_of_another_gpu_is_not_reused(tmp_path):
    first = build_setup(tmp_path, "ebt", ebt_schedule())
    first.provenance = replace(PROVENANCE, device_type="cuda", gpu=GPU)
    train_to_marks(first, SETTINGS)
    second = build_setup(tmp_path, "ebt", ebt_schedule())
    second.provenance = replace(PROVENANCE, device_type="cuda", gpu=GPU.replace("4090", "5090"))
    with pytest.raises(ValueError, match="holds a finished run that differs"):
        engine.train_or_continue(second, SETTINGS)
    assert (tmp_path / RESUME_FILE).exists()


@pytest.mark.parametrize(
    ("change", "name"),
    [
        (lambda s: replace(s, marks=(s.marks[0], s.marks[1] + 1)), "marks"),
        (lambda s: replace(s, cooldown_fraction=0.3), "cooldown_fraction"),
        (lambda s: replace(s, warmup_steps=3), "warmup_steps"),
    ],
)
def test_a_resume_with_other_schedule_settings_is_refused(tmp_path, change, name):
    train_to_marks(build_setup(tmp_path, "ebt", ebt_schedule()), replace(SETTINGS, max_steps=2))
    second = build_setup(tmp_path, "ebt", change(ebt_schedule()))
    with pytest.raises(ValueError, match=rf"cannot resume: {name}: run"):
        resume(second, SETTINGS)
    with pytest.raises(ValueError, match="does not match the run: micro_batches: record 2, run 3"):
        resume(build_setup(tmp_path, "ebt", ebt_schedule()), replace(SETTINGS, micro_batches=3))


def test_a_resume_names_every_field_of_the_run_record_that_differs(tmp_path):
    train_to_marks(build_setup(tmp_path, "ebt", ebt_schedule()), replace(SETTINGS, max_steps=2))
    second = build_setup(tmp_path, "ebt", ebt_schedule())
    second.run_record = replace(
        second.run_record, seeds={"model": 9}, dtype="torch.float32", subset_size=1000
    )
    with pytest.raises(ValueError) as refused:
        resume(second, SETTINGS)
    message = str(refused.value)
    assert message.startswith("cannot resume: ")
    assert all(f"{field}: run" in message for field in ("seeds", "dtype", "subset_size"))


def test_a_branch_before_the_end_of_the_warm_up_is_refused(tmp_path):
    step = flops.autoregressive_step_flops("training", CONFIG, 4, LENGTH)
    schedule = ScheduleConfig(warmup_steps=10, marks=(4 * step,), cooldown_fraction=0.5)
    with pytest.raises(ValueError, match="warm-up of 10 steps may need"):
        train_to_marks(build_setup(tmp_path, "autoregressive", schedule), SETTINGS)
    assert not (tmp_path / "log.jsonl").exists()  # refused before training


def test_the_largest_step_counts_the_most_replayed_rows_of_the_objective(tmp_path):
    """The objective says how many replayed rows it can add: half of 4 fresh rows for the small
    EBT's buffer (capacity 16), none without a buffer or for the autoregressive model."""
    assert ebt_objective().largest_replayed_rows(4) == 2
    assert ebt_objective().largest_replayed_rows(64) == 16  # the capacity
    assert ebt_objective(replay=False).largest_replayed_rows(4) == 0
    assert autoregressive_objective().largest_replayed_rows(4) == 0
    setup = build_setup(tmp_path, "ebt", ebt_schedule())
    assert engine.largest_step_flops(setup) == LARGEST_STEP


def test_a_refused_step_undoes_its_draws(tmp_path):
    """A step that cannot fit leaves the sampler, the noise and global generators and the
    replay buffer (rows and generator) as they were: preparing a batch only reads the rows."""
    setup = build_setup(tmp_path, "ebt", ScheduleConfig(0, (1,), 0.5))
    setup.objective.batch_loss(windows(4, 41), setup.noise_generator)  # rows in the buffer
    run = Engine(setup, SETTINGS, EngineState(base_rates=[1e-2]))
    before = draw_state(setup)
    assert before["objective"]["replay"]["rows"]
    assert not run.try_step()
    assert_equal_states(before, draw_state(setup))


def test_the_trunk_after_a_branch_equals_the_trunk_without_that_branch(uninterrupted, tmp_path):
    """The trunk of the two-mark run equals the trunk of a run whose only mark is the second."""
    full, _ = uninterrupted
    schedule = ebt_schedule()
    single = build_setup(tmp_path, "ebt", replace(schedule, marks=(schedule.marks[1],)))
    train_to_marks(single, SETTINGS)

    def trunk(setup):
        return [
            (r.step, r.flops, r.learning_rate, r.loss)
            for r in setup.log.records()
            if r.kind == "step" and r.phase == "trunk"
        ]

    assert trunk(full) == trunk(single)


def test_the_time_limit_counts_from_the_start_of_the_call(tmp_path):
    """A limit shorter than the run but longer than the interval between branch ends still
    stops the run: ending a branch does not reset the clock. The clock advances by one second
    at every attempted step."""
    setup = build_setup(tmp_path, "ebt", ebt_schedule())
    now = [0.0]
    count = setup.step_flops

    def counting(rows, steps):
        now[0] += 1.0
        return count(rows, steps)

    setup.step_flops, setup.clock = counting, lambda: now[0]
    outcome = train_to_marks(setup, replace(SETTINGS, max_seconds=12.0))
    records = setup.log.records()
    ended = [r for r in records if r.kind == "checkpoint" and r.reason == "cooled_at_mark"]
    assert not outcome.finished and len(ended) == 1
    stop = next(r for r in records if r.kind == "checkpoint" and r.reason == "stop")
    assert stop.wall_seconds == 12.0


def test_a_complete_run_is_not_resumed(uninterrupted):
    full, _ = uninterrupted
    with pytest.raises(ValueError, match="the run is complete"):
        resume(build_setup(full.directory, "ebt", ebt_schedule()), SETTINGS)


def test_a_crash_after_a_cooled_checkpoint_does_not_repeat_it(uninterrupted, tmp_path, monkeypatch):
    """A run that stops between the cooled-down checkpoint of the first mark and the restore of
    the trunk resumes without a second validation or checkpoint of that mark."""
    full, _ = uninterrupted
    original = engine.read_state

    def crash(path):
        if path.name.startswith("trunk-"):
            raise RuntimeError("stopped before the trunk was restored")
        return original(path)

    monkeypatch.setattr(engine, "read_state", crash)
    with pytest.raises(RuntimeError, match="before the trunk"):
        train_to_marks(build_setup(tmp_path, "ebt", ebt_schedule()), SETTINGS)
    monkeypatch.setattr(engine, "read_state", original)
    second = build_setup(tmp_path, "ebt", ebt_schedule())
    assert resume(second, SETTINGS).finished
    assert_equal_states(full.after_run, final_state(second))
    assert comparable(full.log.records()) == comparable(second.log.records())


def test_a_branch_without_a_step_is_logged_as_critical(tmp_path, caplog):
    step = flops.autoregressive_step_flops("training", CONFIG, 4, LENGTH)
    # The trunk point: 3 steps (0.9 · 3.5 = 3.15); a fourth step would exceed the mark of 3.5.
    schedule = ScheduleConfig(warmup_steps=1, marks=(int(3.5 * step),), cooldown_fraction=0.1)
    with caplog.at_level(logging.CRITICAL, logger=engine.__name__):
        assert train_to_marks(build_setup(tmp_path, "autoregressive", schedule), SETTINGS).finished
    (message,) = [r.getMessage() for r in caplog.records if r.levelno == logging.CRITICAL]
    assert "mark 0 took no step" in message


def test_the_draws_of_a_call_come_in_the_order_of_the_loop():
    """The step count, the jitter of α, then the Langevin noise of each step, from one
    generator."""
    loop = ThinkingLoop(THINKING).double()
    initial = torch.zeros(3, LENGTH, VOCABULARY, dtype=torch.float64)
    draws = loop.draw(torch.Size((3, LENGTH)), initial, torch.Generator().manual_seed(8))
    generator = torch.Generator().manual_seed(8)
    steps = int(torch.randint(2, 5, (1,), generator=generator).item())
    jitter = torch.rand((3, LENGTH), generator=generator, dtype=torch.float64)
    noise = [3.0 * torch.randn(initial.shape, generator=generator, dtype=torch.float64)
             for _ in range(steps)]  # fmt: skip
    assert draws.steps == steps
    assert torch.equal(draws.jitter, jitter)
    assert len(draws.noise) == steps
    assert all(torch.equal(a, b) for a, b in zip(draws.noise, noise, strict=True))


# Convergence and the log


def test_not_converged_on_hand_curves():
    falling = [(100, 3.0), (200, 2.5), (300, 2.2), (400, 2.1)]
    # Window 0.5: from the last point at or before 200 FLOPs (2.5) to 2.1, an improvement of 0.4.
    assert not_converged(falling, window=0.5, delta=0.3)
    assert not not_converged(falling, window=0.5, delta=0.4)
    # Window 0.25: from the point at 300 (2.2), an improvement of about 0.1.
    assert not not_converged(falling, window=0.25, delta=0.2)
    assert not not_converged([(100, 2.0), (200, 2.1)], window=0.5, delta=0.0)
    for curve, window in (([], 0.5), ([(200, 1.0), (100, 1.0)], 0.5), (falling, 0.0)):
        with pytest.raises(ValueError):
            not_converged(curve, window, 0.1)
    with pytest.raises(ValueError, match="no point"):
        not_converged([(100, 1.0)], window=0.5, delta=0.1)


def test_the_log_has_every_field_of_design_5_1_and_refuses_another_schema(uninterrupted):
    setup, _ = uninterrupted
    records = setup.log.records()
    kinds = {r.kind for r in records}
    assert {"run", "step", "validation", "checkpoint"} <= kinds
    assert records[0].kind == "run" and records[0].seeds and records[0].code_fingerprint
    step = next(r for r in records if r.kind == "step")
    assert step.thinking_steps in (2, 3, 4) and len(step.energies) == step.thinking_steps
    assert step.flops > 0 and step.fresh_characters == 4 * LENGTH and step.wall_seconds >= 0
    reasons = {r.reason for r in records if r.kind == "checkpoint"}
    assert {"trunk_at_mark", "cooled_at_mark"} <= reasons
    line = run_log.to_line(step)
    assert run_log.from_line(line) == step
    with pytest.raises(ValueError, match="fields"):
        run_log.from_line(line.replace('"kind": "step"', '"kind": "step", "extra": 1'))
    with pytest.raises(ValueError, match="unknown kind"):
        run_log.from_line('{"kind": "other"}')
    with pytest.raises(TypeError):
        run_log.to_line({"kind": "step"})
    sample = run_log.SampleRecord(1, 10, "ab", "cd", {"temperature": 1.0})
    assert run_log.from_line(run_log.to_line(sample)) == sample


MPS_RESUME_TOLERANCE = 6e-5
"""Largest absolute weight difference allowed between a resumed and an uninterrupted MPS run of
16 steps of the small EBT (float32): 4 times the largest difference measured over 20 resumes on
26 November 2026, 1.32e-5, rounded up (docs/numerics.md, Reproducibility)."""


@pytest.mark.mps
@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS backend not available")
def test_a_resumed_mps_run_stays_within_the_measured_tolerance(tmp_path):
    mps = torch.device("mps")
    full = build_setup(tmp_path / "full", "ebt", ebt_schedule(), device=mps, dtype=torch.float32)
    train_to_marks(full, SETTINGS)
    first = build_setup(tmp_path / "part", "ebt", ebt_schedule(), device=mps, dtype=torch.float32)
    train_to_marks(first, replace(SETTINGS, max_steps=7))
    second = build_setup(
        tmp_path / "part", "ebt", ebt_schedule(), seed=5, device=mps, dtype=torch.float32,
        recorded_seed=0,
    )  # fmt: skip
    assert resume(second, SETTINGS).finished
    pairs = zip(
        full.objective.module.state_dict().values(),
        second.objective.module.state_dict().values(),
        strict=True,
    )
    largest = max((a.cpu() - b.cpu()).abs().max().item() for a, b in pairs)
    assert largest <= MPS_RESUME_TOLERANCE


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA backend not available")
def test_a_resumed_cuda_run_equals_the_uninterrupted_one_bitwise(tmp_path):
    """The counterpart of the MPS resume check on CUDA, configured by `select_device`
    (deterministic algorithms, strict float32): a run stopped at step 7 and resumed ends bitwise
    equal to the run trained without a stop."""
    cuda = torch.device("cuda")
    full = build_setup(tmp_path / "full", "ebt", ebt_schedule(), device=cuda, dtype=torch.float32)
    train_to_marks(full, SETTINGS)
    first = build_setup(tmp_path / "part", "ebt", ebt_schedule(), device=cuda, dtype=torch.float32)
    train_to_marks(first, replace(SETTINGS, max_steps=7))
    second = build_setup(
        tmp_path / "part", "ebt", ebt_schedule(), seed=5, device=cuda, dtype=torch.float32,
        recorded_seed=0,
    )  # fmt: skip
    assert resume(second, SETTINGS).finished
    pairs = zip(
        full.objective.module.state_dict().values(),
        second.objective.module.state_dict().values(),
        strict=True,
    )
    assert all(torch.equal(a.cpu(), b.cpu()) for a, b in pairs)


def test_a_run_killed_after_an_interval_checkpoint_resumes_from_it(uninterrupted, tmp_path):
    """An interval checkpoint, two more steps, then the process dies without a stop checkpoint:
    the resume truncates the log to the checkpoint and ends equal to the uninterrupted run."""
    full, _ = uninterrupted
    setup = build_setup(tmp_path, "ebt", ebt_schedule())
    now, attempts = [0.0], [0]
    count = setup.step_flops

    def counting(rows, steps):
        attempts[0] += 1
        if attempts[0] == 10:  # the warm-up check calls the counter once before training
            raise KeyboardInterrupt("killed")
        now[0] += 1.0
        return count(rows, steps)

    setup.step_flops, setup.clock = counting, lambda: now[0]
    with pytest.raises(KeyboardInterrupt):
        train_to_marks(setup, replace(SETTINGS, checkpoint_seconds=5.0))
    records = setup.log.records()
    interval = [r for r in records if r.kind == "checkpoint" and r.reason == "interval"]
    assert len(interval) == 1
    after = [r for r in records if r.kind == "step" and r.step > interval[0].step]
    assert len(after) == 2
    second = build_setup(tmp_path, "ebt", ebt_schedule())
    assert resume(second, SETTINGS).finished
    assert_equal_states(full.after_run, final_state(second))
    assert comparable(full.log.records()) == comparable(second.log.records())


def test_the_name_of_a_mark_checkpoint_is_written_once_in_the_engine(tmp_path):
    """`engine.mark_path` and `engine.reached_marks` are the one definition of the checkpoint of
    a mark; no other module of the package spells the file name."""
    import re

    from equipoise.fingerprint import PACKAGE

    assert engine.mark_path(tmp_path, 2) == tmp_path / engine.MARKS_DIRECTORY / "mark-2.pt"
    assert (
        engine.mark_path(tmp_path, 0, "trunk") == tmp_path / engine.MARKS_DIRECTORY / "trunk-0.pt"
    )
    for index in (10, 2, 0):
        engine.mark_path(tmp_path, index).parent.mkdir(exist_ok=True)
        engine.mark_path(tmp_path, index).write_bytes(b"")
    engine.mark_path(tmp_path, 1, "trunk").write_bytes(b"")
    assert engine.reached_marks(tmp_path) == [engine.mark_path(tmp_path, i) for i in (0, 2, 10)]
    spelled = [
        path.relative_to(PACKAGE).as_posix()
        for path in PACKAGE.rglob("*.py")
        if re.search(r"mark-(\{[^}]*\}|\*)\.pt", path.read_text())
    ]
    assert spelled == ["training/engine.py"] or spelled == []
