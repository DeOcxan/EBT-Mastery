"""M1, one setting in its own process: the time of one micro-batch's forward and backward pass
with the replay buffer full, and of the optimizer step apart, with the peak memory and the
FLOPs per step (Stage 1, M1; owner, 2026-11-28).

usage: python -m tools.v11_budget.step --dim D --depth L --seq S --batch B
       --model {autoregressive,ebt} [--steps K] [--device {cpu,mps,cuda}] [--repeats 5]
       [--evaluation-warmup 2] [--steady-window 10] [--steady-threshold 0.02]
       [--steady-limit 30] [--vocabulary 27] [--head-width 64]

The family is built as a v1.1 run builds it (`FamilyAdapter.family_config` with the S2 thinking at a
fixed k = K, and an effective batch of B fresh rows, so the replay buffer holds 3 B rows), on random
tokens (`Training`). Each step prepares one micro-batch of B fresh rows (with ⌊0.5 B⌋ replayed rows
once the buffer holds them: the steady state, 1.5 rows per fresh row), runs its forward and backward
pass (timed), then the clipping and the optimizer step (timed apart). Before the timed steps the
setting reaches its steady state (`tools.measurement.steady_state`, owner, 2026-12-02): steps are
run until the coefficient of variation of the last 10 forward-backward times is below 0.02, for at
most 30 steps, which also fills the buffer; the record holds the steps run, the final coefficient
of variation and whether the steady state was reached, and the timed steps follow either way. Then
the log-probabilities of B random evaluation windows at the evaluated inference (the EBT at 4
steps) are timed after --evaluation-warmup calls, the cost of a validation or a BPC evaluation.
The device is synchronized before every clock read. The evaluation does not depend on the training
k: M1 asks for it (--evaluate 1) once per family, size and micro-batch, and records null elsewhere.
The device is selected and, on CUDA, configured by `equipoise.runtime.device.select_device` before
any work (deterministic algorithms, strict float32; method.md section 26.12), and its settings are
recorded in the conditions (`device_settings`). The thermal state (`tools.v11_budget.machine.
thermal`: the thermal pressure level on MPS, NVML's temperature, SM clock and clocks event reasons
on CUDA) is read before the steady state and after the last timed call, and recorded in the
conditions. Output: one JSON record on
standard output; an out of memory ends the process with an error whose text says so. The process
ends itself at once when its parent is gone (`tools.measurement.exit_with_parent`).
"""

import argparse
import json
import math
import time
from dataclasses import dataclass, replace
from statistics import median
from typing import Any

import torch

from equipoise.config import HEAD_WIDTH, Family, TextTransformerConfig
from equipoise.data.batch import Batch
from equipoise.experiments.protocol_config import S2_THINKING
from equipoise.metrics.latency import synchronize
from equipoise.runtime.device import DEVICES, select_device
from equipoise.runtime.memory import memory_size, memory_snapshot
from equipoise.runtime.seeding import make_generator, seed_everything
from equipoise.tasks.families import ADAPTERS
from equipoise.training.accumulate import backward_share, micro_parts, trainable_parameters
from equipoise.training.optimizer import adamw
from tools.measurement import (
    add_steady_arguments,
    exit_with_parent,
    steady_state,
)
from tools.v11_budget import machine
from tools.v11_budget.common import conditions_of

CANDIDATE = {"learning_rate": 1e-3, "step_size": 0.5}
"""Hyperparameters of the measured runs: they change no product and no memory."""
GRADIENT_CLIP = 1.0
WEIGHT_DECAY = 0.01


def key(dim: int, depth: int, seq: int, batch: int, model: str, steps: int | None) -> str:
    """The name of a setting in hardware.jsonl and oom.jsonl."""
    return f"{dim}x{depth} S{seq} B{batch} {model}" + ("" if steps is None else f" k{steps}")


def random_batch(rows: int, length: int, vocabulary: int, generator, device) -> Batch:
    tokens = torch.randint(0, vocabulary, (rows, length + 1), generator=generator)
    return Batch(tokens[:, :-1].to(device), tokens[:, 1:].to(device))


def summary(seconds: list[float]) -> dict:
    """Every timed second, their median and their range."""
    return {"seconds": seconds, "median": median(seconds), "min": min(seconds),
            "max": max(seconds)}  # fmt: skip


@dataclass
class Step:
    """One training step of a micro-batch: its forward-backward and optimizer seconds."""

    forward_backward: float
    optimizer: float
    prepared: Any
    done: list


class Training:
    """The family at one M1 setting on random tokens, built as a v1.1 run builds it, whose `step`
    runs one training step; M1 (`measure`) and the heat soak (`tools.v11_budget.heat_soak`) run
    the same steps."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.device = select_device(args.device)  # configured on CUDA before any work
        self.family = Family(args.model)
        self.adapter = ADAPTERS[self.family]
        model = TextTransformerConfig(
            args.vocabulary, args.dim, args.depth, head_width=args.head_width
        )
        thinking = replace(S2_THINKING, steps_min=args.steps, steps_max=args.steps) \
            if args.steps else S2_THINKING  # fmt: skip
        self.config = self.adapter.family_config(model, thinking, args.batch, CANDIDATE)
        seed_everything(0)
        self.built = self.adapter.build(self.config, 0, self.device)
        self.objective = self.built.objective
        self.optimizer = adamw(
            self.objective.module, self.built.loop, CANDIDATE["learning_rate"], WEIGHT_DECAY
        )
        self.parameters = trainable_parameters(self.objective.module)
        self.generator, self.noise = make_generator(1), make_generator(2, self.device)
        self.largest = 0

    def step(self) -> Step:
        """One micro-batch of fresh random rows: forward and backward (timed), then the clipping
        and the optimizer step (timed apart), the device synchronized before every clock read."""
        args, device, objective = self.args, self.device, self.objective
        batch = random_batch(args.batch, args.seq, args.vocabulary, self.generator, device)
        synchronize(device)
        start = time.perf_counter()
        prepared = objective.prepare(batch, self.noise)
        self.optimizer.zero_grad(set_to_none=True)
        done = []
        for part in micro_parts(objective, prepared, 1):
            backward_share(part.loss, 1.0)
            done.append(part)
        synchronize(device)
        middle = time.perf_counter()
        torch.nn.utils.clip_grad_norm_(self.parameters, GRADIENT_CLIP)
        self.optimizer.step()
        synchronize(device)
        end = time.perf_counter()
        objective.complete(prepared, done)
        self.largest = max(self.largest, memory_size(memory_snapshot(device)))
        return Step(middle - start, end - middle, prepared, done)


def measure(args: argparse.Namespace) -> dict:
    begun = machine.thermal(args.device)
    training = Training(args)
    device, adapter, built = training.device, training.adapter, training.built
    counter = adapter.step_counter(training.config, args.seq)
    steady = steady_state(
        lambda: training.step().forward_backward,
        args.steady_window,
        args.steady_threshold,
        args.steady_limit,
    )
    forward_backward, optimizer_seconds, flops, rows = [], [], set(), set()
    for _ in range(args.repeats):
        timed = training.step()
        forward_backward.append(timed.forward_backward)
        optimizer_seconds.append(timed.optimizer)
        flops.add(counter(timed.prepared.rows, timed.prepared.steps))
        rows.add(timed.prepared.rows)
    evaluation = []
    built.objective.module.eval()
    generator = training.generator
    for index in range(args.evaluation_warmup + args.repeats if args.evaluate else 0):
        windows = random_batch(args.batch, args.seq, args.vocabulary, generator, device)
        synchronize(device)
        start = time.perf_counter()
        initial = adapter.initial(built, windows, index)
        for _ in adapter.chunk_log_probabilities(built, windows, initial, args.batch,
                                                 adapter.evaluated(built.config)):  # fmt: skip
            pass
        synchronize(device)
        if index >= args.evaluation_warmup:
            evaluation.append(time.perf_counter() - start)
    ended = machine.thermal(device)
    if len(flops) != 1 or len(rows) != 1:
        raise RuntimeError(f"the timed steps differ in rows {rows} or FLOPs {flops}")
    snapshot = memory_snapshot(device)
    return {
        "key": key(args.dim, args.depth, args.seq, args.batch, args.model, args.steps or None),
        "family": str(training.family), "dim": args.dim, "depth": args.depth, "seq": args.seq,
        "micro_batch": args.batch, "steps": args.steps or None, "rows": rows.pop(),
        "flops_per_micro_batch": flops.pop(), "forward_backward": summary(forward_backward),
        "optimizer": summary(optimizer_seconds),
        "evaluation": summary(evaluation) if args.evaluate else None,
        "steady_state": steady, "evaluation_warmup": args.evaluation_warmup,
        "largest_memory_bytes": training.largest, "memory_source": snapshot.source,
        "conditions": {**conditions_of(device, args.batch, args.seq),
                       machine.thermal_key(device): {"start": begun, "end": ended}},
        "finite": all(math.isfinite(part.loss.item()) for part in timed.done),
    }  # fmt: skip


def add_setting_arguments(parser: argparse.ArgumentParser) -> None:
    """The arguments of one M1 setting, shared with the heat soak (`tools.v11_budget.heat_soak`)."""
    parser.add_argument("--dim", type=int, required=True)
    parser.add_argument("--depth", type=int, required=True)
    parser.add_argument("--seq", type=int, required=True)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--model", choices=[str(f) for f in Family], required=True)
    parser.add_argument("--steps", type=int, default=0, help="k of the EBT; 0 for none")
    parser.add_argument("--device", default="mps", choices=list(DEVICES))
    parser.add_argument("--vocabulary", type=int, default=27)
    parser.add_argument("--head-width", type=int, default=HEAD_WIDTH)


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_setting_arguments(parser)
    parser.add_argument("--evaluate", type=int, choices=(0, 1), default=1,
                        help="1: time the evaluation at the evaluated inference too")  # fmt: skip
    parser.add_argument("--evaluation-warmup", type=int, default=2,
                        help="untimed evaluation calls before the timed ones")  # fmt: skip
    parser.add_argument("--repeats", type=int, default=5)
    add_steady_arguments(parser)
    return parser.parse_args(argv)


if __name__ == "__main__":
    exit_with_parent()
    print(json.dumps(measure(parse()), sort_keys=True))
