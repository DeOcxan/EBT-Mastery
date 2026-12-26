"""The learning-rate schedule of the v1.1 runs and the budget boundaries (method.md section 23).

Warm-up over a number of optimizer steps, then a constant learning rate; at each compute mark a
cool-down branch of shape 1-sqrt from the trunk [Hägele]. The constant phase, the compute marks
and the cool-down are in training FLOPs, the unit of the budget. [Hägele] (arXiv:2405.18392)
defines the schedule in section 3, Eq. 1, and the (1-sqrt) cool-down shape in section 3.2, over
steps n of a run of N steps whose last N_decay steps cool down:

    f(n, N, N_decay) = (1 - sqrt((n - (N - N_decay)) / N_decay))

Here the position is the cumulative training FLOPs φ at the start of an optimizer step, the
cool-down starts at φ_start and ends at the mark φ_end, and the learning rate is

    lr(φ) = lr_max · (1 - sqrt((φ - φ_start) / (φ_end - φ_start))).

The warm-up rises as (n + 1) / N_warmup at step n (from 0), carried over from v1.0, where
[Hägele] Eq. 1 uses n / N_warmup.

Boundaries: a run (or branch) takes an optimizer step only if its cumulative FLOPs after the
step do not exceed its target, so no family exceeds its budget; the trunk point where the branch
of a mark starts is the last step not exceeding (1 - cool-down fraction) of the mark.
"""

import itertools
import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ScheduleConfig:
    """The schedule of one run."""

    warmup_steps: int
    """Optimizer steps of the linear warm-up: the common W of both families, fixed by the rule of
    design.md section 4.9, item 7, not tuned."""
    marks: tuple[int, ...]
    """The compute marks in training FLOPs, increasing."""
    cooldown_fraction: float
    """The share of each mark's FLOPs spent in its cool-down branch."""

    def __post_init__(self) -> None:
        if self.warmup_steps < 0:
            raise ValueError("warmup_steps must be non-negative")
        if not self.marks or any(b <= a for a, b in itertools.pairwise(self.marks)):
            raise ValueError("marks must be a non-empty increasing sequence")
        if not 0 < self.cooldown_fraction < 1:
            raise ValueError("cooldown_fraction must lie in (0, 1)")

    def branch_start(self, mark: int) -> float:
        """The trunk FLOPs that the trunk point of the branch of `mark` may not exceed:
        (1 - cooldown_fraction) · mark."""
        return (1 - self.cooldown_fraction) * self.marks[mark]


def warmup_factor(step: int, warmup_steps: int) -> float:
    """The factor of optimizer step `step` (counted from 0) in the trunk: (step + 1) /
    warmup_steps during the warm-up, as in the v1.0 schedule, then 1."""
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    return 1.0


def cooldown_factor(position: int, start: int, end: int) -> float:
    """1 - sqrt((position - start) / (end - start)) for a step starting at `position` FLOPs in a
    cool-down from `start` to `end` FLOPs; ValueError outside [start, end]."""
    if not start <= position <= end or end <= start:
        raise ValueError(f"position {position} outside the cool-down [{start}, {end}]")
    return 1.0 - math.sqrt((position - start) / (end - start))


@dataclass
class Position:
    """Where a run is: optimizer steps taken and cumulative training FLOPs."""

    steps: int = 0
    flops: int = 0


class FlopSchedule:
    """Sets the learning rate of every parameter group to its base rate times the factor of the
    run's position, at construction and at every `step()` (called after the optimizer step,
    once `position` holds the position of the next step, as `LambdaLR.step` does).

    `cooldown` is None in the trunk (warm-up, then constant) or (start, end) in FLOPs in a
    branch."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        base_rates: list[float],
        warmup_steps: int,
        position: Position,
        cooldown: tuple[int, int] | None = None,
    ) -> None:
        self.optimizer, self.base_rates = optimizer, base_rates
        self.warmup_steps, self.position, self.cooldown = warmup_steps, position, cooldown
        self.step()

    def factor(self) -> float:
        if self.cooldown is None:
            return warmup_factor(self.position.steps, self.warmup_steps)
        return cooldown_factor(self.position.flops, *self.cooldown)

    def step(self) -> None:
        factor = self.factor()
        for group, rate in zip(self.optimizer.param_groups, self.base_rates, strict=True):
            group["lr"] = rate * factor
