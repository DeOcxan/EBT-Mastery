"""One optimizer step over K micro-batches, shared by every training loop (method.md section 23).

The objective prepares the whole effective batch of an optimizer step with every random draw
made once (`TrainingObjective.prepare`: for the EBT the initial candidates, the replayed rows,
the step count k, the jitter of α and the Langevin noise), the micro-batches split its rows and
draw nothing on their own, and the replay buffer is updated once, after every micro-batch
(`TrainingObjective.complete`). Each micro-batch's loss, a mean over its rows, is scaled by its
share of the rows (1/K when the micro-batches are equal), so the summed gradient is the gradient
of the whole batch: the micro-batch size, chosen only to fit memory, does not change the method.
"""

import math
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import Protocol

import torch
from torch import Tensor

from equipoise.training.objectives import PartLoss, Prepared, PreparedObjective


def parts(rows: int, count: int) -> list[slice]:
    """`count` contiguous slices covering `rows` rows, as equal as possible (the first ones
    take one row more). ValueError if a part would be empty."""
    if not 1 <= count <= rows:
        raise ValueError(f"{count} micro-batches of a {rows}-row batch")
    size, extra = divmod(rows, count)
    bounds, start = [], 0
    for index in range(count):
        end = start + size + (1 if index < extra else 0)
        bounds.append(slice(start, end))
        start = end
    return bounds


def trainable_parameters(module: torch.nn.Module) -> list[torch.nn.Parameter]:
    """The parameters that the optimizer updates and whose gradient norm is clipped."""
    return [parameter for parameter in module.parameters() if parameter.requires_grad]


def backward_share(loss: Tensor, share: float) -> None:
    """Add the gradient of `share` · `loss` (the loss itself when the share is 1)."""
    (loss if share == 1 else loss * share).backward()


@dataclass
class StepResult:
    """What one optimizer step leaves: the loss of the whole batch (the share-weighted sum of
    the micro-batch losses), its parts and the prepared batch."""

    loss: float
    parts: list[PartLoss]
    prepared: Prepared


def micro_parts(
    objective: PreparedObjective, prepared: Prepared, micro_batches: int
) -> Iterator[PartLoss]:
    """The loss of each micro-batch of `prepared`, computed one at a time."""
    for index in parts(prepared.rows, micro_batches):
        yield objective.part_loss(prepared, index)


class Schedule(Protocol):
    """A learning-rate schedule stepped after every optimizer step (`LambdaLR`,
    `schedule.FlopSchedule`)."""

    def step(self) -> None: ...


class NonFiniteStep(FloatingPointError):
    """A non-finite loss, energy or gradient norm before an optimizer step."""


def optimizer_step(
    losses: Iterable[tuple[Tensor, float]],
    parameters: list[torch.nn.Parameter],
    optimizer: torch.optim.Optimizer,
    gradient_clip: float,
    schedule: Schedule,
    before_step: Callable[[float], None] | None = None,
    after_clip: Callable[[Tensor], None] | None = None,
) -> float:
    """The one optimizer step of every training loop: the gradient of each loss times its
    share, summed by backward passes made one at a time, the gradient norm clipped to
    `gradient_clip`, then the optimizer step and `schedule.step()`. Returns the share-weighted
    sum of the losses. `before_step`, given the summed loss, runs after the backward passes and
    before the parameters change; `after_clip`, given the gradient norm that the clipping
    computes, runs after the clipping and before the parameters change (the v1.1 engine checks
    finiteness in both). Neither adds arithmetic to the step."""
    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    for loss, share in losses:
        backward_share(loss, share)
        total += share * loss.item()
    if before_step is not None:
        before_step(total)
    norm = torch.nn.utils.clip_grad_norm_(parameters, gradient_clip)
    if after_clip is not None:
        after_clip(norm)
    optimizer.step()
    schedule.step()
    return total


def accumulated_gradient(
    objective: PreparedObjective, prepared: Prepared, micro_batches: int
) -> list[PartLoss]:
    """The gradient of a prepared batch accumulated over `micro_batches` parts into the
    parameters' `.grad`, without an optimizer step (for tests and diagnostics)."""
    done = []
    for part in micro_parts(objective, prepared, micro_batches):
        backward_share(part.loss, part.rows / prepared.rows)
        done.append(part)
    return done


def require_finite(total: float, parts: list[PartLoss]) -> None:
    """NonFiniteStep for a non-finite summed loss or a non-finite thinking energy of a part."""
    if not math.isfinite(total):
        raise NonFiniteStep(f"non-finite loss {total}")
    for part in parts:
        if part.trajectory is None:
            continue
        for index, energy in enumerate(part.trajectory.energies):
            if not torch.isfinite(energy).all():
                raise NonFiniteStep(f"non-finite energy at thinking step {index}")


def require_finite_norm(norm: Tensor) -> None:
    """NonFiniteStep for a non-finite gradient norm (a NaN or infinite gradient)."""
    if not torch.isfinite(norm).item():
        raise NonFiniteStep(f"non-finite gradient norm {norm.item()}")


def accumulated_step(
    objective: PreparedObjective,
    prepared: Prepared,
    micro_batches: int,
    optimizer: torch.optim.Optimizer,
    gradient_clip: float,
    schedule: Schedule,
    check_finite: bool = False,
) -> StepResult:
    """`optimizer_step` over the micro-batches of `prepared`, then `objective.complete` (the
    replay buffer is updated once, with the final candidates of the fresh rows). With
    `check_finite`, NonFiniteStep before the parameters change for a non-finite loss or
    energy (`require_finite`) or a non-finite gradient norm (`require_finite_norm`)."""
    done = list[PartLoss]()

    def losses() -> Iterator[tuple[Tensor, float]]:
        for part in micro_parts(objective, prepared, micro_batches):
            done.append(part)
            yield part.loss, part.rows / prepared.rows

    parameters = trainable_parameters(objective.module)
    before = (lambda total: require_finite(total, done)) if check_finite else None
    after = require_finite_norm if check_finite else None
    loss = optimizer_step(losses(), parameters, optimizer, gradient_clip, schedule, before, after)
    objective.complete(prepared, done)
    return StepResult(loss, done, prepared)
