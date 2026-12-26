"""Loss of one training batch for an EBT, an InfoNCE energy and a feed-forward model.

Method: method.md sections 6, 16 and 17.
"""

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from equipoise.compute.cost import PassCount
from equipoise.config import ObjectiveConfig
from equipoise.data.batch import Batch
from equipoise.energy.contrastive import contrastive_loss, energy_magnitude, info_nce
from equipoise.energy.energy import EnergyModel
from equipoise.energy.objective import trajectory_loss
from equipoise.energy.replay import ReplayBatch, ReplayBuffer
from equipoise.energy.thinking import ThinkingDraws, ThinkingLoop, Trajectory

LossFn = Callable[[Tensor, Tensor], Tensor]
InitialFn = Callable[[Batch, torch.Generator], Tensor]
InputFn = Callable[[Batch, torch.Generator], Tensor]


@dataclass
class BatchLoss:
    """Training loss of one batch and the passes it took, in example-passes.

    An example-pass is one pass for one row: a batched pass over n rows counts n.
    """

    loss: Tensor
    cost: PassCount


@dataclass
class Prepared:
    """One optimizer step's batch with every random draw made: the rows (fresh rows first,
    then replayed rows), and for the EBT its initial candidates, the thinking draws and the
    replay batch to store after the step."""

    batch: Batch
    fresh: int
    """Fresh rows; the rows after them are replayed."""
    inputs: Tensor | None = None
    """Model inputs of a feed-forward objective with an input function; None otherwise."""
    initial: Tensor | None = None
    draws: ThinkingDraws | None = None
    replayed: ReplayBatch | None = None

    @property
    def rows(self) -> int:
        return len(self.batch)

    @property
    def steps(self) -> int | None:
        """The thinking steps drawn for this optimizer step; None without thinking."""
        return None if self.draws is None else self.draws.steps


@dataclass
class PartLoss:
    """Loss of a part of a prepared batch (the mean over its rows), its passes and, for the
    EBT, its trajectory."""

    loss: Tensor
    cost: PassCount
    rows: int
    trajectory: Trajectory | None = None


class TrainingObjective(ABC):
    """What the v1.0 training loop optimizes: the trainable module and the loss of one batch."""

    module: nn.Module
    """Everything that is saved and optimized, including the thinking loop of an EBT."""
    loop: ThinkingLoop | None
    """The thinking loop, whose α the optimizer puts in its own group; None for a baseline."""

    @abstractmethod
    def batch_loss(self, batch: Batch, generator: torch.Generator) -> BatchLoss:
        """Loss of one batch; `generator` supplies initial candidates and thinking noise."""


class PreparedObjective(TrainingObjective):
    """An objective that the v1.1 engine trains (method.md section 23.1): every random draw of
    an optimizer step is made once for the whole batch (`prepare`), the rows are then trained
    in parts (`part_loss`), and the step ends with `complete`. Its `batch_loss` is the three in
    one part, which the v1.0 loop uses."""

    def batch_loss(self, batch: Batch, generator: torch.Generator) -> BatchLoss:
        prepared = self.prepare(batch, generator)
        part = self.part_loss(prepared, slice(0, prepared.rows))
        self.complete(prepared, [part])
        return BatchLoss(part.loss, part.cost)

    @abstractmethod
    def prepare(self, batch: Batch, generator: torch.Generator) -> Prepared:
        """Every random draw of one optimizer step on `batch`, made once for the whole batch."""

    @abstractmethod
    def part_loss(self, prepared: Prepared, index: slice) -> PartLoss:
        """Loss of the rows `index` of a prepared batch, as a mean over those rows."""

    def complete(self, prepared: Prepared, parts: list[PartLoss]) -> None:
        """Work after every part of an optimizer step (the replay buffer of the EBT); none by
        default."""

    def state(self, rows: bool = True) -> dict:
        """The objective's own state for resumption (the EBT's replay buffer; with `rows`
        False its generator only); empty by default."""
        return {}

    def load_state(self, state: dict, device: torch.device) -> None:
        """Restore what `state` returned, tensors on `device`; nothing by default."""

    def largest_replayed_rows(self, fresh_rows: int) -> int:
        """The most replayed rows `prepare` can add to a batch of `fresh_rows` fresh rows; 0 by
        default."""
        return 0


class EBTObjective(PreparedObjective):
    """Thinking, then the weighted reconstruction and contrastive losses (method.md 6.2, 16).

    With a replay buffer, each fresh batch is extended with replayed rows that restart from
    their stored candidates, and the fresh rows are stored afterwards (method.md section 9).
    The losses are computed over all rows, fresh and replayed.
    """

    def __init__(
        self,
        model: EnergyModel,
        loop: ThinkingLoop,
        loss_fn: LossFn,
        objective: ObjectiveConfig,
        initial: InitialFn,
        replay: ReplayBuffer | None = None,
    ) -> None:
        self.model = model
        self.loop = loop
        self.module = nn.ModuleList([model, loop])
        self.loss_fn = loss_fn
        self.objective = objective
        self.initial = initial
        self.replay = replay

    def prepare(self, batch: Batch, generator: torch.Generator) -> Prepared:
        """The initial candidates, the replayed rows (drawn once for the whole batch) and the
        thinking draws (the step count, the jitter and the noise), in this order."""
        initial = self.initial(batch, generator)
        replayed = None
        if self.replay is not None:
            replayed = self.replay.extend(batch.context, batch.target, initial)
            batch = Batch(replayed.context, replayed.target)
            initial = replayed.initial
        draws = self.loop.draw(self.model.energy_shape(initial), initial, generator)
        fresh = len(batch) if replayed is None else replayed.fresh
        return Prepared(batch=batch, fresh=fresh, initial=initial, draws=draws, replayed=replayed)

    def part_loss(self, prepared: Prepared, index: slice) -> PartLoss:
        rows = prepared.batch.rows(index)
        context, target, initial = rows.context, rows.target, prepared.initial[index]
        trajectory = self.loop.run_with(self.model, context, initial, prepared.draws.rows(index))
        count = initial.shape[0]
        cost = trajectory.cost * count
        loss = torch.zeros((), dtype=initial.dtype, device=initial.device)
        if self.objective.reconstruction_weight > 0:
            reconstruction = trajectory_loss(
                trajectory.candidates[1:], target, self.loss_fn, self.loop.config.mode
            )
            loss = loss + self.objective.reconstruction_weight * reconstruction
        contrastive_weight = self.objective.contrastive_weight
        regularization_weight = self.objective.energy_regularization_weight
        if contrastive_weight > 0 or regularization_weight > 0:
            # Fake energy: the energy at the input of the final step, which keeps its graph
            # (method.md section 16.4). Real energy: one extra forward and backward pass.
            real = self.model.energy(context, self.model.encode_candidate(target))
            fake = trajectory.energies[-1]
            if contrastive_weight > 0:
                loss = loss + contrastive_weight * contrastive_loss(real, fake)
            if regularization_weight > 0:
                loss = loss + regularization_weight * energy_magnitude(real, fake)
            cost = cost + PassCount(forward=1, backward=1) * count
        return PartLoss(loss, cost, count, trajectory)

    def state(self, rows: bool = True) -> dict:
        return {} if self.replay is None else {"replay": self.replay.state(rows)}

    def largest_replayed_rows(self, fresh_rows: int) -> int:
        """The replay fraction of the fresh rows, at most the buffer's capacity; 0 without a
        replay buffer."""
        if self.replay is None:
            return 0
        config = self.replay.config
        return min(int(config.fraction * fresh_rows), config.capacity)

    def load_state(self, state: dict, device: torch.device) -> None:
        if self.replay is not None:
            self.replay.load_state(state["replay"], device)

    def complete(self, prepared: Prepared, parts: list[PartLoss]) -> None:
        """Store the fresh rows with their final candidates, once per optimizer step."""
        if prepared.replayed is not None:
            final = torch.cat([part.trajectory.candidates[-1] for part in parts])
            self.replay.store(prepared.replayed, final)


class InfoNCEObjective(TrainingObjective):
    """InfoNCE with uniform counter-examples (method.md section 16.8; Florence et al. 2021, §2).

    For every row, `counter_examples` candidates are drawn uniformly from `bounds` and the loss
    is the cross-entropy of the logits -E over the true target and those candidates, with the
    true target as the correct class. Each row costs one forward and one backward pass for each
    of its counter_examples + 1 energies.
    """

    def __init__(
        self, model: EnergyModel, counter_examples: int, bounds: tuple[float, float]
    ) -> None:
        self.model = model
        self.loop = None
        self.module = model
        self.counter_examples = counter_examples
        self.bounds = bounds

    def batch_loss(self, batch: Batch, generator: torch.Generator) -> BatchLoss:
        target, count = batch.target, self.counter_examples
        low, high = self.bounds
        uniform = torch.rand(
            (len(batch), count, *target.shape[1:]),
            generator=generator,
            dtype=target.dtype,
            device=target.device,
        )
        counter = low + (high - low) * uniform
        context = batch.context.unsqueeze(1).expand(-1, count, *batch.context.shape[1:])
        counter_energy = self.model.energy(context, self.model.encode_candidate(counter))
        real_energy = self.model.energy(batch.context, self.model.encode_candidate(target))
        passes = PassCount(forward=count + 1, backward=count + 1) * len(batch)
        return BatchLoss(info_nce(real_energy, counter_energy), passes)


class FeedForwardObjective(PreparedObjective):
    """A feed-forward model trained on the loss of its output: one forward, one backward pass.

    `inputs` builds the model input of a batch, for example a freshly noised image; by default
    the input is the context. `loss_fn` compares the output with the target; for a mixture
    density network the output is the mixture's parameters and the loss its negative
    log-likelihood.
    """

    def __init__(self, model: nn.Module, loss_fn: Callable, inputs: InputFn | None = None) -> None:
        self.model = model
        self.loop = None
        self.module = model
        self.loss_fn = loss_fn
        self.inputs = inputs

    def prepare(self, batch: Batch, generator: torch.Generator) -> Prepared:
        """The model inputs of the whole batch, drawn once (by default the context)."""
        inputs = None if self.inputs is None else self.inputs(batch, generator)
        return Prepared(batch=batch, fresh=len(batch), inputs=inputs)

    def part_loss(self, prepared: Prepared, index: slice) -> PartLoss:
        rows = prepared.batch.rows(index)
        inputs = rows.context if prepared.inputs is None else prepared.inputs[index]
        output = self.model(inputs)
        count = len(rows)
        return PartLoss(
            self.loss_fn(output, rows.target), PassCount(forward=1, backward=1) * count, count
        )
