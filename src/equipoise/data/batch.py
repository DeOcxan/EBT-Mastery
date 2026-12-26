"""A batch of (context, target) rows and its shuffled iteration, shared by every task."""

from collections.abc import Iterator
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class Batch:
    """Rows along dimension 0: the context x and the target y of each example.

    The context is None for an unconditional energy, such as the image denoising energy
    (method.md section 3.2).
    """

    context: Tensor | None
    target: Tensor

    def __post_init__(self) -> None:
        if self.context is not None and self.context.shape[0] != self.target.shape[0]:
            raise ValueError("context and target must have the same number of rows")

    def __len__(self) -> int:
        return self.target.shape[0]

    @property
    def device(self) -> torch.device:
        return self.target.device

    def rows(self, index: Tensor | slice) -> "Batch":
        """The rows selected by `index`."""
        context = None if self.context is None else self.context[index]
        return Batch(context, self.target[index])

    def to(self, device: torch.device) -> "Batch":
        context = None if self.context is None else self.context.to(device)
        return Batch(context, self.target.to(device))


class BatchSampler:
    """Batches of `batch_size` rows of `data` (a `Batch`, or any rows source with `len`, `rows`
    and `device`, such as `tasks.text8.TokenWindows`): each pass over the data uses a new random
    order.

    The permutation is drawn on the CPU with `generator` when a pass starts; rows that do not
    fill a whole batch at the end of a pass are dropped, so every batch has `batch_size` rows.
    `state` and `load_state` save and restore the position, so that a resumed run reads the
    same batches.
    """

    def __init__(self, data: Batch, batch_size: int, generator: torch.Generator) -> None:
        if batch_size > len(data):
            raise ValueError("batch_size exceeds the number of rows")
        self.data, self.batch_size, self.generator = data, batch_size, generator
        self.order: Tensor | None = None
        self.pass_state: Tensor | None = None
        """The generator state before the permutation of the current pass."""
        self.start = 0

    def new_pass(self) -> None:
        self.pass_state = self.generator.get_state()
        self.order = torch.randperm(len(self.data), generator=self.generator)
        self.start = 0

    def next(self) -> Batch:
        if self.order is None or self.start > len(self.data) - self.batch_size:
            self.new_pass()
        index = self.order[self.start : self.start + self.batch_size].to(self.data.device)
        self.start += self.batch_size
        return self.data.rows(index)

    def state(self) -> dict:
        """The generator state before the current pass's permutation (the state now, before
        the first pass) and the position in the pass; the permutation itself is not stored."""
        started = self.pass_state is not None
        return {
            "generator": self.pass_state if started else self.generator.get_state(),
            "started": started,
            "start": self.start,
        }

    def load_state(self, state: dict) -> None:
        """Restore the position. The current pass's permutation is drawn again from the saved
        generator state, unless the saved pass is the one in memory (an undone step), whose
        permutation is kept: drawing it again would give the same order."""
        same_pass = (
            state["started"]
            and self.pass_state is not None
            and torch.equal(state["generator"], self.pass_state)
        )
        if same_pass:
            self.start = state["start"]
            return
        self.generator.set_state(state["generator"])
        self.order, self.pass_state = None, None
        if state["started"]:
            self.new_pass()
        self.start = state["start"]


def shuffled_batches(data: Batch, batch_size: int, generator: torch.Generator) -> Iterator[Batch]:
    """An endless stream of the batches of a `BatchSampler`."""
    sampler = BatchSampler(data, batch_size, generator)
    while True:
        yield sampler.next()
