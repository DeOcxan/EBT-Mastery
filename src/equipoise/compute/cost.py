"""Pass counting for cost comparisons (method.md section 6.3) and the parameter count of a model."""

import dataclasses
from collections.abc import Sequence
from dataclasses import dataclass

from torch import nn


def parameter_count(module: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)


def non_embedding_parameter_count(module: nn.Module, embedding: Sequence[nn.Parameter]) -> int:
    """Trainable parameters of `module` other than the `embedding` parameters: N of [Kaplan]
    section 2.1, "the number of model parameters, excluding all vocabulary and positional
    embeddings" (section 1.3), with the maps each family declares as its vocabulary maps
    (`FamilyAdapter.embedding_parameters`)."""
    excluded = {id(parameter) for parameter in embedding}
    return sum(
        parameter.numel()
        for parameter in module.parameters()
        if parameter.requires_grad and id(parameter) not in excluded
    )


@dataclass
class PassCount:
    """Passes per input example, counted where the passes are made.

    One batched pass counts as one pass for every example in the batch.
    """

    forward: int = 0
    """Energy evaluations."""
    backward: int = 0
    """First-order backward passes: gradients of the energy with respect to the candidate, or,
    for a feed-forward model, the backward pass of its loss."""
    second_order: int = 0
    """Steps whose candidate gradient keeps its graph. Each costs one Hessian-vector product,
    plus the backward pass through that step's energy, when the training loss is backpropagated."""

    def __add__(self, other: "PassCount") -> "PassCount":
        """Counts of two sets of passes together (method.md section 6.3)."""
        return PassCount(
            self.forward + other.forward,
            self.backward + other.backward,
            self.second_order + other.second_order,
        )

    def __mul__(self, factor: int) -> "PassCount":
        """Counts of `factor` times these passes, for example over `factor` examples."""
        return PassCount(self.forward * factor, self.backward * factor, self.second_order * factor)


def cost_record(train: PassCount, train_examples: int, inference: PassCount, rows: int) -> dict:
    """The `cost` field of a training result: the total passes of training, the fresh examples
    trained on, and the passes per example of the reported inference over `rows` rows."""
    return {
        "train_total_example_passes": dataclasses.asdict(train),
        "train_examples": train_examples,
        "inference_example_passes_per_example": {
            key: value / rows for key, value in dataclasses.asdict(inference).items()
        },
    }
