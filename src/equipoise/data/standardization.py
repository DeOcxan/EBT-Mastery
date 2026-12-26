"""Standardization of the regression data with the statistics of its training split (method.md
16.8)."""

from dataclasses import dataclass

from torch import Tensor

from equipoise.data.batch import Batch


@dataclass(frozen=True)
class Standardization:
    """Means and standard deviations of x and y on the training split (method.md 16.8)."""

    x_mean: float
    x_std: float
    y_mean: float
    y_std: float

    @classmethod
    def of(cls, train: Batch) -> "Standardization":
        x, y = train.context, train.target
        return cls(x.mean().item(), x.std().item(), y.mean().item(), y.std().item())

    def apply(self, batch: Batch) -> Batch:
        """The batch with x and y mapped to zero mean and unit variance."""
        return Batch(
            (batch.context - self.x_mean) / self.x_std, (batch.target - self.y_mean) / self.y_std
        )

    def target_to_original(self, y: Tensor) -> Tensor:
        return y * self.y_std + self.y_mean
