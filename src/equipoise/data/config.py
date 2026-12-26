"""Configurations of the task data (method.md section 16)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class RegressionDataConfig:
    """Two-branch regression data y = ±sqrt(x) (method.md section 16)."""

    train_size: int
    validation_size: int
    test_size: int
    ood_size: int
    x_min: float = 0.25
    x_max: float = 4.0
    ood_x_min: float = 4.0
    ood_x_max: float = 9.0
    """Out-of-distribution range for G5; generated but not evaluated for G2."""

    def __post_init__(self) -> None:
        if not 0 < self.x_min < self.x_max <= self.ood_x_min < self.ood_x_max:
            raise ValueError("ranges must satisfy 0 < x_min < x_max <= ood_x_min < ood_x_max")
