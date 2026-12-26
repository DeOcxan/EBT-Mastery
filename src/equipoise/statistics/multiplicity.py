"""Holm's step-down correction within a question (method.md section 24.4; design.md section 4.5).

With the m p-values ordered p_(1) ≤ ... ≤ p_(m) (ties in their given order), the adjusted value
of p_(i) is max_{j ≤ i} min(1, (m - j + 1) p_(j)), monotone in i; hypothesis (i) is rejected at
α when its adjusted value is at most α, which is Holm's rule of rejecting while
p_(j) ≤ α / (m - j + 1) [Holm].
"""

from collections.abc import Sequence
from dataclasses import dataclass

FAMILY_ALPHA = 0.05
"""The family-wise level of design.md section 4.5."""


@dataclass(frozen=True)
class Holm:
    p_values: tuple[float, ...]
    adjusted: tuple[float, ...]
    """Holm-adjusted p-values, in the order given."""
    rejected: tuple[bool, ...]
    alpha: float


def holm(p_values: Sequence[float], alpha: float = FAMILY_ALPHA) -> Holm:
    """Holm-adjusted p-values and the rejections at `alpha`."""
    if not p_values:
        raise ValueError("no p-values")
    if any(not 0.0 <= p <= 1.0 for p in p_values):
        raise ValueError("p-values lie in [0, 1]")
    m = len(p_values)
    order = sorted(range(m), key=lambda index: p_values[index])
    adjusted = [0.0] * m
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[index]))
        adjusted[index] = running
    rejected = tuple(value <= alpha for value in adjusted)
    return Holm(tuple(p_values), tuple(adjusted), rejected, alpha)
