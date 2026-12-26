"""The thinking step size α (method.md sections 8.1 and 10)."""

import torch
from torch import Tensor, nn

MIN_STEP_SIZE = 1e-4
"""Lower clamp applied to α before use (method.md section 10)."""

ENERGY_SCALE_TEMPERATURE = 9.0
"""T in the energy-scaled step α · exp(E / T); the only value the upstream scripts use."""


class StepSize(nn.Module):
    """Raw scalar step size, optionally learnable, jittered and energy-scaled.

    Implements method.md sections 8.1 and 10.
    """

    def __init__(self, value: float, learnable: bool, jitter: float, energy_scaled: bool) -> None:
        super().__init__()
        self.raw = nn.Parameter(torch.tensor(float(value)), requires_grad=learnable)
        self.jitter = jitter
        self.energy_scaled = energy_scaled

    def clamped(self) -> Tensor:
        """The raw α clamped below at MIN_STEP_SIZE (method.md section 10), in the graph."""
        return self.raw.clamp(min=MIN_STEP_SIZE)

    def draw_jitter(
        self, energy_shape: torch.Size, training: bool, generator: torch.Generator | None
    ) -> Tensor | None:
        """The uniform draws u in [0, 1) of the jitter, one per energy element, or None without
        jitter (at evaluation, or with r = 1)."""
        if not training or self.jitter == 1.0:
            return None
        raw = self.raw
        return torch.rand(energy_shape, generator=generator, dtype=raw.dtype, device=raw.device)

    def from_jitter(self, energy_shape: torch.Size, jitter: Tensor | None) -> Tensor:
        """One α per energy element: the clamped α, or with the draws u of `draw_jitter`
        α / r + u · (α · r − α / r), uniform in [α / r, α · r] (method.md section 8.1)."""
        alpha = self.clamped()
        if jitter is None:
            return alpha.expand(energy_shape)
        low = alpha / self.jitter
        high = alpha * self.jitter
        return low + jitter * (high - low)

    def value(self) -> float:
        """The clamped α as a number, without jitter."""
        return self.clamped().item()

    def scale(self, alpha: Tensor, energy: Tensor) -> Tensor:
        """α · exp(E / T) per energy element when energy-scaled, otherwise α (method.md 10)."""
        if not self.energy_scaled:
            return alpha
        return alpha * torch.exp(energy / ENERGY_SCALE_TEMPERATURE)
