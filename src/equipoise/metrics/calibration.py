"""Calibration of next-character probabilities (method.md section 26.5; design.md section 5,
supplementary).

The expected calibration error of the top-1 confidence with M equal-width bins (Guo et al.
2017): bin m holds the positions whose confidence lies in ((m - 1) / M, m / M] (a confidence of
exactly 0 falls into the first bin), and
ECE = sum_m |B_m| / n · |accuracy(B_m) - confidence(B_m)|, with accuracy the share of positions
of the bin whose most probable character is the target, and confidence their mean top-1
probability. The number of bins is an argument of the caller, not a protocol field: item 8
(design.md section 4.9, fixed 2026-11-29) uses 15, as Guo et al. 2017 report ECE "with M = 15
bins" (Table 1). The weighted counts are computed on the CPU in float64: `torch.bincount` with
weights is among the operations that throw on a CUDA tensor under
`torch.use_deterministic_algorithms(True)` (its docstring, torch 2.15).
"""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class Calibration:
    bins: int
    ece: float
    counts: tuple[int, ...]
    """Positions per bin."""
    accuracy: tuple[float | None, ...]
    """Accuracy per bin; None for an empty bin."""
    confidence: tuple[float | None, ...]
    """Mean confidence per bin; None for an empty bin."""


def expected_calibration_error(probabilities: Tensor, target: Tensor, bins: int) -> Calibration:
    """ECE of `probabilities` (..., V) against character indices `target` (...)."""
    if bins < 1:
        raise ValueError("at least one bin")
    flat = probabilities.reshape(-1, probabilities.shape[-1]).cpu().double()
    confidence, predicted = flat.max(dim=-1)
    correct = (predicted == target.reshape(-1).cpu().long()).double()
    index = (torch.ceil(confidence * bins).long() - 1).clamp(0, bins - 1)
    total = len(confidence)
    counts = torch.bincount(index, minlength=bins)
    hits = torch.bincount(index, weights=correct, minlength=bins)
    sums = torch.bincount(index, weights=confidence, minlength=bins)
    ece, accuracy, mean_confidence = 0.0, [], []
    for m in range(bins):
        n = int(counts[m])
        if n == 0:
            accuracy.append(None)
            mean_confidence.append(None)
            continue
        a, c = hits[m].item() / n, sums[m].item() / n
        accuracy.append(a)
        mean_confidence.append(c)
        ece += n / total * abs(a - c)
    return Calibration(
        bins, ece, tuple(int(n) for n in counts), tuple(accuracy), tuple(mean_confidence)
    )
