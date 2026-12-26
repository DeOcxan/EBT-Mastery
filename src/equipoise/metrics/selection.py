"""Self-scoring selection, C3 (method.md section 26.7; design.md section 5, Self-scoring).

The definition of the v1.0 G4 fraction (method.md section 19): among N candidates of each row,
the family's own choice (`inference.best_of_n.choose`, the lowest own cost) is compared with a
uniformly random choice (the row mean of the errors) and with the oracle (the lowest error):
fraction = (random - chosen) / (random - oracle). `selection_fraction` and its tolerance moved
here unchanged from `experiments/inference_g3_g4.py`, whose G4 summary uses them as before.

How a candidate's error is judged is item 8 of design.md section 4.9, fixed 2026-11-29 (the
bits per character under the n-gram model of order 11, `experiments/selection_v11.ngram_judge`):
the error comes from a judge passed by the caller. Only the family's own cost chooses (design.md
section 4.9, item 13).
"""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from equipoise.inference.best_of_n import choose

UNDEFINED_TOLERANCE = 1e-5
"""Best-of-N fraction: undefined when the oracle's gain over random selection is at most this
times |random error|. The errors come from float32 candidates (resolution about 1.2e-7 relative);
the factor leaves room for the rounding accumulated over the inference steps, so a gain this
small is not distinguished from an oracle equal to random selection."""


def selection_fraction(random: float, oracle: float, chosen: float) -> float | None:
    """(random - chosen) / (random - oracle): 0 for no gain over random selection, 1 for the
    oracle's gain. None when the oracle's gain is at most UNDEFINED_TOLERANCE · |random|."""
    gain = random - oracle
    if gain <= UNDEFINED_TOLERANCE * abs(random):
        return None
    return (random - chosen) / gain


@dataclass(frozen=True)
class Selection:
    """The mean errors over rows of the chosen, a random and the oracle candidate among
    `candidates` per row, and the fraction (None when undefined)."""

    candidates: int
    random: float
    oracle: float
    chosen: float
    fraction: float | None


def select(errors: Tensor, costs: Tensor) -> Selection:
    """The selection of `errors` (rows, N) by the own `costs` (rows, N), both finite, in
    float64. ValueError for a non-finite value."""
    if not (torch.isfinite(errors).all() and torch.isfinite(costs).all()):
        raise ValueError("selection needs finite errors and costs")
    errors, costs = errors.double(), costs.double()
    chosen = errors.gather(1, choose(costs).unsqueeze(1)).mean().item()
    random, oracle = errors.mean().item(), errors.min(dim=1).values.mean().item()
    fraction = selection_fraction(random, oracle, chosen)
    return Selection(errors.shape[1], random, oracle, chosen, fraction)


def self_selection(
    candidates: Tensor, costs: Tensor, judge: Callable[[Tensor], Tensor]
) -> Selection:
    """C3: `select` with the errors (rows, N) that `judge` gives the `candidates` (rows, N, ...),
    lower is better. The judge only measures; the own `costs` choose."""
    return select(judge(candidates), costs)
