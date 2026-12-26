"""Best-of-N: the choice among candidates by the family's own cost (method.md section 25.5).

The one implementation of the choice, used by the autoregressive sampler's best-of-N, the C3
selection (`metrics/selection.py`) and the G4 summary of v1.0: the candidate of lowest cost, the
first in candidate order among equal costs. The cost is the family's own score, lower is
better: the negative log-likelihood for the autoregressive model, the final energy for the EBT.
No other model chooses; an evaluating model only measures the chosen candidate.
"""

import torch
from torch import Tensor


def choose(costs: Tensor) -> Tensor:
    """The index of the lowest cost along the last dimension of `costs` (..., N), the first
    among equal costs (`torch.argmin` returns the first minimal index). ValueError for a
    non-finite cost."""
    if not torch.isfinite(costs).all():
        raise ValueError("best-of-N needs finite costs")
    return costs.argmin(dim=-1)
