"""Log-probabilities and negative log-likelihoods of characters, shared by sampling, the family
adapters, the metrics and the v1.0 G3/G4 evaluation (method.md sections 25 and 26.1)."""

from collections.abc import Callable

import torch
from torch import Tensor

from equipoise.config import InferenceConfig

InitialFn = Callable[[int, int, torch.Generator], Tensor]
"""The EBT's initial candidate logits (rows, length, V) from rows, length and a generator: what
the family adapters make (`tasks.families.initial_fn`) and the samplers take."""


def log_probabilities(logits: Tensor) -> Tensor:
    """Float64 log-softmax over the vocabulary (the last dimension), as
    `metrics.likelihood.bits_per_character` computes it."""
    return logits.double().log_softmax(dim=-1)


def negative_log_likelihood(log_probabilities: Tensor, target: Tensor) -> Tensor:
    """-log p(target) in nats at every position: `log_probabilities` (..., V) and character
    indices `target` (...)."""
    return -log_probabilities.gather(-1, target.long().unsqueeze(-1)).squeeze(-1)


def require_no_langevin(inference: InferenceConfig) -> None:
    """ValueError for an inference with Langevin noise (`langevin_std` > 0) where no generator
    seeds the noise: never drawn from the global generator (design.md section 4.9, item 27)."""
    if inference.langevin_std > 0:
        raise ValueError(
            f"inference with Langevin noise (langevin_std {inference.langevin_std}) needs a "
            "seeded generator of its own, which only the σ = 3 evaluation (item 27, t27) will "
            "pass; refused rather than drawn from the global generator"
        )
