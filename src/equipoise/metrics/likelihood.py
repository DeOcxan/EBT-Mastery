"""Bits per character (method.md section 26.1; design.md section 5, Likelihood).

The BPC of v1.1 is computed on the same non-overlapping blocks of held-out text for every family
(design.md section 4.8) and is always labelled with its kind: exact, or an upper bound of the
negative log-likelihood (variational families). A `Bpc` record cannot be made without its kind.
Decided 26 November 2026: the autoregressive model and the EBT are exact, the EBT for the stated
inference step count and initial-candidate seed; the adapters fix the kind and the label
(`tasks/families.py`).

`cross_entropy`, `bits_per_character` and `bits_from_log_probabilities` moved here unchanged from
`tasks/text.py`; the v1.0 experiments use them as before.
"""

import math
from dataclasses import dataclass
from enum import StrEnum

import torch.nn.functional as F
from torch import Tensor

from equipoise.inference.likelihood import negative_log_likelihood


def cross_entropy(logits: Tensor, target: Tensor) -> Tensor:
    """Mean cross-entropy in nats of logits (..., V) against character indices (...)."""
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1).long())


def bits_per_character(logits: Tensor, target: Tensor) -> float:
    """Mean cross-entropy in bits over every predicted character."""
    return cross_entropy(logits.double(), target).item() / math.log(2)


def bits_from_log_probabilities(log_probabilities: Tensor, target: Tensor) -> float:
    """Mean negative log-likelihood in bits of `target` (...) under `log_probabilities` (..., V),
    the reduction `bits_per_character` makes after its log-softmax: equal to it when the
    log-probabilities are the float64 log-softmax of the same logits."""
    flat = log_probabilities.reshape(-1, log_probabilities.shape[-1])
    return F.nll_loss(flat, target.reshape(-1).long()).item() / math.log(2)


class LikelihoodKind(StrEnum):
    """What a BPC value is: the exact negative log-likelihood of the family's distribution, or an
    upper bound of it (the variational bound of a diffusion family)."""

    EXACT = "exact"
    UPPER_BOUND = "upper_bound"


def block_bits(log_probabilities: Tensor, target: Tensor) -> Tensor:
    """The negative log-likelihood in bits (blocks,), float64, of each block's characters: the
    sum over its positions of -log2 p(target). `log_probabilities` (blocks, S, V) and `target`
    (blocks, S); one row is one block."""
    nats = negative_log_likelihood(log_probabilities.double(), target)
    return nats.sum(dim=-1) / math.log(2)


@dataclass(frozen=True)
class Bpc:
    """A BPC value with its kind, the label a report shows (for the EBT "exact at 4 steps, seed
    s"), its blocks and its characters."""

    value: float
    kind: LikelihoodKind
    label: str
    blocks: int
    characters: int

    def __post_init__(self) -> None:
        if not isinstance(self.kind, LikelihoodKind):
            raise TypeError(f"a BPC needs its kind (LikelihoodKind), not {self.kind!r}")


def bpc_from_block_bits(bits: Tensor, characters: int, kind: LikelihoodKind, label: str) -> Bpc:
    """The BPC of blocks whose bits `bits` (blocks,) cover `characters` characters: their sum over
    the characters. ValueError without a block."""
    if bits.numel() == 0 or characters == 0:
        raise ValueError("a BPC needs at least one block of held-out text")
    return Bpc(bits.sum().item() / characters, kind, label, bits.numel(), characters)


def bpc_over_blocks(
    log_probabilities: Tensor, target: Tensor, kind: LikelihoodKind, label: str
) -> Bpc:
    """The BPC over every block: the sum of the blocks' bits (`block_bits`) over the number of
    characters, labelled with `kind` and `label`. The family adapters give both
    (`tasks/families.py: FamilyAdapter.bpc`, which sums the blocks chunk by chunk)."""
    return bpc_from_block_bits(block_bits(log_probabilities, target), target.numel(), kind, label)
