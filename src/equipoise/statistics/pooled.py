"""The blinded pooled standard deviation of the list-fixing pilot (method.md section 24.5;
design.md section 4.9, item 28) [Gould-Shih] [Kieser-Friede]."""

from collections.abc import Sequence
from dataclasses import dataclass

from equipoise.statistics.seeds import sample_std


@dataclass(frozen=True)
class BlindedPooledSd:
    value: float
    runs: int


def blinded_pooled_sd(values: Sequence[float]) -> BlindedPooledSd:
    """The one-sample standard deviation (divisor n - 1) of every pilot run together.

    It takes one flat sequence of numbers and no family labels, so no per-family mean or standard
    deviation can be computed through it. It overstates the within-family standard deviation by
    a term that grows with the difference between the families: for two groups of n runs with
    common variance σ² whose means differ by Δ, its expected variance is σ² + n Δ² / (2 (2n - 1)),
    about σ² + Δ²/4 (Gould & Shih 1992; Kieser & Friede 2003), which makes a threshold built on it
    conservative (design.md section 4.5; questions.md,
    Limitations of v1.1). ValueError below 2 values."""
    if len(values) < 2:
        raise ValueError("at least 2 runs")
    return BlindedPooledSd(sample_std(list(values)), len(values))
