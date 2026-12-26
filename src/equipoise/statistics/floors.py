"""The practical floors and the minimum meaningful effect of design.md section 4.5 (method.md
section 24.1).

The minimum meaningful effect for superiority of a metric is the larger of its practical floor
and 1 times the blinded pooled standard deviation of the list-fixing pilot (the factor 1 is fixed
and does not depend on the number of seeds). Equivalence bounds are ± the practical floor only.
Both terms must be on one scale: C6's times are compared on the log of the time, where its 10%
relative floor is ln(1.1) and its pooled standard deviation is that of the log-times;
`minimum_effect` refuses terms on different scales.
"""

import math
from dataclasses import dataclass
from enum import StrEnum


class Scale(StrEnum):
    """The scale on which a metric's differences, floor and standard deviation are taken."""

    ABSOLUTE = "absolute"
    """The metric's own units."""
    LOG = "log"
    """The natural log of the metric (relative differences; C6's times)."""


BPC_FLOOR = 0.01
"""C1 and C5: bits per character."""
SELECTION_FLOOR = 0.02
"""C3: the best-of-N selection fraction, 2 percentage points."""
OOD_RATIO_FLOOR = 0.01
"""C4: the out-of-distribution BPC ratio."""
LATENCY_RELATIVE_FLOOR = 0.10
"""C6: 10% relative on the median and the 90th percentile of the time."""
LEARNING_RATE_FLOOR = 2 * BPC_FLOOR
"""C7: twice the BPC floor, since it compares differences."""
DIVERGENCE_GAP_FRACTION = 0.1
"""C2: the share of the gap between the n-gram floor model and held-out text, measured from
held-out text (rule (a), owner, 2026-11-29)."""
DIVERGENCE_HELD_OUT_FACTOR = 2.0
"""C2: the multiple of the standard deviation, over repeated disjoint draws of the samples' size,
of the divergence between two disjoint held-out sets (rule (b), revised 29 November 2026)."""


@dataclass(frozen=True)
class PracticalFloor:
    """One row of the practical floors of design.md section 4.5, decided 26 November 2026."""

    metric: str
    questions: str
    value: float | None
    """The floor where it is one number, on `scale`; None where it follows from a measurement
    (`rule`)."""
    scale: Scale
    unit: str
    rule: str


PRACTICAL_FLOORS = (
    PracticalFloor("bits per character", "C1, C5", BPC_FLOOR, Scale.ABSOLUTE, "BPC", "0.01 BPC"),
    PracticalFloor(
        "generation divergences",
        "C2",
        None,
        Scale.ABSOLUTE,
        "the divergence's own units",
        "the larger of 10% of the gap between the character n-gram floor model and held-out text, "
        "the floor model's divergence to the reference minus held-out text's, and twice the "
        "standard deviation, over repeated disjoint draws of the samples' size, of "
        "the divergence between two disjoint held-out sets, with at least 5000 samples per model "
        "(`divergence_floor`)",
    ),
    PracticalFloor(
        "best-of-N selection fraction",
        "C3",
        SELECTION_FLOOR,
        Scale.ABSOLUTE,
        "fraction (2 percentage points)",
        "never below the effect detectable at 80% power with the evaluated examples "
        "(`selection_floor`)",
    ),
    PracticalFloor(
        "out-of-distribution BPC ratio",
        "C4",
        OOD_RATIO_FLOOR,
        Scale.ABSOLUTE,
        "ratio units",
        "0.01, about 1%",
    ),
    PracticalFloor(
        "latency and throughput",
        "C6",
        math.log(1 + LATENCY_RELATIVE_FLOOR),
        Scale.LOG,
        "the log of the time, on the median and the 90th percentile",
        "10% relative, ln(1.1) on the log of the time, with the percentile's error at most 0.5%",
    ),
    PracticalFloor(
        "learning-rate robustness",
        "C7",
        LEARNING_RATE_FLOOR,
        Scale.ABSOLUTE,
        "BPC, on the learning-rate sensitivity over the grid (item 17)",
        "twice the BPC floor",
    ),
)


def divergence_floor(model_gap: float, held_out_sd: float) -> float:
    """The C2 floor: the larger of (a) 10% of `model_gap`, the gap between the character n-gram
    floor model and held-out text measured from held-out text, D(floor-model samples, reference)
    − D(held-out windows, reference), every set of the samples' size, and (b) twice
    `held_out_sd`, the standard deviation over repeated disjoint draws of the samples' size of the
    divergence between two disjoint held-out sets (design.md section 4.5; both rules revised 29
    November 2026: a divergence between finite samples carries the plug-in estimate's bias, the
    same for every set of one size, which cancels in a difference). ValueError for a negative
    gap, a floor model closer to the reference than held-out text, and for a negative standard
    deviation."""
    if model_gap < 0:
        raise ValueError(
            f"a negative model_gap ({model_gap}): the floor model is closer to the reference than "
            "held-out text"
        )
    if held_out_sd < 0:
        raise ValueError("a standard deviation is non-negative")
    return max(DIVERGENCE_GAP_FRACTION * model_gap, DIVERGENCE_HELD_OUT_FACTOR * held_out_sd)


def selection_floor(detectable_effect: float) -> float:
    """The C3 floor: 2 percentage points, never below the effect detectable at 80% power
    (design.md section 4.5; owner, 2026-11-29). ValueError for a negative or NaN effect, as the
    other floors refuse their impossible inputs: `max` would pass NaN through."""
    if not detectable_effect >= 0:
        raise ValueError(f"a detectable effect is non-negative, got {detectable_effect}")
    return max(SELECTION_FLOOR, detectable_effect)


NOISE_FACTOR = 1.0
"""The factor of the blinded pooled standard deviation in the minimum effect, fixed (design.md
section 4.5)."""


def minimum_effect(
    practical_floor: float, blinded_pooled_sd: float, *, floor_scale: Scale, sd_scale: Scale
) -> float:
    """The minimum meaningful effect for superiority: the larger of the practical floor and 1 times
    the blinded pooled standard deviation of the pilot, both on one scale. ValueError for terms on
    different scales or negative terms."""
    if Scale(floor_scale) is not Scale(sd_scale):
        raise ValueError(
            f"the floor is on the {floor_scale} scale and the standard deviation on the {sd_scale} "
            "scale; take both on one scale (C6: the log of the time)"
        )
    if practical_floor < 0 or blinded_pooled_sd < 0:
        raise ValueError("the floor and the standard deviation are non-negative")
    return max(practical_floor, NOISE_FACTOR * blinded_pooled_sd)
