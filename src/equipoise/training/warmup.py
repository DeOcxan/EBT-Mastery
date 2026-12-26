"""The warm-up rule of v1.1 (design.md section 4.9, item 7; method.md section 23.2).

One number of warm-up optimizer steps W for both families, checked before any training:

- floor: W ≥ 2 / (1 - β2), the default of [Ma-Yarats] used as a floor (2 000 at β2 = 0.999);
- ceiling: W at most 20% of the EBT's optimizer steps at the smallest compute mark, counted as
  that mark's FLOPs over the EBT's largest step cost (`engine.step_cost_bound`), the fewest
  steps the EBT can take there, so the ceiling is never overstated;
- W above the ceiling is refused, unless W equals the floor and the floor exceeds the ceiling:
  then the smallest mark is too small for the EBT, W is not cut, and that is recorded;
- the robustness runs at W / 2 and 2 W (item 7) are exempt from both bounds, and say so.

That the warm-up ends before the first cool-down is checked per run by `engine.check_warmup`.
W is decided once, over the marks fixed with it, and never moves: a mark fixed later must be one
it admits (`smallest_admissible_mark`; owner, 2026-11-28).
"""

import math
from dataclasses import dataclass
from fractions import Fraction

CEILING_SHARE = 0.2
"""The share of the EBT's optimizer steps at the smallest mark that W may take [Porian]."""


@dataclass(frozen=True)
class WarmupDecision:
    """The warm-up of a run and the bounds it was checked against."""

    warmup_steps: int
    beta2: float
    floor: int
    ceiling: int
    smallest_mark_flops: int
    ebt_largest_step_flops: int
    floor_over_ceiling: bool
    """The floor exceeds the ceiling and W is the floor, not cut (item 7)."""
    exempt: bool
    """A robustness run at W / 2 or 2 W, exempt from the floor and the ceiling."""


def warmup_floor(beta2: float) -> int:
    """⌈2 / (1 - β2)⌉ optimizer steps, in exact rational arithmetic on the decimal that β2 is
    written as (`repr`): in binary floating point 2 / (1 - 0.999) is 1999.999999999998."""
    if not 0 <= beta2 < 1:
        raise ValueError(f"β2 must lie in [0, 1), not {beta2}")
    return math.ceil(Fraction(2) / (1 - Fraction(repr(beta2))))


def warmup_ceiling(smallest_mark_flops: int, ebt_largest_step_flops: int) -> int:
    """⌊0.2 · smallest mark / the EBT's largest step cost⌋, in integers."""
    return smallest_mark_flops // (ebt_largest_step_flops * round(1 / CEILING_SHARE))


def decide_warmup(
    warmup_steps: int,
    beta2: float,
    smallest_mark_flops: int,
    ebt_largest_step_flops: int,
    exempt: bool = False,
) -> WarmupDecision:
    """The checked warm-up; ValueError naming the bound it breaks, unless `exempt`."""
    floor = warmup_floor(beta2)
    ceiling = warmup_ceiling(smallest_mark_flops, ebt_largest_step_flops)
    floor_over_ceiling = floor > ceiling and warmup_steps == floor
    if not exempt:
        if warmup_steps < floor:
            raise ValueError(
                f"the warm-up of {warmup_steps} steps is below the floor 2 / (1 - β2) = {floor} "
                f"(β2 = {beta2}; design.md section 4.9, item 7)"
            )
        if warmup_steps > ceiling and not floor_over_ceiling:
            raise ValueError(
                f"the warm-up of {warmup_steps} steps exceeds the ceiling of {ceiling} steps, 20% "
                f"of the EBT's fewest optimizer steps at the smallest mark ({smallest_mark_flops} "
                f"FLOPs over its largest step cost of {ebt_largest_step_flops}); only a warm-up "
                f"equal to the floor {floor} may exceed it (design.md section 4.9, item 7)"
            )
    return WarmupDecision(
        warmup_steps, beta2, floor, ceiling, smallest_mark_flops, ebt_largest_step_flops,
        floor_over_ceiling and not exempt, exempt,
    )  # fmt: skip


def smallest_admissible_mark(decision: WarmupDecision) -> int:
    """The smallest mark at which the decided W stands (design.md section 4.9, item 7; owner,
    2026-11-28): where W is within its ceiling, W · 5 · the EBT's largest step cost FLOPs, the
    smallest mark whose ceiling is W; where W was taken as the floor over the ceiling, the
    smallest mark it was decided at, below which it was never checked."""
    if decision.floor_over_ceiling:
        return decision.smallest_mark_flops
    return decision.warmup_steps * round(1 / CEILING_SHARE) * decision.ebt_largest_step_flops
