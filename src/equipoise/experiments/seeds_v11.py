"""The run seeds of the v1.1 stages: three declared, disjoint ranges (decided 27 November 2026).

- CONFIRMATORY: the runs that enter a confirmatory test (`final`, `c5`, `c7`, `w5`,
  `warmup-robustness`), and the checkpoints every evaluation stage reads;
- TUNING: the trials of `tune` only, kept apart from the measured runs as in v1.0 (search seed
  100 against report seeds 0 to 4), so that hyperparameters are not chosen on the random streams
  that are later measured;
- PILOT: the list-fixing pilot (design.md section 4.9, item 28), whose runs never enter a
  confirmatory test.

All lie within the run seeds of `runtime.seeding.derive_seed`, [0, 1000). Every stage checks its
seeds against its range before any work (`require_range`).
"""

from collections.abc import Iterable
from itertools import combinations

from equipoise.runtime.seeding import RUN_SEED_STRIDE

CONFIRMATORY = range(0, 500)
TUNING = range(500, 600)
PILOT = range(900, 1000)

STAGE_RANGES = {
    "tune": TUNING,
    "pilot": PILOT,
    **dict.fromkeys(
        ("final", "warmup-robustness", "c5", "c7", "w5", "c2", "c3", "c4", "c6", "t25",
         "step-sweep"),
        CONFIRMATORY,
    ),
}  # fmt: skip
"""The seed range of every stage; an evaluation stage evaluates confirmatory checkpoints only."""

for first, second in combinations((CONFIRMATORY, TUNING, PILOT), 2):
    if set(first) & set(second):
        raise AssertionError(f"the seed ranges {first} and {second} overlap")
if any(r.start < 0 or r.stop > RUN_SEED_STRIDE for r in (CONFIRMATORY, TUNING, PILOT)):
    raise AssertionError(f"a seed range lies outside [0, {RUN_SEED_STRIDE})")


def require_range(stage: str, seeds: Iterable[int]) -> None:
    """ValueError, before any work, naming every seed of `seeds` outside the range of
    `stage`."""
    allowed = STAGE_RANGES[stage]
    outside = sorted(seed for seed in seeds if seed not in allowed)
    if outside:
        raise ValueError(
            f"the stage {stage} runs seeds in [{allowed.start}, {allowed.stop}) only; "
            f"refused: {outside}"
        )
