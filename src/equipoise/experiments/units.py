"""Units of machine work of the v1.1 stages: the time limit of one invocation and its status
line.

Every unit fits in about 7 hours. `--max-hours` sets one deadline for the
invocation of a stage; each training run gets the time that remains as the engine's
`max_seconds`, so it stops at its next step with a resumable state, and the stage then stops and
says how to continue.
"""

import time
from collections.abc import Callable

from equipoise.experiments.runner import status

HOUR = 3600.0


class Deadline:
    """The end of an invocation's time, `max_hours` after it was made (None: no limit), on the
    clock the runs use."""

    def __init__(self, max_hours: float | None, clock: Callable[[], float] = time.monotonic):
        if max_hours is not None and not max_hours > 0:
            raise ValueError("--max-hours must be positive")
        self.clock = clock
        self.end = None if max_hours is None else clock() + max_hours * HOUR

    def remaining(self) -> float | None:
        """Seconds left, at least 0; None without a limit."""
        return None if self.end is None else max(self.end - self.clock(), 0.0)


def progress_line(
    label: str, interval: float = 60.0, clock: Callable[[], float] = time.monotonic
) -> Callable[[int, int, float], None]:
    """The status line of a training run: its label, the optimizer step, the training FLOPs and
    the wall-clock time, at most once every `interval` seconds. The same rule for every stage:
    it takes no loss and no metric, so none can reach the console (design.md section 4.9, item
    28)."""
    last = [-interval]

    def report(step: int, flops: int, wall: float) -> None:
        now = clock()
        if now - last[0] >= interval:
            last[0] = now
            status(f"{label}: step {step}, {flops:.4g} training FLOPs, {wall:.0f} s")

    return report
