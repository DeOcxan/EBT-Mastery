"""The heat soak of M1: before the first setting of each `measure` invocation, one fixed heavy
training workload runs until the machine's thermal state is steady (owner, 2026-12-02;
docs/method.md section 26.10).

usage: python -m tools.v11_budget.heat_soak --dim D --depth L --seq S --batch B
       --model {autoregressive,ebt} [--steps K] [--device {cpu,mps,cuda}] [--window-seconds 60]
       [--minimum-windows 10] [--maximum-windows 30] [--tolerance 0.01]

The workload is the training step of M1 (`tools.v11_budget.step.Training`) at the largest setting of
the grid that fits in memory: the grid at the main context in reverse order (the largest size,
micro-batch and k first), each tried in its own process until one does not run out of memory
(`soak`). It runs in windows of --window-seconds (60): per window the number of steps, the median
forward-backward time of its steps and the thermal state at its end
(`tools.v11_budget.machine.thermal`: the thermal pressure level on MPS, recorded as
`thermal_pressure`; NVML's temperature, SM clock and clocks event reasons on CUDA, recorded as
`gpu_thermal`). The rule is the same on both platforms. It runs at least --minimum-windows (10, so
at least 10 min) and then until the medians of two consecutive windows differ by less than
--tolerance (1%), for at most --maximum-windows (30, so at most 30 min). These are this project's
conventions, anchored to the evidence of 2026-12-02: under M1's load the thermal pressure level rose
to heavy about 7 minutes after the run began, so 10 minutes is that time with a margin. Generation
(M6, M7) did not heat the machine there, so `latency` has no heat soak.

The record, in the invocation's entry of command.json (`heat_soak`): the setting soaked and those
that ran out of memory before it, the rule, every window and whether the plateau was reached;
when the limit comes first the measurement starts all the same, recorded as not reached. A dry
run (`--dry-run` of `measure`) runs one window only, recorded as dry. The child process prints
one JSON record on standard output and ends itself when its parent is gone
(`tools.measurement.exit_with_parent`).
"""

import argparse
import json
import sys
import time
from statistics import median

from tools.measurement import (
    TIMEOUT,
    Record,
    exit_with_parent,
    log,
    run_child,
    thermal_pressure,
)
from tools.v11_budget import machine
from tools.v11_budget.step import Training, add_setting_arguments, key

WINDOW_SECONDS = 60.0
MINIMUM_WINDOWS, MAXIMUM_WINDOWS = 10, 30
TOLERANCE = 0.01
"""The heat soak's windows of 1 minute, at least 10 and at most 30, and the 1% between the medians
of two consecutive windows: this project's conventions (owner, 2026-12-02), anchored to the
7 minutes the thermal pressure level took to reach heavy under M1's load."""
CHILD = "tools.v11_budget.heat_soak"
FIELDS = ("dim", "depth", "seq", "batch", "model", "steps")
"""The fields of a grid setting that the heat soak's process takes."""


def plateau(medians: list[float], minimum: int, tolerance: float) -> bool:
    """True once at least `minimum` windows have run and the last two medians differ by less
    than `tolerance` relative to the earlier one."""
    return len(medians) >= max(minimum, 2) and abs(medians[-1] / medians[-2] - 1) < tolerance


def soak_windows(
    step,
    window_seconds: float,
    minimum: int,
    maximum: int,
    tolerance: float,
    clock=time.perf_counter,
    thermal=thermal_pressure,
    thermal_key: str = "thermal_pressure",
) -> Record:
    """Run `step` (one training step, returning its forward-backward seconds) in windows of
    `window_seconds` until `plateau`, for at most `maximum` windows; each window records the
    thermal state at its end (`thermal`) under `thermal_key`."""
    if not 1 <= minimum <= maximum or not window_seconds > 0 or not tolerance > 0:
        raise ValueError("1 ≤ minimum ≤ maximum windows, window seconds > 0 and tolerance > 0")
    windows, medians, begun = [], [], clock()
    while len(windows) < maximum and not plateau(medians, minimum, tolerance):
        seconds, start = [], clock()
        while not seconds or clock() - start < window_seconds:
            seconds.append(step())
        medians.append(median(seconds))
        windows.append({"window": len(windows) + 1, "steps": len(seconds),
                        "median_seconds": medians[-1], thermal_key: thermal()})  # fmt: skip
        print(f"heat soak window {len(windows)}: {len(seconds)} steps, median "
              f"{medians[-1]:.4f} s, thermal {machine.thermal_label(windows[-1][thermal_key])}",
              file=sys.stderr, flush=True)  # fmt: skip
    return {"windows": windows, "plateau": plateau(medians, minimum, tolerance),
            "seconds": clock() - begun}  # fmt: skip


def candidates(grid: list[dict], context: int) -> list[dict]:
    """The settings to soak at, largest first: the grid's settings at the main context, in
    reverse order."""
    return [{name: fields[name] for name in FIELDS} for fields in grid
            if fields["seq"] == context][::-1]  # fmt: skip


def soak(args: argparse.Namespace, env, grid: list[dict]) -> Record:
    """The heat soak of one `measure` invocation into args.output: each candidate in its own
    process until one fits; its record (module docstring)."""
    out = args.output
    minimum, maximum = (1, 1) if args.dry_run else (args.soak_minimum_windows,
                                                    args.soak_maximum_windows)  # fmt: skip
    rule = {"window_seconds": args.soak_window_seconds, "minimum_windows": minimum,
            "maximum_windows": maximum, "tolerance": args.soak_tolerance}  # fmt: skip
    extra = {"device": args.device, "vocabulary": args.vocabulary, "head-width": args.head_width,
             "window-seconds": args.soak_window_seconds, "minimum-windows": minimum,
             "maximum-windows": maximum, "tolerance": args.soak_tolerance}  # fmt: skip
    timeout = maximum * args.soak_window_seconds + TIMEOUT
    not_fitting = []
    for fields in candidates(grid, args.context):
        name = key(fields["dim"], fields["depth"], fields["seq"], fields["batch"],
                   fields["model"], fields["steps"] or None)  # fmt: skip
        log(out, f"heat soak start {name} (at least {minimum}, at most {maximum} windows)")
        stdout, reason, _ = run_child(
            out, [sys.executable, "-m", CHILD], env, {**fields, **extra}, timeout,
            f"heat soak {name}",
        )  # fmt: skip
        if reason is not None:
            log(out, f"heat soak {name}: {reason}; the next smaller setting")
            not_fitting.append({"setting": name, "reason": reason})
            continue
        record = json.loads(stdout.strip().splitlines()[-1])
        log(out, f"heat soak done {name}: {len(record['windows'])} windows, plateau "
                 f"{'reached' if record['plateau'] else 'not reached'}")  # fmt: skip
        return {"setting": name, "not_fitting": not_fitting, **rule, **record,
                "dry": args.dry_run}  # fmt: skip
    log(out, "heat soak: no setting of the grid fits; measuring without it")
    return {"setting": None, "not_fitting": not_fitting, **rule, "windows": [],
            "plateau": False, "seconds": 0.0, "dry": args.dry_run}  # fmt: skip


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """The heat soak's options of `measure`."""
    parser.add_argument("--soak-window-seconds", type=float, default=WINDOW_SECONDS)
    parser.add_argument("--soak-minimum-windows", type=int, default=MINIMUM_WINDOWS)
    parser.add_argument("--soak-maximum-windows", type=int, default=MAXIMUM_WINDOWS)
    parser.add_argument("--soak-tolerance", type=float, default=TOLERANCE,
                        help="the relative difference of two consecutive windows' medians "
                             "below which the plateau is reached")  # fmt: skip


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_setting_arguments(parser)
    parser.add_argument("--window-seconds", type=float, default=WINDOW_SECONDS)
    parser.add_argument("--minimum-windows", type=int, default=MINIMUM_WINDOWS)
    parser.add_argument("--maximum-windows", type=int, default=MAXIMUM_WINDOWS)
    parser.add_argument("--tolerance", type=float, default=TOLERANCE)
    return parser.parse_args(argv)


def main(args: argparse.Namespace) -> Record:
    training = Training(args)
    return soak_windows(
        lambda: training.step().forward_backward,
        args.window_seconds,
        args.minimum_windows,
        args.maximum_windows,
        args.tolerance,
        thermal=lambda: machine.thermal(training.device),
        thermal_key=machine.thermal_key(training.device),
    )


if __name__ == "__main__":
    exit_with_parent()
    print(json.dumps(main(parse()), sort_keys=True))
